// FP32 Mamba operations used by the DPCRN frame kernel.
static inline float32x4_t silu(float32x4_t x) {
    return vmulq_f32(x, sig(x));
}

// One causal Mamba step over the 24 context bands. The convolution and SSM
// retain their frame-graph state layouts so either runtime can resume a stream.
static void mamba_step(int width, const MambaWeights& w, float* x, const float* cache, const float* h,
                       float* next_cache, float* next_h, bool keep) {
    constexpr int rows = kContextBands;
    constexpr int entries = rows * kMaxHidden;
    const int rank = width / 16;
    const int projected = rank + 2 * kStateWidth;
    thread_local float context[entries], xz[2 * entries], u[entries], mix[rows * (8 + 2 * kStateWidth)];
    thread_local float delta_input[rows * 8], delta[entries], exp_delta[entries], y[entries];
    thread_local float expanded[kBands * kMaxHidden];

    gemm(rows, width, kBands, w.pool, x, context);
    gemm(rows, 2 * width, width, context, w.input, xz);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < width; col += 4) {
            const int i = row * width + col;
            const auto recent = vld1q_f32(xz + 2 * row * width + col);
            const auto history = vld3q_f32(cache + 3 * i);
            const auto taps = vld4q_f32(w.conv + 4 * col);
            auto conv = vfmaq_f32(vld1q_f32(w.conv_bias + col), history.val[0], taps.val[0]);
            conv = vfmaq_f32(conv, history.val[1], taps.val[1]);
            conv = vfmaq_f32(conv, history.val[2], taps.val[2]);
            conv = vfmaq_f32(conv, recent, taps.val[3]);
            vst1q_f32(u + i, silu(conv));
            const auto zero = vdupq_n_f32(0);
            const float32x4x3_t updated = keep
                ? float32x4x3_t{{history.val[1], history.val[2], recent}}
                : float32x4x3_t{{zero, zero, zero}};
            vst3q_f32(next_cache + 3 * i, updated);
        }
    }
    gemm(rows, projected, width, u, w.project, mix);
    for (int row = 0; row < rows; ++row)
        std::memcpy(delta_input + row * rank, mix + row * projected, rank * sizeof(float));
    gemm(rows, width, rank, delta_input, w.delta, delta);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < width; col += 4) {
            const int i = row * width + col;
            const auto raw = vaddq_f32(vld1q_f32(delta + i), vld1q_f32(w.delta_bias + col));
            vst1q_f32(delta + i, vmaxq_f32(raw, vdupq_n_f32(0)));
            vst1q_f32(exp_delta + i, gate_exp(vnegq_f32(vabsq_f32(raw))));
            vst1q_f32(y + i, silu(vld1q_f32(xz + (2 * row + 1) * width + col)));
        }
    }
    const int count = rows * width;
    vvlog1pf(exp_delta, exp_delta, &count);
    for (int row = 0; row < rows; ++row) {
        const float* b = mix + row * projected + rank;
        const float* c = b + kStateWidth;
        for (int col = 0; col < width; ++col) {
            const int i = row * width + col;
            const float dt = delta[i] + exp_delta[i];
            const float drive = dt * u[i];
            auto readout = vdupq_n_f32(0);
            for (int s = 0; s < kStateWidth; s += 4) {
                const int index = i * kStateWidth + s;
                const auto decay = gate_exp(vmulq_n_f32(vld1q_f32(w.decay + col * kStateWidth + s), dt));
                const auto updated = vfmaq_n_f32(vmulq_f32(vld1q_f32(h + index), decay), vld1q_f32(b + s), drive);
                vst1q_f32(next_h + index, keep ? updated : vdupq_n_f32(0));
                readout = vfmaq_f32(readout, updated, vld1q_f32(c + s));
            }
            y[i] *= vaddvq_f32(readout) + w.skip[col] * u[i];
        }
    }
    gemm(rows, width, width, y, w.output, context);
    for (int row = 0; row < rows; ++row) {
        auto* values = context + row * width;
        norm(width, values, nullptr, w.norm.gain, w.norm.shift, values, 1e-5f);
    }
    gemm(kBands, width, rows, w.expand, context, expanded);
    vDSP_vadd(x, 1, expanded, 1, x, 1, kBands * width);
}
