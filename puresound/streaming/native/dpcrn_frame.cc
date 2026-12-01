// Single-hop FP32 DPCRN and DPCRN-Mamba for Apple Silicon.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "include/onnxruntime_c_api.h"

namespace {
constexpr int kBands = 64;
constexpr int kChannels = 128;
constexpr int kMaxHidden = 128;
constexpr int kFramePorts = 15;
constexpr int kWeightPorts = 49;
constexpr int kMambaWeightPorts = 63;
constexpr int kContextBands = 24;
constexpr int kStateWidth = 16;
constexpr int kScratchFloats = kBands * kMaxHidden * (8 + 2);

enum Port {
    Spectrum,
    Down0,
    Down1,
    Down2,
    Up0,
    Up1,
    Up2,
    Hidden0,
    Hidden1,
    Cell0,
    Cell1,
    Skip1,
    Skip2,
    NoisyCache,
    Counter
};

struct Dense {
    const float *weights, *bias;
};
struct Normalization {
    const float *gain, *shift;
};
struct Convolution {
    Dense filter;
    float slope;
};
struct TransposeConvolution {
    Dense filter;
    Normalization norm;
    float slope;
};
struct RecurrentBlock {
    const float *intra_input, *intra_recurrent, *intra_bias;
    Dense intra_projection;
    Normalization intra_norm;
    Dense inter_gates, inter_projection;
    Normalization inter_norm;
};
struct MambaWeights {
    const float *pool, *expand, *input, *conv, *conv_bias, *project, *delta, *delta_bias;
    const float *decay, *skip, *output;
    Normalization norm;
};
struct FrameWeights {
    Normalization input_norm;
    Convolution down[3];
    RecurrentBlock recurrent[2];
    TransposeConvolution up[2];
    Dense mask;
    MambaWeights mamba[2];
};

// Clamp before range reduction so the vector exponent cannot overflow.
// The polynomial is evaluated over [-ln(2)/2, ln(2)/2].
static inline float32x4_t gate_exp(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0f)), vdupq_n_f32(88.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.442695041f));
    const float32x4_t r = vmlsq_n_f32(x, n, 0.69314718056f);
    // Evaluate pairs of coefficients independently to shorten the dependent
    // SIMD instruction chain in the recurrent gate.
    const auto r2 = vmulq_f32(r, r);
    const auto p01 = vaddq_f32(vdupq_n_f32(1.f), r);
    const auto p23 = vfmaq_n_f32(vdupq_n_f32(0.49999086f), r, 0.16666457f);
    const auto p45 = vfmaq_n_f32(vdupq_n_f32(0.04189467f), r, 0.00837191f);
    const auto p = vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p45));
    return vmulq_f32(p,
                     vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23)));
}
static inline float32x4_t sig(float32x4_t x) {
    const auto one = vdupq_n_f32(1.f);
    return vdivq_f32(one, vaddq_f32(one, gate_exp(vnegq_f32(x))));
}
static inline float32x4_t tanh_v(float32x4_t x) {
    const auto one = vdupq_n_f32(1.f);
    const auto v = gate_exp(vmulq_n_f32(vabsq_f32(x), -2.0f));
    const auto a = vdivq_f32(vsubq_f32(one, v), vaddq_f32(one, v));
    return vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.f)), vnegq_f32(a), a);
}

static void gemm(int m, int n, int k, const float* x, const float* w, float* y) {
    // The constant projection is already laid out as [input, output].
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, x, k, w, n, 0, y, n);
}

// Each intra LSTM scans frequency inside the current hop. Its two
// directions start from zero and never read temporal state or other hops.
template <typename WaitForProjection = std::nullptr_t>
static void dir(int hidden, const float* r, const float* b, const float* wx, float* y, bool reverse,
                int wx_stride = 0, WaitForProjection wait_for_projection = nullptr) {
    constexpr bool split_projection = !std::is_same_v<WaitForProjection, std::nullptr_t>;
    const int hdim = split_projection ? kMaxHidden : hidden;
    const int G = 4 * hdim;
    if (!wx_stride) wx_stride = 2 * G;
    float h[128] = {}, c[128] = {}, rh[512];
    for (int i = 0; i < kBands; i++) {
        if constexpr (split_projection) {
            if (i == kBands / 2) wait_for_projection();
        }
        const int j = reverse ? kBands - 1 - i : i;
        if (i)
            cblas_sgemv(CblasRowMajor, CblasTrans, hdim, G, 1, r, G, h, 1, 0, rh, 1);
        else
            std::memset(rh, 0, G * sizeof(float));
        const float* w = wx + j * wx_stride;
        for (int k = 0; k < hdim; k += 4) {
            float32x4_t a[4];
            for (int g = 0; g < 4; g++) {
                int s = g * hdim + k;
                a[g] = vaddq_f32(vaddq_f32(vld1q_f32(w + s), vld1q_f32(rh + s)), vld1q_f32(b + s));
            }
            const auto nc = vfmaq_f32(vmulq_f32(sig(a[2]), vld1q_f32(c + k)), sig(a[0]), tanh_v(a[3]));
            const auto nh = vmulq_f32(sig(a[1]), tanh_v(nc));
            vst1q_f32(c + k, nc);
            vst1q_f32(h + k, nh);
            vst1q_f32(y + j * 2 * hdim + k, nh);
        }
    }
}

static void norm(int n, const float* x, const float* bias, const float* gamma, const float* beta,
                 float* residual, float eps) {
    float32x4_t sum = vdupq_n_f32(0);
    float32x4_t vals[128];
    int lanes = n / 4;
    for (int i = 0; i < lanes; i++) {
        vals[i] = vld1q_f32(x + i * 4);
        if (bias) vals[i] = vaddq_f32(vals[i], vld1q_f32(bias + i * 4));
        sum = vaddq_f32(sum, vals[i]);
    }
    const auto mean = vdupq_n_f32(vaddvq_f32(sum) / n);
    auto squares = vdupq_n_f32(0);
    for (int i = 0; i < lanes; i++) {
        vals[i] = vsubq_f32(vals[i], mean);
        squares = vfmaq_f32(squares, vals[i], vals[i]);
    }
    float inv = 1.f / std::sqrt(vaddvq_f32(squares) / n + eps);
    for (int i = 0; i < lanes; i++) {
        int j = 4 * i;
        auto base = vld1q_f32(beta + j);
        if (residual != x) base = vaddq_f32(base, vld1q_f32(residual + j));
        vst1q_f32(residual + j, vfmaq_f32(base, vmulq_n_f32(vals[i], inv), vld1q_f32(gamma + j)));
    }
}

// The temporal LSTM advances once for each frequency bin. The halves
// write disjoint state and output rows, so independent streams can share
// the immutable weights without a scratch-buffer lock.
template <int Rows>
static void inter_rows(int H, const RecurrentBlock& w, float* x, const float* hs, const float* cs, float* hn,
                       float* cn, bool keep, const float* intra) {
    int G = 4 * H;
    // The 64-row path must also fit on a caller with a small thread stack.
    thread_local float proj[Rows * 128], packed[Rows * 256], wx[Rows * 512], y[Rows * 128];
    gemm(Rows, 128, 2 * H, intra, w.intra_projection.weights, proj);
    for (int f = 0; f < Rows; f++) {
        int offset = f * (128 + H);
        norm(128, proj + f * 128, w.intra_projection.bias, w.intra_norm.gain, w.intra_norm.shift, x + f * 128,
             1e-5f);
        std::memcpy(packed + offset, x + f * 128, 128 * sizeof(float));
        std::memcpy(packed + offset + 128, hs + f * H, H * sizeof(float));
    }
    gemm(Rows, G, 128 + H, packed, w.inter_gates.weights, wx);
    for (int f = 0; f < Rows; f++) {
        float* yy = y + f * H;
        const float* row = wx + f * G;
        for (int k = 0; k < H; k += 4) {
            float32x4_t gate[4];
            for (int g = 0; g < 4; g++) {
                int j = g * H + k;
                gate[g] = vaddq_f32(vld1q_f32(row + j), vld1q_f32(w.inter_gates.bias + j));
            }
            const auto nc =
                vfmaq_f32(vmulq_f32(sig(gate[1]), vld1q_f32(cs + f * H + k)), sig(gate[0]), tanh_v(gate[2]));
            const auto nh = vmulq_f32(sig(gate[3]), tanh_v(nc));
            vst1q_f32(yy + k, nh);
            vst1q_f32(hn + f * H + k, keep ? nh : vdupq_n_f32(0));
            vst1q_f32(cn + f * H + k, keep ? nc : vdupq_n_f32(0));
        }
    }
    gemm(Rows, 128, H, y, w.inter_projection.weights, proj);
    for (int f = 0; f < Rows; f++)
        norm(128, proj + f * 128, w.inter_projection.bias, w.inter_norm.gain, w.inter_norm.shift, x + f * 128,
             1e-5f);
}

// One sleeping helper per PCM stream. Work is handed back before the next hop.
class RecurrentWorker {
   public:
    RecurrentWorker() : worker_([this] { serve(); }) {}
    ~RecurrentWorker() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_one();
        worker_.join();
    }

    template <class Operation>
    void pair(Operation operation) {
        {
            std::lock_guard lock(mutex_);
            context_ = &operation;
            run_ = [](void* context) { (*static_cast<Operation*>(context))(1); };
        }
        ready_.notify_one();
        operation(0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [&] { return context_ == nullptr; });
    }

   private:
    void serve() {
        std::unique_lock lock(mutex_);
        while (true) {
            ready_.wait(lock, [&] { return stopping_ || context_ != nullptr; });
            if (stopping_) return;
            auto* context = context_;
            auto run = run_;
            lock.unlock();
            run(context);
            lock.lock();
            context_ = nullptr;
            done_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_, done_;
    void* context_ = nullptr;
    void (*run_)(void*) = nullptr;
    bool stopping_ = false;
    std::thread worker_;
};

static float* intra(int H, int channels, const RecurrentBlock& w, const float* x, float* scratch,
                    RecurrentWorker* worker = nullptr) {
    int G = 4 * H;
    float* wx = scratch;
    float* y = scratch + kBands * 8 * kMaxHidden;
    gemm(kBands, 2 * G, channels, x, w.intra_input, wx);

    const auto direction = [&](size_t d) {
        dir(H, w.intra_recurrent + d * G * H, w.intra_bias + d * G, wx + d * G, y + d * H, d != 0);
    };
    if (worker)
        worker->pair(direction);
    else
        dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t d) { direction(d); });
    return y;
}

static void dprnn(int H, const RecurrentBlock& w, float* x, const float* hs, const float* cs, float* hn,
                  float* cn, bool keep, float* scratch) {
    float* y = intra(H, kChannels, w, x, scratch);
    if (H == kMaxHidden) {
        // In the wide model, one 64-row temporal projection has better
        // packing reuse and avoids a second worker join in each block.
        inter_rows<kBands>(H, w, x, hs, cs, hn, cn, keep, y);
        return;
    }
    dispatch_apply(2, DISPATCH_APPLY_AUTO, ^(size_t part) {
      size_t begin = part * (kBands / 2);
      inter_rows<kBands / 2>(H, w, x + begin * 128, hs + begin * H, cs + begin * H, hn + begin * H,
                             cn + begin * H, keep, y + begin * 2 * H);
    });
}

#include "include/mamba_frame.h"

static void dprnn_mamba(int width, const RecurrentBlock& w, const MambaWeights& mamba, float* x,
                        const float* cache, const float* h, float* next_cache, float* next_h, bool keep,
                        float* scratch, RecurrentWorker* worker) {
    const float* y = intra(width, width, w, x, scratch, worker);
    gemm(kBands, width, 2 * width, y, w.intra_projection.weights, scratch);
    for (int row = 0; row < kBands; ++row)
        norm(width, scratch + row * width, w.intra_projection.bias, w.intra_norm.gain,
             w.intra_norm.shift, x + row * width, 1e-5f);
    mamba_step(width, mamba, x, cache, h, next_cache, next_h, keep);
}

class TwoWayBarrier {
   public:
    void arrive() {
        std::unique_lock lock(mutex_);
        const int previous = generation_;
        if (waiting_) {
            waiting_ = false;
            ++generation_;
            lock.unlock();
            arrived_.notify_one();
        } else {
            waiting_ = true;
            arrived_.wait(lock, [&] { return generation_ != previous; });
        }
    }

   private:
    std::mutex mutex_;
    std::condition_variable arrived_;
    int generation_ = 0;
    bool waiting_ = false;
};

// Both directions have consumed half their input when they cross the midpoint.
// A direction can use the other half as soon as that projection is published.
class IntraProjections {
   public:
    void publish() {
        if (ready_.fetch_add(1, std::memory_order_acq_rel) == 0) return;
        // Serialize notification with the wait check to avoid a lost wakeup.
        std::lock_guard lock(mutex_);
        changed_.notify_one();
    }

    void wait_for_both() {
        if (both_ready()) return;
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return both_ready(); });
    }

   private:
    bool both_ready() const { return ready_.load(std::memory_order_acquire) == 2; }

    std::atomic<int> ready_{0};
    std::mutex mutex_;
    std::condition_variable changed_;
};

static void dprnn_wide_pair(const FrameWeights& weights, float* x, const float* const* inputs,
                            float* const* outputs, bool keep, float* scratch, RecurrentWorker& worker) {
    float* y = scratch + kBands * 8 * kMaxHidden;
    constexpr int H = kMaxHidden, G = H * 4, rows = kBands / 2;
    TwoWayBarrier stage;
    IntraProjections second_layer_projection;
    worker.pair([&](size_t part) {
        const size_t begin = part * rows;
        for (int i = 0; i < 2; ++i) {
            const auto& w = weights.recurrent[i];
            const float* recurrent = w.intra_recurrent + part * G * H;
            const float* bias = w.intra_bias + part * G;
            if (i == 0) {
                float* wx = scratch + part * kBands * G;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, kBands, G, kChannels, 1, x,
                            kChannels, w.intra_input + part * G, 2 * G, 0, wx, G);
                dir(H, recurrent, bias, wx, y + part * H, part != 0, G);
            } else {
                // Each lane projects its rows after finishing the first layer on
                // those rows. At the midpoint the peer's publication also
                // guarantees it is done reading the previous layer's output.
                gemm(rows, 2 * G, kChannels, x + begin * kChannels, w.intra_input,
                     scratch + begin * (2 * G));
                second_layer_projection.publish();
                dir(H, recurrent, bias, scratch + part * G, y + part * H, part != 0, 2 * G,
                    [&] { second_layer_projection.wait_for_both(); });
            }
            stage.arrive();
            inter_rows<rows>(H, w, x + begin * kChannels, inputs[Hidden0 + i] + begin * H,
                             inputs[Cell0 + i] + begin * H, outputs[Hidden0 + i] + begin * H,
                             outputs[Cell0 + i] + begin * H, keep, y + begin * 2 * H);
        }
    });
}

static void down(const float* x, const float* cache, float* y, float* newcache, int fi, int ci, int co,
                 int stride, int k, const Convolution& w, float* scratch) {
    float* old = scratch;
    float* patch = scratch + 96 * 64;
    vDSP_mtrans(cache, 1, old, 1, fi, ci);
    vDSP_mtrans(x, 1, newcache, 1, ci, fi);
    int fo = fi / stride;
    for (int i = 0; i < fo; i++)
        for (int j = 0; j < k; j++) {
            int f = i * stride + j - k / 2;
            size_t o = (i * k + j) * ci * 2;
            if (f >= 0 && f < fi) {
                std::memcpy(patch + o, old + f * ci, ci * sizeof(float));
                std::memcpy(patch + o + ci, x + f * ci, ci * sizeof(float));
            } else
                std::memset(patch + o, 0, ci * 2 * sizeof(float));
        }
    gemm(fo, co, k * 2 * ci, patch, w.filter.weights, y);
    float slope = w.slope;
    for (int f = 0; f < fo; f++)
        for (int o = 0; o < co; o++) {
            auto& v = y[f * co + o];
            v += w.filter.bias[o];
            if (v < 0) v *= slope;
        }
}

static void up(const float* input, const float* skip, const float* prev, float* y, float* next, int fi,
               int ci, int co, int stride, int k, const Dense& filter,
               const TransposeConvolution* postprocess, float* scratch) {
    float* concat = scratch;
    float* raw = scratch + 128 * 256;
    for (int f = 0; f < fi; f++) {
        std::memcpy(concat + f * 2 * ci, input + f * ci, ci * sizeof(float));
        std::memcpy(concat + f * 2 * ci + ci, skip + f * ci, ci * sizeof(float));
    }
    gemm(fi, k * 2 * co, ci * 2, concat, filter.weights, raw);
    for (int f = 0; f < fi * stride; f++) {
        float sum0[96] = {}, sum1[96] = {};
        for (int ff = (f + k / 2) % stride; ff < k; ff += stride) {
            int src = (f + k / 2 - ff) / stride;
            if (src < 0 || src >= fi) continue;
            auto ptr = raw + (src * k + ff) * 2 * co;
            for (int c = 0; c < co; c++) {
                sum0[c] += ptr[c];
                sum1[c] += ptr[c + co];
            }
        }
        for (int c = 0; c < co; c++) {
            int ch = c * (fi * stride) + f;
            // Each transpose-convolution tap carries the bias. The pending
            // tap from the previous hop supplies the one bias we keep.
            float curr = (sum0[c] + filter.bias[c] + prev[ch]) - filter.bias[c];
            next[ch] = sum1[c] + filter.bias[c];
            if (postprocess) {
                curr = curr * postprocess->norm.gain[c] + postprocess->norm.shift[c];
                if (curr < 0) curr *= postprocess->slope;
            }
            y[f * co + c] = curr;
        }
    }
}

static void run_frame(const float* const* inputs, float* const* outputs, const FrameWeights& w, int C1,
                      int C2, int H, RecurrentWorker* worker = nullptr, bool mamba = false) {
    // The largest projection would otherwise overflow a Python or GCD worker
    // stack. The encode, recurrent and decode stages reuse one per-thread
    // buffer. Each dispatch joins before the following stage reclaims it.
    thread_local float scratch[kScratchFloats];
    const float* noisy = inputs[Spectrum];
    float x0[512], x1[128 * 48], x2[64 * 96], x3[64 * 128], main[64 * 128], skip1[64 * 96],
        oldskip2[128 * 48], skip2[128 * 48], y0[64 * 96], y1[128 * 48], y2[512];
    for (int f = 0; f < 256; f++) {
        for (int c = 0; c < 2; c++) {
            int j = c * 256 + f;
            x0[j] = noisy[2 * (f + 1) + c];
            std::memcpy(outputs[NoisyCache] + j * 3, inputs[NoisyCache] + j * 3 + 1, 2 * sizeof(float));
            outputs[NoisyCache][j * 3 + 2] = x0[j];
        }
    }
    norm(512, x0, nullptr, w.input_norm.gain, w.input_norm.shift, x0, 1e-8f);
    float x0f[512];
    vDSP_mtrans(x0, 1, x0f, 1, 256, 2);
    down(x0f, inputs[Down0], x1, outputs[Down0], 256, 2, C1, 2, 5, w.down[0], scratch);
    down(x1, inputs[Down1], x2, outputs[Down1], 128, C1, C2, 2, 3, w.down[1], scratch);
    const int channels = mamba ? H : kChannels;
    down(x2, inputs[Down2], x3, outputs[Down2], 64, C2, channels, 1, 3, w.down[2], scratch);
    bool keep = inputs[Counter][0] >= 3.f;
    outputs[Counter][0] = inputs[Counter][0] + 1.f;
    std::memcpy(main, x3, kBands * channels * sizeof(float));
    if (mamba) {
        for (int i = 0; i < 2; ++i)
            dprnn_mamba(H, w.recurrent[i], w.mamba[i], main, inputs[Hidden0 + i], inputs[Cell0 + i],
                        outputs[Hidden0 + i], outputs[Cell0 + i], keep, scratch, worker);
    } else if (worker) {
        dprnn_wide_pair(w, main, inputs, outputs, keep, scratch, *worker);
    } else {
        dprnn(H, w.recurrent[0], main, inputs[Hidden0], inputs[Cell0], outputs[Hidden0], outputs[Cell0], keep,
              scratch);
        dprnn(H, w.recurrent[1], main, inputs[Hidden1], inputs[Cell1], outputs[Hidden1], outputs[Cell1], keep,
              scratch);
    }
    up(main, x3, inputs[Up0], y0, outputs[Up0], 64, channels, C2, 1, 3, w.up[0].filter, &w.up[0], scratch);
    vDSP_mtrans(inputs[Skip1], 1, skip1, 1, 64, C2);
    std::memcpy(outputs[Skip1], outputs[Down2], 64 * C2 * sizeof(float));
    up(y0, skip1, inputs[Up1], y1, outputs[Up1], 64, C2, C1, 2, 3, w.up[1].filter, &w.up[1], scratch);
    for (int i = 0; i < C1 * 128; i++) {
        oldskip2[i] = inputs[Skip2][2 * i];
        outputs[Skip2][2 * i] = inputs[Skip2][2 * i + 1];
        outputs[Skip2][2 * i + 1] = outputs[Down1][i];
    }
    vDSP_mtrans(oldskip2, 1, skip2, 1, 128, C1);
    up(y1, skip2, inputs[Up2], y2, outputs[Up2], 128, C1, 2, 2, 5, w.mask, nullptr, scratch);
    outputs[Spectrum][0] = outputs[Spectrum][1] = 0.f;
    for (int f = 0; f < 256; f++) {
        float r = inputs[NoisyCache][f * 3], i = inputs[NoisyCache][(256 + f) * 3];
        float mr = y2[2 * f], mi = y2[2 * f + 1];
        outputs[Spectrum][2 + 2 * f] = r * mr - i * mi;
        outputs[Spectrum][3 + 2 * f] = r * mi + i * mr;
    }
}

using Shape = std::vector<int64_t>;

static std::array<Shape, kFramePorts> frame_shapes(int low, int middle, int hidden, bool mamba) {
    std::array<Shape, kFramePorts> shapes{
        Shape{1, 257, 2}, {1, 2, 256, 1}, {1, low, 128, 1},
        {1, middle, 64, 1}, {1, middle, 64, 1}, {1, low, 128, 1}, {1, 2, 256, 1},
        {1, kBands, hidden}, {1, kBands, hidden}, {1, kBands, hidden}, {1, kBands, hidden},
        {1, middle, 64, 1}, {1, low, 128, 2}, {1, 2, 256, 3}, {1},
    };
    if (mamba)
        for (int i = 0; i < 2; ++i) {
            shapes[Hidden0 + i] = {kContextBands, hidden, 3};
            shapes[Cell0 + i] = {kContextBands, hidden, kStateWidth};
        }
    return shapes;
}

struct Kernel {
    const OrtApi* api;
    int low_channels, middle_channels, hidden;
    std::array<Shape, kFramePorts> shapes;
    std::array<std::vector<float>, kMambaWeightPorts> parameters;
    FrameWeights weights;
};

template <size_t N>
static FrameWeights assign_weights(const std::array<std::vector<float>, N>& parameters, bool mamba = false) {
    size_t index = 0;
    const auto take = [&] { return parameters[index++].data(); };
    const auto dense = [&] { return Dense{take(), take()}; };
    const auto affine = [&] { return Normalization{take(), take()}; };
    FrameWeights weights{};
    weights.input_norm = affine();
    for (auto& layer : weights.down) layer = {dense(), *take()};
    for (int i = 0; i < 2; ++i) {
        auto& block = weights.recurrent[i];
        block = {take(), take(), take(), dense(), affine(), {}, {}, {}};
        if (mamba) {
            weights.mamba[i] = {take(), take(), take(), take(), take(), take(), take(), take(),
                                take(), take(), take(), affine()};
        } else {
            block.inter_gates = dense();
            block.inter_projection = dense();
            block.inter_norm = affine();
        }
    }
    for (auto& layer : weights.up) layer = {dense(), affine(), *take()};
    weights.mask = dense();
    return weights;
}

struct ParameterLayout {
    int elements;
    int projection_inputs = 0;
};

static std::vector<ParameterLayout> parameter_layouts(int low, int middle, int hidden, bool mamba = false) {
    const int gates = 4 * hidden;
    const int channels = mamba ? hidden : kChannels;
    const int rank = hidden / 16;
    const auto projection = [](int outputs, int inputs) { return ParameterLayout{outputs * inputs, inputs}; };
    std::vector<ParameterLayout> layouts{
        {512},       {512}, projection(low, 2 * 5 * 2),
        {low},       {1},   projection(middle, low * 3 * 2),
        {middle},    {1},   projection(channels, middle * 3 * 2),
        {channels},  {1},
    };
    for (int i = 0; i < 2; ++i) {
        layouts.insert(layouts.end(), {
                                          projection(2 * gates, channels),
                                          {2 * gates * hidden},
                                          {2 * gates},
                                          projection(channels, 2 * hidden),
                                          {channels}, {channels}, {channels},
                                      });
        if (mamba)
            layouts.insert(layouts.end(), {
                {kContextBands * kBands}, {kBands * kContextBands}, {2 * hidden * hidden},
                {4 * hidden}, {hidden}, {hidden * (rank + 2 * kStateWidth)}, {rank * hidden},
                {hidden}, {hidden * kStateWidth}, {hidden}, {hidden * hidden}, {hidden}, {hidden},
            });
        else
            layouts.insert(layouts.end(), {
                projection(gates, channels + hidden), {gates}, projection(channels, hidden),
                {channels}, {channels}, {channels},
            });
    }
    layouts.insert(layouts.end(), {
                                      projection(middle * 3 * 2, 2 * channels),
                                      {middle},
                                      {middle},
                                      {middle},
                                      {1},
                                      projection(low * 3 * 2, 2 * middle),
                                      {low},
                                      {low},
                                      {low},
                                      {1},
                                      projection(2 * 5 * 2, 2 * low),
                                      {2},
                                  });
    return layouts;
}

static void store_parameter(std::vector<float>& parameter, const float* values, ParameterLayout layout) {
    const auto [size, columns] = layout;
    if (columns) {
        parameter.resize(size);
        vDSP_mtrans(values, 1, parameter.data(), 1, columns, size / columns);
    } else {
        parameter.assign(values, values + size);
    }
}

static OrtStatus* validate_input(const OrtApi* api, const OrtKernelInfo* info, size_t index,
                                 const Shape& expected) {
    OrtTypeInfo* type = nullptr;
    auto* status = api->KernelInfo_GetInputTypeInfo(info, index, &type);
    if (status) return status;
    const OrtTensorTypeAndShapeInfo* tensor = nullptr;
    status = api->CastTypeInfoToTensorInfo(type, &tensor);
    size_t rank = 0;
    ONNXTensorElementDataType dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    std::array<int64_t, 4> dimensions{};
    if (!status && tensor) status = api->GetDimensionsCount(tensor, &rank);
    if (!status && rank == expected.size()) status = api->GetDimensions(tensor, dimensions.data(), rank);
    if (!status && tensor) status = api->GetTensorElementType(tensor, &dtype);
    api->ReleaseTypeInfo(type);
    if (status) return status;
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || rank != expected.size() ||
        !std::equal(expected.begin(), expected.end(), dimensions.begin()))
        return api->CreateStatus(ORT_INVALID_ARGUMENT,
                                 "DPCRN frame received an incompatible frame or state shape");
    return nullptr;
}

template <bool Mamba>
static OrtStatus* ORT_API_CALL create(const OrtCustomOp*, const OrtApi* api, const OrtKernelInfo* info,
                                      void** result) {
    try {
        int64_t low = 0, middle = 0, hidden = 0;
        if (auto* status = api->KernelInfoGetAttribute_int64(info, "low_channels", &low)) return status;
        if (auto* status = api->KernelInfoGetAttribute_int64(info, "middle_channels", &middle)) return status;
        if (auto* status = api->KernelInfoGetAttribute_int64(info, "hidden", &hidden)) return status;
        if (!((low == 32 && middle == 64 && hidden == 96) ||
              (low == 48 && middle == 96 && hidden == kMaxHidden)))
            return api->CreateStatus(ORT_INVALID_ARGUMENT, "DPCRN frame received unsupported channel widths");
        auto kernel = std::make_unique<Kernel>();
        kernel->api = api;
        kernel->low_channels = static_cast<int>(low);
        kernel->middle_channels = static_cast<int>(middle);
        kernel->hidden = static_cast<int>(hidden);
        kernel->shapes = frame_shapes(kernel->low_channels, kernel->middle_channels, kernel->hidden, Mamba);
        for (size_t i = 0; i < kFramePorts; ++i)
            if (auto* status = validate_input(api, info, i, kernel->shapes[i])) return status;
        const auto layouts = parameter_layouts(kernel->low_channels, kernel->middle_channels, kernel->hidden, Mamba);
        for (size_t i = 0; i < layouts.size(); ++i) {
            const OrtValue* value = nullptr;
            int is_constant = 0;
            if (auto* status =
                    api->KernelInfoGetConstantInput_tensor(info, kFramePorts + i, &is_constant, &value))
                return status;
            if (!is_constant || !value)
                return api->CreateStatus(ORT_INVALID_ARGUMENT, "DPCRN frame requires constant weights");
            if (auto* status = validate_input(api, info, kFramePorts + i, Shape{layouts[i].elements}))
                return status;
            void* data = nullptr;
            if (auto* status = api->GetTensorMutableData(const_cast<OrtValue*>(value), &data)) return status;
            store_parameter(kernel->parameters[i], static_cast<const float*>(data), layouts[i]);
        }
        kernel->weights = assign_weights(kernel->parameters, Mamba);
        *result = kernel.release();
        return nullptr;
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}

template <bool Mamba>
static OrtStatus* ORT_API_CALL compute(void* raw, OrtKernelContext* context) {
    const auto* kernel = static_cast<const Kernel*>(raw);
    const auto* api = kernel->api;
    std::array<const float*, kFramePorts> inputs{};
    std::array<float*, kFramePorts> outputs{};
    for (size_t i = 0; i < kFramePorts; ++i) {
        const OrtValue* in = nullptr;
        if (auto* status = api->KernelContext_GetInput(context, i, &in)) return status;
        void* in_data = nullptr;
        if (auto* status = api->GetTensorMutableData(const_cast<OrtValue*>(in), &in_data)) return status;
        inputs[i] = static_cast<const float*>(in_data);

        OrtValue* out = nullptr;
        const Shape& shape = kernel->shapes[i];
        if (auto* status = api->KernelContext_GetOutput(context, i, shape.data(), shape.size(), &out))
            return status;
        void* out_data = nullptr;
        if (auto* status = api->GetTensorMutableData(out, &out_data)) return status;
        outputs[i] = static_cast<float*>(out_data);
    }
    run_frame(inputs.data(), outputs.data(), kernel->weights, kernel->low_channels, kernel->middle_channels,
              kernel->hidden, nullptr, Mamba);
    return nullptr;
}

template <bool Mamba>
static const char* ORT_API_CALL name(const OrtCustomOp*) { return Mamba ? "MambaFrame" : "ViFrame"; }
static const char* ORT_API_CALL provider(const OrtCustomOp*) { return "CPUExecutionProvider"; }
template <bool Mamba>
static size_t ORT_API_CALL inputs(const OrtCustomOp*) {
    return kFramePorts + (Mamba ? kMambaWeightPorts : kWeightPorts);
}
static size_t ORT_API_CALL outputs(const OrtCustomOp*) { return kFramePorts; }
static ONNXTensorElementDataType ORT_API_CALL float_type(const OrtCustomOp*, size_t) {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
static OrtCustomOpInputOutputCharacteristic ORT_API_CALL required(const OrtCustomOp*, size_t) {
    return INPUT_OUTPUT_REQUIRED;
}
static OrtMemType ORT_API_CALL memory(const OrtCustomOp*, size_t) { return OrtMemTypeDefault; }
static void ORT_API_CALL destroy(void* kernel) { delete static_cast<Kernel*>(kernel); }
template <bool Mamba>
static OrtCustomOp custom_op = []() {
    OrtCustomOp op{};
    op.version = ORT_API_VERSION;
    op.CreateKernelV2 = create<Mamba>;
    op.KernelComputeV2 = compute<Mamba>;
    op.GetName = name<Mamba>;
    op.GetExecutionProviderType = provider;
    op.GetInputTypeCount = inputs<Mamba>;
    op.GetOutputTypeCount = outputs;
    op.GetInputType = float_type;
    op.GetOutputType = float_type;
    op.GetInputCharacteristic = required;
    op.GetOutputCharacteristic = required;
    op.GetInputMemoryType = memory;
    op.KernelDestroy = destroy;
    return op;
}();
}  // namespace

extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api) return base->GetApi(1)->CreateStatus(ORT_FAIL, "DPCRN frame kernels need ORT API 20 or newer");
    try {
        struct Domain {
            const OrtApi* api;
            OrtCustomOpDomain* value = nullptr;
            ~Domain() {
                if (value) api->ReleaseCustomOpDomain(value);
            }
            OrtStatus* add(OrtSessionOptions* options, const char* name, const OrtCustomOp* op) {
                if (!value) {
                    if (auto* status = api->CreateCustomOpDomain(name, &value)) return status;
                    if (auto* status = api->CustomOpDomain_Add(value, op)) {
                        api->ReleaseCustomOpDomain(value);
                        value = nullptr;
                        return status;
                    }
                }
                return api->AddCustomOpDomain(options, value);
            }
        };
        static Domain vi{api}, dpcrn{api};
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (auto* status = vi.add(options, "com.puresound.vi", &custom_op<false>)) return status;
        return dpcrn.add(options, "com.puresound.dpcrn", &custom_op<true>);
    } catch (const std::exception& error) {
        return api->CreateStatus(ORT_FAIL, error.what());
    }
}

namespace {
constexpr vDSP_Length kPcmFftLog2 = 9;
constexpr size_t kPcmWindow = 1 << kPcmFftLog2;
constexpr size_t kPcmHop = 160;
constexpr size_t kPcmLookahead = 3 * kPcmHop;
// A partial packet can leave window - 1 samples queued before the next hop.
constexpr size_t kPcmHistory = kPcmWindow - 1 + kPcmHop + kPcmLookahead;
constexpr int kPcmLow = 48;
constexpr int kPcmMiddle = 96;

struct PcmModel {
    int low, middle, hidden;
    bool mamba;
    std::array<std::vector<float>, kMambaWeightPorts> parameters;
    FrameWeights weights;
};

struct PcmStream {
    explicit PcmStream(const PcmModel* owner) : model(owner) {}
    ~PcmStream() {
        if (fft) vDSP_destroy_fftsetup(fft);
    }
    const PcmModel* model;
    FFTSetup fft{};
    RecurrentWorker worker;
    float window[kPcmWindow], squared[kPcmWindow], input[kPcmWindow + kPcmHop]{};
    float ola[kPcmWindow]{}, norm[kPcmWindow]{}, dry[kPcmHistory]{};
    size_t filled = 0, received = 0, emitted = 0, current = 0;
    float wet_gain = 1.f, dry_gain = 0.f;
    std::array<std::vector<float>, kFramePorts> state[2];
    std::array<const float*, kFramePorts> feeds[2];
    std::array<float*, kFramePorts> results[2];
};

static size_t process_pcm_window(PcmStream& stream, float* audio, size_t count) {
    const size_t src = stream.current, dst = 1 - src;
    float* noisy = stream.results[src][Spectrum];
    float real[kPcmWindow / 2], imag[kPcmWindow / 2];
    DSPSplitComplex fft{real, imag};
    for (size_t k = 0; k < kPcmWindow / 2; ++k) {
        real[k] = stream.input[2 * k] * stream.window[2 * k];
        imag[k] = stream.input[2 * k + 1] * stream.window[2 * k + 1];
    }
    // vDSP packs the Nyquist value with DC and scales the forward RFFT by two.
    vDSP_fft_zrip(stream.fft, &fft, 1, kPcmFftLog2, kFFTDirection_Forward);
    noisy[0] = 0.5f * real[0];
    noisy[1] = 0.f;
    noisy[kPcmWindow] = 0.5f * imag[0];
    noisy[kPcmWindow + 1] = 0.f;
    for (size_t k = 1; k < kPcmWindow / 2; ++k) {
        noisy[2 * k] = 0.5f * real[k];
        noisy[2 * k + 1] = 0.5f * imag[k];
    }

    const auto& model = *stream.model;
    run_frame(stream.feeds[src].data(), stream.results[dst].data(), model.weights, model.low,
              model.middle, model.hidden, &stream.worker, model.mamba);
    stream.current = dst;

    const float* enhanced = stream.feeds[dst][Spectrum];
    real[0] = enhanced[0];
    imag[0] = enhanced[kPcmWindow];
    for (size_t k = 1; k < kPcmWindow / 2; ++k) {
        real[k] = enhanced[2 * k];
        imag[k] = enhanced[2 * k + 1];
    }
    vDSP_fft_zrip(stream.fft, &fft, 1, kPcmFftLog2, kFFTDirection_Inverse);
    for (size_t k = 0; k < kPcmWindow / 2; ++k) {
        stream.ola[2 * k] += (real[k] / kPcmWindow) * stream.window[2 * k];
        stream.ola[2 * k + 1] += (imag[k] / kPcmWindow) * stream.window[2 * k + 1];
    }
    for (size_t k = 0; k < kPcmWindow; ++k) stream.norm[k] += stream.squared[k];
    for (size_t k = 0; k < count; ++k) {
        const size_t i = stream.emitted + k;
        float v = stream.ola[k] / std::max(stream.norm[k], 1e-8f);
        if (stream.dry_gain > 0.f) {
            if (i >= kPcmLookahead && i - kPcmLookahead < stream.received)
                v = stream.wet_gain * v + stream.dry_gain * stream.dry[(i - kPcmLookahead) % kPcmHistory];
            v = std::clamp(v, -1.f, 1.f);
        }
        audio[k] = v;
    }
    stream.emitted += count;
    const size_t hop = std::min(kPcmHop, stream.filled);
    stream.filled -= hop;
    std::memmove(stream.input, stream.input + hop, stream.filled * sizeof(float));
    for (auto* buffer : {stream.ola, stream.norm}) {
        std::memmove(buffer, buffer + kPcmHop, (kPcmWindow - kPcmHop) * sizeof(float));
        std::fill(buffer + kPcmWindow - kPcmHop, buffer + kPcmWindow, 0.f);
    }
    return count;
}
static PcmModel* create_pcm_model(const float* const* weights, const size_t* sizes, size_t count,
                                  int low, int middle, int hidden, bool mamba) {
    if (!weights || !sizes || count != (mamba ? kMambaWeightPorts : kWeightPorts)) return nullptr;
    try {
        const auto layouts = parameter_layouts(low, middle, hidden, mamba);
        auto model = std::make_unique<PcmModel>();
        model->low = low;
        model->middle = middle;
        model->hidden = hidden;
        model->mamba = mamba;
        for (size_t i = 0; i < count; ++i) {
            if (!weights[i] || sizes[i] != static_cast<size_t>(layouts[i].elements)) return nullptr;
            store_parameter(model->parameters[i], weights[i], layouts[i]);
        }
        model->weights = assign_weights(model->parameters, mamba);
        return model.release();
    } catch (...) {
        return nullptr;
    }
}
}  // namespace

extern "C" PcmModel* puresound_vi_pcm_model(const float* const* weights, const size_t* sizes, size_t count) {
    return create_pcm_model(weights, sizes, count, kPcmLow, kPcmMiddle, kMaxHidden, false);
}

extern "C" PcmModel* puresound_mamba_pcm_model(const float* const* weights, const size_t* sizes,
                                               size_t count, int hidden) {
    if (hidden == 96) return create_pcm_model(weights, sizes, count, 32, 64, hidden, true);
    if (hidden == 128) return create_pcm_model(weights, sizes, count, 48, 96, hidden, true);
    return nullptr;
}

extern "C" void puresound_vi_pcm_model_destroy(PcmModel* model) { delete model; }

extern "C" PcmStream* puresound_vi_pcm_open(const PcmModel* model, const float* window, float wet,
                                            float dry) {
    if (!model || !window) return nullptr;
    try {
        auto stream = std::make_unique<PcmStream>(model);
        stream->fft = vDSP_create_fftsetup(kPcmFftLog2, kFFTRadix2);
        if (!stream->fft) return nullptr;
        stream->wet_gain = wet;
        stream->dry_gain = dry;
        const auto shapes = frame_shapes(model->low, model->middle, model->hidden, model->mamba);
        for (int bank = 0; bank < 2; ++bank) {
            for (int port = 0; port < kFramePorts; ++port) {
                auto& value = stream->state[bank][port];
                size_t elements = 1;
                for (auto dim : shapes[port]) elements *= dim;
                value.resize(elements);
                stream->feeds[bank][port] = value.data();
                stream->results[bank][port] = value.data();
            }
        }
        std::copy_n(window, kPcmWindow, stream->window);
        for (size_t i = 0; i < kPcmWindow; ++i) stream->squared[i] = window[i] * window[i];
        return stream.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void puresound_vi_pcm_reset(PcmStream* stream) {
    stream->received = stream->emitted = stream->filled = stream->current = 0;
    for (auto& bank : stream->state)
        for (auto& value : bank) std::fill(value.begin(), value.end(), 0.f);
    std::fill_n(stream->ola, kPcmWindow, 0.f);
    std::fill_n(stream->norm, kPcmWindow, 0.f);
}

extern "C" void puresound_vi_pcm_close(PcmStream* stream) { delete stream; }

// One call consumes up to one PCM hop and emits zero or one hop.
extern "C" size_t puresound_vi_pcm_push(PcmStream* stream, const float* pcm, size_t count, float* audio) {
    if (count > kPcmHop) return 0;
    for (size_t i = 0; i < count; ++i) {
        const float value = std::isfinite(pcm[i]) ? pcm[i] : 0.f;
        stream->input[stream->filled++] = value;
        stream->dry[stream->received++ % kPcmHistory] = value;
    }
    return stream->filled >= kPcmWindow ? process_pcm_window(*stream, audio, kPcmHop) : 0;
}

extern "C" size_t puresound_vi_pcm_flush(PcmStream* stream, float* audio) {
    size_t written = 0;
    const size_t end = stream->received ? stream->received + kPcmLookahead : 0;
    while (stream->emitted < end) {
        std::fill(stream->input + stream->filled, stream->input + kPcmWindow, 0.f);
        written += process_pcm_window(*stream, audio + written, std::min(kPcmHop, end - stream->emitted));
    }
    stream->filled = 0;
    std::fill_n(stream->ola, kPcmWindow, 0.f);
    std::fill_n(stream->norm, kPcmWindow, 0.f);
    return written;
}

extern "C" size_t puresound_vi_pcm_snapshot(const PcmStream* stream, float* const* state, float* input,
                                            float* ola, float* norm, float* dry) {
    for (int port = 1; port < kFramePorts; ++port) {
        const auto& value = stream->state[stream->current][port];
        std::copy(value.begin(), value.end(), state[port - 1]);
    }
    std::copy_n(stream->input, stream->filled, input);
    std::copy_n(stream->ola, kPcmWindow, ola);
    std::copy_n(stream->norm, kPcmWindow, norm);
    if (stream->dry_gain > 0.f) {
        const size_t start = stream->emitted > kPcmLookahead ? stream->emitted - kPcmLookahead : 0;
        for (size_t i = start; i < stream->received; ++i) dry[i - start] = stream->dry[i % kPcmHistory];
    }
    return stream->filled;
}
