const wasm = { executionProviders: ["wasm"] };
async function modelBytes(source) {
    if (typeof source !== "string")
        return source;
    const response = await fetch(source);
    if (!response.ok)
        throw Error(`Model download failed (${response.status})`);
    return new Uint8Array(await response.arrayBuffer());
}
async function sha256(bytes) {
    const digest = await globalThis.crypto.subtle.digest("SHA-256", Uint8Array.from(bytes));
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}
const f32 = Math.fround;
export function concat(...arrays) {
    const out = new Float32Array(arrays.reduce((n, a) => n + a.length, 0));
    let offset = 0;
    for (const a of arrays) {
        out.set(a, offset);
        offset += a.length;
    }
    return out;
}
export function fft(re, im, inverse = false) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            [re[i], re[j]] = [re[j], re[i]];
            [im[i], im[j]] = [im[j], im[i]];
        }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const angle = ((inverse ? 2 : -2) * Math.PI) / len;
        for (let start = 0; start < n; start += len) {
            let wr = 1, wi = 0;
            const cr = Math.cos(angle), ci = Math.sin(angle);
            for (let k = 0; k < len / 2; k++) {
                const a = start + k, b = a + len / 2, br = re[b] * wr - im[b] * wi, bi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - br;
                im[b] = im[a] - bi;
                re[a] += br;
                im[a] += bi;
                const nw = wr * cr - wi * ci;
                wi = wi * cr + wr * ci;
                wr = nw;
            }
        }
    }
    if (inverse)
        for (let i = 0; i < n; i++) {
            re[i] /= n;
            im[i] /= n;
        }
}
function pyround(x) {
    const floor = Math.floor(x);
    return x - floor === 0.5
        ? floor % 2 === 0
            ? floor
            : floor + 1
        : Math.round(x);
}
class Guard {
    k;
    hop;
    floor = Infinity;
    i = 0;
    last = -1e9;
    held = 0;
    run = 0;
    sil = 0;
    confirmed = false;
    started = false;
    gain = 1;
    previous = null;
    init = [];
    win = [];
    nInit;
    nFloor;
    nHold;
    nMin;
    nArm;
    nForget;
    rise;
    up;
    down;
    constructor(knobs, hop, sr) {
        this.k = {
            t_arm_s: 1,
            t_forget_s: 5,
            tau_up_s: 0.05,
            tau_dn_s: 2,
            margin_db: 8,
            floor_win_s: 2,
            floor_rise_db_per_s: 3,
            init_s: 0.2,
            hangover_s: 0.2,
            min_run_s: 0.1,
            snap: 0.001,
        };
        for (const key of Object.keys(this.k))
            if (key in knobs)
                this.k[key] = knobs[key] === null ? Infinity : Number(knobs[key]);
        const k = this.k, fps = sr / hop;
        this.hop = hop;
        this.nInit = Math.max(1, pyround(k.init_s * fps));
        this.nFloor = Math.max(1, pyround(k.floor_win_s * fps));
        this.nHold = Math.floor(k.hangover_s * fps) + 1;
        this.nMin = Math.max(1, Math.floor(k.min_run_s * fps));
        this.nArm = Math.max(1, pyround(k.t_arm_s * fps));
        this.nForget = Math.max(1, pyround(k.t_forget_s * fps));
        this.rise = k.floor_rise_db_per_s / fps;
        this.up = 1 - Math.exp(-1 / (k.tau_up_s * fps));
        this.down = 1 - Math.exp(-1 / (k.tau_dn_s * fps));
        if (this.nInit + 2 > this.nMin + this.nArm)
            throw Error("Onset guard priming exceeds arming window");
    }
    advance(i, e) {
        while (this.win.length && this.win[this.win.length - 1][1] >= e)
            this.win.pop();
        this.win.push([i, e]);
        if (this.win[0][0] <= i - this.nFloor)
            this.win.shift();
        const c = this.win[0][1];
        this.floor = c < this.floor ? c : Math.min(c, this.floor + this.rise);
        if (e > this.floor + this.k.margin_db)
            this.last = i;
        const held = i - this.last <= this.nHold - 1;
        this.held = held ? this.held + 1 : 0;
        if (this.held >= this.nMin) {
            this.run++;
            this.sil = 0;
            if (!this.confirmed && this.run >= this.nArm)
                this.confirmed = true;
        }
        else {
            this.run = 0;
            this.sil++;
            if (this.confirmed && this.sil >= this.nForget)
                this.confirmed = false;
        }
        const target = this.confirmed ? 0 : 1;
        if (!this.started) {
            this.gain = target;
            this.started = true;
        }
        else if (Math.abs(this.gain - target) <= this.k.snap)
            this.gain = target;
        else {
            const a = target > this.gain ? this.up : this.down;
            this.gain = target + (this.gain - target) * (1 - a);
            if (Math.abs(this.gain - target) <= this.k.snap)
                this.gain = target;
        }
        this.i = i + 1;
        return this.gain;
    }
    step(chunk) {
        if (!this.previous) {
            this.previous = chunk;
            return 1;
        }
        let power = 0;
        for (const x of this.previous)
            power += x * x;
        for (const x of chunk)
            power += x * x;
        this.previous = chunk;
        const e = 10 * Math.log10(power / (2 * this.hop) + 1e-12), i = this.i;
        if (i < this.nInit - 1) {
            this.init.push(e);
            this.i++;
            return 1;
        }
        if (i === this.nInit - 1) {
            this.init.push(e);
            this.floor = Math.min(...this.init);
            for (let j = 0; j < this.init.length; j++)
                this.advance(j, this.init[j]);
            this.init = [];
            return this.gain;
        }
        return this.advance(i, e);
    }
}
export class PureSoundStreamingRuntime {
    manifest;
    sampleRate;
    backend;
    session;
    window;
    states = {};
    input = new Float32Array(0);
    ola;
    norm;
    dry = new Float32Array(0);
    dryStart = 0;
    emitted = 0;
    guard = null;
    guardBuffer = new Float32Array(0);
    guardGains = [];
    gainStart = 0;
    hops = 0;
    received = 0;
    ended = false;
    disposed = false;
    busy = false;
    blockHops = 0;
    blockLoader = null;
    blockSession = null;
    processedBlockHops = 0;
    constructor(backend, session, m) {
        this.backend = backend;
        this.session = session;
        this.manifest = m;
        this.sampleRate = m.sample_rate;
        if (m.processor !== "stft_frame_ort" ||
            m.sample_rate !== 16000 ||
            m.fft_length < 2 ||
            m.fft_length & (m.fft_length - 1) ||
            m.win_length > m.fft_length ||
            m.hop_length < 1 ||
            m.win_length < m.hop_length ||
            m.freq_bins !== m.fft_length / 2 + 1 ||
            m.state_input_names.length !== m.state_output_names.length)
            throw Error("Unsupported streaming manifest");
        const p = m.recommended_inference ?? {}, blend = p.dry_blend ?? 1;
        if (p.spec_floor ||
            p.mix_phase ||
            p.pcs ||
            !Number.isFinite(blend) ||
            blend <= 0 ||
            blend > 1)
            throw Error("Unsupported postprocessing");
        this.window = Float32Array.from({ length: m.win_length }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / m.win_length));
        this.ola = new Float32Array(m.win_length);
        this.norm = new Float32Array(m.win_length);
        this.reset();
    }
    static async create(model, manifest, options = {}) {
        const backend = options.backend ?? (await import("onnxruntime-web"));
        const companion = options.session ? undefined : options.frameBlock;
        // Load the primary bytes once when the two assets must be paired by hash.
        const source = companion === undefined ? model : await modelBytes(model);
        const session = options.session ??
            (await (typeof source === "string"
                ? backend.InferenceSession.create(source, wasm)
                : backend.InferenceSession.create(source, wasm)));
        try {
            const runtime = new PureSoundStreamingRuntime(backend, session, manifest);
            if (companion !== undefined && typeof source !== "string")
                runtime.configureFrameBlock(source, companion);
            return runtime;
        }
        catch (error) {
            await session.release();
            throw error;
        }
    }
    configureFrameBlock(primary, companion) {
        const m = this.manifest, spec = m.cpu_optimization?.frame_block;
        const digest = /^[0-9a-f]{64}$/;
        if (!spec || !Number.isSafeInteger(spec.hops) || spec.hops <= Math.max(1, m.streaming_delay_frames ?? 0)
            || !m.streaming_delay_frames || typeof spec.path !== "string" || !spec.path
            || spec.path !== spec.path.split(/[\\/]/).pop()
            || !digest.test(spec.sha256) || !digest.test(spec.frame_sha256)
            || m.quantization || m.extra_output_names?.length || m.state_shapes.counter?.[0] !== 1) {
            console.warn("Invalid frame block manifest; using the frame graph");
            return;
        }
        this.blockHops = spec.hops;
        this.blockLoader = async () => {
            if (await sha256(primary) !== spec.frame_sha256)
                throw Error("Frame graph SHA256 mismatch");
            const bytes = await modelBytes(companion);
            if (await sha256(bytes) !== spec.sha256)
                throw Error("Frame block SHA256 mismatch");
            const session = await this.backend.InferenceSession.create(bytes, wasm);
            const spectrum = [1, m.freq_bins, spec.hops, 2];
            const shapes = [spectrum, ...m.state_input_names.map((name) => m.state_shapes[name])];
            const match = (ports, names) => ports.length === names.length && ports.every((port, i) => port.name === names[i]
                && port.isTensor && port.type === "float32" && port.shape.length === shapes[i].length
                && port.shape.every((dim, j) => dim === shapes[i][j]));
            if (!match(session.inputMetadata, ["noisy_frame", ...m.state_input_names])
                || !match(session.outputMetadata, m.output_names)) {
                await session.release();
                throw Error("Frame block ports disagree with the manifest");
            }
            return session;
        };
    }
    async getFrameBlock() {
        if (this.blockLoader) {
            const load = this.blockLoader;
            this.blockLoader = null;
            try {
                this.blockSession = await load();
            }
            catch (error) {
                console.warn("Could not load frame block; using the frame graph", error);
                this.blockHops = 0;
            }
        }
        return this.blockSession;
    }
    get frameBlockHops() {
        return this.processedBlockHops;
    }
    reset() {
        if (this.busy || this.disposed)
            throw Error("Runtime is busy or disposed");
        this.processedBlockHops = 0;
        for (const name of this.manifest.state_input_names) {
            const dims = this.manifest.state_shapes[name];
            if (!dims || dims.some((v) => !Number.isInteger(v) || v < 1))
                throw Error("Invalid state shape");
            this.states[name] = new this.backend.Tensor("float32", new Float32Array(dims.reduce((a, b) => a * b, 1)), dims);
        }
        this.input = new Float32Array(0);
        this.ola.fill(0);
        this.norm.fill(0);
        this.dry = new Float32Array(0);
        this.dryStart = 0;
        this.emitted = 0;
        this.guard = this.manifest.onset_guard
            ? new Guard(this.manifest.onset_guard, this.manifest.hop_length, this.sampleRate)
            : null;
        if (this.guard &&
            (this.manifest.streaming_delay_frames ?? 0) +
                Math.floor(this.manifest.win_length / this.manifest.hop_length) -
                2 <
                0)
            throw Error("Insufficient guard lookahead");
        this.guardBuffer = new Float32Array(0);
        this.guardGains = [];
        this.gainStart = 0;
        this.hops = 0;
        this.ended = false;
        this.received = 0;
    }
    feedGuard(samples) {
        if (!this.guard)
            return;
        this.guardBuffer = concat(this.guardBuffer, samples);
        const hop = this.manifest.hop_length;
        while (this.guardBuffer.length >= hop) {
            const gain = this.guard.step(this.guardBuffer.slice(0, hop));
            this.guardBuffer = this.guardBuffer.slice(hop);
            if (this.hops++)
                this.guardGains.push(gain);
        }
    }
    blend(output) {
        const m = this.manifest, blend = m.recommended_inference?.dry_blend ?? 1;
        const start = this.emitted - (m.streaming_delay_frames ?? 0) * m.hop_length;
        this.emitted += output.length;
        if (blend === 1 && !this.guard)
            return output;
        const lo = Math.max(start, this.dryStart), hi = Math.min(start + output.length, this.dryStart + this.dry.length);
        for (let i = lo; i < hi; i++) {
            const at = i - start, raw = this.dry[i - this.dryStart];
            if (blend < 1)
                output[at] = Math.max(-1, Math.min(1, f32(f32(f32(blend) * output[at]) + f32(f32(1 - blend) * raw))));
            if (this.guard) {
                const frame = Math.floor(i / m.hop_length) - this.gainStart;
                if (frame < 0 || frame >= this.guardGains.length)
                    throw Error("Missing onset gain");
                const g = f32(this.guardGains[frame]);
                output[at] = f32(f32(g * raw) + f32(f32(1 - g) * output[at]));
            }
        }
        for (let i = 0; i < output.length; i++)
            output[i] = Math.max(-1, Math.min(1, output[i]));
        const drop = Math.max(0, Math.min(this.dry.length, this.emitted -
            (m.streaming_delay_frames ?? 0) * m.hop_length -
            this.dryStart));
        this.dry = this.dry.slice(drop);
        this.dryStart += drop;
        const old = Math.floor((this.emitted - (m.streaming_delay_frames ?? 0) * m.hop_length) /
            m.hop_length);
        const gains = Math.max(0, Math.min(this.guardGains.length, old - this.gainStart));
        this.guardGains.splice(0, gains);
        this.gainStart += gains;
        return output;
    }
    async frame(frame, keep = this.manifest.hop_length) {
        const m = this.manifest, n = m.fft_length, re = new Float64Array(n), im = new Float64Array(n);
        const data = new Float32Array(m.freq_bins * 2);
        this.analyze(frame, re, im, data, 2, 0);
        const outputs = await this.session.run({
            noisy_frame: new this.backend.Tensor("float32", data, [
                1,
                m.freq_bins,
                2,
            ]),
            ...this.states,
        }, m.output_names);
        for (let i = 0; i < m.state_input_names.length; i++)
            this.states[m.state_input_names[i]] = outputs[m.state_output_names[i]];
        const enhanced = outputs[m.output_names[0]].data;
        return this.synthesize(enhanced, re, im, keep, 2, 0);
    }
    analyze(frame, re, im, data, stride, offset) {
        const m = this.manifest;
        re.fill(0, m.win_length);
        im.fill(0);
        for (let i = 0; i < m.win_length; i++)
            re[i] = f32(frame[i] * this.window[i]);
        fft(re, im);
        for (let i = 0; i < m.freq_bins; i++) {
            data[i * stride + offset] = re[i];
            data[i * stride + offset + 1] = im[i];
        }
    }
    synthesize(enhanced, re, im, keep, stride, offset) {
        const m = this.manifest, n = m.fft_length;
        for (let i = 0; i < m.freq_bins; i++) {
            re[i] = enhanced[i * stride + offset];
            im[i] = enhanced[i * stride + offset + 1];
        }
        for (let i = m.freq_bins; i < n; i++) {
            re[i] = re[n - i];
            im[i] = -im[n - i];
        }
        im[0] = 0;
        im[n / 2] = 0;
        fft(re, im, true);
        for (let i = 0; i < m.win_length; i++) {
            this.ola[i] = f32(this.ola[i] + f32(f32(re[i]) * this.window[i]));
            this.norm[i] = f32(this.norm[i] + f32(this.window[i] * this.window[i]));
        }
        const out = Float32Array.from(this.ola.subarray(0, keep), (v, i) => v / Math.max(this.norm[i], 1e-8));
        this.ola.copyWithin(0, m.hop_length);
        this.ola.fill(0, m.win_length - m.hop_length);
        this.norm.copyWithin(0, m.hop_length);
        this.norm.fill(0, m.win_length - m.hop_length);
        return this.blend(out);
    }
    async block(session, samples, hops) {
        const m = this.manifest, stride = hops * 2;
        const re = new Float64Array(m.fft_length), im = new Float64Array(m.fft_length);
        const data = new Float32Array(m.freq_bins * stride);
        for (let t = 0; t < hops; t++) {
            const start = t * m.hop_length;
            this.analyze(samples.subarray(start, start + m.win_length), re, im, data, stride, 2 * t);
        }
        const outputs = await session.run({
            noisy_frame: new this.backend.Tensor("float32", data, [1, m.freq_bins, hops, 2]),
            ...this.states,
        }, m.output_names);
        const enhanced = outputs[m.output_names[0]].data;
        for (let i = 0; i < m.state_input_names.length; i++)
            this.states[m.state_input_names[i]] = outputs[m.state_output_names[i]];
        this.processedBlockHops += hops;
        return Array.from({ length: hops }, (_, t) => this.synthesize(enhanced, re, im, m.hop_length, stride, 2 * t));
    }
    async processSamples(samples) {
        if (this.busy || this.ended || this.disposed)
            throw Error("Reset before processing a finished stream; calls must be sequential");
        if (samples.some((v) => !Number.isFinite(v)))
            throw Error("Audio contains nonfinite values");
        this.busy = true;
        try {
            if ((this.manifest.recommended_inference?.dry_blend ?? 1) < 1 ||
                this.guard)
                this.dry = concat(this.dry, samples);
            this.feedGuard(samples);
            this.received += samples.length;
            this.input = concat(this.input, samples);
            const out = [];
            const m = this.manifest;
            while (this.input.length >= m.win_length) {
                const hops = this.blockHops;
                const span = m.win_length + (hops - 1) * m.hop_length;
                if (hops && this.input.length >= span
                    && Number(this.states.counter.data[0]) >= (m.streaming_delay_frames ?? 0)) {
                    const session = await this.getFrameBlock();
                    if (session) {
                        out.push(...(await this.block(session, this.input, hops)));
                        this.input = this.input.slice(hops * m.hop_length);
                        continue;
                    }
                }
                out.push(await this.frame(this.input.subarray(0, m.win_length)));
                this.input = this.input.slice(m.hop_length);
            }
            return concat(...out);
        }
        finally {
            this.busy = false;
        }
    }
    async flush() {
        if (this.disposed || this.busy)
            throw Error("Runtime is busy or disposed");
        if (this.ended)
            return new Float32Array(0);
        this.busy = true;
        this.ended = true;
        try {
            const m = this.manifest, out = [];
            if (this.guard) {
                const pad = (m.hop_length - (this.guardBuffer.length % m.hop_length)) %
                    m.hop_length;
                this.feedGuard(new Float32Array(pad + m.hop_length));
            }
            // Owed: every output sample that carries input, i.e. received plus the
            // graph's look-ahead. Zero frames drain that look-ahead; a hop is complete
            // once the frame starting in it has run. The overlap-add remainder maps
            // to padding and holds only part of its window sum, so it is dropped.
            const end = this.received
                ? this.received + (m.streaming_delay_frames ?? 0) * m.hop_length
                : 0;
            while (this.emitted < end) {
                const frame = new Float32Array(m.win_length);
                frame.set(this.input.subarray(0, m.win_length));
                out.push(await this.frame(frame, Math.min(m.hop_length, end - this.emitted)));
                this.input = this.input.slice(m.hop_length);
            }
            this.input = new Float32Array(0);
            this.ola.fill(0);
            this.norm.fill(0);
            return concat(...out);
        }
        finally {
            this.busy = false;
        }
    }
    async dispose() {
        if (this.busy)
            throw Error("Runtime is busy");
        if (!this.disposed) {
            this.disposed = true;
            this.dry = new Float32Array(0);
            this.input = new Float32Array(0);
            this.states = {};
            this.blockLoader = null;
            try {
                await this.blockSession?.release();
            }
            finally {
                await this.session.release();
            }
        }
    }
}
