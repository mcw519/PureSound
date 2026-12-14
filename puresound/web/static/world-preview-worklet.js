/* Live room preview for Acoustic World. Each input carries one mono source.
 * The editor posts a complete pose snapshot in input order as
 * { sources: [{ gain, pan, delay, cutoff, reflections? }], reverb? },
 * using seconds and Hz. Reflections carry the same pose fields.
 * Snapshots can include reset: true when the playback position jumps. */
const MAX_SOURCES = 8;
const MAX_DELAY_SECONDS = 1;
const MAX_GAIN = 4;
const REFLECTIONS = 6;
const PATH_BLOCK_SIZE = 128;
// Distinct, mutually decorrelated delay times keep the tail from recirculating
// at a single period. Their feedback gains follow the requested mid-band RT60.
const REVERB_DELAYS = [0.0297, 0.0371, 0.0411, 0.0437];
const MAX_DELAY_SLEW = 0.1; // samples of delay change per output sample
const NYQUIST = sampleRate / 2;
const SMOOTH = -Math.expm1(-1 / (sampleRate * 0.02));

function bounded(value, min, max, fallback) {
  return Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : fallback;
}

function lowPassCoefficient(cutoff) {
  if (cutoff >= NYQUIST) return 1;
  // Solve the one-pole response for -3 dB at the requested digital frequency.
  const term = 2 * Math.sin(Math.PI * cutoff / sampleRate) ** 2;
  return Math.sqrt(term * (term + 2)) - term;
}

function pathState() {
  return {
    configured: false, delay: 0, delayTarget: 0, filtered: 0,
    lowPass: 1, lowPassTarget: 1,
    left: 0, right: 0, leftTarget: 0, rightTarget: 0,
  };
}

function updatePath(path, source, reset) {
  const gain = bounded(source?.gain, 0, MAX_GAIN, 0);
  const pan = bounded(source?.pan, -1, 1, 0);
  const angle = (pan + 1) * Math.PI / 4;
  path.leftTarget = gain * Math.cos(angle);
  path.rightTarget = gain * Math.sin(angle);
  // Keep an absent path's last position while it fades out.
  if (source) {
    path.delayTarget = bounded(source.delay, 0, MAX_DELAY_SECONDS, 0) * sampleRate;
    path.lowPassTarget = lowPassCoefficient(bounded(source.cutoff, 20, NYQUIST, NYQUIST));
  }
  if ((source && !path.configured) || reset) {
    path.configured = Boolean(source);
    path.delay = path.delayTarget;
    path.lowPass = path.lowPassTarget;
    path.filtered = path.left = path.right = 0;
  }
}

function renderPath(path, state, left, right, start, end) {
  const { ring, write, available } = state;
  const length = ring.length;
  const { delayTarget, lowPassTarget, leftTarget, rightTarget } = path;
  let { delay, lowPass, filtered, left: gainL, right: gainR } = path;
  if (!leftTarget && !rightTarget && !gainL && !gainR) return;
  let cursor = write;
  for (let frame = start; frame < end; frame += 1) {
    // Moving the read head gradually avoids discontinuities as the source moves.
    const change = (delayTarget - delay) * SMOOTH;
    delay += Math.min(MAX_DELAY_SLEW, Math.max(-MAX_DELAY_SLEW, change));
    const whole = Math.floor(delay);
    let index = cursor - whole;
    if (index < 0) index += length;
    const history = available + frame - start + 1;
    const newer = whole < history ? ring[index] : 0;
    const older = whole + 1 < history ? ring[index === 0 ? length - 1 : index - 1] : 0;
    const delayed = newer + (older - newer) * (delay - whole);
    if (++cursor === length) cursor = 0;

    lowPass += (lowPassTarget - lowPass) * SMOOTH;
    filtered += (delayed - filtered) * lowPass;
    gainL += (leftTarget - gainL) * SMOOTH;
    gainR += (rightTarget - gainR) * SMOOTH;
    if (right) {
      left[frame] += filtered * gainL;
      right[frame] += filtered * gainR;
    } else {
      left[frame] += filtered * (gainL + gainR) * Math.SQRT1_2;
    }
  }
  path.delay = delay;
  path.lowPass = lowPass;
  path.filtered = Math.abs(filtered) < 1e-15 ? 0 : filtered;
  path.left = gainL < 1e-15 ? 0 : gainL;
  path.right = gainR < 1e-15 ? 0 : gainR;
}

class WorldPreviewProcessor extends AudioWorkletProcessor {
  constructor({ numberOfInputs = 1 } = {}) {
    super();
    // Keep one worklet block of headroom when writing before reading all paths.
    const ringLength = Math.ceil(sampleRate * MAX_DELAY_SECONDS) + PATH_BLOCK_SIZE + 1;
    const count = Math.floor(bounded(numberOfInputs, 1, MAX_SOURCES, 1));
    this.sources = Array.from({ length: count }, () => ({
      ring: new Float32Array(ringLength), write: 0, available: 0,
      paths: Array.from({ length: REFLECTIONS + 1 }, pathState),
    }));
    this.reverb = REVERB_DELAYS.map(seconds => ({
      seconds, ring: new Float32Array(Math.max(1, Math.round(sampleRate * seconds))),
      write: 0, filtered: 0, feedback: 0, target: 0,
    }));
    this.damping = lowPassCoefficient(Math.min(3200, NYQUIST));
    this.wet = this.wetTarget = 0;
    this.disposed = false;
    this.port.onmessage = ({ data }) => this.update(data);
  }

  update(data) {
    if (this.disposed) return;
    if (data?.type === "dispose") {
      this.disposed = true;
      return;
    }
    if (!Array.isArray(data?.sources)) return;
    const reset = data.reset === true;
    const rt60 = bounded(data.reverb, 0, 2, 0);
    this.wetTarget = rt60 ? 0.12 : 0;
    for (const line of this.reverb) {
      line.target = rt60 ? 10 ** (-3 * line.seconds / rt60) : 0;
      if (reset) {
        line.ring.fill(0);
        line.filtered = 0;
        line.feedback = line.target;
      }
    }
    if (reset) this.wet = 0;
    for (let i = 0; i < this.sources.length; i += 1) {
      const state = this.sources[i];
      const source = data.sources[i];
      updatePath(state.paths[0], source, reset);
      for (let tap = 0; tap < REFLECTIONS; tap += 1) {
        updatePath(state.paths[tap + 1], source?.reflections?.[tap], reset);
      }
      if (reset) state.available = 0;
    }
  }

  mixReverb(left, right) {
    if (!this.wet && !this.wetTarget) return;
    const inputGain = this.wetTarget ? 1 : 0;
    for (let frame = 0; frame < left.length; frame += 1) {
      this.wet += (this.wetTarget - this.wet) * SMOOTH;
      const input = inputGain * (right ? (left[frame] + right[frame]) * Math.SQRT1_2 : left[frame]);
      let tailL = 0;
      let tailR = 0;
      for (let i = 0; i < this.reverb.length; i += 1) {
        const line = this.reverb[i];
        const delayed = line.ring[line.write];
        line.feedback += (line.target - line.feedback) * SMOOTH;
        line.filtered += (delayed - line.filtered) * this.damping;
        line.ring[line.write] = input + line.filtered * line.feedback;
        if (++line.write === line.ring.length) line.write = 0;
        if (i % 2 === 0) tailL += delayed;
        else tailR += delayed;
      }
      left[frame] += this.wet * (right ? tailL : (tailL + tailR) * Math.SQRT1_2);
      if (right) right[frame] += this.wet * tailR;
    }
    if (!this.wetTarget && this.wet < 1e-6) {
      this.wet = 0;
      for (const line of this.reverb) {
        line.ring.fill(0);
        line.filtered = line.feedback = 0;
      }
    }
  }

  process(inputs, outputs) {
    if (this.disposed) return false;
    const left = outputs[0]?.[0];
    const right = outputs[0]?.[1];
    if (!left) return true;
    left.fill(0);
    if (right) right.fill(0);
    for (let i = 0; i < this.sources.length; i += 1) {
      const input = inputs[i]?.[0];
      const state = this.sources[i];
      const ring = state.ring;
      const length = ring.length;
      for (let start = 0; start < left.length; start += PATH_BLOCK_SIZE) {
        const end = Math.min(start + PATH_BLOCK_SIZE, left.length);
        let write = state.write;
        for (let frame = start; frame < end; frame += 1) {
          const sample = input ? input[frame] : 0;
          ring[write] = sample >= -4 && sample <= 4 ? sample : bounded(sample, -4, 4, 0);
          if (++write === length) write = 0;
        }
        for (const path of state.paths) renderPath(path, state, left, right, start, end);
        state.write = write;
        state.available = Math.min(length, state.available + end - start);
      }
    }
    this.mixReverb(left, right);
    // A stereo-linked soft knee keeps loud sums below full scale and preserves pan.
    for (let frame = 0; frame < left.length; frame += 1) {
      const peak = Math.max(Math.abs(left[frame]), Math.abs(right?.[frame] ?? 0));
      if (peak <= 0.8) continue;
      const excess = peak - 0.8;
      const scale = (0.8 + 0.19 * excess / (0.19 + excess)) / peak;
      left[frame] *= scale;
      if (right) right[frame] *= scale;
    }
    return true;
  }
}

registerProcessor("world-preview", WorldPreviewProcessor);
