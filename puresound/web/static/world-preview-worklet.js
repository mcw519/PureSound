/* Direct-path preview for Acoustic World. Each input carries one mono source.
 * The editor posts a complete pose snapshot in input order as
 * { sources: [{ gain, pan, delay, cutoff }] }, using seconds and Hz.
 * Snapshots can include reset: true when the playback position jumps. */
const MAX_SOURCES = 8;
const MAX_DELAY_SECONDS = 1;
const MAX_GAIN = 4;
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

class WorldPreviewProcessor extends AudioWorkletProcessor {
  constructor({ numberOfInputs = 1 } = {}) {
    super();
    // Two extra samples allow interpolation at the maximum delay.
    const ringLength = Math.ceil(sampleRate * MAX_DELAY_SECONDS) + 2;
    const count = Math.floor(bounded(numberOfInputs, 1, MAX_SOURCES, 1));
    this.sources = Array.from({ length: count }, () => ({
      ring: new Float32Array(ringLength), write: 0, available: 0,
      configured: false, delay: 0, delayTarget: 0,
      lowPass: 1, lowPassTarget: 1, filtered: 0,
      left: 0, right: 0, leftTarget: 0, rightTarget: 0,
    }));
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
    for (let i = 0; i < this.sources.length; i += 1) {
      const state = this.sources[i];
      const source = data.sources[i];
      const gain = bounded(source?.gain, 0, MAX_GAIN, 0);
      const pan = bounded(source?.pan, -1, 1, 0);
      const angle = (pan + 1) * Math.PI / 4;
      state.leftTarget = gain * Math.cos(angle);
      state.rightTarget = gain * Math.sin(angle);
      // Keep a disconnected or muted source's position while it fades out.
      if (source) {
        state.delayTarget = bounded(source.delay, 0, MAX_DELAY_SECONDS, 0) * sampleRate;
        state.lowPassTarget = lowPassCoefficient(bounded(source.cutoff, 20, NYQUIST, NYQUIST));
        if (!state.configured) {
          state.configured = true;
          state.delay = state.delayTarget;
          state.lowPass = state.lowPassTarget;
        }
      }
      if (data.reset === true) {
        state.available = 0;
        state.delay = state.delayTarget;
        state.lowPass = state.lowPassTarget;
        state.filtered = state.left = state.right = 0;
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
      const { delayTarget, lowPassTarget, leftTarget, rightTarget } = state;
      let { write, available, delay, lowPass, filtered, left: gainL, right: gainR } = state;
      for (let frame = 0; frame < left.length; frame += 1) {
        const sample = input ? input[frame] : 0;
        ring[write] = sample >= -4 && sample <= 4 ? sample : bounded(sample, -4, 4, 0);
        if (available < length) available += 1;

        // Moving the read head gradually avoids discontinuities as the source moves.
        const change = (delayTarget - delay) * SMOOTH;
        delay += change > MAX_DELAY_SLEW ? MAX_DELAY_SLEW : change < -MAX_DELAY_SLEW ? -MAX_DELAY_SLEW : change;
        const whole = Math.floor(delay);
        let index = write - whole;
        if (index < 0) index += length;
        const newer = whole < available ? ring[index] : 0;
        const older = whole + 1 < available ? ring[index === 0 ? length - 1 : index - 1] : 0;
        const delayed = newer + (older - newer) * (delay - whole);
        if (++write === length) write = 0;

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
      state.write = write;
      state.available = available;
      state.delay = delay;
      state.lowPass = lowPass;
      state.filtered = Math.abs(filtered) < 1e-15 ? 0 : filtered;
      state.left = gainL < 1e-15 ? 0 : gainL;
      state.right = gainR < 1e-15 ? 0 : gainR;
    }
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
