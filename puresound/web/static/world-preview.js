/* Schedule dry scene assets on a common Web Audio clock. The worklet applies
 * the live geometry; this transport keeps clip starts and repeat phases fixed. */
(() => {
  "use strict";

  const MAX_SOURCES = 8;
  const MAX_ASSET_SECONDS = 120;
  const CACHE_BYTES = 64 * 1024 * 1024;
  const SCHEDULE_AHEAD = 0.03;

  function soundInterval(source, duration, offset, buffer) {
    const start = source.start_s;
    const clip = buffer.duration;
    const available = duration - start;
    const noise = source.role === "noise";
    // Decode and scene duration can round in different sample rates.
    const epsilon = 1 / buffer.sampleRate;
    if (!noise && clip > available + epsilon) {
      throw new Error(`${source.source_id}: complete speech clip does not fit in the scene`);
    }
    const length = !source.repeat ? clip : noise ? available : Math.floor((available + epsilon) / clip) * clip;
    const end = Math.min(duration, start + length);
    const from = Math.max(start, offset);
    if (from >= end) return null;
    const elapsed = from - start;
    return {
      wait: from - offset,
      phase: source.repeat ? elapsed % clip : elapsed,
      length: end - from,
    };
  }

  function mono(context, buffer, repeat) {
    const ramp = repeat ? Math.min(Math.floor(0.01 * buffer.sampleRate), Math.floor(buffer.length / 2)) : 0;
    if (!ramp && buffer.numberOfChannels === 1) return buffer;
    const result = context.createBuffer(1, buffer.length, buffer.sampleRate);
    const output = result.getChannelData(0);
    const left = buffer.getChannelData(0);
    const right = buffer.numberOfChannels === 2 ? buffer.getChannelData(1) : null;
    if (!right) output.set(left);
    else for (let i = 0; i < output.length; i++) output[i] = (left[i] + right[i]) * 0.5;
    for (let i = 0; i < ramp; i++) {
      const fade = 0.5 - 0.5 * Math.cos(Math.PI * i / ramp);
      output[i] *= fade;
      output[output.length - 1 - i] *= fade;
    }
    return result;
  }

  function create({ onEnd = () => {}, onError = () => {} } = {}) {
    let context;
    let moduleReady;
    let disposed = false;
    let current;
    let cacheBytes = 0;
    const cache = new Map();

    async function bufferFor(url, repeat, signal) {
      const key = JSON.stringify([url, repeat]);
      const hit = cache.get(key);
      if (hit) {
        cache.delete(key);
        cache.set(key, hit);
        return hit;
      }
      const response = await fetch(url, { signal });
      if (!response.ok) throw new Error(`Preview audio could not be loaded (HTTP ${response.status})`);
      const bytes = await response.arrayBuffer();
      if (signal.aborted) return null;
      const decoded = await context.decodeAudioData(bytes);
      if (signal.aborted) return null;
      if (!decoded.length || decoded.numberOfChannels > 2 || decoded.duration > MAX_ASSET_SECONDS + 1 / decoded.sampleRate) {
        throw new Error("Preview assets must be nonempty mono or stereo audio under two minutes");
      }
      const buffer = mono(context, decoded, repeat);
      const size = Float32Array.BYTES_PER_ELEMENT * buffer.length;
      if (size <= CACHE_BYTES) {
        while (cacheBytes + size > CACHE_BYTES || cache.size >= 32) {
          const oldest = cache.keys().next().value;
          cacheBytes -= Float32Array.BYTES_PER_ELEMENT * cache.get(oldest).length;
          cache.delete(oldest);
        }
        cache.set(key, buffer);
        cacheBytes += size;
      }
      return buffer;
    }

    function stop() {
      const job = current;
      if (!job) return;
      current = null;
      job.controller.abort();
      job.cancel();
      for (const node of job.nodes) {
        node.audio.onended = null;
        if (node.started) node.audio.stop();
        node.audio.disconnect();
      }
      if (job.worklet) {
        job.worklet.onprocessorerror = null;
        job.worklet.port.postMessage({ type: "dispose" });
        job.worklet.disconnect();
      }
    }

    async function play(scene, urls, offset, params) {
      stop();
      if (disposed) throw new Error("Preview audio has been closed");
      if (!Number.isFinite(scene.duration_s) || scene.duration_s <= 0 || !Number.isFinite(offset) ||
          scene.sources.length < 1 || scene.sources.length > MAX_SOURCES ||
          urls.length !== scene.sources.length || urls.some(url => typeof url !== "string" || !url)) {
        throw new Error("Preview audio needs a valid scene and one asset URL per source");
      }
      const duration = scene.duration_s;
      const sources = scene.sources.map(({ source_id, role, repeat, start_s }) => ({ source_id, role, repeat: Boolean(repeat), start_s }));
      offset = Math.max(0, offset);
      if (offset >= duration) return false;
      const job = { duration, offset, params, controller: new AbortController(), worklet: null, nodes: [], startedAt: null };
      const cancelled = new Promise(resolve => { job.cancel = resolve; });
      current = job;
      try {
        const AudioContext = window.AudioContext || window.webkitAudioContext;
        if (!AudioContext || !window.AudioWorkletNode) throw new Error("This browser has no AudioWorklet support");
        context ??= new AudioContext({ latencyHint: "interactive" });
        if (!context.audioWorklet) throw new Error("AudioWorklet needs localhost or an HTTPS page");
        // Resume inside the user's event before decoding or compiling the worklet.
        // Some browsers leave resume pending indefinitely without an output device.
        let timeout;
        const resumed = Promise.race([
          context.resume(),
          new Promise((_, reject) => {
            timeout = setTimeout(() => reject(new Error("Preview audio clock unavailable")), 2000);
          }),
          cancelled,
        ]).finally(() => clearTimeout(timeout));
        moduleReady ??= context.audioWorklet.addModule("/world-preview-worklet.js").catch(error => {
          moduleReady = null;
          throw error;
        });
        const loading = new Map();
        const buffers = Promise.all(sources.map(({ repeat }, i) => {
          const key = JSON.stringify([urls[i], repeat]);
          if (!loading.has(key)) loading.set(key, bufferFor(urls[i], repeat, job.controller.signal));
          return loading.get(key);
        }));
        const ready = await Promise.race([cancelled, Promise.all([buffers, resumed, moduleReady])]);
        if (current !== job) return false;
        const [audio] = ready;
        const intervals = audio.map((buffer, i) => soundInterval(sources[i], duration, offset, buffer));
        job.worklet = new window.AudioWorkletNode(context, "world-preview", {
          numberOfInputs: sources.length,
          numberOfOutputs: 1,
          outputChannelCount: [2],
          channelCount: 1,
          channelCountMode: "explicit",
          channelInterpretation: "speakers",
        });
        job.worklet.onprocessorerror = () => {
          if (current !== job) return;
          stop();
          onError(new Error("The preview audio processor stopped"));
        };
        job.worklet.port.postMessage(job.params);
        job.worklet.connect(context.destination);
        const startedAt = context.currentTime + SCHEDULE_AHEAD;
        audio.forEach((buffer, i) => {
          const interval = intervals[i];
          if (!interval) return;
          const clip = context.createBufferSource();
          const entry = { audio: clip, started: false };
          job.nodes.push(entry);
          clip.buffer = buffer;
          clip.loop = sources[i].repeat;
          clip.connect(job.worklet, 0, i);
          clip.start(startedAt + interval.wait, interval.phase);
          entry.started = true;
          clip.stop(startedAt + interval.wait + interval.length);
        });
        // A silent source uses the audio clock to signal end even if all clips
        // finish early. Background tab timer throttling cannot move the end.
        const clock = context.createBufferSource();
        const entry = { audio: clock, started: false };
        job.nodes.push(entry);
        clock.buffer = context.createBuffer(1, 1, context.sampleRate);
        clock.loop = true;
        clock.connect(context.destination);
        clock.onended = () => {
          if (current !== job) return;
          stop();
          onEnd();
        };
        clock.start(startedAt);
        entry.started = true;
        clock.stop(startedAt + duration - offset);
        job.startedAt = startedAt;
        return true;
      } catch (error) {
        if (current !== job) return false;
        stop();
        throw error;
      }
    }

    return {
      play,
      stop,
      time() {
        if (current?.startedAt == null) return null;
        return Math.min(current.duration, current.offset + Math.max(0, context.currentTime - current.startedAt));
      },
      update(params) {
        if (!current) return;
        current.params = params;
        current.worklet?.port.postMessage(params);
      },
      async dispose() {
        stop();
        disposed = true;
        cache.clear();
        cacheBytes = 0;
        if (context && context.state !== "closed") await context.close();
      },
    };
  }

  window.WorldPreview = { create };
})();
