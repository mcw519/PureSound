const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");

const script = readFileSync(join(__dirname, "../../puresound/web/static/world-preview.js"), "utf8");
const rate = 1000;

function audioBuffer(channels, length, sampleRate = rate) {
  const data = Array.from({ length: channels }, () => new Float32Array(length));
  return { numberOfChannels: channels, length, duration: length / sampleRate, sampleRate, getChannelData: c => data[c] };
}

function harness({ addModule, assets = { "/clip": audioBuffer(1, 1000) }, fetchAsset, resume } = {}) {
  const connections = [];
  const clips = [];
  const processors = [];
  const fetches = [];
  const modules = [];
  const audioContext = {
    currentTime: 3, sampleRate: rate, state: "running", destination: {},
    audioWorklet: {
      addModule: async (path) => {
        modules.push(path);
        return addModule?.();
      },
    },
    createBuffer: audioBuffer,
    createBufferSource() {
      const node = {
        start(...args) { this.startArgs = args; },
        stop(...args) { this.stopArgs = args; },
        connect: (target, output, input) => connections.push({ node, target, output, input }),
        disconnect() { this.disconnected = true; },
      };
      clips.push(node);
      return node;
    },
    resume() { return resume?.() || Promise.resolve(); },
    decodeAudioData: async (bytes) => assets[bytes],
    close: async () => { audioContext.state = "closed"; },
  };
  const window = {
    AudioContext: class { constructor() { return audioContext; } },
    AudioWorkletNode: class {
      constructor(context, name, options) {
        Object.assign(this, { context, name, options, messages: [] });
        this.port = { postMessage: message => this.messages.push(message) };
        processors.push(this);
      }
      connect(destination) { assert.equal(destination, audioContext.destination); }
      disconnect() { this.disconnected = true; }
    },
  };
  vm.runInNewContext(script, {
    window, AbortController, setTimeout, clearTimeout,
    fetch: async (url, { signal }) => {
      fetches.push({ url, signal });
      if (fetchAsset) return fetchAsset(url, signal);
      return { ok: Boolean(assets[url]), status: 404, arrayBuffer: async () => url };
    },
  });
  return { create: window.WorldPreview.create, audioContext, connections, clips, processors, fetches, modules };
}

const speaker = { source_id: "speaker", start_s: 0.5, role: "target", repeat: true };
const noise = { source_id: "noise", start_s: 0.5, role: "noise", repeat: true };
const scene = { duration_s: 3, sources: [speaker] };
const params = { sources: [{ gain: 0.6, pan: 0, delay: 0.01, cutoff: 4000 }] };
const closeTo = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} versus ${expected}`);

test("seeking preserves repeat phase and complete speech cycles while noise fills the scene", async () => {
  const h = harness();
  let ended = 0;
  const player = h.create({ onEnd: () => ended++ });
  assert.equal(await player.play({ ...scene, sources: [speaker, noise] }, ["/clip", "/clip"], 1.7, params), true);
  assert.deepEqual(h.modules, ["/world-preview-worklet.js"]);
  assert.equal(h.fetches.length, 1);
  assert.equal(h.processors[0].name, "world-preview");
  assert.equal(h.processors[0].options.numberOfInputs, 2);
  assert.equal(h.processors[0].options.channelCount, 1);
  assert.equal(h.processors[0].options.outputChannelCount[0], 2);
  assert.equal(h.processors[0].messages[0], params);
  const [voice, background, clock] = h.clips;
  for (const clip of [voice, background]) {
    assert(clip.loop);
    closeTo(clip.startArgs[0], 3.03);
    closeTo(clip.startArgs[1], 0.2);
  }
  assert.equal(h.connections[0].input, 0);
  assert.equal(h.connections[1].input, 1);
  closeTo(voice.stopArgs[0], 3.83);
  closeTo(background.stopArgs[0], 4.33);
  closeTo(clock.stopArgs[0], 4.33);
  closeTo(player.time(), 1.7);
  h.audioContext.currentTime = 3.23;
  closeTo(player.time(), 1.9);
  const edited = { sources: [{ ...params.sources[0], pan: 1 }] };
  player.update(edited);
  assert.equal(h.processors[0].messages[1], edited);
  const complete = clock.onended;
  complete();
  complete();
  assert.equal(ended, 1);
  assert.equal(player.time(), null);
  assert.equal(clock.onended, null);
  assert.equal(h.processors[0].messages.at(-1).type, "dispose");
  assert(h.processors[0].disconnected);
  assert(h.clips.every(clip => clip.disconnected));
});

test("asset preparation downmixes stereo, tapers loop edges, and caches completed decodes", async () => {
  const original = audioBuffer(2, 1000);
  original.getChannelData(0).fill(0.75);
  original.getChannelData(1).fill(-0.25);
  const h = harness({ assets: { "/clip": original } });
  const player = h.create();
  assert(await player.play(scene, ["/clip"], 0, params));
  const loop = h.clips[0].buffer.getChannelData(0);
  assert.equal(loop[0], 0);
  assert.equal(loop[999], 0);
  assert.equal(loop[10], 0.25);
  assert.equal(original.getChannelData(0)[0], 0.75);
  closeTo(h.clips[0].startArgs[0], 3.53);
  assert(await player.play(scene, ["/clip"], 1, params));
  assert.equal(h.fetches.length, 1);
  assert.equal(h.modules.length, 1);
  assert(await player.play({ ...scene, sources: [{ ...speaker, repeat: false }] }, ["/clip"], 0, params));
  assert.equal(h.clips.at(-2).buffer.getChannelData(0)[0], 0.25);
  assert.equal(h.clips.at(-2).loop, false);
  await player.dispose();
  assert.equal(h.audioContext.state, "closed");
  await assert.rejects(player.play(scene, ["/clip"], 0, params), /closed/);
});

test("a late speech tail remains silent and overlength utterances reject before attaching audio nodes", async () => {
  const h = harness();
  const player = h.create();
  await assert.rejects(player.play({ ...scene, duration_s: 1 }, ["/clip"], 0, params), /complete speech clip does not fit/);
  assert.equal(h.processors.length, 0);
  assert.equal(player.time(), null);
  assert(await player.play(scene, ["/clip"], 2.8, params));
  assert.equal(h.clips.length, 1);
});

test("stop cancels an unresolved start and preserves the latest params for the replacement", async () => {
  let resolveModule;
  const h = harness({ addModule: () => new Promise(resolve => { resolveModule = resolve; }) });
  const player = h.create();
  const pending = player.play(scene, ["/clip"], 0, params);
  assert.equal(player.time(), null);
  assert.equal(h.fetches[0].signal.aborted, false);
  player.stop();
  assert.equal(await pending, false);
  assert.equal(h.fetches[0].signal.aborted, true);
  assert.equal(h.processors.length, 0);
  const next = player.play(scene, ["/clip"], 1.7, params);
  const latest = { sources: [{ ...params.sources[0], pan: -0.75 }] };
  player.update(latest);
  resolveModule();
  assert.equal(await next, true);
  assert.equal(h.processors[0].messages[0], latest);
});

test("failed worklet setup can be retried and a processor error tears down playback", async () => {
  let attempts = 0;
  const h = harness({ addModule: async () => { if (++attempts === 1) throw new Error("module failed"); } });
  const errors = [];
  const player = h.create({ onError: error => errors.push(error.message) });
  await assert.rejects(player.play(scene, ["/clip"], 0, params), /module failed/);
  assert.equal(player.time(), null);
  assert(await player.play(scene, ["/clip"], 0, params));
  h.processors[0].onprocessorerror();
  assert.equal(player.time(), null);
  assert.deepEqual(errors, ["The preview audio processor stopped"]);
});

test("an audio clock that never resumes times out and releases pending work", async () => {
  const h = harness({ resume: () => new Promise(() => {}) });
  const player = h.create();
  await assert.rejects(player.play(scene, ["/clip"], 0, params), /clock unavailable/);
  assert.equal(player.time(), null);
  assert.equal(h.fetches[0].signal.aborted, true);
  assert.equal(h.processors.length, 0);
  await player.dispose();
});
