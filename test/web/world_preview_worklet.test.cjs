const test = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const vm = require("node:vm");

const code = readFileSync(join(__dirname, "../../puresound/web/static/world-preview-worklet.js"), "utf8");

function worklet({ rate = 16000, count = 1 } = {}) {
  let Processor;
  vm.runInNewContext(code, {
    sampleRate: rate,
    AudioWorkletProcessor: class { constructor() { this.port = {}; } },
    registerProcessor(name, constructor) {
      assert.equal(name, "world-preview");
      Processor = constructor;
    },
  });
  const processor = new Processor({ numberOfInputs: count });
  return {
    send(data) { processor.port.onmessage({ data }); },
    block(size, ...sources) {
      const outputs = [new Float32Array(size), new Float32Array(size)];
      const inputs = sources.map(source => source == null ? [] : [Float32Array.from(source)]);
      const active = processor.process(inputs, [outputs]);
      return { left: outputs[0], right: outputs[1], active };
    },
  };
}

const samples = (size, fn) => Float32Array.from({ length: size }, (_, i) => fn(i));
const constant = (size, value) => samples(size, () => value);
const pose = (overrides = {}) => ({ gain: 1, pan: -1, delay: 0, cutoff: 24000, ...overrides });
const near = (value, expected, tolerance = 1e-5) => {
  assert.ok(Math.abs(value - expected) <= tolerance, `expected ${expected} ± ${tolerance}, got ${value}`);
};

test("mono inputs mix in order with equal-power pan, a gain ramp and independent gains", () => {
  const preview = worklet({ count: 2 });
  assert.equal(preview.block(193, constant(193, 1)).left.at(-1), 0);
  preview.send({ sources: [pose({ gain: 0.5, pan: 0 }), pose({ gain: 0.25, pan: 1 })] });
  const ramp = preview.block(64, constant(64, 0.4), constant(64, 0.8));
  assert.ok(ramp.left[0] < 0.001);
  assert.ok(ramp.left[63] > ramp.left[0]);
  const mix = preview.block(4800, constant(4800, 0.4), constant(4800, 0.8));
  const center = 0.2 * Math.SQRT1_2;
  near(mix.left.at(-1), center);
  near(mix.right.at(-1), center + 0.2);

  preview.send({ sources: [pose({ gain: 0.5, pan: 0 })] });
  const first = preview.block(35, constant(35, 0.4), constant(35, 0.8));
  assert.ok(first.right[0] > center + 0.19);
  assert.ok(first.right[34] < first.right[0]);
  const settled = preview.block(4800, constant(4800, 0.4), constant(4800, 0.8));
  near(settled.right.at(-1), center);
});

test("fractional delay interpolates neighbouring samples across quanta and ring wrap", () => {
  const preview = worklet();
  preview.send({ sources: [pose({ delay: 2.5 / 16000 })] });
  preview.block(16000);
  const before = preview.block(2, [0, 0.5]);
  assert.deepEqual(Array.from(before.left), [0, 0]);
  const after = preview.block(5);
  assert.equal(after.left[0], 0);
  assert.equal(after.left[1], 0.25);
  assert.equal(after.left[2], 0.25);
  assert.equal(after.left[3], 0);
  assert.ok(after.right.every(value => value === 0));
});

test("initial propagation delay is exact and seeking clears pending history", () => {
  const preview = worklet();
  preview.send({ sources: [pose({ delay: 0.1 })] });
  const launch = preview.block(64, constant(64, 0.5));
  assert.ok(launch.left.every(value => value === 0));
  const tail = preview.block(1600);
  assert.ok(tail.left.slice(0, 1536).every(value => value === 0));
  assert.ok(tail.left[1536] > 0.45);
  preview.block(64, constant(64, 0.5));
  preview.send({ reset: true, sources: [pose({ delay: 0.1 })] });
  assert.ok(preview.block(4800).left.every(value => value === 0));
});

test("a reflection arrives after the direct sound and pans from the wall", () => {
  const preview = worklet();
  preview.send({ sources: [pose({ reflections: [pose({ gain: 0.4, pan: 1, delay: 0.02 })] })] });
  preview.block(4800);
  const { left, right } = preview.block(480, [0.5]);
  near(left[0], 0.5);
  assert.ok(right.subarray(0, 320).every(value => value < 1e-8));
  near(right[320], 0.2);
});

test("the room tail decays, has stereo variation, and clears on a seek", () => {
  function tail(reverb) {
    const preview = worklet();
    preview.send({ reverb, sources: [pose()] });
    preview.block(4800);
    return { preview, ...preview.block(12800, [0.5]) };
  }
  const room = tail(0.7);
  const dry = tail(0);
  const rms = channel => Math.sqrt(channel.reduce((sum, value) => sum + value ** 2, 0) / channel.length);
  assert.ok(room.left[475] > 0.01 && room.right[475] < 1e-8);
  assert.ok(rms(room.left.slice(1600, 3200)) > 20 * rms(room.left.slice(11000)));
  assert.ok(dry.left.slice(1).every(value => value === 0));
  room.preview.send({ reset: true, reverb: 0.7, sources: [pose()] });
  assert.ok(room.preview.block(4800).left.every(value => value === 0));
});

test("occlusion low-pass is -3 dB at cutoff and attenuates the highs", () => {
  const rate = 48000;
  const preview = worklet({ rate });
  const cutoff = 800;
  const measure = (frequency, lowPass) => {
    preview.send({ reset: true, sources: [pose({ cutoff: lowPass })] });
    const signal = samples(24000, i => 0.5 * Math.sin(i * 2 * Math.PI * frequency / rate));
    const { left } = preview.block(signal.length, signal);
    const steady = left.slice(-9600);
    return Math.sqrt(steady.reduce((power, x) => power + x * x, 0) / steady.length);
  };
  near(measure(80, cutoff) / measure(80, 24000), 0.995, 0.001);
  near(measure(cutoff, cutoff) / measure(cutoff, 24000), Math.SQRT1_2, 0.001);
  assert.ok(measure(8000, cutoff) / measure(8000, 24000) < 0.11);
});

test("moving the read head changes the signal without a sample discontinuity", () => {
  const preview = worklet();
  const dry = worklet();
  preview.send({ sources: [pose()] });
  dry.send({ sources: [pose()] });
  const signal = samples(7680, i => 0.5 * Math.sin(i * Math.PI / 50));
  let last;
  for (let start = 0; start < 4800; start += 120) {
    const block = signal.subarray(start, start + 120);
    last = preview.block(120, block).left.at(-1);
    dry.block(120, block);
  }
  preview.send({ sources: [pose({ delay: 0.015 })] });
  let differs = false;
  for (let start = 4800; start < signal.length; start += 120) {
    const block = signal.subarray(start, start + 120);
    const changed = preview.block(120, block).left;
    const unchanged = dry.block(120, block).left;
    for (let i = 0; i < changed.length; i += 1) {
      assert.ok(Math.abs(changed[i] - last) <= 0.036);
      if (Math.abs(changed[i] - unchanged[i]) > 0.1) differs = true;
      last = changed[i];
    }
  }
  assert.ok(differs);
});

test("large mixes stay below full scale, invalid poses stay finite, and dispose halts", () => {
  const preview = worklet({ count: 8 });
  preview.send(null);
  preview.send({ sources: [
    ...Array.from({ length: 7 }, () => pose({ gain: 100, pan: -0.5 })),
    { gain: NaN, pan: NaN, delay: Infinity, cutoff: -100 },
  ] });
  const signal = constant(3200, 1);
  const mixed = preview.block(3200, ...Array(8).fill(signal));
  assert.ok(mixed.active);
  assert.ok(mixed.left.every(x => Number.isFinite(x) && Math.abs(x) < 1));
  assert.ok(mixed.right.every(x => Number.isFinite(x) && Math.abs(x) < 1));
  assert.ok(mixed.left.at(-1) > 0.95);
  near(mixed.right.at(-1) / mixed.left.at(-1), Math.tan(Math.PI / 8));
  preview.send({ type: "dispose" });
  assert.equal(preview.block(64, signal).active, false);
});
