// The comparison deck's audio helpers (audio-view.js) that need no browser,
// run by test_web_js.py.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const window = {};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../../puresound/web/static/audio-view.js"), "utf8"), { window, Float32Array, Math, Number, String, Map, Promise });
const A = window.PureSoundAudio;

test("a time that rounds up to the next minute reads as that minute", () => {
  assert.equal(A.formatTime(0), "0:00.000");
  assert.equal(A.formatTime(12.3456), "0:12.346");
  assert.equal(A.formatTime(59.9996), "1:00.000");
  assert.equal(A.formatTime(61.001), "1:01.001");
  assert.equal(A.formatTime(-3), "0:00.000");
  assert.equal(A.formatTime(NaN), "0:00.000");
});

test("a slice of a 16-bit WAV is a WAV of that span at the file's own rate", () => {
  const rate = 16000;
  const samples = Float32Array.from({ length: rate * 2 }, (_, index) => Math.sin(index / 40));
  const slice = A.sliceWav(A.encodeWav(samples, rate), 0.5, 1.25);
  assert.equal(slice.sampleRate, rate);
  const view = new DataView(slice.bytes);
  assert.equal(view.getUint32(40, true), 0.75 * rate * 2);
  assert.equal(view.getUint32(4, true), 36 + 0.75 * rate * 2);
  assert.equal(slice.bytes.byteLength, 44 + 0.75 * rate * 2);
  assert.equal(A.sliceWav(new ArrayBuffer(10), 0, 1), null);
});

test("a headphone slice retains both float channels and the original rate", () => {
  const rate = 16000;
  const wav = new ArrayBuffer(56 + 4 * 8);
  const view = new DataView(wav);
  const text = (offset, value) => [...value].forEach((char, index) => view.setUint8(offset + index, char.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, wav.byteLength - 8, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 3, true);
  view.setUint16(22, 2, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 8, true);
  view.setUint16(32, 8, true);
  view.setUint16(34, 32, true);
  text(36, "fact");
  view.setUint32(40, 4, true);
  view.setUint32(44, 4, true);
  text(48, "data");
  view.setUint32(52, 4 * 8, true);
  for (let i = 0; i < 4; i += 1) {
    view.setFloat32(56 + 8 * i, i / 8, true);
    view.setFloat32(60 + 8 * i, -i / 4, true);
  }
  const result = A.sliceWav(wav, 1 / rate, 3 / rate);
  const sliced = new DataView(result.bytes);
  assert.equal(result.sampleRate, rate);
  assert.equal(sliced.getUint32(4, true), result.bytes.byteLength - 8);
  assert.equal(sliced.getUint16(20, true), 3);
  assert.equal(sliced.getUint16(22, true), 2);
  assert.equal(sliced.getUint32(44, true), 2);
  assert.equal(sliced.getUint32(52, true), 16);
  assert.deepEqual([56, 60, 64, 68].map(offset => sliced.getFloat32(offset, true)), [0.125, -0.25, 0.25, -0.5]);
});
