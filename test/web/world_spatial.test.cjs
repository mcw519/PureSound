const test = require("node:test");
const assert = require("node:assert/strict");
const M = require("../../puresound/web/static/world-model.js");

test("spatial monitoring tracks are gated by report metadata and keep ACN order", () => {
  const ids = ["headphones", "foa-w", "foa-y", "foa-z", "foa-x"];
  const output_urls = Object.fromEntries(["input", ...ids].map(id => [id, `/test/${id}`]));
  assert.deepEqual(M.spatialMonitorTracks({ output_urls }), []);
  const tracks = M.spatialMonitorTracks({ monitor: { ambisonic: "listener ACN/SN3D W,Y,Z,X" }, output_urls });
  assert.deepEqual(tracks.map(track => track.id), ids);
  assert.deepEqual(tracks.map(track => track.expectedChannels), [2, 1, 1, 1, 1]);
  assert.equal(tracks.filter(track => track.defaultVisible).length, 1);
  assert(!tracks.some(track => track.levelReference));
});

test("background render identity detects spatial monitor changes without mutating the scene", () => {
  const request = { scene: { room: {} }, assets: {} };
  const monitored = { ...request, monitor: true };
  assert.notEqual(M.renderIdentity(request), M.renderIdentity(monitored));
  assert.equal(M.renderIdentity(request), M.renderIdentity({ ...request, monitor: false }));
  assert(!Object.hasOwn(monitored.scene, "monitor"));
});
