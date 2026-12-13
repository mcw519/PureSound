const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const M = require("../../puresound/web/static/world-model.js");

function scene() {
  return {
    rir_algorithm: "v2", duration_s: 4, render_settings: { occlusion: "fresnel_kirchhoff" },
    room: {
      receivers: [{ pose: { position_m: [1, 2, 0.8], orientation_ypr_deg: [0, 0, 0] } }],
      sources: [{ transducer_id: "talker", directivity_id: "omnidirectional" }],
      objects: [{
        object_id: "door", z_min: 0, z_max: 2,
        footprint: [[2, 1], [2.25, 1], [2.25, 3], [2, 3]],
      }],
    },
    sources: [{
      source_id: "talker", start_s: 0, role: "target",
      keyframes: [{ time_s: 0, position_m: [4, 2, 0.8], yaw_deg: 0 }],
    }],
    opening_keyframes: [
      { object_id: "door", time_s: 2, openness: 1 },
      { object_id: "door", time_s: 3, openness: 0.25 },
    ],
  };
}

test("vertical opening interpolates, removes the full panel and holds the last pose", () => {
  const s = scene();
  const panel = s.room.objects[0];
  assert.equal(M.obstacleAt(s, panel, 0), panel);
  assert.equal(M.obstacleAt(s, panel, 1).z_min, 1);
  assert.equal(M.obstacleAt(s, panel, 1).z_max, 2);
  assert.equal(M.obstacleAt(s, panel, 2), null);
  assert.equal(M.obstacleAt(s, panel, 4).z_min, 0.5);
  assert.equal(panel.z_min, 0);
  s.opening_keyframes.unshift({ object_id: "door", time_s: 0, openness: 0.25 });
  assert.equal(M.opennessAt(s, "door", 0), 0.25);
  assert.equal(M.opennessAt(s, "door", 1), 0.625);
});

test("preview uses the same obstruction as the plan throughout opening and closing", () => {
  const s = scene();
  const options = { dry: false, muted: new Set(), solo: new Set() };
  const source = s.sources[0].keyframes[0].position_m;
  const wet = time => M.previewParams(s, time, options).sources[0];
  assert.equal(M.sightBlocked(s, source, 0.5), true);
  assert.equal(M.sightBlocked(s, source, 1), false);
  assert.equal(M.sightBlocked(s, source, 2), false);
  assert.equal(M.sightBlocked(s, source, 4), true);
  assert.equal(wet(0.5).cutoff, wet(4).cutoff);
  assert(wet(0.5).cutoff < wet(1).cutoff);
  assert.equal(wet(1).gain, 4 * wet(0.5).gain);
  assert.equal(wet(1).delay, wet(0.5).delay);
  s.render_settings.occlusion = "none";
  assert.equal(wet(0).cutoff, wet(2).cutoff);
  assert.equal(s.opening_keyframes.length, 2);
});

test("inserting a key preserves interpolation and applies per-object ordering", () => {
  const s = scene();
  s.room.objects.push({ ...s.room.objects[0], object_id: "window" });
  s.opening_keyframes.splice(1, 0, { object_id: "window", time_s: 0.25, openness: 0.75 });
  const next = M.withOpeningKeyframe(s, "door", 1);
  assert.equal(s.opening_keyframes.length, 3);
  assert.deepEqual(M.openingKeys(next, "door").map(key => key.time_s), [1, 2, 3]);
  assert.equal(M.opennessAt(next, "door", 0.75), M.opennessAt(s, "door", 0.75));
  assert.equal(M.opennessAt(next, "window", 1), 0.75);
  assert.equal(M.withOpeningKeyframe(next, "door", 1), next);
  assert.equal(M.withOpeningKeyframe(next, "missing", 1), next);
  assert.deepEqual(M.openingIssues(next), []);
  const shortened = M.withDuration(next, 2);
  assert.deepEqual(M.openingKeys(shortened, "door").map(key => key.time_s), [0.5, 1, 1.5]);
});

test("validation enforces renderer, count, object, time and percentage constraints", () => {
  const s = scene();
  s.rir_algorithm = "legacy";
  assert.equal(M.withOpeningKeyframe(s, "door", 1), s);
  assert.equal(M.opennessAt(s, "door", 2), 0);
  assert.equal(M.openingIssues(s)[0].kind, "renderer");
  s.rir_algorithm = "v2";
  s.opening_keyframes = Array.from({ length: 64 }, (_, i) => ({ object_id: "door", time_s: i / 32, openness: 0 }));
  assert.deepEqual(M.openingIssues(s), []);
  assert.equal(M.withOpeningKeyframe(s, "door", 3), s);
  s.opening_keyframes.push(
    { object_id: "door", time_s: 0, openness: -0.1 },
    { object_id: "missing", time_s: 5, openness: NaN },
  );
  assert.deepEqual(M.openingIssues(s).map(issue => issue.kind), ["count", "order", "openness", "object", "range", "openness"]);
});

test("3D panels retain their top edge, hide at full opening and return without rebuilding", async () => {
  const THREE = await import("../../puresound/web/static/vendor/three/three.module.min.js");
  const context = { THREE, Event: class {}, window: { matchMedia: () => ({ matches: false }), dispatchEvent() {} } };
  const code = fs.readFileSync(path.join(__dirname, "../../puresound/web/static/pipeline-room.js"), "utf8");
  vm.runInNewContext(code.replace(/^import .*;$/mg, ""), context);
  const view = Object.create(context.window.PureSoundRoomView.prototype);
  const panel = new THREE.Group();
  Object.assign(view, { obstacles: [{ panel, bottom: 0.8, height: 1.2 }], request() {} });
  view.updateObstacleOpenings([0.25]);
  assert.equal(panel.position.y, 1.1);
  assert(Math.abs(panel.position.y + panel.scale.y * 1.2 - 2) < 1e-12);
  assert.equal(panel.visible, true);
  view.updateObstacleOpenings([1]);
  assert.equal(panel.visible, false);
  view.updateObstacleOpenings([0]);
  assert.equal(panel.visible, true);
  assert.equal(panel.position.y, 0.8);
  assert.equal(panel.scale.y, 1);
});
