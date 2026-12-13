const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const M = require('../../puresound/web/static/world-model.js');

function scene() {
  return {
    rir_algorithm: 'v2', duration_s: 4, near_radius_m: 1,
    room: { dimensions_m: [6, 5, 3], objects: [], receivers: [{ pose: { position_m: [1, 2.5, 1.4], orientation_ypr_deg: [170, 0, 0] } }] },
    sources: [{ role: 'target', keyframes: [{ time_s: 0, position_m: [4, 2.5, 1.4], yaw_deg: 0, pitch_deg: 0 }] }],
    receiver_keyframes: [{ time_s: 2, position_m: [2, 2.5, 1.4], yaw_deg: -170, pitch_deg: 0 }],
  };
}

const limits = { speed_m_s: 2, min_mic_distance_m: 0.2 };

test('receiver pose holds endpoints, unwraps rotation and updates source distance', () => {
  const s = scene();
  assert.deepEqual(M.receiverPose(s, -1).position_m, [1, 2.5, 1.4]);
  assert.deepEqual(M.receiverPose(s, 1).position_m, [1.5, 2.5, 1.4]);
  assert.equal(M.receiverPose(s, 1).yaw_deg, 180);
  assert.equal(M.receiverPose(s, 4).yaw_deg, 190);
  assert.equal(M.sourceState(s, s.sources[0], 2).distance_m, 2);
  assert.deepEqual(M.receiverIssues(s, limits), []);
  s.room.receivers[0].pose.position_m[0] = 1.2;
  assert.equal(M.receiverPose(s, 0).position_m[0], 1.2);
  s.rir_algorithm = 'legacy';
  assert.equal(M.receiverPose(s, 2).position_m[0], 1.2);
  assert.equal(M.receiverIssues(s, limits)[0].kind, 'renderer');
});

test('receiver keyframe insertion preserves motion, limits and duration scaling', () => {
  const s = scene();
  const updated = M.withReceiverKeyframe(s, 1);
  assert.equal(s.receiver_keyframes.length, 1);
  assert.equal(updated.receiver_keyframes.length, 2);
  assert.deepEqual(updated.receiver_keyframes[0].position_m, [1.5, 2.5, 1.4]);
  assert.equal(M.withReceiverKeyframe(updated, 1).receiver_keyframes.length, 2);
  assert.equal(M.withReceiverKeyframe(updated, 0).receiver_keyframes.length, 2);
  assert.deepEqual(M.withDuration(updated, 8).receiver_keyframes.map(k => k.time_s), [2, 4]);
  updated.receiver_keyframes = Array.from({ length: 63 }, (_, i) => ({ time_s: (i + 1) / 20, position_m: [2, 2.5, 1.4], yaw_deg: 0, pitch_deg: 0 }));
  assert.equal(M.withReceiverKeyframe(updated, 4).receiver_keyframes.length, 63);
});

test('receiver validation marks invalid geometry, time, values and peak speed', () => {
  const s = scene();
  s.receiver_keyframes[0].time_s = 0.1;
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'speed'));
  s.receiver_keyframes[0].time_s = 0;
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'order'));
  s.receiver_keyframes[0].time_s = 5;
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'range'));
  s.receiver_keyframes[0].yaw_deg = NaN;
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'finite'));
  s.receiver_keyframes[0].position_m[0] = 7;
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'outside'));
  s.receiver_keyframes[0] = { time_s: 2, position_m: [3, 2.5, 1.4], yaw_deg: 0, pitch_deg: 0 };
  s.room.objects = [{ footprint: [[1.8, 2], [2.2, 2], [2.2, 3], [1.8, 3]], z_min: 0, z_max: 2 }];
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'crosses'));
  s.receiver_keyframes[0].position_m[0] = 2;
  assert(M.receiverIssues(s, limits).some(i => i.kind === 'obstacle'));
});

test('the 3D receiver updates its marker, stand, direction and path endpoints', () => {
  class Vector3 {
    constructor(x = 0, y = 0, z = 0) { Object.assign(this, { x, y, z }); }
    clone() { return new Vector3(this.x, this.y, this.z); }
    copy(v) { return this.set(v.x, v.y, v.z); }
    set(x, y, z) { Object.assign(this, { x, y, z }); return this; }
    add(v) { this.x += v.x; this.y += v.y; this.z += v.z; return this; }
    sub(v) { this.x -= v.x; this.y -= v.y; this.z -= v.z; return this; }
  }
  const context = { THREE: { Vector3 }, Event: class {}, window: { matchMedia: () => ({ matches: false }), dispatchEvent() {} } };
  const source = fs.readFileSync(path.join(__dirname, '../../puresound/web/static/pipeline-room.js'), 'utf8').replace(/^import .*;$/mg, '');
  vm.runInNewContext(source, context);
  const view = Object.create(context.window.PureSoundRoomView.prototype);
  const line = (dash) => ({ isLine: true, material: { isLineDashedMaterial: true, dashSize: dash }, geometry: { setFromPoints(points) { this.points = points.map(p => p.clone()); } }, computeLineDistances() {} });
  const drop = line(0.05), ray = line(0.12), sourceDrop = line(0.05);
  Object.assign(view, {
    receiver: new Vector3(1, 1.4, -2.5),
    place: ([x, y, z]) => new Vector3(x, z, -y),
    micBall: { position: new Vector3() }, micLabel: { position: new Vector3(1, 1.7, -2.5) },
    micStand: { children: [drop, { position: new Vector3() }] },
    micArrow: { position: new Vector3(), setDirection(v) { this.direction = v; } },
    sources: [{ position: new Vector3(4, 1.4, -2.5), parts: [ray, sourceDrop] }],
    request() { this.requested = true; },
  });
  view.updateReceiverPosition([2, 3, 1.6], { yaw_deg: 90, pitch_deg: 0 });
  assert.deepEqual([view.receiver.x, view.receiver.y, view.receiver.z], [2, 1.6, -3]);
  assert.equal(view.micLabel.position.x, 2);
  assert(Math.abs(view.micLabel.position.y - 1.9) < 1e-12);
  assert.equal(drop.geometry.points[0].y, 1.6);
  assert.equal(ray.geometry.points[1].x, 2);
  assert.equal(sourceDrop.geometry.points, undefined);
  assert(Math.abs(view.micArrow.direction.x) < 1e-12);
  assert.equal(view.micArrow.direction.z, -1);
  assert.equal(view.micArrow.visible, true);
  assert(view.requested);
});

test('pose drag preserves untouched axes, snaps, clamps, and edits only the requested key', () => {
  const s = scene();
  const start = structuredClone(s.sources[0].keyframes[0]);
  const key = s.sources[0].keyframes[0];
  M.dragPose(s, 0, 0, start, [0.156, -0.24], 0, 0, 'xy', true);
  assert.deepEqual(key.position_m, [4.2, 2.3, 1.4]);
  M.dragPose(s, 0, 0, start, [20, -20], 0, 0, 'xy', false);
  assert.deepEqual(key.position_m, [5.95, 0.05, 1.4]);
  M.dragPose(s, 0, 0, start, [], 0, 500, 'height', true);
  assert.deepEqual(key.position_m, [4, 2.5, 2.95]);
  const mic = structuredClone(M.receiverKeys(s)[0]);
  M.dragPose(s, -1, 0, mic, [], 24, 0, 'yaw', true);
  assert.equal(M.receiverKeys(s)[0].yaw_deg, -165);
  M.dragPose(s, -1, 0, mic, [], 0, -36, 'height', true);
  assert.equal(M.receiverKeys(s)[0].yaw_deg, 170);
  assert.equal(M.micPosition(s)[2], 1);
  M.dragPose(s, -1, 1, structuredClone(s.receiver_keyframes[0]), [], 8, 0, 'yaw', false);
  assert.equal(s.receiver_keyframes[0].yaw_deg, -162);
  assert.equal(M.receiverKeys(s)[0].yaw_deg, 170);
});

test('Three.js ray picking maps the horizontal plane to room XY and releases orbit controls', async () => {
  const THREE = await import('../../puresound/web/static/vendor/three/three.module.min.js');
  const context = { THREE, AbortController, Event, window: { matchMedia: () => ({ matches: false }), dispatchEvent() {} } };
  const source = fs.readFileSync(path.join(__dirname, '../../puresound/web/static/pipeline-room.js'), 'utf8').replace(/^import .*;$/mg, '');
  vm.runInNewContext(source, context);
  const view = Object.create(context.window.PureSoundRoomView.prototype);
  const canvas = Object.assign(new EventTarget(), {
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 400, height: 400 }),
    setPointerCapture(id) { assert.equal(id, 7); },
  });
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
  camera.position.set(0, 5, 5);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld();
  const ball = new THREE.Mesh(new THREE.SphereGeometry(0.2));
  const micBall = ball.clone();
  micBall.position.x = 2;
  micBall.updateMatrixWorld();
  Object.assign(view, { camera, renderer: { domElement: canvas }, controls: { enabled: true }, micBall, sources: [{ ball }] });
  const ended = [];
  let delta;
  view.enablePoseEditing(track => {
    assert.equal(track, 0);
    return { move(d) { delta = d; }, end(cancelled) { ended.push(cancelled); } };
  });
  const send = (type, x = 210, y = 220, button = 0) => canvas.dispatchEvent(Object.assign(new Event(type), {
    clientX: x, clientY: y, button, pointerId: 7,
  }));
  send('pointerdown', 20, 30);
  send('pointerdown', 210, 220, 2);
  assert(view.controls.enabled);
  send('pointerdown');
  assert(!view.controls.enabled);
  send('pointermove', 230, 200);
  assert(delta[0] > 0 && delta[1] > 0);
  send('pointerup');
  send('lostpointercapture');
  assert(view.controls.enabled);
  send('pointerdown');
  send('pointercancel');
  assert.deepEqual(ended, [false, true]);
  assert(view.controls.enabled);
});
