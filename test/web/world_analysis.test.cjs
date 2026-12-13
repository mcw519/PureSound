const test = require("node:test");
const assert = require("node:assert/strict");
const A = require("../../puresound/web/static/world-analysis.js");

test("playhead ignores the rendered tail and rounds to milliseconds", () => {
  assert.equal(A.timeAtPlayhead(2.34567, 5), 2.346);
  assert.equal(A.timeAtPlayhead(5.2, 5), 5);
  assert.equal(A.timeAtPlayhead(-1, 5), 0);
});

test("late snapshot cannot overwrite a newer playhead", async () => {
  const replies = [];
  const query = A.latestRequest((body, signal) => new Promise(resolve => replies.push({resolve,signal})));
  const received = [];
  const handlers = {done: data => received.push(data), fail: assert.fail};
  const first = query.load(1,handlers);
  const second = query.load(2,handlers);
  assert.equal(replies[0].signal.aborted, true);
  replies[1].resolve(2);
  replies[0].resolve(1);
  await Promise.all([first,second]);
  assert.deepEqual(received,[2]);
});

test("empty grid data is not silently converted to zero dB", () => {
  assert.deepEqual(A.numericRange([[null,-9],[NaN,3]],"levels_db"),[-9,3]);
  assert.deepEqual(A.numericRange([[null]],"levels_db"),[null,null]);
  assert.deepEqual(A.rowBounds([1,3,5],6),[0,2,4,6]);
  assert.equal(A.safeAudioUrl("https://example.com/clip"),null);
  assert.equal(A.safeAudioUrl("/api/runs/abc/path"),"/api/runs/abc/path");
});

test("only consecutive playback frames share an in-flight snapshot", () => {
  const previous = {scene:{}, open:true, playing:true, active:true, revision:3, sourceId:"a",time:2};
  const next = {...previous,time:2.02};
  assert.equal(A.followsClock(previous,next,true),true);
  for (const changed of [{playing:false},{scene:{}},{active:false},{editing:true},{time:0},{time:9},{sourceId:"b"},{revision:4}]) {
    assert.equal(A.followsClock(previous,{...next,...changed},true),false);
  }
  assert.equal(A.followsClock(previous,next,false),false);
});

test("the response chart labels intermediate ticks and leaves gaps across missing samples", () => {
  const chart = A.curveSvg([0, .25, .5, .75, 1], [0, -10, null, -50, -120], "ETC", "dB", text => text);
  assert.match(chart, /role="img" aria-label="ETC · dB"/);
  assert.equal((chart.match(/class="analysis-grid-line"/g) ?? []).length, 10);
  assert.match(chart, />-60<\/text>/);
  assert.match(chart, />0\.50<\/text>/);
  assert.match(chart, /class="analysis-curve-line" d="M[^"]+L[^"]+M[^"]+L[^"]+"/);
});

test("the heatmap separates missing values from the color scale and exposes cell coordinates", () => {
  const data = { x_m: [1, 3], y_m: [1, 3], z_m: 1.4, levels_db: [[-10, null], [-5, 0]] };
  const scene = { room: { dimensions_m: [4, 4, 3] } };
  const map = A.heatmap(data, scene, "levels_db", [1, 0], text => text);
  assert.match(map, /id="world-analysis-map-unavailable"/);
  assert.match(map, /class="analysis-map-cell is-missing"\s+data-map-cell="1,0" role="button" tabindex="0" aria-pressed="true" aria-label="X 3\.00 m · Y 1\.00 m · Unavailable grid value"/);
  assert.equal((map.match(/tabindex="0"/g) ?? []).length, 1);
  assert.match(map, /data-analysis-map-value role="status">X 3\.00 m · Y 1\.00 m · Unavailable grid value/);
  assert.match(map, /<span>-10\.0 dB<\/span><span>-5\.0 dB<\/span><span>0\.0 dB<\/span>/);
});

test("snapshot and map requests carry the asset references of added sources", () => {
  const listeners = {};
  const parts = {};
  const element = id => ({
    value: "", hidden: false, textContent: "", innerHTML: "",
    addEventListener(type, handler) { listeners[`${id}:${type}`] = handler; },
    querySelector: () => null, hasAttribute: () => false, pause() {},
  });
  const panel = { ...element("panel"), open: true, querySelector: id => (parts[id] ??= element(id)) };
  const bodies = [];
  // "+ Talker" and "Duplicate" give IDs that are not sample names; only this map resolves them.
  const assets = { "copy-1": { sample: "speaker-a" } };
  const scene = { rir_algorithm: "v2", duration_s: 5 };
  const analysis = A.create(panel, {
    api: (url, options) => { bodies.push(JSON.parse(options.body)); return new Promise(() => {}); },
    t: text => text, scene: () => scene, assets: () => assets, pauseScene() {},
  });
  parts["#world-analysis-view"].value = "snapshot";
  parts["#world-analysis-frequency"].value = "1000";
  analysis.update({ scene, revision: 1, sourceId: "copy-1", time: 0, playing: false, editing: false, active: true });
  listeners["#world-analysis-update:click"]();
  parts["#world-analysis-view"].value = "map";
  listeners["#world-analysis-view:change"]();
  listeners["#world-analysis-update:click"]();
  assert.deepEqual(bodies.map(body => body.view), ["snapshot", "map"]);
  for (const body of bodies) assert.deepEqual(body.assets, assets);
});
