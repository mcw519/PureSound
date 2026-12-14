/* Acoustic world screen, pure logic: poses along keyframed paths, scene
 * edits that keep a scene consistent, the checks the editor shows before the
 * server validates, sweep axes and the plan's coordinate transform.  No DOM
 * here, so Node can test it (test/web/world_model.test.cjs); the browser
 * loads it as a plain script. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.PureSoundWorldModel = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

  // One shared dBFS scale, never normalized per source: distance, source gain
  // and silence remain visible. Traces are RMS levels from the rendered stems.
  function volumeAt(trace, time) {
    if (!trace || time < 0 || time >= trace.levels.length * trace.frameSeconds) return 0;
    const index = Math.floor(time / trace.frameSeconds);
    let level = 0;
    // Fast attack, 100 ms release; look back only, so seeking stays exact.
    const history = Math.ceil(0.3 / trace.frameSeconds);
    for (let j = Math.max(0, index - history); j <= index; j += 1) {
      const db = trace.levels[j];
      if (Number.isFinite(db)) level = Math.max(level, clamp((db + 65) / 50, 0, 1) * Math.exp(-(index - j) * trace.frameSeconds / 0.1));
    }
    return level;
  }

  // Reconstruct a bounded set of ripples from the audio clock. Seeking,
  // pausing, looping and frame rate cannot change their ages or origins.
  function volumeRipples(trace, time) {
    const period = 0.28;
    const frames = [];
    for (let i = 0; i < 4; i += 1) {
      const birth = (Math.floor(time / period) - i) * period;
      if (birth < 0 || !trace) continue;
      let level = 0;
      // Keep brief syllables between successive fronts visible.
      for (let t = Math.max(0, birth - period); t <= birth + 1e-9; t += trace.frameSeconds) level = Math.max(level, volumeAt(trace, t));
      const age = time - birth;
      const lifetime = 0.3 + 0.7 * level;
      if (level <= 0 || age >= lifetime) continue;
      frames.push({ birth, radius: 0.08 + age * 1.4, opacity: 0.65 * level * (1 - age / lifetime) ** 1.5 });
    }
    return frames;
  }

  /* Signed shortest turn from angle a to b, in degrees. */
  function angleDelta(a, b) {
    const raw = b - a;
    const delta = ((((raw + 180) % 360) + 360) % 360) - 180;
    return delta === -180 && raw > 0 ? 180 : delta;
  }

  function trajectoryFactor(source) {
    const name = source.trajectory === undefined ? "linear" : source.trajectory;
    return { linear: 1, cubic_hermite: 1.5, minimum_jerk: 1.875 }[name];
  }

  /* Each eased segment follows its straight line and stops at its endpoints. */
  function pose(source, time) {
    const keys = source.keyframes;
    const angles = [];
    keys.forEach((key, i) => {
      const raw = [key.yaw_deg, key.pitch_deg || 0];
      angles.push(i === 0 ? raw : raw.map((v, j) => angles[i - 1][j] + angleDelta(j === 0 ? keys[i - 1].yaw_deg : keys[i - 1].pitch_deg || 0, v)));
    });
    let before = 0;
    while (before + 1 < keys.length && keys[before + 1].time_s <= time) before++;
    const after = Math.min(before + 1, keys.length - 1);
    const span = keys[after].time_s - keys[before].time_s;
    const u = span > 0 ? clamp((time - keys[before].time_s) / span, 0, 1) : 0;
    const name = source.trajectory === undefined ? "linear" : source.trajectory;
    const weight = name === "cubic_hermite" ? u * u * (3 - 2 * u) : name === "minimum_jerk" ? u ** 3 * (10 - 15 * u + 6 * u * u) : u;
    return {
      position_m: keys[before].position_m.map((v, i) => v + (keys[after].position_m[i] - v) * weight),
      yaw_deg: angles[before][0] + (angles[after][0] - angles[before][0]) * weight,
      pitch_deg: angles[before][1] + (angles[after][1] - angles[before][1]) * weight,
    };
  }

  /* The renderer's near-region weight: a raised cosine across 0.2 m. */
  function nearWeight(metres, radius) {
    const x = clamp((metres - (radius - 0.1)) / 0.2, 0, 1);
    return 0.5 * (1 + Math.cos(Math.PI * x));
  }

  function micPosition(scene) {
    return scene.room.receivers[0].pose.position_m;
  }

  function receiverKeys(scene) {
    const mic = scene.room.receivers[0].pose;
    return [{ time_s: 0, position_m: mic.position_m, yaw_deg: mic.orientation_ypr_deg?.[0] || 0, pitch_deg: mic.orientation_ypr_deg?.[1] || 0 }, ...(scene.receiver_keyframes || [])];
  }

  function receiverPose(scene, time) {
    return pose({ keyframes: scene.rir_algorithm === "v2" ? receiverKeys(scene) : receiverKeys(scene).slice(0, 1) }, time);
  }

  function receiverIssues(scene, limits) {
    const keys = receiverKeys(scene);
    const issues = [];
    const dims = scene.room.dimensions_m;
    if (keys.length > 1 && scene.rir_algorithm !== "v2") issues.push({ kind: "renderer", key: 0 });
    if (keys.length > 64) issues.push({ kind: "count", key: 0 });
    keys.forEach((key, i) => {
      const add = (kind) => issues.push({ kind, key: i });
      const p = key.position_m;
      if (![key.time_s, ...p, key.yaw_deg ?? 0, key.pitch_deg ?? 0].every(Number.isFinite)) add("finite");
      if (p.some((v, axis) => v <= 0 || v >= dims[axis])) add("outside");
      if (scene.room.objects.some(obj => insideObject(p, obj))) add("obstacle");
      if (key.time_s < 0 || key.time_s > scene.duration_s) add("range");
      if (i > 0) {
        const before = keys[i - 1];
        const dt = key.time_s - before.time_s;
        if (dt <= 0) add("order");
        else if (distance(before.position_m, p) / dt > limits.speed_m_s + 1e-9) add("speed");
        if (scene.room.objects.some(obj => segmentHitsObject(before.position_m, p, obj))) add("crosses");
      }
    });
    return issues.map(issue => ({ ...issue, receiver: true, source: -1 }));
  }

  function withReceiverKeyframe(scene, time) {
    const next = structuredClone(scene);
    const at = clamp(Math.round(time * 1000) / 1000, 0, next.duration_s);
    const keys = next.receiver_keyframes || (next.receiver_keyframes = []);
    if (next.rir_algorithm !== "v2" || at <= 0 || keys.length >= 63 || keys.some(key => key.time_s === at)) return next;
    const state = receiverPose(next, at);
    keys.push({ time_s: at, position_m: state.position_m, yaw_deg: state.yaw_deg, pitch_deg: state.pitch_deg });
    keys.sort((a, b) => a.time_s - b.time_s);
    return next;
  }

  /* What a source is doing at `time`, for the readout under the plan. */
  function sourceState(scene, source, time) {
    const state = pose(source, time);
    const metres = distance(state.position_m, receiverPose(scene, time).position_m);
    return {
      ...state,
      distance_m: metres,
      near_weight: isTalker(source) ? nearWeight(metres, scene.near_radius_m) : 0,
    };
  }

  // Restore only the public controls recorded by the backend, even for failed comparisons.
  function comparisonSettings(report) {
    const config = report.comparisons?.aicoustics;
    if (!config?.model_id || !Number.isFinite(config.enhancement_level)) return { enabled: false, autoShow: false };
    return { enabled: true, autoShow: true, model_id: config.model_id, enhancement_level: config.enhancement_level };
  }

  // Compare the submitted scene with the editor without retaining credentials.
  function renderIdentity({ scene, assets, model_id, provider, dry_blend, aicoustics, monitor }) {
    const comparison = aicoustics?.enabled ? [aicoustics.model_id, aicoustics.enhancement_level] : null;
    // Asynchronous validation refreshes this derived display value during jobs.
    const { predicted_octave_rt60_s, ...room } = scene.room;
    return JSON.stringify([{ ...scene, room }, assets, model_id, provider, dry_blend, comparison, monitor === true]);
  }

  function referenceTracks(report, colors) {
    const { scene, output_urls: urls, metadata } = report;
    const device = metadata?.reference_domain === "device";
    const hasTalker = scene.sources.some(isTalker);
    const policies = [
      ["target", scene.sources.some(s => s.role === "target"), "Target talkers", "Target · device", "Target · acoustic", "reference: every target talker"],
      ["speech", hasTalker, "All speech", "Speech · device", "Speech · acoustic", "reference: every talker"],
      ["near", hasTalker, "Near region", "Near · device", "Near · acoustic", "reference: talkers inside the near radius"],
    ];
    const tracks = [];
    for (const [key, active, label, deviceLabel, acousticLabel, hint] of policies) {
      if (!active) continue;
      const id = `reference-${key}`;
      const acoustic = `acoustic-${id}`;
      if (urls[id]) tracks.push({
        id, url: urls[id], color: colors[key], label: device ? deviceLabel : label,
        hint: device ? "scoring reference with microphone filters and gain" : hint,
      });
      if (device && urls[acoustic]) tracks.push({
        id: acoustic, url: urls[acoustic], color: colors[key], label: acousticLabel,
        hint: "reference before microphone electronics",
      });
    }
    return tracks;
  }

  function spatialMonitorTracks(report) {
    if (!report.monitor || !report.output_urls) return [];
    return [
      { id: "headphones", label: "Headphones · analytic FOA", color: "#a78ad7", hint: "stereo listening demonstration", defaultVisible: true, expectedChannels: 2 },
      ...["W", "Y", "Z", "X"].map(channel => ({
        id: `foa-${channel.toLowerCase()}`, label: `FOA ${channel}`, color: "#a78ad7",
        hint: "isolated first-order Ambisonics channel", expectedChannels: 1, diagnostic: true,
      })),
    ].filter(track => report.output_urls[track.id]).map(track => ({
      ...track, monitorOnly: true, url: report.output_urls[track.id],
    }));
  }

  const PREVIEW_BOUNDARIES = ["west", "east", "south", "north", "floor", "ceiling"];

  function previewAbsorption(room, boundary) {
    const surface = room.surfaces?.find(item => item.boundary === boundary);
    const absorption = id => {
      const band = room.materials?.[id]?.absorption;
      if (!band?.values.length) return 0.3;
      const index = band.center_frequencies_hz.findIndex(hz => hz >= 1000);
      return band.values[index < 0 ? band.values.length - 1 : index];
    };
    const base = absorption(surface?.material_id);
    return clamp((surface?.patches || []).reduce(
      (value, patch) => value + patch.area_fraction * (absorption(patch.material_id) - base), base,
    ), 0, 1);
  }

  // Live listening aid. The offline renderer computes the scored room response.
  function previewParams(scene, time, { muted, solo, dry }) {
    const mic = receiverPose(scene, time);
    const room = scene.room;
    const air = room.environment || {};
    const speed = air.sound_speed_m_s || 331.3 + 0.606 * (air.temperature_c ?? 20) + 0.0124 * (air.relative_humidity_percent ?? 50);
    const rad = Math.PI / 180;
    const dimensions = room.dimensions_m;
    const previewRoom = !dry && dimensions?.length === 3 && dimensions.every(value => value > 0);
    const absorption = previewRoom ? PREVIEW_BOUNDARIES.map(boundary => previewAbsorption(room, boundary)) : [];
    const volume = previewRoom ? dimensions[0] * dimensions[1] * dimensions[2] : 0;
    const lossArea = absorption.reduce((area, value, i) => area + value * volume / dimensions[i >> 1], 0);
    const reverb = previewRoom && scene.late_reverb !== false
      ? clamp(24 * Math.log(10) * volume / (speed * Math.max(lossArea, 1e-9)), 0.05, 2)
      : 0;
    const obstacles = dry || scene.render_settings?.occlusion === "none" ? []
      : room.objects.map(object => obstacleAt(scene, object, time)).filter(Boolean);
    function response(pattern, pose, dx, dy, dz) {
      const yaw = pose.yaw_deg * rad, pitch = (pose.pitch_deg || 0) * rad;
      const cosine = Math.cos(pitch) * (dx * Math.cos(yaw) + dy * Math.sin(yaw)) + dz * Math.sin(pitch);
      const alpha = { cardioid: 0.5, supercardioid: 0.37, hypercardioid: 0.25, figure_eight: 0, speech_cardioid: 0.6, speech_human: 0.7, speech_body_3d: 0.7 }[pattern] ?? 1;
      return Math.abs(alpha + (1 - alpha) * cosine);
    }
    return { reverb, sources: scene.sources.map(source => {
      const id = source.source_id;
      const audible = !muted.has(id) && (!solo.size || solo.has(id));
      const gain = audible ? 0.4 * 10 ** ((source.gain_db || 0) / 20) : 0;
      if (dry) return { gain, delay: 0, cutoff: 96000, pan: 0 };
      const now = pose(source, time);
      const tr = room.sources.find(item => item.transducer_id === id);
      const yaw = mic.yaw_deg * rad;
      function path(image, axis, weight, blocked) {
        const delta = image.map((value, i) => value - mic.position_m[i]);
        const distance = Math.max(0.001, Math.hypot(...delta));
        const arrival = delta.map(value => value / distance);
        const departure = arrival.map((value, i) => i === axis ? value : -value);
        const directivity = response(tr?.directivity_id, now, ...departure)
          * response(room.receivers[0].directivity_id, mic, ...arrival);
        return {
          gain: gain * weight * directivity * (blocked ? 0.25 : 1) / Math.max(0.25, distance),
          pan: arrival[0] * Math.sin(yaw) - arrival[1] * Math.cos(yaw),
          delay: distance / speed,
          cutoff: blocked ? 950 : axis < 0 ? 96000 : 5500,
        };
      }
      const position = now.position_m;
      const direct = path(position, -1, 1, obstacles.some(object => segmentHitsObject(position, mic.position_m, object)));
      const reflections = scene.max_order === 0 ? [] : absorption.map((value, i) => {
        const axis = i >> 1;
        const wall = i % 2 ? dimensions[axis] : 0;
        const image = position.slice();
        image[axis] = 2 * wall - image[axis];
        const distanceOnAxis = image[axis] - mic.position_m[axis];
        const share = distanceOnAxis ? (wall - mic.position_m[axis]) / distanceOnAxis : 0;
        const bounce = mic.position_m.map((value, dimension) => value + share * (image[dimension] - value));
        const blocked = obstacles.some(object =>
          segmentHitsObject(position, bounce, object) || segmentHitsObject(bounce, mic.position_m, object));
        return path(image, axis, 0.5 * Math.sqrt(1 - value), blocked);
      });
      return { ...direct, reflections };
    }) };
  }

  /* A source's role: "target", "interferer" (another talker) or "noise". */
  function sourceRole(scene, source) {
    return source.role;
  }

  function isTalker(source) {
    return source.role === "target" || source.role === "interferer";
  }

  function insidePolygon(point, polygon) {
    let inside = false;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
      const [xi, yi] = polygon[i];
      const [xj, yj] = polygon[j];
      if (yi > point[1] !== yj > point[1] && point[0] < ((xj - xi) * (point[1] - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  function insideObject(point, object) {
    return point[2] >= object.z_min && point[2] <= object.z_max && insidePolygon(point, object.footprint);
  }

  function turn(a, b, c) {
    return Math.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
  }

  function within(a, b, c) {
    return Math.min(a[0], b[0]) <= c[0] && c[0] <= Math.max(a[0], b[0]) && Math.min(a[1], b[1]) <= c[1] && c[1] <= Math.max(a[1], b[1]);
  }

  /* Whether floor segments ab and cd share a point. */
  function segmentsMeet(a, b, c, d) {
    const [abc, abd, cda, cdb] = [turn(a, b, c), turn(a, b, d), turn(c, d, a), turn(c, d, b)];
    if (abc !== abd && cda !== cdb) return true;
    return (abc === 0 && within(a, b, c)) || (abd === 0 && within(a, b, d)) || (cda === 0 && within(c, d, a)) || (cdb === 0 && within(c, d, b));
  }

  /* Whether the segment from a to b touches an obstacle (a vertical prism):
   * the server's rule for a path that crosses one, and for a blocked line of
   * sight. */
  function segmentHitsObject(a, b, object) {
    let from = 0;
    let to = 1;
    const rise = b[2] - a[2];
    if (Math.abs(rise) < 1e-10) {
      if (a[2] < object.z_min || a[2] > object.z_max) return false;
    } else {
      const first = (object.z_min - a[2]) / rise;
      const second = (object.z_max - a[2]) / rise;
      from = Math.max(0, Math.min(first, second));
      to = Math.min(1, Math.max(first, second));
      if (from > to) return false;
    }
    const at = (u) => [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])];
    const [p, q] = [at(from), at(to)];
    const polygon = object.footprint;
    return insidePolygon(p, polygon) || insidePolygon(q, polygon) || polygon.some((corner, i) => segmentsMeet(p, q, corner, polygon[(i + 1) % polygon.length]));
  }

  const MAX_OPENING_KEYFRAMES = 64;

  function openingEnabled(scene) {
    return scene.rir_algorithm === "v2" && scene.render_settings?.occlusion !== "none";
  }

  function openingKeys(scene, objectId) {
    return (scene.opening_keyframes || []).filter(key => key.object_id === objectId);
  }

  function opennessAt(scene, objectId, time) {
    if (!openingEnabled(scene)) return 0;
    let previous = { time_s: 0, openness: 0 };
    for (const key of openingKeys(scene, objectId)) {
      if (time < key.time_s) {
        const share = clamp((time - previous.time_s) / (key.time_s - previous.time_s), 0, 1);
        return previous.openness + share * (key.openness - previous.openness);
      }
      previous = key;
    }
    return previous.openness;
  }

  function obstacleAt(scene, object, time) {
    const openness = opennessAt(scene, object.object_id, time);
    if (openness >= 1) return null;
    if (openness <= 0) return object;
    return { ...object, z_min: object.z_min + (object.z_max - object.z_min) * openness };
  }

  function withOpeningKeyframe(scene, objectId, time) {
    const all = scene.opening_keyframes || [];
    const at = clamp(Math.round(time * 1000) / 1000, 0, scene.duration_s);
    if (!openingEnabled(scene) || all.length >= MAX_OPENING_KEYFRAMES ||
        !scene.room.objects.some(object => object.object_id === objectId) ||
        openingKeys(scene, objectId).some(key => key.time_s === at)) return scene;
    const next = structuredClone(scene);
    const keys = next.opening_keyframes ||= [];
    const successor = keys.findIndex(key => key.object_id === objectId && key.time_s > at);
    keys.splice(successor < 0 ? keys.length : successor, 0,
      { object_id: objectId, time_s: at, openness: opennessAt(scene, objectId, at) });
    return next;
  }

  function openingIssues(scene) {
    const keys = scene.opening_keyframes || [];
    if (!keys.length) return [];
    const issues = [];
    if (!openingEnabled(scene)) issues.push({ opening: true, kind: "renderer" });
    if (keys.length > MAX_OPENING_KEYFRAMES) issues.push({ opening: true, kind: "count" });
    const previous = new Map();
    for (const key of keys) {
      const index = previous.has(key.object_id) ? previous.get(key.object_id).index + 1 : 0;
      const add = kind => issues.push({ opening: true, kind, objectId: key.object_id, key: index });
      if (!scene.room.objects.some(object => object.object_id === key.object_id)) add("object");
      if (!Number.isFinite(key.time_s) || key.time_s < 0 || key.time_s > scene.duration_s) add("range");
      if (previous.has(key.object_id) && key.time_s <= previous.get(key.object_id).time) add("order");
      if (!Number.isFinite(key.openness) || key.openness < 0 || key.openness > 1) add("openness");
      previous.set(key.object_id, { time: key.time_s, index });
    }
    return issues;
  }

  /* Whether an obstacle stands between a point and the microphone. */
  function sightBlocked(scene, point, time = 0) {
    const mic = receiverPose(scene, time).position_m;
    return scene.room.objects.some(object => {
      const effective = obstacleAt(scene, object, time);
      return effective && segmentHitsObject(point, mic, effective);
    });
  }

  /* An obstacle's floor rectangle as [x, y, width, depth]. */
  function objectBounds(object) {
    const xs = object.footprint.map((point) => point[0]);
    const ys = object.footprint.map((point) => point[1]);
    const x = Math.min(...xs);
    const y = Math.min(...ys);
    return [x, y, Math.max(...xs) - x, Math.max(...ys) - y];
  }

  /* Move or resize obstacle `index` to `bounds`, kept inside the room and at
   * least 5 cm on a side; the footprint keeps its shape. */
  function withObjectBounds(scene, index, bounds) {
    const next = structuredClone(scene);
    const object = next.room.objects[index];
    const dims = next.room.dimensions_m;
    const old = objectBounds(object);
    const width = clamp(bounds[2], 0.05, dims[0]);
    const depth = clamp(bounds[3], 0.05, dims[1]);
    const x = clamp(bounds[0], 0, dims[0] - width);
    const y = clamp(bounds[1], 0, dims[1] - depth);
    const place = (value) => Math.round(value * 1000) / 1000;
    object.footprint = object.footprint.map(([px, py]) => [place(x + ((px - old[0]) * width) / old[2]), place(y + ((py - old[1]) * depth) / old[3])]);
    return next;
  }

  /* Add a 1.8 m high screen halfway between the microphone and `point`,
   * broadside to the line between them, so it blocks the direct sound.
   * Returns { scene, index }, or null at the obstacle limit. */
  function addObstacle(scene, point, limit) {
    if (scene.room.objects.length >= limit) return null;
    const next = structuredClone(scene);
    const { objects, materials, dimensions_m: dims } = next.room;
    const mic = micPosition(next);
    let n = 1;
    while (objects.some((object) => object.object_id === `obstacle-${n}`)) n += 1;
    const along = Math.abs(point[0] - mic[0]) >= Math.abs(point[1] - mic[1]);
    const [width, depth] = along ? [0.1, 0.8] : [0.8, 0.1];
    const place = (value) => Math.round(value * 100) / 100;
    const screen = { object_id: `obstacle-${n}`, family: "partition", z_min: 0, z_max: Math.min(1.8, dims[2]),
      material_id: Object.keys(materials)[0], absorption: 0.3, scattering: 0.1, transmission: 0 };
    const at = (share, aside = 0) => {
      const x = clamp(mic[0] + share * (point[0] - mic[0]) + (along ? 0 : aside) - width / 2, 0, dims[0] - width);
      const y = clamp(mic[1] + share * (point[1] - mic[1]) + (along ? aside : 0) - depth / 2, 0, dims[1] - depth);
      const [x0, y0, x1, y1] = [place(x), place(y), place(x + width), place(y + depth)];
      return { ...screen, footprint: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] };
    };
    // Halfway if nothing is in the way there, else the nearest spot along the
    // line that no source stands in or walks through and no obstacle occupies,
    // else beside the line, where it is at least free to be dragged from.
    const apart = (a, b) => {
      const [ax, ay, aw, ad] = objectBounds(a);
      const [bx, by, bw, bd] = objectBounds(b);
      return ax >= bx + bw || bx >= ax + aw || ay >= by + bd || by >= ay + ad;
    };
    const clear = (object) => !insideObject(mic, object) && objects.every((other) => apart(object, other)) && next.sources.every((source) => source.keyframes.every((key, k) =>
      !insideObject(key.position_m, object) && (k === 0 || !segmentHitsObject(source.keyframes[k - 1].position_m, key.position_m, object))));
    const spots = [...[0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.1, 0.9].map((share) => at(share)), ...[1, -1, 2, -2, 3, -3].map((step) => at(0.5, step * 0.6))];
    objects.push(spots.find(clear) || spots[0]);
    return { scene: next, index: objects.length - 1 };
  }

  /* Where a label of width × height goes beside the point (x, y) on the plan:
   * the corner, counted from `prefer` so a label keeps its side while it can,
   * that stays inside `bounds` and overlaps the `taken` boxes least.  Boxes
   * are [left, top, right, bottom]; the chosen one joins `taken`. */
  function placeLabel(taken, bounds, x, y, width, height, prefer = 0, gap = 10, { omitIfCrowded = false, centered = false } = {}) {
    let best = null;
    const corners = centered ? [0, 2] : [0, 1, 2, 3].map((i) => (prefer + i) % 4);
    for (const corner of corners) {
      const left = centered ? x - width / 2 : (corner % 2 ? x - gap - width : x + gap);
      const top = corner < 2 ? y - gap - height : y + gap;
      const box = [left, top, left + width, top + height];
      const outside = Math.max(0, bounds[0] - box[0]) + Math.max(0, box[2] - bounds[2]) + Math.max(0, bounds[1] - box[1]) + Math.max(0, box[3] - bounds[3]);
      const overlap = taken.reduce((sum, other) => sum
        + Math.max(0, Math.min(box[2], other[2]) - Math.max(box[0], other[0])) * Math.max(0, Math.min(box[3], other[3]) - Math.max(box[1], other[1])), 0);
      const cost = overlap + outside * height;
      if (!best || cost < best.cost - 1e-9) best = { corner, box, cost };
      if (cost === 0) break;
    }
    if (omitIfCrowded && best.cost > 0) return null;
    taken.push(best.box);
    return { corner: best.corner, left: best.box[0], top: best.box[1] };
  }

  // A return to the same floor position shares a handle. Draw the selected
  // handle last, with the selected frame number isolated when a spot is shared.
  function planKeyframes(keys, selectedKey) {
    const spots = new Map();
    keys.forEach((key, index) => {
      const spot = key.position_m.slice(0, 2).map((value) => value.toFixed(2)).join(",");
      if (!spots.has(spot)) spots.set(spot, []);
      spots.get(spot).push(index);
    });
    const handles = [...spots.values()].map((members) => {
      const selected = members.includes(selectedKey);
      const index = selected ? selectedKey : members[0];
      const label = members.map((member) => member + 1).join(",");
      return { members, selected, index, label, face: selected ? String(index + 1) : label };
    });
    return handles.sort((a, b) => Number(a.selected) - Number(b.selected));
  }

  /* Problems the editor can see without the server, as { source, key, kind }
   * so the table and plan can mark the exact keyframe (a "speed" issue marks
   * the segment that ends there).  The server's validation stays
   * authoritative; these only point at where to look.  Kinds: outside, mic,
   * obstacle, start, order, range, speed, crosses. */
  function keyframeIssues(scene, limits) {
    const issues = [];
    const dims = scene.room.dimensions_m;
    const mic = micPosition(scene);
    scene.sources.forEach((source, s) => {
      const keys = source.keyframes;
      if (trajectoryFactor(source) === undefined) issues.push({ source: s, key: 0, kind: "trajectory" });
      keys.forEach((key, k) => {
        const add = (kind, extra = {}) => issues.push({ source: s, key: k, kind, ...extra });
        const p = key.position_m;
        if (p.some((v, i) => v <= 0 || v >= dims[i])) add("outside");
        else if (!(scene.rir_algorithm === "v2" && scene.receiver_keyframes?.length) && distance(p, mic) < limits.min_mic_distance_m - 1e-9) add("mic");
        else if (scene.room.objects.some((object) => insideObject(p, object))) add("obstacle");
        if (k === 0 && key.time_s !== 0) add("start");
        if (key.time_s < 0 || key.time_s > scene.duration_s) add("range");
        if (k === 0) return;
        const previous = keys[k - 1];
        const dt = key.time_s - previous.time_s;
        const moved = distance(p, previous.position_m);
        if (dt <= 0) add("order");
        else if (trajectoryFactor(source) * moved / dt > limits.speed_m_s + 1e-9) add("speed", { speed: trajectoryFactor(source) * moved / dt });
        if (moved > 1e-10 && scene.room.objects.some((object) => segmentHitsObject(previous.position_m, p, object))) add("crosses");
      });
    });
    return issues;
  }

  /* Speed of the segment that ends at keyframe k, in m/s (null for the first). */
  function segmentSpeed(source, k) {
    if (k === 0) return null;
    const a = source.keyframes[k - 1];
    const b = source.keyframes[k];
    const dt = b.time_s - a.time_s;
    return dt > 0 ? trajectoryFactor(source) * distance(a.position_m, b.position_m) / dt : Infinity;
  }

  /* Change the duration; keyframe times keep their share of the scene and
   * start times stay inside it. */
  function withDuration(scene, seconds) {
    const next = structuredClone(scene);
    const scale = seconds / scene.duration_s;
    next.duration_s = seconds;
    for (const key of next.receiver_keyframes || []) key.time_s = Math.round(key.time_s * scale * 1000) / 1000;
    for (const key of next.opening_keyframes || []) {
      key.time_s = key.time_s === scene.duration_s ? seconds : key.time_s * scale;
    }
    for (const source of next.sources) {
      for (const key of source.keyframes) key.time_s = Math.round(key.time_s * scale * 1000) / 1000;
      source.start_s = Math.min(source.start_s, Math.max(0, seconds - 0.1));
    }
    return next;
  }

  /* Change one room dimension; the shoebox surfaces follow. */
  function withRoomSize(scene, axis, metres) {
    const next = structuredClone(scene);
    const old = next.room.dimensions_m[axis];
    next.room.dimensions_m[axis] = metres;
    for (const surface of next.room.surfaces) {
      for (const vertex of surface.vertices_m) vertex[axis] = (vertex[axis] / old) * metres;
    }
    return next;
  }

  /* Insert a keyframe on the current path. Eased segments stop at the new key. */
  function withKeyframe(scene, s, time) {
    const next = structuredClone(scene);
    const source = next.sources[s];
    const keys = source.keyframes;
    const at = clamp(Math.round(time * 100) / 100, 0, next.duration_s);
    if (keys.some((key) => Math.abs(key.time_s - at) < 0.005)) return { scene: next, index: keys.findIndex((key) => Math.abs(key.time_s - at) < 0.005) };
    const state = pose(source, at);
    const key = { time_s: at, position_m: state.position_m.map((v) => Math.round(v * 1000) / 1000), yaw_deg: Math.round(state.yaw_deg * 10) / 10, pitch_deg: Math.round(state.pitch_deg * 10) / 10 };
    const index = keys.findIndex((existing) => existing.time_s > at);
    if (index < 0) keys.push(key);
    else keys.splice(index, 0, key);
    return { scene: next, index: index < 0 ? keys.length - 1 : index };
  }

  /* Remove keyframe k; the first keyframe anchors time zero and stays. */
  function withoutKeyframe(scene, s, k) {
    const next = structuredClone(scene);
    const keys = next.sources[s].keyframes;
    if (k > 0 && keys.length > 1) keys.splice(k, 1);
    return next;
  }

  const SPEECH_SAMPLES = ["speaker-a", "speaker-b", "speaker-c", "speaker-d", "speaker-e", "speaker-f", "speaker-g", "speaker-h"];
  const NOISE_SAMPLES = ["fan", "keyboard", "rain", "traffic", "cafe-dishes", "phone-ring", "footsteps", "hum", "babble", "clatter", "pink", "rumble"];
  const DIRECTIVITY = { target: "speech_human", interferer: "speech_human", noise: "omnidirectional" };

  /* Add a talker or a noise source, standing still 1.5 m from the
   * microphone at the first free bearing (inside the walls, outside
   * obstacles, at least 0.5 m on the floor from every other source's path),
   * facing the microphone.  A talker is the target when the scene has none.  Returns
   * { scene, index, sample } with a suggested sample for its audio, or null
   * at the source limit. */
  function addSource(scene, kind, limits) {
    if (scene.sources.length >= limits.sources) return null;
    const next = structuredClone(scene);
    const prefix = kind === "noise" ? "noise" : "talker";
    const taken = new Set(next.sources.map((source) => source.source_id));
    let n = 1;
    while (taken.has(`${prefix}-${n}`)) n += 1;
    const id = `${prefix}-${n}`;
    const role = kind === "noise" ? "noise" : next.sources.some((source) => source.role === "target") ? "interferer" : "target";
    const height = kind === "noise" ? 0.8 : 1.5;
    const position = freeSpot(next, height);
    const mic = micPosition(next);
    const yaw = kind === "noise" ? 0 : Math.round((Math.atan2(mic[1] - position[1], mic[0] - position[0]) * 180) / Math.PI);
    const same = next.sources.filter((source) => (kind === "noise") === (source.role === "noise")).length;
    const pool = kind === "noise" ? NOISE_SAMPLES : SPEECH_SAMPLES;
    next.sources.push({
      source_id: id,
      asset_id: id,
      keyframes: [{ time_s: 0, position_m: position, yaw_deg: yaw, pitch_deg: 0 }],
      role,
      gain_db: role === "target" ? 0 : role === "interferer" ? -6 : -12,
      start_s: 0,
      repeat: true,
    });
    const template = next.room.sources[0];
    next.room.sources.push({
      ...structuredClone(template),
      transducer_id: id,
      pose: { ...structuredClone(template.pose), position_m: [...position], orientation_ypr_deg: [yaw, 0, 0] },
      directivity_id: DIRECTIVITY[role],
    });
    return { scene: next, index: next.sources.length - 1, sample: pool[same % pool.length] };
  }

  function freeSpot(scene, height) {
    const mic = micPosition(scene);
    const dims = scene.room.dimensions_m;
    const paths = scene.sources.flatMap((source) => {
      const keys = source.keyframes.map((key) => key.position_m);
      return keys.length > 1 ? keys.slice(1).map((b, i) => [keys[i], b]) : [[keys[0], keys[0]]];
    });
    for (const radius of [1.5, 1.0, 2.0, 2.5, 0.6]) {
      for (let step = 0; step < 24; step++) {
        const angle = (step * Math.PI) / 12;
        const point = [mic[0] + radius * Math.cos(angle), mic[1] + radius * Math.sin(angle), height].map((v) => Math.round(v * 1000) / 1000);
        const inside = point[0] > 0.1 && point[1] > 0.1 && point[0] < dims[0] - 0.1 && point[1] < dims[1] - 0.1;
        if (!inside || scene.room.objects.some((object) => insideObject(point, object))) continue;
        if (paths.every(([a, b]) => floorDistanceToSegment(point, a, b) >= 0.5)) return point;
      }
    }
    return [dims[0] / 2, dims[1] / 2, height];
  }

  function floorDistanceToSegment(point, a, b) {
    const d = [b[0] - a[0], b[1] - a[1]];
    const length = d[0] ** 2 + d[1] ** 2;
    const u = length ? Math.max(0, Math.min(1, ((point[0] - a[0]) * d[0] + (point[1] - a[1]) * d[1]) / length)) : 0;
    return Math.hypot(point[0] - a[0] - u * d[0], point[1] - a[1] - u * d[1]);
  }

  /* Remove source `index` and its transducer; a scene keeps one source. */
  function removeSource(scene, index) {
    if (scene.sources.length <= 1) return scene;
    const next = structuredClone(scene);
    const [removed] = next.sources.splice(index, 1);
    next.room.sources = next.room.sources.filter((t) => t.transducer_id !== removed.source_id);
    return next;
  }

  /* Change a source's role; talkers radiate like a person, noise evenly. */
  function withRole(scene, index, role) {
    const next = structuredClone(scene);
    const source = next.sources[index];
    source.role = role;
    const transducer = next.room.sources.find((t) => t.transducer_id === source.source_id);
    if (transducer) transducer.directivity_id = DIRECTIVITY[role];
    return next;
  }

  function isStill(source) {
    return source.keyframes.length === 1;
  }

  /* Still keeps only the first keyframe; moving again adds a keyframe at the
   * end of the scene on the same spot, ready to be dragged. */
  function withStill(scene, index, still) {
    const next = structuredClone(scene);
    const source = next.sources[index];
    if (still) source.keyframes = source.keyframes.slice(0, 1);
    else if (source.keyframes.length === 1) source.keyframes.push({ ...structuredClone(source.keyframes[0]), time_s: next.duration_s });
    return next;
  }

  /* The reference a model is scored against unless the user picks one. */
  function activeFailures(intervals, track, time) {
    return intervals.filter(event => event.track === track && event.start_s <= time && time < event.end_s);
  }

  function defaultPolicy(task, scene, defaults) {
    if (defaults && defaults[task]) return defaults[task];
    return scene.sources.some((source) => source.role === "target") ? "target" : "speech";
  }

  /* 0..1 position of a source among the sources sharing its role. */
  function roleShade(scene, index) {
    const role = scene.sources[index].role;
    const peers = scene.sources.map((source, i) => (source.role === role ? i : -1)).filter((i) => i >= 0);
    return peers.length > 1 ? peers.indexOf(index) / (peers.length - 1) : 0;
  }

  /* A role colour lightened by `shade` (0 keeps it), up to 45 % toward white. */
  function shadeColor(hex, shade) {
    const mix = 0.45 * shade;
    const channels = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    return `#${channels.map((c) => Math.round(c + (255 - c) * mix).toString(16).padStart(2, "0")).join("")}`;
  }

  /* "−24, −12, 0" -> numbers.  `error` is null, or { kind, value } with kind
   * "empty", "number" (value: the entry that is not one) or "count". */
  function parseValues(text, maximum) {
    const parts = String(text).split(/[,\s]+/).map((part) => part.replace("\u2212", "-")).filter(Boolean);
    if (!parts.length) return { values: [], error: { kind: "empty" } };
    const values = [];
    for (const part of parts) {
      const value = Number(part);
      if (!Number.isFinite(value)) return { values: [], error: { kind: "number", value: part } };
      values.push(value);
    }
    return { values, error: values.length > maximum ? { kind: "count", value: maximum } : null };
  }

  /* Uniform plan scale: metres -> SVG units, y pointing up, with `pad` units
   * around the room.  Returns the transform and its inverse. */
  function planTransform(dims, width, height, pad) {
    const scale = Math.min((width - 2 * pad) / dims[0], (height - 2 * pad) / dims[1]);
    const left = (width - dims[0] * scale) / 2;
    const top = (height - dims[1] * scale) / 2;
    return {
      scale,
      x: (metres) => left + metres * scale,
      y: (metres) => top + (dims[1] - metres) * scale,
      toMetres: (x, y) => [(x - left) / scale, dims[1] - (y - top) / scale],
      box: { left, top, width: dims[0] * scale, height: dims[1] * scale },
    };
  }

  /* Position of a cell in the sweep grid: axis 0 runs across, axis 1 down. */
  function cellPosition(index, axes) {
    const rows = axes[1].values.length;
    return { column: Math.floor(index / rows), row: index % rows };
  }

  /* 0..1 position of `value` inside the finite values of a map, for shading;
   * a map with one distinct value sits in the middle. */
  function shade(value, values) {
    const finite = values.filter(Number.isFinite);
    if (!Number.isFinite(value) || !finite.length) return null;
    const low = Math.min(...finite);
    const high = Math.max(...finite);
    return high > low ? (value - low) / (high - low) : 0.5;
  }

  /* -1..1 position of `value` against the largest magnitude in a map, for
   * shading a change either side of zero. */
  function signedShade(value, values) {
    const reach = Math.max(0, ...values.filter(Number.isFinite).map(Math.abs));
    if (!Number.isFinite(value)) return null;
    return reach > 0 ? value / reach : 0;
  }

  /* Merge a re-run of some cells into the map they came from. */
  function mergeCells(previous, update) {
    if (!previous || !update.request?.cell_indices) return update;
    if (JSON.stringify(previous.axes) !== JSON.stringify(update.axes)) return update;
    const replaced = new Map(update.cells.map((cell) => [cell.index, cell]));
    return { ...previous, cells: previous.cells.map((cell) => replaced.get(cell.index) || cell) };
  }

  // Apply absolute deltas from the start of a gesture, avoiding accumulated rounding.
  function dragPose(scene, track, frame, start, delta, dx, dy, mode, snap) {
    const key = track < 0 ? receiverKeys(scene)[frame] : scene.sources[track].keyframes[frame];
    const step = snap ? 10 : 100;
    const position = start.position_m.map((value, axis) => {
      if (mode === "yaw" || (mode === "height") !== (axis === 2)) return value;
      const next = value + (axis === 2 ? dy / 100 : delta[axis]);
      return Math.max(0.05, Math.min(scene.room.dimensions_m[axis] - 0.05, Math.round(next * step) / step));
    });
    key.position_m.splice(0, 3, ...position);
    const degrees = snap ? 15 : 1;
    const yaw = mode === "yaw" ? angleDelta(0, Math.round((start.yaw_deg + dx) / degrees) * degrees) : start.yaw_deg;
    if (track < 0 && !frame) {
      const pose = scene.room.receivers[0].pose;
      if (mode === "yaw" || pose.orientation_ypr_deg) (pose.orientation_ypr_deg ??= [0, 0, 0])[0] = yaw;
    } else key.yaw_deg = yaw;
  }

  function retimeKey(scene, track, index, seconds, snap = false) {
    const keys = track === -1 ? receiverKeys(scene) : scene.sources[track]?.keyframes;
    if (!keys?.[index] || index < 1 || !Number.isFinite(seconds)) return scene;
    const min = Math.floor(keys[index - 1].time_s * 1000) + 1;
    const max = keys[index + 1] ? Math.ceil(keys[index + 1].time_s * 1000) - 1 : Math.floor(scene.duration_s * 1000);
    if (min > max) return scene;
    const units = snap ? 10 : 1000;
    const time = clamp(Math.round(seconds * units) * (1000 / units), min, max) / 1000;
    if (time === keys[index].time_s) return scene;
    const next = structuredClone(scene);
    const key = track === -1 ? next.receiver_keyframes[index - 1] : next.sources[track].keyframes[index];
    key.time_s = time;
    return next;
  }

  // Keep credentials, playback objects and pending jobs outside the edit history.
  function editHistory(limit = 50) {
    const entries = [];
    let index = -1;
    const snapshot = ({ scene, assets, uploads, selected, preset, receiverSelection = null, pick = null, obstacleIndex = 0 }) =>
      structuredClone({ scene, assets, uploads, selected, preset, receiverSelection, pick, obstacleIndex });
    return {
      get canUndo() { return index > 0; },
      get canRedo() { return index + 1 < entries.length; },
      record(state, replaceCurrent = false) {
        const item = snapshot(state);
        if (index >= 0 && replaceCurrent) {
          entries[index] = item;
          return;
        }
        if (index >= 0 && JSON.stringify(entries[index]) === JSON.stringify(item)) return;
        entries.splice(index + 1);
        entries.push(item);
        if (entries.length > limit + 1) entries.shift();
        index = entries.length - 1;
      },
      move(direction) {
        if (direction !== 1 && direction !== -1 || !entries[index + direction]) return null;
        index += direction;
        return structuredClone(entries[index]);
      },
    };
  }

  function duplicateSource(state, limits) {
    const { scene, assets, uploads, selected } = state;
    if (scene.sources.length >= limits.sources) return null;
    const source = scene.sources[selected.source];
    const tr = scene.room.sources.find((item) => item.transducer_id === source.source_id);
    const taken = new Set([...scene.sources.flatMap((item) => [item.source_id, item.asset_id]), ...Object.keys(assets)]);
    let n = 1;
    while (taken.has("copy-" + n)) n++;
    const id = "copy-" + n;
    const next = structuredClone(scene);
    next.sources.push({ ...structuredClone(source), source_id: id, asset_id: id });
    next.room.sources.push({ ...structuredClone(tr), transducer_id: id });
    const asset = assets[source.asset_id] || { sample: source.asset_id };
    return {
      scene: next, receiverSelection: null, pick: null, selected: { source: next.sources.length - 1, key: selected.key },
      assets: { ...assets, [id]: structuredClone(asset) },
      uploads: uploads[source.asset_id] ? { ...uploads, [id]: uploads[source.asset_id] } : uploads,
    };
  }

  return {
    activeFailures,
    retimeKey,
    editHistory,
    duplicateSource,
    volumeAt,
    volumeRipples,
    angleDelta,
    dragPose,
    previewParams,
    renderIdentity,
    referenceTracks,
    spatialMonitorTracks,
    comparisonSettings,
    cellPosition,
    distance,
    addObstacle,
    addSource,
    defaultPolicy,
    insideObject,
    isStill,
    isTalker,
    keyframeIssues,
    placeLabel,
    planKeyframes,
    mergeCells,
    micPosition,
    receiverKeys,
    receiverPose,
    receiverIssues,
    withReceiverKeyframe,
    nearWeight,
    objectBounds,
    obstacleAt,
    openingEnabled,
    openingIssues,
    openingKeys,
    opennessAt,
    withOpeningKeyframe,
    MAX_OPENING_KEYFRAMES,
    parseValues,
    planTransform,
    pose,
    removeSource,
    roleShade,
    segmentHitsObject,
    segmentSpeed,
    shade,
    shadeColor,
    sightBlocked,
    signedShade,
    sourceRole,
    sourceState,
    withDuration,
    withKeyframe,
    withObjectBounds,
    withRole,
    withRoomSize,
    withStill,
    withoutKeyframe,
  };
});
