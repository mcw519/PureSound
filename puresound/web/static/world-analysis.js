/* Acoustic World snapshot and grid views share the scene playback clock. */
(function (root) {
  "use strict";

  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
  const fixed = (value, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : "—";
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const frequencies = [63, 100, 125, 160, 200, 250, 500, 1000, 2000, 4000];
  const pathTypes = {
    direct: "Direct", specular_reflection: "Specular reflection",
    diffraction: "Diffraction", scattering: "Scattering", transmission: "Transmission",
  };
  const layers = {
    levels_db: ["Relative level", "dB"],
    snr_db: ["Estimated SNR", "dB"],
    drr_db: ["Estimated DRR", "dB"],
    occlusion: ["Direct-ray obstruction", ""],
    mode: ["Mode amplitude", ""],
  };

  function timeAtPlayhead(time, duration) {
    return clamp(Math.round(time * 1000) / 1000, 0, duration);
  }

  // Also suppress obsolete responses from clients that do not honor abort.
  function latestRequest(request) {
    let pending = null;
    function cancel() {
      pending?.abort();
      pending = null;
    }
    async function load(body, handlers) {
      cancel();
      const signalOwner = new AbortController();
      pending = signalOwner;
      let result;
      try {
        result = await request(body, signalOwner.signal);
      } catch (error) {
        if (pending === signalOwner) {
          pending = null;
          handlers.fail(error);
        }
        return;
      }
      if (pending === signalOwner) {
        pending = null;
        handlers.done(result);
      }
    }
    return { load, cancel };
  }

  function followsClock(previous, next, panelOpen) {
    return Boolean(panelOpen && previous?.open && previous.playing && next.playing &&
      previous.active && next.active && !previous.editing && !next.editing &&
      previous.scene === next.scene && previous.revision === next.revision &&
      previous.sourceId === next.sourceId && next.time >= previous.time &&
      next.time - previous.time <= 0.5);
  }

  function rowBounds(centers, span) {
    return [0, ...centers.slice(1).map((value, index) => (value + centers[index]) / 2), span];
  }

  function numericRange(matrix, layer) {
    if (layer === "mode" || layer === "occlusion") return [0, 1];
    const values = matrix.flat().filter(Number.isFinite);
    return values.length ? [Math.min(...values), Math.max(...values)] : [null, null];
  }

  function roomFrame(dims) {
    const [width, depth] = dims;
    const x = (value) => value + width * 0.04;
    const y = (value) => depth * 1.06 - value;
    return { x, y, viewBox: `0 0 ${width * 1.08} ${depth * 1.12}`, max: Math.min(width, depth) };
  }

  function pointsAt(points, frame) {
    return points.filter((point) => [point?.[0], point?.[1]].every(Number.isFinite))
      .map(([x, y]) => `${frame.x(x)},${frame.y(y)}`).join(" ");
  }

  function patternPoints(gains, [x, y], radius, frame) {
    return pointsAt(gains.map((gain, index) => {
      const angle = index * Math.PI * 2 / gains.length;
      return [x + radius * gain * Math.cos(angle), y + radius * gain * Math.sin(angle)];
    }), frame);
  }

  function plotPathRoom(data, scene, selected, t) {
    const frame = roomFrame(scene.room.dimensions_m);
    const [width, depth, height] = scene.room.dimensions_m;
    const points = (position) => `cx="${frame.x(position[0])}" cy="${frame.y(position[1])}"`;
    const polar = (values, position, name) => `<polygon class="analysis-pattern ${name}" points="${patternPoints(values, position, frame.max * .13, frame)}"></polygon>`;
    const obstacles = scene.room.objects.map(object => `<polygon class="analysis-obstacle" points="${pointsAt(object.footprint, frame)}"></polygon>`).join("");
    const trace = (event, highlighted) => {
      const order = event.path_type === "specular_reflection" ? event.surface_ids.length : 0;
      const style = event.path_type === "direct" ? " is-direct" : order > 1 ? " is-higher-order" : "";
      return `<polyline class="analysis-route${style}${highlighted ? " is-selected" : ""}" points="${pointsAt(event.points_m, frame)}"></polyline>`;
    };
    const id = selected?.event_id;
    return `<figure class="world-analysis-room">
      <svg role="img" aria-label="${esc(t("Propagation paths and horizontal directivity"))}" viewBox="${frame.viewBox}">
        <rect class="analysis-boundary" x="${frame.x(0)}" y="${frame.y(depth)}" width="${width}" height="${depth}"></rect>
        ${obstacles}
        ${data.paths.filter(event => event.event_id !== id).map(event => trace(event, false)).join("")}
        ${selected ? trace(selected, true) : ""}
        ${polar(data.source_pattern, data.source_m, "source")}
        ${polar(data.receiver_pattern, data.receiver_m, "receiver")}
        <circle class="analysis-source" ${points(data.source_m)} r="${frame.max * .027}"></circle>
        <circle class="analysis-receiver" ${points(data.receiver_m)} r="${frame.max * .027}"></circle>
      </svg>
      <figcaption>
        <span class="analysis-source-key">${esc(t("Source directivity"))}</span>
        <span class="analysis-receiver-key">${esc(t("Microphone directivity"))}</span>
        <span>${width} × ${depth} × ${height} m</span>
      </figcaption>
    </figure>`;
  }

  function curveSvg(times, series, name, unit, t, tip = "") {
    const end = times.at(-1);
    const values = series.filter(Number.isFinite);
    if (!values.length || !Number.isFinite(end) || end <= 0) {
      return `<p class="field-hint">${esc(t("No response available"))}</p>`;
    }
    const [low, high] = unit === "dB" ? [Math.min(-10, ...values), Math.max(0, ...values)] :
      [-Math.max(1e-8, ...values.map(Math.abs)), Math.max(1e-8, ...values.map(Math.abs))];
    const x = time => 54 + 298 * time / end;
    const y = value => 12 + 104 * (high - value) / (high - low);
    const yTicks = [0, 1, 2, 3, 4].map(index => high - (high - low) * index / 4);
    const xTicks = [0, 1, 2, 3, 4].map(index => end * index / 4);
    const amplitude = Math.max(Math.abs(low), Math.abs(high));
    const yLabel = value => unit === "dB" ? fixed(value, 0) : amplitude < .01 ?
      (Math.abs(value) < 1e-12 ? "0" : value.toExponential(1)) : fixed(value, 2);
    let penUp = true;
    const trace = series.map((value, index) => {
      if (!Number.isFinite(value) || !Number.isFinite(times[index])) {
        penUp = true;
        return "";
      }
      const point = `${penUp ? "M" : "L"}${fixed(x(times[index]), 2)} ${fixed(y(value), 2)}`;
      penUp = false;
      return point;
    }).join("");
    return `<figure class="world-analysis-curve">
      <figcaption>${esc(name)} · <span class="help-tip-glue">${unit}${tip}</span></figcaption>
      <svg role="img" aria-label="${esc(`${name} · ${unit}`)}" viewBox="0 0 376 140">
        ${yTicks.map(value => `<line class="analysis-grid-line" x1="54" x2="352" y1="${y(value)}" y2="${y(value)}"></line>
          <text x="48" y="${y(value) + 3.5}" text-anchor="end">${yLabel(value)}</text>`).join("")}
        ${xTicks.map((value, index) => `<line class="analysis-grid-line" x1="${x(value)}" x2="${x(value)}" y1="12" y2="116"></line>
          <text x="${x(value)}" y="132" text-anchor="middle">${index === 0 ? "0" : fixed(value, end < .1 ? 3 : 2)}${index === 4 ? " s" : ""}</text>`).join("")}
        <path class="analysis-axis" d="M54 12V116H352"></path>
        <path class="analysis-curve-line" d="${trace}"></path>
      </svg>
    </figure>`;
  }

  function heatmap(data, scene, layer, selected, t) {
    const matrix = data[layer];
    const [label, unit] = layers[layer];
    const [width, depth] = scene.room.dimensions_m;
    const frame = roomFrame([width, depth]);
    const xs = rowBounds(data.x_m, width);
    const ys = rowBounds(data.y_m, depth);
    const [low, high] = numericRange(matrix, layer);
    function text(value) {
      if (!Number.isFinite(value)) return t("Unavailable grid value");
      if (layer === "occlusion") return value ? t("Obstructed") : t("Clear");
      return `${fixed(value, layer === "mode" ? 2 : 1)}${unit ? ` ${unit}` : ""}`;
    }
    const cellLabel = (i, j) => `X ${fixed(data.x_m[i])} m · Y ${fixed(data.y_m[j])} m · ${text(matrix[j][i])}`;
    const cells = matrix.flatMap((row, j) => row.map((value, i) => {
      const shade = Number.isFinite(value) ? low === high ? 0.55 : clamp((value - low) / (high - low), 0, 1) : null;
      const pressed = selected?.[0] === i && selected?.[1] === j;
      const first = (selected?.[0] ?? 0) === i && (selected?.[1] ?? matrix.length - 1) === j;
      return `<rect x="${frame.x(xs[i])}" y="${frame.y(ys[j + 1])}" width="${xs[i + 1] - xs[i]}" height="${ys[j + 1] - ys[j]}"
        class="analysis-map-cell${shade === null ? " is-missing" : ""}"${shade === null ? "" : ` style="--map-shade:${10 + 82 * shade}%"`}
        data-map-cell="${i},${j}" role="button" tabindex="${first ? 0 : -1}" aria-pressed="${pressed}" aria-label="${esc(cellLabel(i, j))}">
        <title>${esc(cellLabel(i, j))}</title>
      </rect>`;
    })).join("");
    const table = `<details class="world-analysis-table"><summary>${esc(t("Grid values"))}</summary><div class="world-analysis-scroll"><table aria-label="${esc(t(label))}">
      <thead><tr><th scope="col">Y / X (m)</th>${data.x_m.map(value => `<th scope="col">${fixed(value)}</th>`).join("")}</tr></thead>
      <tbody>${matrix.map((row, index) => `<tr><th scope="row">${fixed(data.y_m[index])}</th>${row.map(value => `<td>${Number.isFinite(value) ? esc(text(value)) : "—"}</td>`).join("")}</tr>`).join("")}</tbody>
    </table></div></details>`;
    const ticks = layer === "occlusion" ? [low, high] : low === high ? [low] : [low, (low + high) / 2, high];
    const scale = Number.isFinite(low) ? `<div class="analysis-map-scale${low === high ? " is-uniform" : ""}${layer === "occlusion" ? " is-binary" : ""}">
      <i aria-hidden="true"></i><div>${ticks.map(value => `<span>${esc(text(value))}</span>`).join("")}</div>
    </div>` : "";
    const modeInfo = layer === "mode" ? `<p class="field-hint">${esc(Number.isFinite(data.mode_hz) ? t("Nearest mode · {frequency} Hz", { frequency: fixed(data.mode_hz, 1) }) : t("No modeled mode below 250 Hz"))}</p>` : "";
    return `<figure class="world-analysis-room world-analysis-grid">
      <svg role="group" aria-label="${esc(t(label))}" viewBox="${frame.viewBox}">
        <defs><pattern id="world-analysis-map-unavailable" patternUnits="userSpaceOnUse" width="${frame.max / 32}" height="${frame.max / 32}">
          <path class="analysis-map-hatch" d="M0 0L${frame.max / 32} ${frame.max / 32}"></path>
        </pattern></defs>
        ${cells}
      </svg>
      <figcaption>X · Y (m) · Z = ${fixed(data.z_m)} m</figcaption>
    </figure>${scale}
    <div class="analysis-map-unavailable"><i aria-hidden="true"></i>${esc(t("Unavailable grid value"))}</div>
    <p class="analysis-map-value" data-analysis-map-value role="status">${esc(selected ? cellLabel(...selected) : t("Select a cell to inspect its position and value."))}</p>
    ${modeInfo}${table}`;
  }

  function safeAudioUrl(path) {
    return typeof path === "string" && /^\/api\/runs\/[a-z0-9_-]+\/path$/i.test(path) ? path : null;
  }

  function create(panel, dependencies) {
    const { api, t, scene, assets, pauseScene } = dependencies;
    const $ = (selector) => panel.querySelector(selector);
    const view = $("#world-analysis-view");
    const frequency = $("#world-analysis-frequency");
    const button = $("#world-analysis-update");
    const context = $("#world-analysis-context");
    const status = $("#world-analysis-status");
    const content = $("#world-analysis-content");
    const audio = $("#world-analysis-audio");
    const request = (body, signal) => api("/api/world/analysis", { method: "POST", body: JSON.stringify(body), signal });
    const analysisRequest = latestRequest(request);
    // Help tips for this panel, in words that need no acoustics.
    const HELP = {
      layer: () => t("Relative level: how loud the selected source would be with the microphone at each spot. Estimated SNR: how much louder it would be there than the other sources playing at that moment. Estimated DRR: how strong its direct sound is next to its echoes and reverberation; higher sounds closer and clearer. Direct-ray obstruction: whether an obstacle blocks the straight line to it. Mode amplitude: how strongly the room's nearest low resonance rings there."),
      path: () => t("One route the sound takes from the source to the microphone: straight, around an obstacle or off the walls. Pick one to see it on the plan and hear it on its own; below it are its delay, its level and the surfaces it touches."),
      RT60: () => t("Reverberation time: how many seconds the sound takes to fade by 60 dB, read from this simulated response."),
      EDT: () => t("Early decay time: the same, judged from the first 10 dB of the fade, which matches how echoey a room sounds more closely."),
      C50: () => t("Clarity for speech: the sound arriving in the first 50 ms against everything later, in dB. Above 0 dB the early sound dominates and speech is easier to follow."),
      C80: () => t("The same split at 80 ms, the usual measure for music."),
      D50: () => t("Definition: the share of all the sound energy that arrives within the first 50 ms. Higher means clearer speech."),
      RIR: () => t("Impulse response: what the microphone would record if the source made a single sharp click. The first spike is the direct sound; the later ones are echoes."),
      ETC: () => t("Energy-time curve: the same response in dB, so that weak late echoes show."),
      EDC: () => t("Energy decay curve: how much sound is still to come at each moment. The steeper it falls, the shorter the reverberation."),
    };
    const helpTip = (key, name, text = HELP[key]()) => root.PureSoundHelpTip ? root.PureSoundHelpTip.tip(text, { name, key: `analysis-${key}` }) : "";
    const auditionRequest = latestRequest(request);

    let current;
    let result;
    let pendingKey;
    let failedKey;
    let message = "";
    let eventId;
    let layer = "levels_db";
    let mapSelection = null;
    let timer;

    function abortAnalysis() {
      clearTimeout(timer);
      timer = null;
      pendingKey = null;
      analysisRequest.cancel();
    }

    function clearAudio() {
      auditionRequest.cancel();
      audio.pause();
      if (audio.hasAttribute("src")) {
        audio.removeAttribute("src");
        audio.load();
      }
      audio.hidden = true;
    }

    function queryKey() {
      return JSON.stringify([current.revision, current.sourceId, current.time, frequency.value, view.value]);
    }

    function enabled() {
      return Boolean(current?.active && current.sourceId && current.scene.rir_algorithm === "v2");
    }

    function statusText() {
      if (message) return message;
      if (pendingKey) return t("Analyzing scene…");
      if (current?.playing && result) return t("Last analysis · {time} s · {frequency} Hz", {
        time: fixed(result.time, 3), frequency: result.frequency,
      });
      if (current?.editing) return t("Analysis updates after the edit.");
      if (result && result.key === queryKey()) return t("Analysis at {time} s · {frequency} Hz", {
        time: fixed(result.time, 3), frequency: result.frequency,
      });
      if (result) return t("Showing analysis at {time} s · {frequency} Hz. Update at the current playhead.", {
        time: fixed(result.time, 3), frequency: result.frequency,
      });
      return view.value === "map" ? t("Analyze at the playhead to calculate the grid.") : "";
    }

    function refreshStatus() {
      if (!panel.open || !enabled()) return;
      const label = result?.key === queryKey() && !current.playing ? current.sourceId :
        t("{source} · playhead {time} s", { source: current.sourceId, time: fixed(current.time, 2) });
      if (context.textContent !== label) context.textContent = label;
      const text = statusText();
      if (status.textContent !== text) status.textContent = text;
      button.disabled = Boolean(current.editing || pendingKey);
      content.querySelector("[data-analysis-listen]")?.toggleAttribute("disabled", result?.key !== queryKey() || current.playing || current.editing);
    }

    function draw() {
      if (!result) {
        content.innerHTML = "";
        refreshStatus();
        return;
      }
      const { data, scene: snapshotScene } = result;
      if (result.view === "map") {
        const choices = Object.entries(layers).map(([key, [label]]) => `<option value="${key}"${key === layer ? " selected" : ""}>${esc(t(label))}</option>`).join("");
        const basis = t("Every source counts as equally loud before its gain, and up to {order} reflections are included, plus the reverberant tail when it is on. The values are relative, not calibrated sound levels.", { order: data.method.max_order });
        content.innerHTML = `<div class="field world-analysis-layer"><div class="field-head"><label for="world-analysis-layer">${esc(t("Map layer"))}</label>${helpTip("layer", t("Map layer"), `${HELP.layer()}\n${basis}`)}</div><select id="world-analysis-layer" data-analysis-layer>${choices}</select></div>
          ${heatmap(data, snapshotScene, layer, mapSelection, t)}`;
      } else {
        drawSnapshot(data, snapshotScene);
      }
      refreshStatus();
    }

    function drawSnapshot(data, snapshotScene) {
      const path = data.paths.find(item => item.event_id === eventId) ?? data.paths[0];
      eventId = path?.event_id;
      const choices = data.paths.map(event => {
        const label = event.path_type === "specular_reflection" ?
          t("Reflection (order {order})", { order: event.surface_ids.length }) : t(pathTypes[event.path_type] ?? "Path");
        return `<option value="${esc(event.event_id)}"${event === path ? " selected" : ""}>${esc(label)} · ${fixed(event.delay_ms, 1)} ms</option>`;
      }).join("");
      const controls = path ? `<div class="world-analysis-path-controls">
        <div class="field"><div class="field-head"><label for="world-analysis-path">${esc(t("Propagation path"))}</label>${helpTip("path", t("Propagation path"))}</div><select id="world-analysis-path" data-analysis-path>${choices}</select></div>
        <button class="button button-secondary button-small" type="button" data-analysis-listen>${esc(t("Listen to path"))}</button>
      </div><p class="field-hint">${fixed(path.delay_ms, 2)} ms · ${fixed(path.level_db, 1)} dB${path.surface_ids.length ? ` · ${esc(path.surface_ids.join(" → "))}` : ""}</p>` :
        `<p class="field-hint">${esc(t("No path reaches the microphone at this instant."))}</p>`;
      const { metrics, curves } = data;
      const stats = [
        ["RT60", metrics.rt60_s, "s"], ["EDT", metrics.edt_s, "s"],
        ["C50", metrics.c50_db, "dB"], ["C80", metrics.c80_db, "dB"],
        ["D50", Number.isFinite(metrics.d50) ? metrics.d50 * 100 : null, "%"],
      ];
      content.innerHTML = `<div class="world-analysis-columns">
        <div>${controls}${plotPathRoom(data, snapshotScene, path, t)}
          <p class="field-hint">${esc(t("Seen from above. The outlines show which directions the source and the microphone favour at the chosen pitch; path levels are relative."))}</p>
        </div>
        <div class="world-analysis-response">
          <dl class="world-analysis-metrics">${stats.map(([name, value, unit]) => `<div><dt>${name}${helpTip(name, name)}</dt><dd>${fixed(value)}${Number.isFinite(value) ? ` <span>${unit}</span>` : ""}</dd></div>`).join("")}</dl>
          <p class="field-hint">${esc(t("Measured on the simulated response at the playhead; a dash means there was too little to estimate."))}</p>
          ${metrics.rt60_method ? `<p class="field-hint">${esc(t("RT60 method · {method}", { method: metrics.rt60_method }))}</p>` : ""}
          ${curveSvg(curves.time_s, curves.rir, "RIR", t("Relative pressure"), t, helpTip("RIR", "RIR"))}
          ${curveSvg(curves.time_s, curves.etc_db, "ETC", "dB", t, helpTip("ETC", "ETC"))}
          ${curveSvg(curves.time_s, curves.edc_db, "EDC", "dB", t, helpTip("EDC", "EDC"))}
        </div>
      </div>`;
    }

    function load() {
      if (!panel.open || !enabled() || (current.playing && view.value !== "snapshot") || current.editing) return;
      abortAnalysis();
      const key = queryKey();
      const selectedView = view.value;
      const selectedFrequency = Number(frequency.value);
      const sourceId = current.sourceId;
      const time = current.time;
      const snapshotScene = scene();
      pendingKey = key;
      failedKey = null;
      message = "";
      refreshStatus();
      analysisRequest.load({
        scene: snapshotScene, time_s: time, source_id: sourceId, assets: assets(),
        frequency_hz: selectedFrequency, view: selectedView,
      }, {
        done(data) {
          pendingKey = null;
          result = { data, scene: snapshotScene, key, time, frequency: selectedFrequency, view: selectedView };
          draw();
        },
        fail(error) {
          pendingKey = null;
          failedKey = key;
          message = t("Analysis failed · {error}", { error: error.message });
          refreshStatus();
        },
      });
    }

    function schedule() {
      if (timer || pendingKey || view.value !== "snapshot" || current.editing) return;
      const key = queryKey();
      if (key === result?.key || key === pendingKey || key === failedKey) return;
      timer = setTimeout(load, current.playing ? 500 : 260);
    }

    function update(input) {
      const next = { ...input, time: timeAtPlayhead(input.time, input.scene.duration_s) };
      const sceneChanged = current?.scene !== next.scene || current.revision !== next.revision || current.sourceId !== next.sourceId;
      const settingsChanged = sceneChanged || !current || current.time !== next.time || current.playing !== next.playing ||
        current.editing !== next.editing || current.active !== next.active || current.open !== panel.open;
      if (!settingsChanged) return;
      const follow = followsClock(current, next, panel.open);
      current = { ...next, open: panel.open };
      if (!follow) {
        abortAnalysis();
        clearAudio();
        message = "";
      }
      if (sceneChanged) {
        result = null;
        failedKey = null;
        eventId = null;
        mapSelection = null;
        content.innerHTML = "";
      }
      $("#world-analysis-ready").hidden = !enabled();
      $("#world-analysis-unavailable").hidden = enabled();
      if (!panel.open || !enabled()) return;
      refreshStatus();
      schedule();
    }

    function selectionChanged() {
      if (!current) return;
      abortAnalysis();
      clearAudio();
      message = "";
      failedKey = null;
      if (view.value !== result?.view) {
        result = null;
        draw();
      }
      // Guarantee a supported frequency for every map layer.
      if (!frequencies.includes(Number(frequency.value))) frequency.value = "1000";
      refreshStatus();
      schedule();
    }

    panel.addEventListener("toggle", () => {
      if (current) update(current);
    });
    view.addEventListener("change", selectionChanged);
    frequency.addEventListener("change", selectionChanged);
    button.addEventListener("click", () => {
      if (current?.playing) pauseScene();
      load();
    });
    content.addEventListener("change", event => {
      if (event.target.matches("[data-analysis-layer]")) {
        layer = event.target.value;
        draw();
        content.querySelector("[data-analysis-layer]").focus({ preventScroll: true });
      } else if (event.target.matches("[data-analysis-path]")) {
        clearAudio();
        message = "";
        eventId = event.target.value;
        draw();
        content.querySelector("[data-analysis-path]").focus({ preventScroll: true });
      }
    });
    function focusMapCell(cell) {
      content.querySelector('[data-map-cell][tabindex="0"]')?.setAttribute("tabindex", "-1");
      cell.setAttribute("tabindex", "0");
      cell.focus({ preventScroll: true });
    }

    function selectMapCell(cell) {
      mapSelection = cell.dataset.mapCell.split(",").map(Number);
      content.querySelector('[data-map-cell][aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      cell.setAttribute("aria-pressed", "true");
      content.querySelector("[data-analysis-map-value]").textContent = cell.getAttribute("aria-label");
      focusMapCell(cell);
    }

    content.addEventListener("keydown", event => {
      const cell = event.target.closest("[data-map-cell]");
      if (!cell) return;
      const moves = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1] };
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        selectMapCell(cell);
      } else if (Object.hasOwn(moves, event.key)) {
        event.preventDefault();
        const [x, y] = cell.dataset.mapCell.split(",").map(Number);
        const [dx, dy] = moves[event.key];
        const next = content.querySelector(`[data-map-cell="${x + dx},${y + dy}"]`);
        if (next) focusMapCell(next);
      }
    });
    content.addEventListener("click", event => {
      const cell = event.target.closest("[data-map-cell]");
      if (cell) {
        selectMapCell(cell);
        return;
      }
      if (!event.target.closest("[data-analysis-listen]") || !eventId || result?.key !== queryKey() || current.playing || current.editing) return;
      clearAudio();
      message = t("Preparing path audio…");
      refreshStatus();
      auditionRequest.load({
        scene: result.scene, time_s: result.time, source_id: current.sourceId, assets: assets(),
        frequency_hz: result.frequency, view: "path", event_id: eventId,
      }, {
        done({ audio_url: url }) {
          const safe = safeAudioUrl(url);
          message = safe ? "" : t("Path audio is unavailable.");
          refreshStatus();
          if (safe) {
            audio.src = safe;
            audio.hidden = false;
            audio.play().catch(() => { /* The native play button remains available. */ });
          }
        },
        fail(error) {
          message = t("Path audio failed · {error}", { error: error.message });
          refreshStatus();
        },
      });
    });
    audio.addEventListener("error", () => {
      if (!audio.hidden) {
        message = t("Path audio is unavailable.");
        refreshStatus();
      }
    });
    return { update, relabel: draw };
  }

  const exported = { create, curveSvg, followsClock, heatmap, latestRequest, timeAtPlayhead, numericRange, rowBounds, patternPoints, safeAudioUrl };
  if (typeof module !== "undefined" && module.exports) module.exports = exported;
  else root.PureSoundWorldAnalysis = exported;
})(typeof window === "undefined" ? globalThis : window);
