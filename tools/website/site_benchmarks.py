"""The Benchmarks page: `puresound models benchmark` records folded into a
history and drawn.

Records with one revision -- one CI run on several runners -- become one entry
in the history; entries stay in the order they ran, the newest last, and the
oldest drop off past ``keep``. The history also keeps the newest records' model
cards: the catalog's account of each model, carried in every record.

The page has one card per model with its catalog description, artifacts, a
chart of per-hop RTF on each platform across runs and its latest latency
percentiles. Filters narrow by task, role, platform, variant, engine and text.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from site_chrome import FILTER_SCRIPT, TASKS, esc, page, segmented, t
from site_markdown import Links

SCHEMA_VERSION = 2
BENCHMARK_PROTOCOL = "process_samples_one_manifest_hop_v1"
#: The mean per-hop RTF the project holds its default artifacts under.
RTF_BUDGET = 0.5
#: An int8 graph this far from its float graph is broken, not merely coarser:
#: puresound.streaming.quantization.INT8_MAX_RELATIVE_ERROR.
INT8_MAX_RELATIVE_ERROR = 0.1
PLATFORMS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
LABELS = {"linux": "Linux", "macos": "macOS", "windows": "Windows"}
RESULT_KEYS = (
    "model_id", "variant", "engine", "rtf", "mean_hop_ms", "p50_hop_ms", "p95_hop_ms",
    "p99_hop_ms", "max_hop_ms", "over_hop_budget", "timed_hops", "hop_duration_ms",
    "cold_start_seconds", "native_ssm", "native_vi_frame", "native_mamba_frame", "native_pcm",
    "intra_op_threads", "inter_op_threads", "frame_block_graph", "frame_block_size",
    "frame_block_hops", "latency_ms", "int8_relative_error", "artifact_path",
    "artifact_sha256", "artifact_catalog_sha256", "manifest_path", "manifest_sha256",
    "native_library_sha256", "input_samples_sha256",
)
MACHINE_KEYS = (
    "system", "release", "machine", "cpu", "logical_cpus", "python", "onnxruntime", "numpy", "ci_image",
)
ENGINE_ORDER = ("portable", "native-frame", "native-ssm")

INTRO = ("Each call processes one manifest hop (usually 160 samples / 10 ms). RTF is mean call latency "
         "divided by hop duration; p95/p99 and calls over the hop budget are shown separately. Calls run "
         "back-to-back after 50 warm-up hops, without real-time sleeps. The default artifact RTF budget is 0.5. "
         "Results are measured on GitHub-hosted "
         "runners after each merge to main and once a week; compare trends on the same platform and engine.")

ZH_TW = {
    "Inference benchmarks": "推論效能量測",
    INTRO: "每次呼叫處理 manifest 定義的一個 hop（通常是 160 samples／10 ms）。RTF 是單次呼叫平均延遲除以 "
           "hop 時長；另列 p95、p99 與超過 hop 預算的次數。先暖機 50 hops，再連續呼叫，不等待即時時鐘。"
           "預設模型檔的 RTF 預算是 0.5。"
           "數據在每次合併進 main 後與每週一次於 GitHub 代管機器量測；請在相同平台與引擎下比較趨勢。",
    "Platforms": "平台", "Variants": "版本",
    "Engines": "引擎",
    "Latest per-hop RTF": "最新逐 hop RTF",
    "Look-ahead": "前瞻延遲", "Default artifact": "預設模型檔", "float weights": "浮點權重",
    "Latest run": "最新一次量測", "logical CPUs": "個邏輯 CPU",
    "budget": "預算", "other variants dashed": "其他版本為虛線",
    "No runs yet.": "還沒有量測紀錄。",
    "model": "模型", "variant": "版本",
    "Measured by": "量測工具",
    "Values above the budget are red.": "超過預算的數值以紅色標示。",
    "Mean / p95 hop latency; over-budget calls": "平均／p95 hop 延遲；超時次數",
    "Latest latency details": "最新延遲明細",
    "Variant / engine": "版本／引擎",
    "Over budget": "超時",
    "CPU changed": "CPU 已更換",
    "engine": "引擎",
    "int8 vs float": "int8 與浮點差距",
}


def _summary(record: dict) -> dict:
    """What a run keeps of one record: its numbers and its machine."""
    return {
        "platform": PLATFORMS.get(record["machine"]["system"], record["machine"]["system"].lower()),
        "machine": {key: record["machine"].get(key) for key in MACHINE_KEYS},
        "protocol": record.get("settings", {}).get("protocol", "legacy_whole_clip_rtf_v1"),
        "settings": {key: record.get("settings", {}).get(key) for key in (
            "seconds", "repeats", "pacing", "warmup_hops", "protocol", "clip",
            "ort_frame_block", "frame_block_policy",
        )},
        "worktree_dirty": record.get("worktree_dirty"),
        "benchmark_script": record.get("benchmark_script"),
        "benchmark_script_sha256": record.get("benchmark_script_sha256"),
        "input_source_sha256": record.get("input_source_sha256"),
        "results": [{key: item.get(key) for key in RESULT_KEYS} for item in record["results"]],
    }


def merge(history: dict, records: list[dict], keep: int) -> dict:
    runs = list(history.get("runs", []))
    by_revision: dict[str, dict] = {}
    for record in records:
        revision = record.get("revision") or "unknown"
        run = by_revision.setdefault(revision, {
            "revision": revision, "created_at": record["created_at"], "platforms": {},
            "title": record.get("title"), "trigger": record.get("trigger"),
        })
        run["created_at"] = min(run["created_at"], record["created_at"])
        for key in ("title", "trigger"):
            if record.get(key) and not run.get(key):
                run[key] = record[key]
        summary = _summary(record)
        run["platforms"][summary.pop("platform")] = summary
    for revision, run in by_revision.items():
        # A rerun of one revision replaces its earlier entry instead of adding one.
        runs = [existing for existing in runs if existing["revision"] != revision]
        runs.append(run)
    runs.sort(key=lambda run: run["created_at"])
    merged = {
        "schema_version": SCHEMA_VERSION,
        "models": history.get("models", {}),
        "repository": history.get("repository"),
        "runs": runs[-keep:],
    }
    # The cards describe the catalog as of the newest record that carries them.
    for record in sorted(records, key=lambda record: record["created_at"]):
        if record.get("models"):
            merged["models"] = {**merged["models"], **record["models"]}
        if record.get("repository"):
            merged["repository"] = record["repository"]
    return merged


def revision_title(message: str | None, head: str | None = None) -> str | None:
    """A commit message's one-line title; a pull request's merge gives the PR's.

    The same rule as puresound.inference.benchmark.revision_title, which this
    site cannot import: "Merge pull request #27 from owner/branch" followed by
    the PR title becomes "#27 <title>".
    """
    lines = [line.strip() for line in (message or "").splitlines() if line.strip()]
    if not lines:
        return None
    merge = re.match(r"Merge pull request (#\d+)", lines[0])
    if merge:
        # A merge with no body: the pull request's first commit, ``head``, names it.
        named = lines[1:] or [line.strip() for line in (head or "").splitlines() if line.strip()]
        if named:
            return f"{merge.group(1)} {named[0]}"
    return lines[0]


def fill_titles(history: dict, log: Callable[..., str | None]) -> dict:
    """Give runs recorded before records carried a title one from ``log(*git_log_args)``."""
    for run in history.get("runs", []):
        if not run.get("title"):
            revision = run["revision"]
            title = revision_title(log("-1", "--format=%B", revision),
                                   log("--reverse", "--format=%s", f"{revision}^1..{revision}^2"))
            if title:
                run["title"] = title
    return history


def _variant_order(variants) -> list[str]:
    return sorted(variants, key=lambda variant: (variant != "default", variant))


def _series(
    runs: list[dict], model: str, variant: str, platform: str, engine: str = "portable"
) -> list[tuple[int, float]]:
    points = []
    for index, run in enumerate(runs):
        summary = run["platforms"].get(platform, {})
        if summary.get("protocol") != BENCHMARK_PROTOCOL:
            continue
        for item in summary.get("results", []):
            if (item["model_id"] == model and item["variant"] == variant
                    and (item.get("engine") or "portable") == engine):
                points.append((index, float(item["rtf"])))
    return points


def _latest_item(
    run: dict | None, model: str, variant: str, platform: str, engine: str = "portable", *,
    mode: str | None = None,
) -> dict | None:
    if run is None:
        return None
    for item in run["platforms"].get(platform, {}).get("results", []):
        if (item["model_id"] == model and item["variant"] == variant
                and (item.get("engine") or "portable") == engine and not item.get("parallel")
                and (mode is None or (item.get("mode") or "clip") == mode)):
            return item
    return None


def headline_item(run: dict, model: str, platform: str) -> dict | None:
    """The default portable measurement, with a fallback for older site history."""
    if run["platforms"].get(platform, {}).get("protocol") == BENCHMARK_PROTOCOL:
        return _latest_item(run, model, "default", platform)
    return (_latest_item(run, model, "default", platform, mode="stream")
            or _latest_item(run, model, "default", platform, mode="clip"))


def _model_combinations(runs: list[dict], model: str) -> list[tuple[str, str]]:
    combinations = {
        (item["variant"], item.get("engine") or "portable")
        for run in runs
        for platform in run["platforms"].values()
        if platform.get("protocol") == BENCHMARK_PROTOCOL
        for item in platform.get("results", [])
        if item["model_id"] == model
    }
    return sorted(combinations, key=lambda pair: (_variant_order([pair[0]])[0], ENGINE_ORDER.index(pair[1])))


def _hop_details(item: dict) -> str:
    mean, p95 = item.get("mean_hop_ms"), item.get("p95_hop_ms")
    if mean is None or p95 is None:
        return ""
    return (f'<small class="hop-details"><span>{mean:.2f} / {p95:.2f} ms</span>'
            f'<span>{t("Over budget")} {int(item.get("over_hop_budget") or 0)} / '
            f'{int(item.get("timed_hops") or 0)}</span></small>')


def _run_tip(run: dict, previous: dict | None, model: str, combinations: list[tuple[str, str]],
             platforms: list[str]) -> tuple[str, str]:
    date = run["created_at"][:10]
    revision = run["revision"][:7]
    title = run.get("title") or ""
    sections = []
    for platform in platforms:
        summary = run["platforms"].get(platform, {})
        if summary.get("protocol") != BENCHMARK_PROTOCOL:
            continue
        rows = []
        for variant, engine in combinations:
            item = _latest_item(run, model, variant, platform, engine)
            if item is None:
                continue
            p95 = item.get("p95_hop_ms")
            detail = f' <small>p95 {p95:.2f} ms</small>' if p95 is not None else ""
            rows.append(f'<li class="v-{esc(variant)} e-{esc(engine)}"><span>{esc(variant)} · {esc(engine)}</span>'
                        f'<span class="tip-value"><strong class="mono">{float(item["rtf"]):.3f}</strong>{detail}</span></li>')
        if not rows:
            continue
        cpu = summary.get("machine", {}).get("cpu")
        previous_cpu = ((previous or {}).get("platforms", {}).get(platform, {}).get("machine", {}).get("cpu"))
        changed = f' · {t("CPU changed")}' if cpu and previous_cpu and cpu != previous_cpu else ""
        sections.append(f'<section class="p-{platform}"><b><i class="swatch c-{platform}" aria-hidden="true"></i>'
                        f'{LABELS[platform]}</b> <small>{esc(cpu or "")}{changed}</small><ul>{"".join(rows)}</ul></section>')
    describe = " · ".join(part for part in (revision, date, title) if part)
    markup = f'<div class="tip-head"><b class="mono">{esc(revision)}</b> · {esc(date)}<span>RTF</span></div>'
    if title:
        markup += f'<div class="tip-title">{esc(title)}</div>'
    return markup + "".join(sections), describe


def _chart(runs: list[dict], model: str, combinations: list[tuple[str, str]], platforms: list[str]) -> str:
    runs = [run for run in runs if any(
        summary.get("protocol") == BENCHMARK_PROTOCOL and any(item["model_id"] == model for item in summary["results"])
        for summary in run["platforms"].values()
    )]
    if not runs:
        return ""
    width, height, left, right, top, bottom = 520, 188, 40, 8, 12, 26
    values = [rtf for p in platforms for v, e in combinations for _, rtf in _series(runs, model, v, p, e)]
    ceiling = max([RTF_BUDGET, *values]) * 1.12
    span = max(1, len(runs) - 1)

    def x(index: int) -> float:
        return left + (width - left - right) * (index / span if len(runs) > 1 else 0.5)

    def y(value: float) -> float:
        return top + (height - top - bottom) * (1 - value / ceiling)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="group" aria-label="{esc(model)}: '
             f'per-hop RTF per run on each platform and engine">']
    for tick in [ceiling * i / 4 for i in range(5)]:
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        parts.append(f'<text class="axis" x="{left - 6}" y="{y(tick) + 3.5:.1f}" text-anchor="end">{tick:.2f}</text>')
    parts.append(f'<line class="budget" x1="{left}" x2="{width - right}" y1="{y(RTF_BUDGET):.1f}" '
                 f'y2="{y(RTF_BUDGET):.1f}"/>')
    parts.append(f'<text class="budget-label" x="{width - right}" y="{y(RTF_BUDGET) - 5:.1f}" '
                 f'text-anchor="end"><tspan data-i18n="budget">budget</tspan> {RTF_BUDGET}</text>')
    if runs:
        parts.append(f'<text class="axis" x="{x(0):.1f}" y="{height - 7}" text-anchor="start">'
                     f'{esc(runs[0]["revision"][:7])}</text>')
        if len(runs) > 1:
            parts.append(f'<text class="axis" x="{x(len(runs) - 1):.1f}" y="{height - 7}" text-anchor="end">'
                         f'{esc(runs[-1]["revision"][:7])}</text>')
    for platform in platforms:
        for variant, engine in combinations:
            points = _series(runs, model, variant, platform, engine)
            if not points:
                continue
            tags = f"p-{platform} v-{esc(variant)} e-{esc(engine)}"
            dash = (" alt" if variant != "default" else "") + (" native" if engine != "portable" else "")
            path = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in points)
            parts.append(f'<polyline class="line c-{platform}{dash} {tags}" points="{path}"/>')
            for i, v in points:
                parts.append(f'<circle class="dot c-{platform} {tags}" cx="{x(i):.1f}" '
                             f'cy="{y(v):.1f}" r="2.75"/>')
    for i, run in enumerate(runs):
        markup, label = _run_tip(run, runs[i - 1] if i else None, model, combinations, platforms)
        x0 = (x(i - 1) + x(i)) / 2 if i else left
        x1 = (x(i) + x(i + 1)) / 2 if i + 1 < len(runs) else width - right
        tab = 0 if i == len(runs) - 1 else -1
        parts.append(f'<rect class="hit" x="{x0:.2f}" y="{top}" width="{x1 - x0:.2f}" height="{height - top - bottom}" '
                     f'tabindex="{tab}" role="button" aria-label="{esc(label)}" data-tip="{esc(markup)}">'
                     f'<title>{esc(label)}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _rtf_cell(item: dict | None, variant: str, platform: str) -> str:
    if item is None:
        return f'<td class="num p-{platform} quiet">—</td>'
    rtf = float(item["rtf"])
    over = " is-over" if variant == "default" and rtf >= RTF_BUDGET else ""
    return f'<td class="num p-{platform}{over}">{rtf:.3f}</td>'


def _card(model: str, info: dict, variants: list[str], runs: list[dict], platforms: list[str],
          links: Links) -> str:
    latest = runs[-1] if runs else None
    task = info.get("task", "")
    roles = info.get("roles") or []
    variants = _variant_order(variants)
    badges = [f'<span class="badge badge-task">{t(TASKS.get(task, task))}</span>']
    badges += [f'<span class="badge badge-{esc(role)}">{t(role)}</span>' for role in roles]
    lifecycle = info.get("lifecycle") or "released"

    artifacts = info.get("artifacts") or {}
    artifact_rows = []
    for variant in _variant_order(set(artifacts) | set(variants)):
        artifact = artifacts.get(variant, {})
        size = artifact.get("size_bytes")
        note = artifact.get("description")
        note_html = esc(note) if note else (t("float weights") if variant == "default" else "")
        artifact_rows.append(
            f'<li class="v-{esc(variant)}"><span class="variant-name">{esc(variant)}</span>'
            f'<span class="mono quiet">{f"{size / 1e6:.1f} MB" if size else ""}</span>'
            f'<span class="artifact-note">{note_html}</span></li>'
        )

    facts = []
    latency = next((item.get("latency_ms") for p in platforms
                    if (item := _latest_item(latest, model, "default", p)) and item.get("latency_ms") is not None),
                   None)
    if latency is not None:
        facts.append(f'<div><dt>{t("Look-ahead")}</dt><dd class="mono">{latency:.0f} ms</dd></div>')
    for key, value in (info.get("recommended_inference") or {}).items():
        facts.append(f'<div><dt>{esc(key)}</dt><dd class="mono">{esc(value)}</dd></div>')

    head = "".join(f'<th class="num p-{p}">{LABELS[p]}</th>' for p in platforms)
    combinations = _model_combinations(runs, model)
    rows, details = [], []
    for variant, engine in combinations:
        items = {p: _latest_item(latest, model, variant, p, engine) for p in platforms}
        configuration = f'{esc(variant)} <small>{esc(engine)}</small>'
        tags = f'v-{esc(variant)} e-{esc(engine)}'
        cells = "".join(_rtf_cell(item, variant, p) for p, item in items.items())
        rows.append(f'<tr class="{tags}"><th scope="row">{configuration}</th>{cells}</tr>')
        platforms_with_latency = []
        for p, item in items.items():
            if item and (latency_detail := _hop_details(item)):
                platforms_with_latency.append(f'<div class="p-{p}"><b>{LABELS[p]}</b>{latency_detail}</div>')
        if platforms_with_latency:
            details.append(f'<section class="{tags}"><b>{configuration}</b>'
                           f'<div class="hop-grid">{"".join(platforms_with_latency)}</div></section>')
    # How far each int8 graph landed from the float one on each runner's CPU.
    for v in variants:
        items = {p: _latest_item(latest, model, v, p, "portable") for p in platforms}
        if not any(item and item.get("int8_relative_error") is not None for item in items.values()):
            continue
        cells = []
        for p, item in items.items():
            error = item.get("int8_relative_error") if item else None
            if error is None:
                cells.append(f'<td class="num p-{p} quiet">—</td>')
            else:
                over = " is-over" if error >= INT8_MAX_RELATIVE_ERROR else ""
                cells.append(f'<td class="num p-{p} quiet{over}">{float(error):.3f}</td>')
        rows.append(f'<tr class="v-{esc(v)} e-portable int8-row"><th scope="row" class="quiet">'
                    f'{esc(v)} <small>{t("int8 vs float")}</small></th>{"".join(cells)}</tr>')
    latency_details = (f'<details class="latest-latency"><summary>{t("Latest latency details")}</summary>'
                       f'<p class="quiet">{t("Mean / p95 hop latency; over-budget calls")}</p>'
                       f'{"".join(details)}</details>') if details else ""
    chart = _chart(runs, model, combinations, platforms)
    default_file = (artifacts.get("default") or {}).get("file") or "—"
    default_size = (artifacts.get("default") or {}).get("size_bytes")
    card = info.get("card")
    href = links.to(card, "README.md") if card else None
    link = f'<a class="card-link" href="{esc(href)}">{t("Model card")}</a>' if href and href != card else ""
    text = " ".join([model, info.get("display_name") or "", task, " ".join(roles),
                     info.get("description") or ""]).lower()
    default_class = " is-default" if "default" in roles else ""

    return f"""<article class="model-card bench-card{default_class}" id="{esc(model)}" data-model="{esc(model)}"
 data-task="{esc(task)}" data-roles="{esc(' '.join(roles))}" data-text="{esc(text)}">
<div class="model-card-top"><div class="model-symbol" aria-hidden="true">∿</div>
<span class="badge badge-quiet">{t(lifecycle)}</span></div>
<div class="card-heading"><h3>{esc(info.get("display_name") or model)}</h3>
<p class="model-card-subtitle">{esc(model)}</p></div>
<div class="model-badges">{''.join(badges)}</div>
<p class="model-description" data-clamp>{esc(info.get("description") or "")}</p>
<button class="card-more" type="button" data-more hidden>{t("More")}</button>
{f'<dl class="facts">{"".join(facts)}</dl>' if facts else ''}
<ul class="artifacts">{''.join(artifact_rows)}</ul>
{f'<figure class="chart">{chart}</figure>' if chart else ''}
<div class="mini-wrap"><table class="table mini"><caption class="caps">{t("Latest per-hop RTF")}</caption>
<thead><tr><th>{t("Variant / engine")}</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>
{latency_details}</div>
<div class="model-footer"><div class="model-meta"><span>{t("Default artifact")}</span>
<strong>{esc(default_file)}{f" · {default_size / 1e6:.1f} MB" if default_size else ""}</strong></div>{link}</div>
</article>"""


CSS = """
.chip-row { display: flex; flex-wrap: wrap; gap: 6px; }
/* Show/hide toggles, all on by default: on is a plain chip, off is dashed and
   faint. The accent stays for focus, as everywhere in the playground. */
.chip-row .chip { cursor: pointer; }
.chip-row .chip.is-active { color: var(--ink); border-color: var(--line-strong); box-shadow: none; }
.chip-row .chip:not(.is-active) { color: var(--ink-3); background: transparent; border-style: dashed; }
.chip-row .chip:not(.is-active) .swatch { opacity: 0.3; }
.swatch { display: inline-block; width: 14px; height: 3px; border-radius: 2px; }
.swatch.c-linux { background: var(--linux); } .swatch.c-macos { background: var(--macos); }
.swatch.c-windows { background: var(--windows); } .swatch.solid { background: var(--ink-2); }
.swatch.dash { background: repeating-linear-gradient(90deg, var(--ink-2) 0 4px, transparent 4px 7px); }
.model-grid.bench { grid-template-columns: repeat(auto-fill, minmax(min(100%, 400px), 1fr)); }
.artifacts { display: grid; gap: 4px; margin: 10px 0 0; padding: 10px 0 0; list-style: none; border-top: 1px solid var(--line);
  font-size: var(--text-small); }
.artifacts li { display: grid; grid-template-columns: 4.5em 4.8em minmax(0, 1fr); gap: 8px; align-items: baseline; }
.variant-name { color: var(--ink); font-weight: 500; }
.artifact-note { color: var(--ink-2); line-height: 1.4; }
.chart { margin: 12px 0 0; }
.chart svg { display: block; width: 100%; height: auto; }
.chart .hit { fill: transparent; cursor: crosshair; }
.chart .hit:is(:hover, :focus-visible) { fill: var(--ink); fill-opacity: 0.06; }
.chart .hit:focus-visible { outline: none; stroke: var(--ink-3); stroke-width: 1; }
.chart-tip { position: fixed; z-index: 30; width: min(300px, calc(100vw - 16px)); max-height: calc(100dvh - 16px);
  overflow: auto; overscroll-behavior: contain; padding: 10px 12px; border: 1px solid var(--line-strong);
  border-radius: var(--radius-panel); background: var(--canvas); box-shadow: 0 8px 28px #0002;
  color: var(--ink); font-size: var(--text-small); pointer-events: none; overflow-wrap: anywhere; }
.chart-tip.is-pinned { pointer-events: auto; }
.chart-tip .tip-head { display: flex; gap: 4px; }
.chart-tip .tip-head span { margin-left: auto; color: var(--ink-3); }
.chart-tip .tip-title { font-weight: 600; }
.chart-tip section { padding-top: 7px; margin-top: 7px; border-top: 1px solid var(--line); }
.chart-tip .swatch { margin-right: 6px; vertical-align: middle; }
.chart-tip small { margin-left: 6px; color: var(--ink-3); }
.chart-tip ul { list-style: none; margin: 3px 0 0; padding: 0; }
.chart-tip li { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.chart-tip .tip-value { text-align: right; }
.chart .grid { stroke: var(--line); stroke-width: 1; }
.chart .axis { fill: var(--ink-3); font-family: var(--font-mono); font-size: 10.5px; }
.chart .budget { stroke: var(--bad); stroke-width: 1.25; stroke-dasharray: 2 4; }
.chart .budget-label { fill: var(--bad); font-family: var(--font-mono); font-size: 10.5px; }
.chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.chart .line.alt { stroke-dasharray: 6 4; }
.chart .line.native { stroke-dasharray: 2 3; }
.chart .line.alt.native { stroke-dasharray: 7 3 2 3; }
.chart .line.c-linux { stroke: var(--linux); } .chart .dot.c-linux { fill: var(--linux); }
.chart .line.c-macos { stroke: var(--macos); } .chart .dot.c-macos { fill: var(--macos); }
.chart .line.c-windows { stroke: var(--windows); } .chart .dot.c-windows { fill: var(--windows); }
.mini-wrap { margin-top: 8px; min-width: 0; }
.table.mini { width: 100%; table-layout: fixed; }
.table.mini th, .table.mini td { padding: 7px 4px; font-size: var(--text-small); white-space: normal; overflow-wrap: anywhere; }
.table.mini th:first-child { width: 34%; }
.table.mini tbody th { text-align: left; text-transform: none; letter-spacing: 0; }
.table.mini tbody th small { display: block; color: var(--ink-3); font-weight: 400; }
.table caption { padding-bottom: 4px; text-align: left; }
.table td.is-over { color: var(--bad); font-weight: 600; }
.latest-latency { margin-top: 8px; font-size: var(--text-small); }
.latest-latency summary { cursor: pointer; }
.latest-latency section { border-top: 1px solid var(--line); padding: 6px 0; }
.latest-latency section > b small { margin-left: 4px; color: var(--ink-2); }
.hop-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 96px), 1fr)); gap: 6px; margin-top: 4px; }
.hop-details { display: grid; color: var(--ink-3); font-family: var(--font-mono); overflow-wrap: anywhere; }
/* Platform names keep their own case under the caps table header. */
.table th.p-linux, .table th.p-macos, .table th.p-windows { text-transform: none; letter-spacing: 0; }
.model-card > .mini-wrap + .model-footer { margin-top: 12px; }
.summary { display: grid; gap: 14px; margin-top: 16px; }
.summary .panel-title { margin-bottom: 0; }
.machines { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr)); gap: 8px; }
.machines .stat strong { font-size: 13px; white-space: normal; }
.scroll { overflow-x: auto; }
.footnote { margin: 16px 0 0; color: var(--ink-3); font-size: var(--text-small); }
main.hide-p-linux .p-linux, main.hide-p-macos .p-macos, main.hide-p-windows .p-windows { display: none; }
main.hide-e-portable .e-portable, main.hide-e-native-frame .e-native-frame,
main.hide-e-native-ssm .e-native-ssm { display: none; }
@media (max-width: 760px) {
  .artifacts li { grid-template-columns: 4.5em minmax(0, 1fr); }
  .artifacts .artifact-note { grid-column: 1 / -1; }
}
"""

TOGGLES = """
(() => {
const main = document.querySelector("main");
const tip = document.createElement("div");
tip.id = "benchmark-chart-tip";
tip.className = "chart-tip";
tip.setAttribute("role", "tooltip");
tip.hidden = true;
main.append(tip);
let active, pinned = false;
function hideTip() {
  active?.removeAttribute("aria-describedby");
  active = null;
  pinned = false;
  tip.hidden = true;
}
function place(x, y) {
  const pad = 12;
  const box = tip.getBoundingClientRect();
  const left = x + pad + box.width <= window.innerWidth ? x + pad : x - pad - box.width;
  const top = y + pad + box.height <= window.innerHeight ? y + pad : y - pad - box.height;
  tip.style.left = `${Math.max(8, Math.min(left, window.innerWidth - box.width - 8))}px`;
  tip.style.top = `${Math.max(8, Math.min(top, window.innerHeight - box.height - 8))}px`;
}
function showTip(hit, pin, event) {
  active?.removeAttribute("aria-describedby");
  active = hit;
  pinned = pin;
  tip.classList.toggle("is-pinned", pin);
  tip.innerHTML = hit.dataset.tip;
  for (const el of tip.querySelectorAll("[data-i18n]")) el.textContent = window.PureSoundSite.tr(el.dataset.i18n);
  hit.setAttribute("aria-describedby", tip.id);
  tip.hidden = false;
  const box = hit.getBoundingClientRect();
  place(event?.clientX ?? (box.left + box.width / 2), event?.clientY ?? (box.top + box.height / 2));
}
for (const chip of document.querySelectorAll("[data-toggle]")) {
  chip.addEventListener("click", () => {
    const on = chip.getAttribute("aria-pressed") !== "true";
    chip.setAttribute("aria-pressed", String(on));
    chip.classList.toggle("is-active", on);
    main.classList.toggle("hide-" + chip.dataset.toggle, !on);
    hideTip();
  });
}
for (const chart of document.querySelectorAll(".chart")) {
  const hits = [...chart.querySelectorAll(".hit")];
  hits.forEach((hit, index) => {
    hit.querySelector("title")?.remove();
    hit.addEventListener("pointerenter", (event) => {
      if (event.pointerType !== "touch" && !pinned) showTip(hit, false, event);
    });
    hit.addEventListener("pointermove", (event) => {
      if (active === hit && !pinned) place(event.clientX, event.clientY);
    });
    hit.addEventListener("pointerleave", () => { if (active === hit && !pinned) hideTip(); });
    hit.addEventListener("click", (event) => {
      if (active === hit && pinned) hideTip();
      else showTip(hit, true, event);
    });
    hit.addEventListener("focus", () => { if (hit.matches(":focus-visible")) showTip(hit, true); });
    hit.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        showTip(hit, true);
      }
      const next = hits[index + (event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0)];
      if (!next || next === hit) return;
      event.preventDefault();
      hit.tabIndex = -1;
      next.tabIndex = 0;
      next.focus();
    });
  });
}
document.addEventListener("pointerdown", (event) => {
  if (active && !tip.contains(event.target) && !event.target.closest(".chart .hit")) hideTip();
});
document.addEventListener("focusin", (event) => {
  if (active && !event.target.closest(".chart .hit")) hideTip();
});
document.addEventListener("keydown", (event) => { if (event.key === "Escape") hideTip(); });
window.addEventListener("resize", hideTip);
})();
"""


def render(history: dict, links: Links) -> str:
    runs = history["runs"]
    cards_info = history.get("models", {})
    platforms = [p for p in LABELS if any(p in run["platforms"] for run in runs)]
    models: dict[str, list[str]] = {}
    for run in runs:
        for summary in run["platforms"].values():
            for item in summary["results"]:
                variants = models.setdefault(item["model_id"], [])
                if item["variant"] not in variants:
                    variants.append(item["variant"])
    latest = runs[-1] if runs else None
    tasks = sorted({cards_info.get(m, {}).get("task", "") for m in models} - {""})
    roles = sorted({r for m in models for r in cards_info.get(m, {}).get("roles", [])},
                   key=lambda role: (role != "default", role))
    variants_all = _variant_order({v for vs in models.values() for v in vs})

    def order(model: str) -> tuple:
        info = cards_info.get(model, {})
        return (info.get("task", ""), "default" not in info.get("roles", []), model)

    cards = "".join(_card(m, cards_info.get(m, {}), models[m], runs, platforms, links)
                    for m in sorted(models, key=order))

    platform_chips = "".join(
        f'<button type="button" class="chip is-active" aria-pressed="true" data-toggle="p-{p}">'
        f'<i class="swatch c-{p}" aria-hidden="true"></i>{LABELS[p]}</button>' for p in platforms
    )
    variant_chips = "".join(
        f'<button type="button" class="chip is-active" aria-pressed="true" data-toggle="v-{esc(v)}">'
        f'<i class="swatch{" dash" if v != "default" else " solid"}" aria-hidden="true"></i>{esc(v)}</button>'
        for v in variants_all
    )
    engines_found = {engine for model in models for _, engine in _model_combinations(runs, model)}
    engines_all = [engine for engine in ENGINE_ORDER if engine in engines_found]
    engine_chips = "".join(
        f'<button type="button" class="chip is-active" aria-pressed="true" data-toggle="e-{esc(engine)}">'
        f'{esc(engine)}</button>' for engine in engines_all
    )

    summary = ""
    if latest:
        head = "".join(f'<th class="num p-{p}">{LABELS[p]}</th>' for p in platforms)
        rows = []
        for model in sorted(models, key=order):
            for variant, engine in _model_combinations(runs, model):
                cells = "".join(
                    _rtf_cell(_latest_item(latest, model, variant, p, engine), variant, p)
                    for p in platforms
                )
                rows.append(f'<tr data-model="{esc(model)}" class="v-{esc(variant)} e-{esc(engine)}">'
                            f'<td class="mono">{esc(model)}</td><td>{esc(variant)}</td>'
                            f'<td>{esc(engine)}</td>{cells}</tr>')
        machines = "".join(
            f'<div class="stat p-{p}"><span>{LABELS.get(p, p)}</span><strong>{esc(s["machine"].get("cpu"))}</strong>'
            f'<small>{esc(s["machine"].get("logical_cpus"))} {t("logical CPUs")} · onnxruntime '
            f'{esc(s["machine"].get("onnxruntime"))}'
            + (f' · {esc(s["machine"].get("ci_image"))}' if s["machine"].get("ci_image") else "")
            + "</small></div>"
            for p, s in sorted(latest["platforms"].items(),
                               key=lambda kv: list(LABELS).index(kv[0]) if kv[0] in LABELS else len(LABELS))
        )
        protocol = next((entry.get("protocol") for entry in latest["platforms"].values()), None)
        protocol_settings = next((entry.get("settings", {}) for entry in latest["platforms"].values()), {})
        if protocol == BENCHMARK_PROTOCOL:
            method_note = (f'{esc(protocol)} · {esc(protocol_settings.get("seconds"))} s · '
                           f'{esc(protocol_settings.get("repeats"))} repeats · '
                           f'{esc(protocol_settings.get("warmup_hops"))} warm-up hops · no pacing · '
                           f'frame-block batching not used')
        else:
            method_note = "legacy whole-clip RTF; not comparable to per-hop runs"
        summary = f"""<section class="panel panel-pad summary">
<div class="panel-title"><h2>{t("Latest run")}</h2><code class="quiet">{esc(latest["revision"][:12])} · {esc(latest["created_at"][:10])}</code></div>
<div class="machines">{machines}</div>
<div class="scroll"><table class="table"><thead><tr><th>{t("model")}</th><th>{t("variant")}</th><th>{t("engine")}</th>{head}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="panel-help">{method_note}</p>
<p class="panel-help">{t("Values above the budget are red.")}</p>
</section>"""

    latest_state = (f'<span class="state is-ok"><span class="mono">{esc(latest["revision"][:7])}</span>'
                    f' · {esc(latest["created_at"][:10])}</span>') if latest else ""
    variant_rules = "".join(f"main.hide-v-{esc(v)} .v-{esc(v)} {{ display: none; }}" for v in variants_all)
    engine_rules = "".join(f"main.hide-e-{esc(engine)} .e-{esc(engine)} {{ display: none; }}"
                           for engine in engines_all)

    body = f"""<header class="page-header">
<div class="page-heading"><h1>{t("Inference benchmarks")}</h1><p class="page-desc">{t(INTRO)}</p></div>
<div class="page-actions">{latest_state}</div>
</header>
<div class="toolbar" id="filters">
<label class="search-field"><span aria-hidden="true">⌕</span><input id="q" type="search" autocomplete="off"
 placeholder="Search models" aria-label="Search models" data-i18n-attr="placeholder,aria-label"></label>
<div class="filter-group"><span class="caps">{t("Task")}</span><div class="segmented" role="group" aria-label="Task">{segmented("task", tasks, TASKS)}</div></div>
<div class="filter-group"><span class="caps">{t("Role")}</span><div class="segmented" role="group" aria-label="Role">{segmented("role", roles, {})}</div></div>
<div class="filter-group"><span class="caps">{t("Platforms")}</span><div class="chip-row" role="group" aria-label="Platforms">{platform_chips}</div></div>
<div class="filter-group"><span class="caps">{t("Variants")}</span><div class="chip-row" role="group" aria-label="Variants">{variant_chips}</div></div>
<div class="filter-group"><span class="caps">{t("Engines")}</span><div class="chip-row" role="group" aria-label="Engines">{engine_chips}</div></div>
<span class="toolbar-count" id="count">{len(models)} of {len(models)} models</span>
</div>
<div class="model-grid bench" id="grid">{cards or f'<div class="empty-state">{t("No runs yet.")}</div>'}
<div class="empty-state" id="no-match" hidden>{t("No models match these filters.")}</div></div>
{summary}
<p class="footnote">{t("Measured by")} <code>puresound models benchmark</code> · <span class="swatch dash" aria-hidden="true"></span> {t("other variants dashed")} · {t("Mean / p95 hop latency; over-budget calls")}</p>"""
    return page(title="Benchmarks", active="benchmarks.html", body=body, repository=links.repository,
                extra_css=CSS + variant_rules + engine_rules, extra_js=FILTER_SCRIPT + TOGGLES, zh=ZH_TW)
