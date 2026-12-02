"""The Benchmarks page: `puresound models benchmark` records folded into a
history and drawn.

Records with one revision -- one CI run on several runners -- become one entry
in the history; entries stay in the order they ran, the newest last, and the
oldest drop off past ``keep``. The history also keeps the newest records' model
cards: the catalog's account of each model, carried in every record.

Every result is one artifact variant, run one way (``mode``: frame by frame
as a live stream, or a whole clip, which may batch hops on several threads)
on one engine (portable ONNX, or an optional native engine). Records from
before modes were measured carry neither field: they were whole-clip runs.

The page has one card per model with its catalog description, artifacts, a
chart of its RTF on each platform across runs -- hover a run for its revision,
date, title and values -- and its latest numbers, for the mode chosen at the
top. Filters narrow it by task, role, platform, variant, engine and text;
without JavaScript everything is shown.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from site_chrome import FILTER_SCRIPT, TASKS, esc, page, segmented, t
from site_markdown import Links

SCHEMA_VERSION = 1
#: The single-thread RTF the project holds its default artifacts under.
RTF_BUDGET = 0.5
#: An int8 graph this far from its float graph is broken, not merely coarser:
#: puresound.streaming.quantization.INT8_MAX_RELATIVE_ERROR.
INT8_MAX_RELATIVE_ERROR = 0.1
PLATFORMS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
LABELS = {"linux": "Linux", "macos": "macOS", "windows": "Windows"}
#: How an artifact was driven, in the order the page offers them.
MODES = {"stream": "Frame by frame", "clip": "Whole clip"}
MODE_CAPTIONS = {
    "stream": "Latest RTF · frame by frame: one 10 ms hop per call, one thread",
    "clip": "Latest RTF · whole clip: float models batch hops, one thread",
}
ENGINES = {"portable": "portable", "native-ssm": "native SSM", "native-frame": "native frame"}
#: Runs a chart draws: the oldest, as a baseline, and the newest after it. The
#: history keeps more; the chart stays readable as it grows.
CHART_RUNS = 7
CAPTION = "Each point is one CI run, oldest on the left; hover for its revision."
GAP_CAPTION = "The first run, then the latest 6, oldest on the left; hover for its revision."
TRIGGERS = {"push": "merge to main", "schedule": "weekly run", "workflow_dispatch": "manual run"}
RESULT_KEYS = ("model_id", "variant", "engine", "mode", "parallel", "rtf", "cpu_per_audio", "cold_start_seconds",
               "native_ssm", "intra_op_threads", "frame_block_hops", "frame_block_intra_op_threads",
               "latency_ms", "int8_relative_error")
MACHINE_KEYS = ("system", "machine", "cpu", "logical_cpus", "onnxruntime", "ci_image")

INTRO = ("Real-time factor of every streaming model in the zoo, measured on GitHub-hosted runners after "
         "each merge to main and once a week. Lower is faster; 0.5 is the budget for the default "
         "artifacts. Every figure is on one thread, so variants and platforms compare. Frame by frame is "
         "how a live session runs: one 10 ms hop per call. Whole clip hands the file over at once, so "
         "float models can batch hops into one graph call. Native rows use an optional compiled engine. Shared runners move these numbers by tens of "
         "percent, so read the trend, not a single point.")
CLIP_NOTE = ("Whole clip, one thread: a float model's multi-frame companion batches hops, so default "
             "gains here and flash (int8), which has no companion and runs frame by frame, does not; "
             "compare the weights themselves under Frame by frame. The reference rows are what "
             "infer() gives an application, with the companion on its own threads (up to 4); they are "
             "not charted. Hover a run to see whether it predates the one-thread rule.")
MOVED_NOTE = "the runner had another CPU than at the point before; not comparable across the step"
NATIVE_FRAME_NOTE = ("Native frame runs the two halves of each hop's recurrent layers on two workers, so its "
                     "CPU time (hover a value) exceeds its RTF: it is not one thread.")
LEGACY_NOTE = ("Recorded before whole clips were held to one thread: a multi-frame companion, "
               "where the model had one, ran on up to 4.")

ZH_TW = {
    "Inference benchmarks": "推論效能量測",
    INTRO: "Model zoo 每個串流模型的即時率（RTF），在每次合併進 main 後與每週一次於 GitHub 代管機器上量測。"
           "數字越小越快；預設版本的預算是 0.5。「逐幀串流」是即時通話的跑法：每次送 10 ms、單執行緒。"
           "所有數字都是單執行緒，版本和平台之間才比得了。「整句推論」一次交出整段音檔，浮點模型可以把多幀合併成一次計算。"
           "native 列使用選用的編譯版引擎。"
           "共用機器的數字會浮動數十個百分點，請看趨勢，不要只看單一點。",
    CLIP_NOTE: "整句推論、單執行緒：浮點模型的多幀合併圖會把多幀一起算，所以 default 在這裡會變快；"
               "flash（int8）沒有多幀合併圖、仍然逐幀處理，不會變快。要比較權重本身請看「逐幀串流」。"
               "「參考」列是應用程式呼叫 infer() 實際得到的速度，多幀合併圖用它自己的執行緒數（最多 4 個），不畫進圖表。"
               "把游標移到某次量測上，可以看它是不是在改成單執行緒以前量的。",
    LEGACY_NOTE: "這次量測在整句推論改成單執行緒以前：模型若有多幀合併圖，最多用了 4 個執行緒。",
    NATIVE_FRAME_NOTE: "native frame 會把每個 hop 的遞迴層拆成兩半、交給兩個 worker 同時算，"
                       "所以它的 CPU 時間（游標移到數值上可看）會高於 RTF，不是單執行緒。",
    MOVED_NOTE: "空心圈：這次分到的 CPU 跟前一個點不同，前後不能直接比較",
    "CPU changed": "換了 CPU",
    "reference": "參考", "up to": "最多", "threads": "執行緒",
    "Platforms": "平台", "Variants": "版本", "Engines": "引擎", "Mode": "推論方式",
    "Frame by frame": "逐幀串流", "Whole clip": "整句推論",
    MODE_CAPTIONS["stream"]: "最新 RTF · 逐幀串流：每次送 10 ms、單執行緒",
    MODE_CAPTIONS["clip"]: "最新 RTF · 整句推論：浮點模型會合併多幀、單執行緒",
    "portable": "可攜", "native SSM": "native SSM", "native frame": "native frame",
    "Look-ahead": "前瞻延遲", "Default artifact": "預設模型檔", "float weights": "浮點權重",
    "Latest run": "最新一次量測", "logical CPUs": "個邏輯 CPU",
    "budget": "預算", "No runs yet.": "還沒有量測紀錄。",
    "No measurement in this mode yet.": "這個推論方式還沒有量測紀錄。",
    "model": "模型", "variant": "版本", "mode": "方式",
    "Measured by": "量測工具",
    "Values above the budget are red.": "超過預算的數值以紅色標示。",
    "int8 vs float": "int8 與浮點差距",
    CAPTION: "每個點是一次 CI 量測，左舊右新；游標移上去可看版本與數值。",
    GAP_CAPTION: "最早一次，接著最近 6 次，左舊右新；游標移上去可看版本與數值。",
    "merge to main": "合併進 main", "weekly run": "每週排程", "manual run": "手動執行",
    "not measured in this run": "這次沒有量測",
    "flash dashed": "flash 為虛線", "native dotted": "native 為點線",
}


def _mode(item: dict) -> str:
    # Records from before modes were measured timed infer() on the whole clip.
    return item.get("mode") or "clip"


def _engine(item: dict) -> str:
    if item.get("engine"):
        return item["engine"]
    if item.get("native_ssm"):
        return "native-ssm"
    if item.get("native_vi_frame") or item.get("native_mamba_frame"):
        return "native-frame"
    return "portable"


def _summary(record: dict) -> dict:
    """What a run keeps of one record: its numbers and its machine."""
    results = []
    for item in record["results"]:
        kept = {key: item.get(key) for key in RESULT_KEYS}
        kept.update(mode=_mode(item), engine=_engine(item))
        results.append(kept)
    return {
        "platform": PLATFORMS.get(record["machine"]["system"], record["machine"]["system"].lower()),
        "machine": {key: record["machine"].get(key) for key in MACHINE_KEYS},
        "results": results,
    }


def merge(history: dict, records: list[dict], keep: int) -> dict:
    runs = list(history.get("runs", []))
    by_revision: dict[str, dict] = {}
    for record in records:
        revision = record.get("revision") or "unknown"
        run = by_revision.setdefault(revision, {
            "revision": revision, "created_at": record["created_at"], "platforms": {},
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


def _config_order(configs) -> list[tuple[str, str]]:
    """(variant, engine) pairs: default first, then portable before native engines."""
    engines = list(ENGINES)
    return sorted(configs, key=lambda c: (c[0] != "default", c[0],
                                          engines.index(c[1]) if c[1] in engines else len(engines), c[1]))


def _matches(item: dict, model: str, variant: str, mode: str, engine: str) -> bool:
    # A parallel row is a reference beside the one-thread row, never part of the trend.
    return (item["model_id"] == model and item["variant"] == variant and not item.get("parallel")
            and _mode(item) == mode and _engine(item) == engine)


def _series(runs: list[dict], model: str, variant: str, platform: str, mode: str = "clip",
            engine: str = "portable") -> list[tuple[int, float]]:
    points = []
    for index, run in enumerate(runs):
        for item in run["platforms"].get(platform, {}).get("results", []):
            if _matches(item, model, variant, mode, engine):
                points.append((index, float(item["rtf"])))
    return points


def _latest_item(run: dict | None, model: str, variant: str, platform: str, mode: str = "clip",
                 engine: str = "portable") -> dict | None:
    if run is None:
        return None
    for item in run["platforms"].get(platform, {}).get("results", []):
        if _matches(item, model, variant, mode, engine):
            return item
    return None


def _legacy(run: dict) -> bool:
    """A run from before whole clips were held to one thread: its rows say nothing of it."""
    return any("parallel" not in item or item.get("parallel") is None
               for summary in run["platforms"].values() for item in summary["results"])


def _parallel_item(run: dict | None, model: str, variant: str, platform: str, engine: str) -> dict | None:
    """The whole-clip reference row: the companion on its own threads."""
    if run is None:
        return None
    return next((item for item in run["platforms"].get(platform, {}).get("results", [])
                 if item["model_id"] == model and item["variant"] == variant and item.get("parallel")
                 and _mode(item) == "clip" and _engine(item) == engine), None)


def headline_item(run: dict | None, model: str, platform: str) -> dict | None:
    """A model's realtime figure: its default artifact frame by frame, else (older runs) whole clip."""
    return (_latest_item(run, model, "default", platform, "stream")
            or _latest_item(run, model, "default", platform, "clip"))


def _config_label(variant: str, engine: str) -> str:
    return esc(variant) + ("" if engine == "portable" else f" · {t(ENGINES.get(engine, engine))}")


def _tags(platform: str | None, variant: str, engine: str) -> str:
    tags = f"v-{esc(variant)} e-{esc(engine)}"
    return f"p-{platform} {tags}" if platform else tags


def _line_class(variant: str, engine: str) -> str:
    return ((" alt" if variant != "default" else "") + (" native" if engine != "portable" else ""))


def _cpu(run: dict | None, platform: str) -> str | None:
    return ((run or {}).get("platforms", {}).get(platform) or {}).get("machine", {}).get("cpu")


def _moved(run: dict, previous: dict | None, platform: str) -> bool:
    """Whether this platform's runner has a different CPU than at the point before it."""
    now, before = _cpu(run, platform), _cpu(previous, platform)
    return bool(now and before and now != before)


def _run_tip(run: dict, model: str, mode: str, configs: list[tuple[str, str]], platforms: list[str],
             previous: dict | None = None) -> tuple[str, str]:
    """One run's hover card, as markup and as plain text for the no-script tooltip.

    It names each platform's CPU: hosted runners are drawn from several CPU
    models, and a point on another CPU is not comparable with the one before.
    """
    trigger = TRIGGERS.get(run.get("trigger") or "")
    head = f'<div class="tip-head"><b class="mono">{esc(run["revision"][:7])}</b> · {esc(run["created_at"][:10])}'
    head += f" · {t(trigger)}</div>" if trigger else "</div>"
    title = f'<div class="tip-title">{esc(run["title"])}</div>' if run.get("title") else ""
    rows, plain = [], [run["revision"][:7], run["created_at"][:10], run.get("title") or ""]
    for platform in platforms:
        for variant, engine in configs:
            item = _latest_item(run, model, variant, platform, mode, engine)
            if item is None:
                continue
            rows.append(f'<tr class="{_tags(platform, variant, engine)}"><td><i class="swatch c-{platform}" '
                        f'aria-hidden="true"></i>{LABELS.get(platform, platform)} {_config_label(variant, engine)}'
                        f'</td><td class="num">{float(item["rtf"]):.3f}</td></tr>')
            plain.append(f"{LABELS.get(platform, platform)} {variant}"
                         f"{'' if engine == 'portable' else ' ' + engine}: {float(item['rtf']):.3f}")
    body = (f'<table>{"".join(rows)}</table>' if rows
            else f'<p class="quiet">{t("not measured in this run")}</p>')
    machines = []
    for platform in platforms:
        cpu = _cpu(run, platform)
        if not cpu:
            continue
        moved = _moved(run, previous, platform)
        flag = f' <b class="tip-moved">{t("CPU changed")}</b>' if moved else ""
        machines.append(f'<li class="p-{platform}"><i class="swatch c-{platform}" aria-hidden="true"></i>'
                        f'{esc(cpu)}{flag}</li>')
        plain.append(f"{LABELS.get(platform, platform)} CPU: {cpu}" + (" (changed)" if moved else ""))
    if machines:
        body += f'<ul class="tip-machines">{"".join(machines)}</ul>'
    if mode == "clip" and rows and _legacy(run):
        body += f'<p class="quiet">{t(LEGACY_NOTE)}</p>'
        plain.append(LEGACY_NOTE)
    return head + title + body, "\n".join(line for line in plain if line)


def _chart(runs: list[dict], model: str, mode: str, configs: list[tuple[str, str]],
           platforms: list[str]) -> str:
    width, height, left, right, top, bottom = 520, 200, 40, 28, 12, 38
    # Past CHART_RUNS, the oldest run stays as the baseline and the newest fill the rest.
    gap = len(runs) > CHART_RUNS
    if gap:
        runs = [runs[0], *runs[-(CHART_RUNS - 1):]]
    values = [rtf for p in platforms for v, e in configs for _, rtf in _series(runs, model, v, p, mode, e)]
    ceiling = max([RTF_BUDGET, *values]) * 1.12
    span = max(1, len(runs) - 1)
    plot = width - left - right

    def x(index: int) -> float:
        return left + plot * (index / span if len(runs) > 1 else 0.5)

    def y(value: float) -> float:
        return top + (height - top - bottom) * (1 - value / ceiling)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(model)}: '
             f'RTF per run on each platform ({esc(mode)})">']
    for tick in [ceiling * i / 4 for i in range(5)]:
        parts.append(f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}"/>')
        parts.append(f'<text class="axis" x="{left - 6}" y="{y(tick) + 3.5:.1f}" text-anchor="end">{tick:.2f}</text>')
    parts.append(f'<line class="budget" x1="{left}" x2="{width - right}" y1="{y(RTF_BUDGET):.1f}" '
                 f'y2="{y(RTF_BUDGET):.1f}"/>')
    parts.append(f'<text class="budget-label" x="{width - right}" y="{y(RTF_BUDGET) - 5:.1f}" '
                 f'text-anchor="end"><tspan data-i18n="budget">budget</tspan> {RTF_BUDGET}</text>')
    base = height - bottom
    for i in range(len(runs)):
        parts.append(f'<line class="tick" x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{base}" y2="{base + 4}"/>')
        parts.append(f'<text class="axis" x="{x(i):.1f}" y="{base + 15}" text-anchor="middle">'
                     f'{esc(runs[i]["revision"][:7])}</text>')
    if gap:
        # The runs left out lie between the baseline and the newest ones.
        parts.append(f'<text class="axis gap-mark" x="{(x(0) + x(1)) / 2:.1f}" y="{base + 4}" '
                     f'text-anchor="middle">⋯</text>')
    if runs:
        caption = GAP_CAPTION if gap else CAPTION
        parts.append(f'<text class="axis-caption" x="{left + plot / 2:.1f}" y="{height - 4}" text-anchor="middle">'
                     f'<tspan data-i18n="{esc(caption)}">{esc(caption)}</tspan></text>')
    for platform in platforms:
        for variant, engine in configs:
            points = _series(runs, model, variant, platform, mode, engine)
            if not points:
                continue
            tags = _tags(platform, variant, engine)
            line = f"line c-{platform}{_line_class(variant, engine)} {tags}"
            if gap and len(points) > 1 and points[0][0] == 0:
                # Across the skipped runs: a faint link, not a trend.
                (i0, v0), (i1, v1) = points[:2]
                parts.append(f'<line class="{line} gap-link" x1="{x(i0):.1f}" y1="{y(v0):.1f}" '
                             f'x2="{x(i1):.1f}" y2="{y(v1):.1f}" style="stroke-width: 1; stroke-dasharray: 1 4; opacity: 0.45"/>')
                points_drawn = points[1:]
            else:
                points_drawn = points
            path = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in points_drawn)
            parts.append(f'<polyline class="{line}" points="{path}"/>')
            for i, v in points:
                # A ring where this platform's runner came with another CPU than the point before.
                if i > 0 and _moved(runs[i], runs[i - 1], platform):
                    parts.append(f'<circle class="dot moved c-{platform} {tags}" cx="{x(i):.1f}" '
                                 f'cy="{y(v):.1f}" r="4"/>')
                else:
                    parts.append(f'<circle class="dot c-{platform} {tags}" cx="{x(i):.1f}" '
                                 f'cy="{y(v):.1f}" r="2.75"/>')
    # One hover band per run, over the whole plot height: its revision, date, title and values.
    band = plot / max(1, len(runs)) if len(runs) > 1 else plot
    for i, run in enumerate(runs):
        markup, plain = _run_tip(run, model, mode, configs, platforms, runs[i - 1] if i else None)
        x0 = max(left, x(i) - band / 2)
        x1 = min(width - right, x(i) + band / 2)
        parts.append(f'<rect class="hit" x="{x0:.1f}" y="{top}" width="{x1 - x0:.1f}" height="{base - top}" '
                     f'data-tip="{esc(markup)}"><title>{esc(plain)}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _rtf_cell(item: dict | None, variant: str, platform: str) -> str:
    if item is None:
        return f'<td class="num p-{platform} quiet">—</td>'
    rtf = float(item["rtf"])
    over = " is-over" if variant == "default" and rtf >= RTF_BUDGET else ""
    detail = []
    if item.get("cpu_per_audio") is not None:
        detail.append(f"CPU time / audio {float(item['cpu_per_audio']):.3f}")
    threads = item.get("frame_block_intra_op_threads") if item.get("frame_block_hops") else item.get("intra_op_threads")
    if threads:
        detail.append(f"{threads} thread{'s' if threads != 1 else ''}")
    title = f' title="{esc(" · ".join(detail))}"' if detail else ""
    return f'<td class="num p-{platform}{over}"{title}>{rtf:.3f}</td>'


def _configs(runs: list[dict], model: str, mode: str) -> list[tuple[str, str]]:
    found = set()
    for run in runs:
        for summary in run["platforms"].values():
            for item in summary["results"]:
                if item["model_id"] == model and _mode(item) == mode:
                    found.add((item["variant"], _engine(item)))
    return _config_order(found)


def _mode_view(model: str, mode: str, runs: list[dict], platforms: list[str]) -> str:
    latest = runs[-1] if runs else None
    configs = _configs(runs, model, mode)
    if not configs:
        return (f'<div class="mode-view m-{mode}"><p class="empty-mode quiet">'
                f'{t("No measurement in this mode yet.")}</p></div>')
    head = "".join(f'<th class="num p-{p}">{LABELS[p]}</th>' for p in platforms)
    rows = "".join(
        f'<tr class="{_tags(None, v, e)}"><td>{_config_label(v, e)}</td>'
        + "".join(_rtf_cell(_latest_item(latest, model, v, p, mode, e), v, p) for p in platforms) + "</tr>"
        for v, e in configs
    )
    # What infer() gives an application: the companion on its own threads. Shown, not charted,
    # and only beside the whole-clip rows it belongs to.
    for v, e in configs if mode == "clip" else ():
        items = {p: _parallel_item(latest, model, v, p, e) for p in platforms}
        threads = max((item.get("frame_block_intra_op_threads") or 0 for item in items.values() if item), default=0)
        if not threads:
            continue
        cells = "".join(_rtf_cell(item, "", p) for p, item in items.items())
        rows += (f'<tr class="{_tags(None, v, e)} reference-row"><td class="quiet">{_config_label(v, e)} · '
                 f'{t("reference")}, {t("up to")} {threads} {t("threads")}</td>{cells}</tr>')
    # How far each int8 graph landed from the float one on each runner's CPU.
    for v in _variant_order({v for v, _ in configs}):
        items = {p: _latest_item(latest, model, v, p, mode) for p in platforms}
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
        rows += (f'<tr class="v-{esc(v)} int8-row"><td class="quiet">{esc(v)} · {t("int8 vs float")}</td>'
                 + "".join(cells) + "</tr>")
    return f"""<div class="mode-view m-{mode}">
<figure class="chart">{_chart(runs, model, mode, configs, platforms)}</figure>
<div class="mini-wrap"><table class="table mini"><caption class="caps">{t(MODE_CAPTIONS[mode])}</caption>
<thead><tr><th>{t("variant")}</th>{head}</tr></thead><tbody>{rows}</tbody></table></div></div>"""


def _card(model: str, info: dict, variants: list[str], runs: list[dict], platforms: list[str],
          links: Links, modes: list[str]) -> str:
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
                    if (item := headline_item(latest, model, p)) and item.get("latency_ms") is not None),
                   None)
    if latency is not None:
        facts.append(f'<div><dt>{t("Look-ahead")}</dt><dd class="mono">{latency:.0f} ms</dd></div>')
    for key, value in (info.get("recommended_inference") or {}).items():
        facts.append(f'<div><dt>{esc(key)}</dt><dd class="mono">{esc(value)}</dd></div>')

    views = "".join(_mode_view(model, mode, runs, platforms) for mode in modes)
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
{views}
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
.swatch.dot { background: repeating-linear-gradient(90deg, var(--ink-2) 0 2px, transparent 2px 5px); }
.model-grid.bench { grid-template-columns: repeat(auto-fill, minmax(min(100%, 400px), 1fr)); }
.artifacts { display: grid; gap: 4px; margin: 10px 0 0; padding: 10px 0 0; list-style: none; border-top: 1px solid var(--line);
  font-size: var(--text-small); }
.artifacts li { display: grid; grid-template-columns: 4.5em 4.8em minmax(0, 1fr); gap: 8px; align-items: baseline; }
.variant-name { color: var(--ink); font-weight: 500; }
.artifact-note { color: var(--ink-2); line-height: 1.4; }
.chart { margin: 12px 0 0; }
.chart svg { width: 100%; height: auto; }
.chart .grid { stroke: var(--line); stroke-width: 1; }
.chart .axis { fill: var(--ink-3); font-family: var(--font-mono); font-size: 10.5px; }
.chart .budget { stroke: var(--bad); stroke-width: 1.25; stroke-dasharray: 2 4; }
.chart .budget-label { fill: var(--bad); font-family: var(--font-mono); font-size: 10.5px; }
.chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.chart .line.alt { stroke-dasharray: 6 4; }
.chart .line.native { stroke-dasharray: 1.5 3.5; stroke-linecap: round; }
.chart .line.alt.native { stroke-dasharray: 7 3 1.5 3; }
.chart .tick { stroke: var(--line-strong); stroke-width: 1; }
.chart .gap-mark { font-size: 13px; }
/* Two classes beyond .dot.c-*, so the hollow fill wins wherever the rules sit. */
.chart .dot.moved.c-linux { fill: var(--canvas); stroke: var(--linux); stroke-width: 1.75; }
.chart .dot.moved.c-macos { fill: var(--canvas); stroke: var(--macos); stroke-width: 1.75; }
.chart .dot.moved.c-windows { fill: var(--canvas); stroke: var(--windows); stroke-width: 1.75; }
.chart-tip .tip-machines { margin: 6px 0 0; padding: 6px 0 0; list-style: none; border-top: 1px solid var(--line);
  color: var(--ink-2); }
.chart-tip .tip-moved { color: var(--bad); font-weight: 500; }
.swatch.ring { width: 8px; height: 8px; border: 1.75px solid var(--ink-2); border-radius: 50%; background: none; }
.chart .axis-caption { fill: var(--ink-3); font-size: 10.5px; }
.chart .hit { fill: transparent; cursor: crosshair; }
.chart .hit:hover { fill: var(--ink); fill-opacity: 0.06; }
.chart-tip { position: fixed; z-index: 50; max-width: 320px; padding: 8px 10px; pointer-events: none;
  color: var(--ink); background: var(--canvas); border: 1px solid var(--line-strong);
  border-radius: var(--radius-panel); box-shadow: var(--shadow-raised); font-size: var(--text-small); }
.chart-tip .tip-head { color: var(--ink-2); }
.chart-tip .tip-title { margin-top: 2px; font-weight: 500; line-height: 1.35; }
.chart-tip table { margin-top: 6px; border-collapse: collapse; }
.chart-tip td { padding: 1px 0; } .chart-tip td.num { padding-left: 14px; font-family: var(--font-mono); text-align: right; }
.chart-tip .swatch { margin-right: 6px; vertical-align: middle; }
.chart-tip p { margin: 6px 0 0; }
.table tr.reference-row td { color: var(--ink-3); }
.empty-mode { margin: 12px 0 0; font-size: var(--text-small); }
.mode-note { margin: 0 0 12px; color: var(--ink-2); font-size: var(--text-small); }
main[data-mode="stream"] .m-clip, main[data-mode="clip"] .m-stream { display: none; }
.chart .line.c-linux { stroke: var(--linux); } .chart .dot.c-linux { fill: var(--linux); }
.chart .line.c-macos { stroke: var(--macos); } .chart .dot.c-macos { fill: var(--macos); }
.chart .line.c-windows { stroke: var(--windows); } .chart .dot.c-windows { fill: var(--windows); }
.mini-wrap { margin-top: 8px; overflow-x: auto; }
.table.mini td:first-child { white-space: normal; }
.table caption { padding-bottom: 4px; text-align: left; }
.table td.is-over { color: var(--bad); font-weight: 600; }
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
main.hide-e-portable .e-portable, main.hide-e-native-ssm .e-native-ssm,
main.hide-e-native-frame .e-native-frame { display: none; }
@media (max-width: 760px) {
  .artifacts li { grid-template-columns: 4.5em minmax(0, 1fr); }
  .artifacts .artifact-note { grid-column: 1 / -1; }
  .table.mini th, .table.mini td { padding-left: 6px; padding-right: 6px; }
}
"""

TOGGLES = """
(() => {
const main = document.querySelector("main");
for (const chip of document.querySelectorAll("[data-toggle]")) {
  chip.addEventListener("click", () => {
    const on = chip.getAttribute("aria-pressed") !== "true";
    chip.setAttribute("aria-pressed", String(on));
    chip.classList.toggle("is-active", on);
    main.classList.toggle("hide-" + chip.dataset.toggle, !on);
  });
}
// One way of running at a time; without this script both are shown.
const modes = [...document.querySelectorAll("[data-mode]")];
function setMode(mode) {
  main.dataset.mode = mode;
  for (const button of modes) button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
}
for (const button of modes) button.addEventListener("click", () => setMode(button.dataset.mode));
if (modes.length) setMode(modes[0].dataset.mode);
// A run's revision, date, title and values, beside the pointer. The SVG
// title stays as the tooltip when this script does not run.
const tip = document.createElement("div");
tip.className = "chart-tip";
tip.hidden = true;
main.append(tip);
function place(event) {
  const pad = 14;
  const box = tip.getBoundingClientRect();
  let x = event.clientX + pad, y = event.clientY + pad;
  if (x + box.width > window.innerWidth - 8) x = event.clientX - box.width - pad;
  if (y + box.height > window.innerHeight - 8) y = event.clientY - box.height - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
for (const hit of document.querySelectorAll(".chart .hit")) {
  hit.querySelector("title")?.remove();
  hit.addEventListener("pointerenter", (event) => {
    tip.innerHTML = hit.dataset.tip;
    for (const el of tip.querySelectorAll("[data-i18n]")) el.textContent = window.PureSoundSite.tr(el.dataset.i18n);
    tip.hidden = false;
    place(event);
  });
  hit.addEventListener("pointermove", place);
  hit.addEventListener("pointerleave", () => { tip.hidden = true; });
}
})();
"""


def render(history: dict, links: Links) -> str:
    runs = history["runs"]
    cards_info = history.get("models", {})
    platforms = [p for p in LABELS if any(p in run["platforms"] for run in runs)]
    models: dict[str, list[str]] = {}
    engines_seen, modes_seen = set(), set()
    for run in runs:
        for summary in run["platforms"].values():
            for item in summary["results"]:
                variants = models.setdefault(item["model_id"], [])
                if item["variant"] not in variants:
                    variants.append(item["variant"])
                engines_seen.add(_engine(item))
                modes_seen.add(_mode(item))
    latest = runs[-1] if runs else None
    tasks = sorted({cards_info.get(m, {}).get("task", "") for m in models} - {""})
    roles = sorted({r for m in models for r in cards_info.get(m, {}).get("roles", [])},
                   key=lambda role: (role != "default", role))
    variants_all = _variant_order({v for vs in models.values() for v in vs})
    engines_all = [e for e in ENGINES if e in engines_seen] + sorted(engines_seen - set(ENGINES))
    # Frame by frame first: it is how a live session runs and what the budget is for.
    modes = [m for m in MODES if m in modes_seen] or ["stream"]

    def order(model: str) -> tuple:
        info = cards_info.get(model, {})
        return (info.get("task", ""), "default" not in info.get("roles", []), model)

    cards = "".join(_card(m, cards_info.get(m, {}), models[m], runs, platforms, links, modes)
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
    engine_chips = "".join(
        f'<button type="button" class="chip is-active" aria-pressed="true" data-toggle="e-{esc(e)}">'
        f'<i class="swatch{" dot" if e != "portable" else " solid"}" aria-hidden="true"></i>'
        f'{t(ENGINES.get(e, e))}</button>'
        for e in engines_all
    )
    mode_buttons = "".join(
        f'<button type="button" aria-pressed="{str(i == 0).lower()}" data-mode="{m}">{t(MODES[m])}</button>'
        for i, m in enumerate(modes)
    )

    summary = ""
    if latest:
        head = "".join(f'<th class="num p-{p}">{LABELS[p]}</th>' for p in platforms)
        rows = []
        for mode in modes:
            for model in sorted(models, key=order):
                for variant, engine in _configs([latest], model, mode):
                    cells = "".join(_rtf_cell(_latest_item(latest, model, variant, p, mode, engine), variant, p)
                                    for p in platforms)
                    rows.append(f'<tr data-model="{esc(model)}" class="m-{mode} {_tags(None, variant, engine)}">'
                                f'<td class="mono">{esc(model)}</td><td>{_config_label(variant, engine)}</td>'
                                f'<td>{t(MODES[mode])}</td>{cells}</tr>')
        machines = "".join(
            f'<div class="stat p-{p}"><span>{LABELS.get(p, p)}</span><strong>{esc(s["machine"].get("cpu"))}</strong>'
            f'<small>{esc(s["machine"].get("logical_cpus"))} {t("logical CPUs")} · onnxruntime '
            f'{esc(s["machine"].get("onnxruntime"))}'
            + (f' · {esc(s["machine"].get("ci_image"))}' if s["machine"].get("ci_image") else "")
            + "</small></div>"
            for p, s in sorted(latest["platforms"].items(),
                               key=lambda kv: list(LABELS).index(kv[0]) if kv[0] in LABELS else len(LABELS))
        )
        title = f' · {esc(latest["title"])}' if latest.get("title") else ""
        summary = f"""<section class="panel panel-pad summary">
<div class="panel-title"><h2>{t("Latest run")}</h2><code class="quiet">{esc(latest["revision"][:12])} · {esc(latest["created_at"][:10])}{title}</code></div>
<div class="machines">{machines}</div>
<div class="scroll"><table class="table"><thead><tr><th>{t("model")}</th><th>{t("variant")}</th><th>{t("mode")}</th>{head}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<p class="panel-help">{t("Values above the budget are red.")}</p>
</section>"""

    latest_state = (f'<span class="state is-ok"><span class="mono">{esc(latest["revision"][:7])}</span>'
                    f' · {esc(latest["created_at"][:10])}</span>') if latest else ""
    variant_rules = "".join(f"main.hide-v-{esc(v)} .v-{esc(v)} {{ display: none; }}" for v in variants_all)
    clip_note = f'<p class="mode-note m-clip">{t(CLIP_NOTE)}</p>' if "clip" in modes else ""

    body = f"""<header class="page-header">
<div class="page-heading"><h1>{t("Inference benchmarks")}</h1><p class="page-desc">{t(INTRO)}</p></div>
<div class="page-actions">{latest_state}</div>
</header>
<div class="toolbar" id="filters">
<label class="search-field"><span aria-hidden="true">⌕</span><input id="q" type="search" autocomplete="off"
 placeholder="Search models" aria-label="Search models" data-i18n-attr="placeholder,aria-label"></label>
<div class="filter-group"><span class="caps">{t("Mode")}</span><div class="segmented" role="group" aria-label="Mode">{mode_buttons}</div></div>
<div class="filter-group"><span class="caps">{t("Task")}</span><div class="segmented" role="group" aria-label="Task">{segmented("task", tasks, TASKS)}</div></div>
<div class="filter-group"><span class="caps">{t("Role")}</span><div class="segmented" role="group" aria-label="Role">{segmented("role", roles, {})}</div></div>
<div class="filter-group"><span class="caps">{t("Platforms")}</span><div class="chip-row" role="group" aria-label="Platforms">{platform_chips}</div></div>
<div class="filter-group"><span class="caps">{t("Variants")}</span><div class="chip-row" role="group" aria-label="Variants">{variant_chips}</div></div>
<div class="filter-group"><span class="caps">{t("Engines")}</span><div class="chip-row" role="group" aria-label="Engines">{engine_chips}</div></div>
<span class="toolbar-count" id="count">{len(models)} of {len(models)} models</span>
</div>
{clip_note}
<div class="model-grid bench" id="grid">{cards or f'<div class="empty-state">{t("No runs yet.")}</div>'}
<div class="empty-state" id="no-match" hidden>{t("No models match these filters.")}</div></div>
{summary}
<p class="footnote">{t("Measured by")} <code>puresound models benchmark</code> · <span class="swatch dash" aria-hidden="true"></span> {t("flash dashed")} · <span class="swatch dot" aria-hidden="true"></span> {t("native dotted")} · <span class="swatch ring" aria-hidden="true"></span> {t(MOVED_NOTE)}</p>
<p class="footnote">{t(NATIVE_FRAME_NOTE)}</p>"""
    return page(title="Benchmarks", active="benchmarks.html", body=body, repository=links.repository,
                extra_css=CSS + variant_rules, extra_js=FILTER_SCRIPT + TOGGLES, zh=ZH_TW)
