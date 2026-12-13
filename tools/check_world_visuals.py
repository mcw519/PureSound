"""Capture and check the Acoustic World layout in Chromium."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

from playwright.sync_api import Browser, Page, expect, sync_playwright


VIEWPORTS = ((1440, 1000), (1024, 900), (390, 844))
LOCALES = ("en", "zh-TW")
THEMES = ("light", "dark")
SECTIONS = {
    "editor": "#world-scene .world-stage",
    "analysis": "#world-analysis",
    "heatmap": "#world-analysis",
}

PLAN_LABELS = "#world-plan :is(.world-axis-label, .world-near-label, .world-mic text, .world-now text)"
# These groups contain peer elements that should stay separated when wrapped.
PEERS = (
    ".world-stage .world-heading > *",
    ".world-stage .world-result-actions > *",
    ".world-stage .world-edit-actions > *",
    ".world-stage .world-transport > *",
    ".world-stage .world-track > *",
    ".world-stage .world-mix > *",
    ".world-analysis-toolbar > *",
    ".world-analysis-path-controls > *",
    ".world-analysis-metrics > div",
    "#world-analysis-content .world-analysis-curve",
)


def layout_errors(page: Page, section: str) -> list[str]:
    prefixes = (".world-stage",) if section == "editor" else (".world-analysis", "#world-analysis")
    groups = tuple(group for group in PEERS if group.startswith(prefixes))
    return page.evaluate(
        """({region, groups, planLabels}) => {
            const errors = [];
            const root = document.documentElement;
            if (root.scrollWidth > root.clientWidth + 1) {
                errors.push(`Page overflows horizontally: ${root.scrollWidth}px > ${root.clientWidth}px`);
            }
            const area = document.querySelector(region).getBoundingClientRect();
            if (area.left < -1 || area.right > root.clientWidth + 1) {
                errors.push(`Panel extends beyond viewport: ${region}`);
            }
            for (const group of groups) {
                const byParent = new Map();
                for (const element of document.querySelectorAll(group)) {
                    const rect = element.getBoundingClientRect();
                    if (!rect.width || !rect.height || !element.checkVisibility()) continue;
                    const parent = group === planLabels ? element.closest("svg") : element.parentElement;
                    const peers = byParent.get(parent) ?? [];
                    peers.push({rect, label: element.id || element.textContent.trim().slice(0, 32)});
                    byParent.set(parent, peers);
                }
                for (const peers of byParent.values()) {
                    peers.forEach(({rect, label}, index) => {
                        for (const {rect: other, label: second} of peers.slice(index + 1)) {
                            const x = Math.min(rect.right, other.right) - Math.max(rect.left, other.left);
                            const y = Math.min(rect.bottom, other.bottom) - Math.max(rect.top, other.top);
                            if (x > 1 && y > 1) errors.push(`Overlapping items in ${group}: ${label} / ${second}`);
                        }
                    });
                }
            }
            return errors;
        }""",
        {
            "region": SECTIONS[section],
            "groups": (*groups, PLAN_LABELS) if section == "editor" else groups,
            "planLabels": PLAN_LABELS,
        },
    )


def changed_fraction(reference: Path, actual: Path) -> float:
    """Ignore antialiasing changes of at most 12 levels per RGB channel."""
    from PIL import Image, ImageChops

    with Image.open(reference) as expected, Image.open(actual) as captured:
        if expected.size != captured.size:
            return 1.0
        delta = ImageChops.difference(expected.convert("RGB"), captured.convert("RGB"))
        red, green, blue = delta.split()
        strongest = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        return sum(strongest.histogram()[13:]) / (captured.width * captured.height)


def capture(
    browser: Browser,
    args: argparse.Namespace,
    size: tuple[int, int],
    locale: str,
    theme: str,
) -> list[str]:
    width, height = size
    context = browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=1,
        locale=locale,
        color_scheme=theme,
        reduced_motion="reduce",
        has_touch=width == 390,
    )
    # Apply the same saved preferences as a normal browser before first paint.
    context.add_init_script(
        f"localStorage.setItem('puresound.lang', '{locale}');"
        f"localStorage.setItem('puresound.theme', '{theme}');"
    )
    prefix = f"{width}-{locale}-{theme}"
    issues = []
    try:
        page = context.new_page()
        page.set_default_timeout(15_000)
        page.goto(args.url)
        expect(page.locator("#world-plan [data-mic='0']")).to_be_visible()
        expect(page.locator("html")).to_have_attribute("lang", "zh-Hant-TW" if locale == "zh-TW" else "en")
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        renderer = page.locator("#world-renderer")
        if not renderer.is_visible():
            page.locator("[data-inspector-toggle='world']").click()
        renderer.select_option("v2")
        if width < 1100 and renderer.is_visible():
            page.locator("[data-inspector-toggle='world']").click()
            expect(page.locator("#inspector-backdrop")).to_be_hidden()
        expect(page.locator("#world-rt60.is-pending")).to_have_count(0)
        page.evaluate("document.fonts.ready")

        def snapshot(section: str) -> None:
            name = f"{prefix}-{section}"
            target = args.output / f"{name}.png"
            if section == "viewport":
                page.evaluate("window.scrollTo(0, 0)")
                page.screenshot(path=target, animations="disabled")
            else:
                issues.extend(f"{name}: {error}" for error in layout_errors(page, section))
                # Capture the entire panel without sticky navigation covering its top.
                page.locator(SECTIONS[section]).screenshot(
                    path=target, animations="disabled",
                    style=".mobile-bar, .page-header { visibility: hidden !important; }",
                )
            if args.baseline:
                reference = args.baseline / target.name
                if not reference.is_file():
                    issues.append(f"{name}: missing baseline {reference}")
                else:
                    fraction = changed_fraction(reference, target)
                    if fraction > args.max_changed_fraction:
                        issues.append(f"{name}: {fraction:.2%} of pixels changed")

        snapshot("viewport")
        snapshot("editor")
        if width == 1440:
            expect(page.locator("#world-plan .world-now text")).to_have_count(3)
            expect(page.locator("#world-plan .world-mic text")).to_be_visible()
            expect(page.locator("#world-plan .world-near-label")).to_be_visible()
        if width == 390:
            expect(page.locator(".world-tips")).not_to_have_attribute("open", "")
            expect(page.locator("#world-plan .world-now text, #world-plan .world-near-label")).to_have_count(0)
            page.locator('[data-track="0"] [data-frame="2"]').press("Enter")
            expect(page.locator('#world-plan [data-key="0:2"][aria-pressed="true"] text')).to_have_text("3")
            page.locator('[data-track="0"] [data-frame="0"]').press("Enter")
            timeline = page.locator("#world-timeline")
            timeline.press("ArrowRight")
            current_time = timeline.input_value()
            if float(current_time) <= 0:
                raise AssertionError("Timeline did not move")
            page.locator("#world-expand").click()
            expanded = page.locator("#world-expanded")
            expect(expanded).to_be_visible()
            expect(expanded.locator("#world-plan")).to_be_visible()
            expect(timeline).to_have_value(current_time)
            page.keyboard.press("Escape")
            expect(expanded).to_be_hidden()
            expect(page.locator("#world-scene > .world-stage")).to_be_visible()
            expect(page.locator("#world-expand")).to_be_focused()
            expect(timeline).to_have_value(current_time)
        page.locator("#world-analysis summary").click()
        expect(page.locator("#world-analysis-content .world-analysis-curve")).to_have_count(3)
        snapshot("analysis")
        page.locator("#world-analysis-view").select_option("map")
        page.locator("#world-analysis-update").click()
        expect(page.locator("#world-analysis-content .analysis-map-cell").first).to_be_visible()
        snapshot("heatmap")
        cell = page.locator('[data-map-cell="3,3"]')
        cell.click()
        readout = page.locator("[data-analysis-map-value]")
        expect(readout).to_have_text(cell.get_attribute("aria-label"))
        cell.press("ArrowRight")
        neighbor = page.locator('[data-map-cell="4,3"]')
        expect(neighbor).to_be_focused()
        neighbor.press("Enter")
        expect(readout).to_have_text(neighbor.get_attribute("aria-label"))
    finally:
        context.close()
    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860/#/world")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="compare with captures from an approved run")
    parser.add_argument("--max-changed-fraction", type=float, default=0.005)
    parser.add_argument("--browser-path", type=Path, help="use an installed Chromium executable")
    args = parser.parse_args()
    if not 0 <= args.max_changed_fraction <= 1:
        parser.error("--max-changed-fraction must be between 0 and 1")
    if args.baseline and (
        not args.baseline.is_dir() or args.output.resolve() == args.baseline.resolve()
    ):
        parser.error("--baseline must be an existing directory distinct from --output")
    args.output.mkdir(parents=True, exist_ok=True)
    issues = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.browser_path)
        for size, locale, theme in product(VIEWPORTS, LOCALES, THEMES):
            name = f"{size[0]}-{locale}-{theme}"
            try:
                errors = capture(browser, args, size, locale, theme)
            except Exception as exc:
                errors = [f"{name}: {exc}"]
            issues.extend(errors)
            print(f"{name} {'FAIL' if errors else 'OK'}", flush=True)
    for issue in issues:
        print(issue)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
