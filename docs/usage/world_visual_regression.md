# Acoustic World visual regression

[繁體中文](world_visual_regression.zh-TW.md)

Run the browser checks against a running local Playground with the sample scenes available. Playwright and Chromium are development dependencies for this check. Pillow is required to compare screenshots against a baseline.

```sh
python -m pip install playwright Pillow
python -m playwright install chromium
puresound web --host 127.0.0.1 --port 7860 --no-history
```

In a second terminal at the project root, capture screenshots and check the layout.

```sh
python -m tools.check_world_visuals --output /tmp/world-visuals
```

The check covers 12 combinations of width (1440, 1024 and 390 px), language (English and Traditional Chinese) and theme (light and dark). Each combination captures the full viewport and three panels (48 images total). Panel captures hide sticky navigation only during the screenshot. The panels include the scene editor with V2 enabled, the acoustic analysis with RIR, ETC and EDC plots, and the heatmap. Browser geometry checks catch horizontal overflow and overlapping sibling controls, metrics or charts. The checks verify the desktop labels and exercise heatmap selection by mouse and keyboard. On mobile the tool also verifies that the editor expands, Escape closes it, focus returns to the trigger, and the playhead position is retained. The command returns a nonzero status on a layout failure, missing baseline or excessive pixel differences.

After reviewing the images, keep a copy of the approved captures as a baseline. Use the same Chromium version, operating system and fonts. Pixel comparison ignores per-channel changes of up to 12 and allows up to 0.5% of pixels to differ by default. To specify a different server or an existing browser binary, pass `--url` or `--browser-path`.

```sh
python -m tools.check_world_visuals \
  --baseline /tmp/world-visuals-approved --output /tmp/world-visuals-current
```
