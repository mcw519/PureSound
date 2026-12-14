# Acoustic world

[繁體中文](world.zh-TW.md)

`puresound web` → **Acoustic world** (`#/world`) places up to eight talkers and
noise sources in a room — each standing still or moving — renders what one
microphone picks up, runs an enhancement model on it and scores the result
against the reference its task calls for. A limit
map repeats the render over a grid of two parameters. The renderer is described
in [moving-source rendering](../algorithms/audio/dynamic_scene.md).

See the [development roadmap](../architecture/acoustic_world_roadmap.md) for planned work and acceptance criteria.

Use the controls above the floor plan to undo or redo up to 50 scene edits
or duplicate the selected source. The copy starts with the same recording
and trajectory and can be edited independently. Outside input fields, press
Ctrl/Cmd+Z to undo and add Shift to redo. Reloading clears history. Export
JSON to save the scene or download a rendered package to include recordings.

Choose **Full screen** to expand the current editor. Exit with the same button
or Escape. The playhead, selection and undo history stay in place. Select a
track name to leave the expanded view and open its settings. On phones,
open **Editing tips** for gestures. The readout below the preview shows
the selected source key, orientation and near radius. If several keys share
one location, select the desired key in the track to see its number on the plan.

Every setting and score has a **?** beside it. Point at it, focus it with the
keyboard or tap it to read what it does in plain words; the tips beside the
scores also mark where this render's value falls on its usual range and which
end is better.

[Failure search and training data](world_regression.md) · [Visual regression](world_visual_regression.md)

## Build a scene

Pick a **Starting point** in Settings:

| Preset | What happens |
| --- | --- |
| Walk up and away | The target talker walks to the microphone and back; another talker stands still. |
| Swap near and far | The two talkers cross the room, trading the near and far positions. |
| Turn while talking | The target talker stays put and turns away from the microphone and back. |
| Walk behind a screen | The target talker walks behind a screen that blocks the direct sound. |
| Busy room | The target talker walks past two other talkers who stand still; a fan runs and a humming machine crosses the room. |
| Typing during a call | A seated talker speaks close to the microphone with a keyboard just below it. |
| Rain by the window | The talker approaches and retreats as traffic passes a rainy window. |
| Café conversation | A second voice joins over nearby dishes and background chatter. |
| Phone interruption | A phone rings beside the microphone as the talker turns away. |
| Classroom footsteps | The teacher walks away while footsteps cross the classroom. |
| Three-way discussion | Two more voices enter from opposite sides at 25% and 55% of the scene. |

The audio selector offers eight English readers and twelve noises. Voices C–H come from [LibriSpeech test-clean](https://www.openslr.org/12/) (Panayotov et al., 2015, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Complete utterances are peak-normalized to −3 dBFS. See the recording IDs in `tools/build_world_voices.py`.

### Sources

**+ Talker** and **+ Noise** under **Sources** add a source, up to eight; at the
limit both are disabled and say so. A new source stands 1.5 m from the
microphone at the first free bearing — inside the room, outside obstacles and at
least 0.5 m from every other source's path — facing the microphone, with its own
audio (talkers take the speech samples in turn, noise the noise samples). **×**
removes a source; the last one stays.

Each source has a role:

| Role | Plays | Radiates |
| --- | --- | --- |
| Target talker | a person the model should keep | like a talker (`speech_human`) |
| Other talker | a person the model should remove, or keep in **All speech** | like a talker |
| Noise | a noise source | evenly (`omnidirectional`) |

A scene can hold several of each, or none of a role. Sources of one role share
its colour, each further one a lighter shade, and carry their ID on the plan, in
the 3-D view and in the deck.

**Stays still** keeps a source on one spot (one keyframe); turning it off adds a
keyframe at the end of the scene on the same spot, ready to drag. Noise can
move like any other source.

Every source follows keyframes: a time, a position and the direction it faces
(yaw, and pitch under **Height and pitch**). Edit them on the floor plan — drag a
numbered keyframe or the microphone; arrow keys nudge the focused one by 5 cm
(Shift: 25 cm), Enter selects it — or in the keyframe table under **Sources**.
The selected keyframe carries a round handle pointing where it faces: drag it to
turn the source (hold Shift for 15° steps), or press `[` and `]` on the focused
keyframe to turn it 5° at a time. A source that radiates evenly (noise) has none.
Double-click the floor to put the selected source there at the timeline's time:
a new keyframe, or the one already at that time moves. **Add keyframe at … s**
under a source adds one on the existing path, so nothing changes until it is
moved. Keyframes that share a spot share one handle ("1,3").

The plan draws the room to scale with a 1 m grid, the microphone, the near region
around it, obstacles, each path and where every source is at the timeline's
time. Under it, the readout gives each talker's distance, its angle off the
microphone and its near-region weight; when an obstacle stands between a source
and the microphone, the blocked line is drawn and the readout says so.

Choose a **Trajectory** for each source: **Linear**, **Smooth start and stop**
(`cubic_hermite`) or **Minimum jerk**. The eased options travel along the same
straight segment and stop at every keyframe; minimum jerk also smooths endpoint
acceleration. Their higher peak speeds count toward the 2 m/s limit.

With the V2 renderer, **Microphone path** adds receiver keyframes. Its first
row follows the microphone position and orientation in the room settings. Add
points from the current timeline position, edit their time, position and yaw or
pitch in the table, or select them on the plan. The microphone moves linearly
between points, at up to 2 m/s. The renderer checks room boundaries, obstacles
and source separation along the paths. This control is available only in V2.

Under **Sources**, Settings shows the selected source in full and each other one
as a line (role, gain, whether it moves); click a line, or a keyframe on the
plan, to switch.

### Obstacles

Enable V2 obstacle acoustics, select a door, window or partition and add
opening keys at the playhead. The bottom edge rises linearly from closed (0%)
to fully clear (100%). Click a timeline marker to seek. Keep trajectories
outside the closed volume. Opening a panel leaves room boundaries unchanged.

Advanced settings allow up to six reflection orders. With a late field,
pruning skips paths beyond the early fade. The optional modal model replaces
low-frequency late sound with rectangular modes at additional compute cost.


**+ Obstacle** above the plan puts a 1.8 m high screen between the microphone
and the selected source (where it is at the timeline's time), broadside to the
line between them: halfway, or at the nearest spot on that line that no source
stands in or walks through and no obstacle occupies, or beside the line when it
has none. A scene holds eight. On the plan, drag an
obstacle to move it and its corners to resize it, nudge it with the arrow keys
and remove it with Delete; it stays inside the room and at least 5 cm on a side.
**Obstacles** in Settings takes its position, width and depth, bottom and top
heights and its absorption, scattering and transmission, with either renderer.
A path that crosses an obstacle is marked and blocks the render.

Other settings:

- **Length** rescales the keyframe times so each keeps its share of the scene.
- **Seed** draws the room's materials (for the chosen **Room type**) and its
  reverberant tail. **Size** and **Microphone** are in metres.
  **Reverberation time (RT60)** under the room type lists the decay time per
  octave band from 125 Hz to 4 kHz:
  a Sabine estimate from the wall, floor and ceiling materials, without obstacles
  or air absorption. After an edit it is dimmed until the server has predicted it
  again.
- With the V2 renderer, air, surface-material, propagation and reverberant-tail
  controls are under **Advanced renderer settings**. **Adapt sampling to motion
  and occlusion** refines geometry and filter updates around motion changes and
  detected screen edges. It is optional; screen-edge detection samples interval
  endpoints and midpoints.
- V2 **Multi-edge prism diffraction** models detours around thick screens.
  Choose **3-D speech with torso shadow** under source directivity to attenuate
  downward rays through an approximate torso. These options affect server renders.
- In V2, **Compensate late energy by frequency band** adjusts late-field
  interpolation energy per band. **Spatially correlated reverberation** uses a
  shared plane-wave approximation of a diffuse field. Both are optional and
  apply when late reverberation is enabled.
- **Microphone electronics** offers ideal, smartphone, laptop, headset and
  conference presets, plus editable filters, self-noise, sensitivity, gain,
  AGC, saturation, clipping and quantization. Presets are illustrative and are
  not calibrated to specific hardware. Device processing happens after the
  shared scene peak normalization and before model inference. Device references
  use the same filters and the mixture's gain, including AGC. They exclude
  self-noise, saturation, clipping and quantization.
- **Reference** sets what each reference keeps of a talker's sound (below).
- **Near radius** sets the near-region reference (below).
- Each source has its audio (a sample or an upload), a gain, a start time and
  **Repeat complete clips** for talkers or **Loop the clip** for noise. Speech
  uses complete source utterances, not the speaker-verification half-clips.
  Only whole repetitions that fit after the start time are played; remaining
  time is silent, with propagation and reverberation preserved. If even one
  speech clip cannot fit, extend the scene, start earlier, or choose a shorter
  complete recording. Sample durations are shown in the selector. Noise can
  fill a partial final cycle. Loop seams get a 10 ms taper. `speaker-a-2` is a
  compatibility alias for the same full utterance as `speaker-a`, not a third
  independent voice. User uploads should themselves contain complete speech;
  the renderer does not infer sentence boundaries within recordings.

Problems are shown as you edit, against the same limits the server checks: a
keyframe outside the room, closer than 0.2 m to the microphone or inside an
obstacle, a path that crosses an obstacle, keyframe times out of order, a path
faster than 2 m/s. **Render** stays disabled, with the reason on its tooltip, until they are
fixed; the server's own check follows a moment after each edit.

### Scene and tracks

Drag a numbered point on the plan or a sphere in 3-D. A sphere selects the keyframe nearest the playhead, with ties going to the earlier key. Drag horizontally with Ctrl or Command to rotate, or vertically with Alt to change height. Hold Shift to snap to 0.1 m or 15°. In 3-D drag empty space to orbit. Edit obstacle bounds on the plan.

Select a track name to open its properties. Click a marker to seek, drag to retime it or use Left and Right for 10 ms steps. Shift snaps to 100 ms. The first pose stays at zero and adjacent keys cannot cross. V2 also shows moving microphone keys. Duplicate copies the selected source with its audio assignment. Undo and redo retain up to 50 edits in memory. Export scene JSON to keep the scene across sessions.

In **Obstacles**, choose a V2 **Obstacle material spectrum** to use the
assigned material for frequency-dependent transmission. The default uses
the saved broadband coefficients. Keep absorption plus transmission at or
below one at each frequency. The preview uses a simplified obstruction filter.

### Live preview and render quality

**Live preview** runs in a browser AudioWorklet on localhost or HTTPS. It follows the moving sources and microphone, approximating direct sound with distance gain, propagation delay, directionality, stereo panning and a low-pass filter behind obstacles. It omits reflected paths, the reverberant tail, microphone electronics and model inference. Use **S** for solo and **M** for mute. Multiple tracks can play solo together, and mute takes priority. **Loop preview** repeats the scene. Switch between **A · Dry** and **B · Spatial** at the same playback position. These controls never change the exported scene or scores.

For a V2 server render, **Standard** uses 10 ms geometry and 40 ms filter steps. **Reference** uses 5 ms and 20 ms, halves the late pose spacing to 0.5 m, samples turns every 30°, and uses 32 delay lines, order-6 FDN filters and a 257-tap air filter. Both presets use fixed sampling. They preserve materials, obstacle acoustics and the device. Changing a resolution parameter can show **Custom**. Scene JSON stores the effective settings. Reference is a denser numerical configuration, not measured ground truth.

For Voice Isolation, **Microphone mix-in** sets the share of the aligned microphone signal in the scored output (0–90%). The default is 10%. Set it to 0% to evaluate the model alone. For `world_render` and `world_sweep`, the optional top-level `dry_blend` is the model share, so 10% microphone uses `0.9` and 0% uses `1.0`. The result records the applied value in `model.dry_blend`.

You can keep editing during a single render. When the submitted scene, assets, model or comparison settings differ from the editor, the result is marked outdated and its scores stay hidden. Render again or explicitly restore the rendered scene and model. Limit-map sweeps still lock editing while they run.

## Render and listen

### Optional ai-coustics comparison

Install the application extra with `uv sync --extra cpu --extra aicoustics`, or
install `aic-sdk==3.3.0` into the server's existing environment. In Settings,
enable **Compare with ai-coustics**, enter the complete SDK key from the
ai-coustics developer platform, select a 16 kHz model and its enhancement
strength. Quail Voice Focus targets a primary speaker; Quail Multi Speaker and
Rook Multi Speaker retain multiple speakers. Use a reference policy appropriate
to the task when interpreting their scores.

The existing world job renders once. Both providers receive the exact same mono
mixture and common scene gain. The native Python SDK processes complete blocks,
flushes with silence and removes its queried audio delay, preserving the original
sample count. The player offers ai-coustics output and removed-component tracks;
all reference policies, transcript comparison and downloads work on these tracks.
The score table shows SI-SDR, improvement, STOI, PESQ, processing RTF and SDK
audio delay. Setup/download time is recorded separately from processing time;
these RTF values are individual runs, not hardware-independent benchmarks.

Sweeps run both providers on each cell. **Map comparison** selects PureSound,
ai-coustics or the SI-SDR difference (ai-coustics minus PureSound). Missing
comparison scores are not treated as silence or as a failed-model threshold.
An optional provider failure preserves the local result and explains the failure.
**Retry** reruns that cell's scene and both processors; re-running a saved
comparison cell requires entering the key again.

Keys stay in tab/job memory. They are omitted from history, saved requests,
scene JSON, ZIPs, reports and application error messages. No credential is read
from an environment variable as an automatic fallback: enabling comparison and
entering a key are explicit. The SDK executes audio locally on the server; model
downloads, authorization and metering use the network. Models are cached under
`~/.cache/puresound/ai-coustics`; `PURESOUND_AIC_CACHE` selects another directory.
Each call has a fresh processor, with cached weights shared between calls.
Reports include requested/resolved model IDs, checksum, SDK version, strength,
block size and delay. This adapter is confined to `puresound.web`; training and
sampling never invoke it.

Official references: [Python SDK](https://docs.ai-coustics.com/reference/sdk/language-bindings/python),
[model catalog](https://docs.ai-coustics.com/reference/sdk/models),
[credentials](https://docs.ai-coustics.com/models/get-started/authenticate-apps),
[delay alignment](https://docs.ai-coustics.com/reference/concepts/latency).

The player opens in **Listen** with larger track cards and waveforms. Use
**Visible tracks** to check the microphone, the pre-electronics **Ideal microphone**
track when device processing is enabled, model output, references or source
stems you want to compare. The browser remembers this combination for the player,
including after a reload. **Inspect audio** exposes spectrograms, zoom and analysis
tools without opening unchecked tracks. Clicking a card switches the audible
track at the same playback position. Unchecking the audible track switches to
another checked, loaded track; at least one track remains checked. The scores
and **Score against** are above the player.

When a matching render finishes, the plan is drawn lower,
with the timeline and the readout beside it on a wide window, so the scores and
the player fit under it; editing the scene brings back its full size.

After rendering, the 3-D view shows volume-driven ripples in each source's
colour. Their brightness and visible range follow that source's RMS level at
the microphone, on a shared −65 to −15 dBFS display scale. They include distance,
occlusion and reverberation, and are independent of the selected listening
track or playback boost. These are slowed visual cues, not simulated physical
wavefronts. Thin glowing shells replace wire grids; a fast attack and 100 ms
release soften level changes. Playback, pause and seeking share the audio clock; emitted ripples
stay at their earlier positions as a source moves. With reduced motion enabled,
only the source's glow changes. Before rendering, no audio ripples are shown.

**Render scene** (Ctrl+Enter) runs a cancellable job; progress shows under the
page header. Pick **None · room only** as the model to render without one; the
scores then describe the microphone itself.

**Score against** chooses the reference, and switching re-scores the same render:

- **Target talkers** — every source whose role is Target talker.
- **All speech** — every talker, target or not. The default for noise-suppression
  models.
- **Near region** — every talker inside the near radius, faded out across 0.2 m at
  its edge. The default for voice-isolation models.

Choosing a model, a preset or an imported scene, or opening a render from
History, picks the default again; without a model it is Target talkers when the
scene has one, else All speech. When a reference is silent — no target talker,
nobody near — the result reports how quiet the output is instead of SI-SDR.

**Reference** (Settings › Scene) sets what the references keep of each talker,
with the training pipeline's names; changing it needs a new render:

| Reference | Keeps |
| --- | --- |
| Early · direct + 50 ms (default) | the direct sound and the first 50 ms of reflections |
| Direct · direct + 6 ms | the direct sound and reflections arriving within 6 ms of it |
| Full · with reverberation | the complete room response including reverberation |
| Anechoic · dry | the dry clip aligned to the direct arrival |

Each window starts at the direct arrival of each emission. With microphone
electronics enabled, open **Visible tracks** to compare **Target · acoustic**
before electronics with **Target · device** used for scoring. Speech and
near-region references have the same pair. Filters and gain apply after the
room response for all four settings, including Anechoic. The filter tail can
extend beyond 6 or 50 ms. The scene ZIP names the pre-device references
`acoustic-reference-*` and the scored tracks `reference-*`. Ideal capture
uses the acoustic tracks directly for scoring and exports a single set.

The stats give **Output match · SI-SDR**, **Microphone match · SI-SDR**,
**Improvement** (the first minus the second), **Intelligibility · STOI** and
**Sound quality · PESQ-WB**. **Levels at the microphone** under them lists each source's
level at the microphone (RMS over the whole render, dBFS) and the level of all
talkers over all noise and of the target talkers over the other talkers. These
are energy ratios over the whole render, pauses included, not the level while
talking that the training pipeline mixes by. The deck plays the microphone, the
model output, what was removed, the references and each source alone; under the
waveforms, in **Listen** and **Inspect audio** alike, run the improvement per
1 s window (without a model, the microphone's SI-SDR) and each talker's distance, aligned with the audio. Windows without a
score, because the reference is silent there, are shaded. Playing moves the sources on
the plan and in the 3-D view. The word check transcribes tracks when you want WER.

When too little speech remains in the reference after removing silence, STOI
shows **—**. The report records `null` and flags `unavailable.stoi` as
`insufficient_frames` for that policy. Paired STOI comparisons skip that clip.
Other metrics are evaluated independently.

**Run on this device** runs the same model in the browser (see
[On this device](web.md#on-this-device)) and adds it as a track, with its difference from the
server's output.

## Spatial monitoring and acoustic analysis

Select **Also render headphone and surround tracks** in V2 and render again. Switch between headphones,
W/Y/Z/X and microphone tracks in the comparison player. The browser uses an
analytic first-order demonstration decoder without a personal HRTF. Monitoring
takes extra render time and leaves model inputs and scores unchanged. The ZIP
contains stereo headphones and four mono FOA tracks.

Open **Acoustic analysis**, select a source and move the playhead. During playback, snapshots refresh at most once every 500 ms. Pause to request the exact playhead position. Select a propagation path to locate it
on the plan and audition up to three seconds of dry audio filtered by that
early path. Auditions are peak-normalized individually. Compare path levels
using the numerical readout. Frequency affects the horizontal patterns and
maps. Response curves and temporal measures are broadband.

Select **Acoustic heatmap** and **Analyze at playhead**. Compare relative
levels, SNR, DRR, obstruction and the nearest low-frequency mode by switching
layers. The previous result and its timestamp remain visible during playback.
Recalculate after pausing. Maps assume equal dry power and are uncalibrated
in dB SPL. Editor animations illustrate positions only.

Select a heatmap cell to read its coordinates and value. Keyboard users can
Tab to the grid, move with the arrow keys and select with Enter or Space.
Hatched cells have no estimate. The response plots show broadband RIR,
ETC and EDC on labelled time and amplitude scales.

## Limit map

Open the **Limit map** tab, choose above the map a parameter and comma-separated
values for the columns and the rows (at most 25 cells), and **Run sweep**. Each parameter
changes every source of its kind by the same amount, so several sources keep
their differences:

| Parameter | Changes |
| --- | --- |
| Noise level change · dB | Added to the gain of every noise source |
| Other talker level change · dB | Added to the gain of every other talker |
| Target distance change · m | Moves every keyframe of every target talker away from (+) or toward (−) the microphone |

A parameter whose kind the scene lacks (a noise change without noise) blocks the
sweep. Gain-only cells reuse unit-gain source renders within that sweep job, then
remix, normalize, infer and score each cell. Other scene changes invalidate the
corresponding cached acoustics. The bounded cache is released when the job
succeeds, fails or is cancelled. Cells fill in as they finish. **Output SI-SDR** leads each cell with the
output's SI-SDR against the chosen reference, shaded from low to high; **Improvement**
leads with how far that is from the microphone's, green
for better and red for worse, as deep as the largest change in the map. Maps made before these
parameters existed still open and show the old parameter names. Shading only compares cells within
one map. Open a cell to listen to it; retry a failed or cancelled cell. A map
needs a model.

## Files and API

**Export scene JSON** keeps the scene and references to its audio (uploads must
still exist). After rendering, **Editable ZIP** downloads `scene-edit.zip` with
`scene.json`, the original source audio and its SHA-256 hashes. **Full ZIP**
downloads `scene.zip` with the same inputs plus rendered tracks and the report.
Both work with **Import…** and the dataset builder.

The editor accepts ZIP files up to 256 MiB. It extracts only the scene (up to
4 MiB) and up to eight source WAVs (120 seconds each), capped at 64 MiB together.
It verifies all source hashes before uploading. Rendered tracks and reports
stay compressed. Scenes and packages saved
before roles existed import with the scored talker as the target and the others
as other talkers.

Older files can include `surface_scattering` and `scattering_branches` even
when the feature was off. Import, History and the Python scene reader accept
valid values and omit these retired settings on the next scene export.
If a V2 scene enabled scattering, the editor warns that new renders use
specular early reflections. Python emits a warning and the validation API
returns `scattering_removed: true`. Keep the original package to hear the
previous rendering. Legacy always ignored this option. Material and obstacle
scattering coefficients are preserved.

- `GET /api/world` — presets, room types, sample assets, limits (roles, reference
  types, source count), sweep parameters and the role each changes, and the
  reference each task defaults to.
- `POST /api/world/validate` — `{scene, assets}`; the normalized scene or the error.
- `POST /api/world/materials` — `{scene, room_type}`; the scene with materials
  re-drawn for the room type and the scene's seed.
- `POST /api/jobs` with `kind: "world_render"` or `"world_sweep"`, `scene` and
  optionally `assets`, `model_id`, `provider`; a sweep adds two
  `axes: [{parameter, values}]` and optionally `cell_indices`. Poll with
  `GET /api/jobs/{id}?summary=1` (a running sweep returns each cell's status and
  SI-SDR) and cancel as for any job; finished jobs export a ZIP with every track.

```python
from puresound.audio.rir.scene.world_presets import world_preset
from puresound.audio.rir.render.dynamic import render_dynamic_scene
scene = world_preset("approach", seed=4)
render = render_dynamic_scene(scene, assets)  # mono 16 kHz arrays keyed by asset_id
```

Tests: `test/rir/test_dynamic_scene.py`, `test/rir/test_rir_path_band_effects.py`,
`test/web/test_world.py` and `test/web/world_model.test.cjs`.
