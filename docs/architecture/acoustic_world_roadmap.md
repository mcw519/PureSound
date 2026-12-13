# Acoustic World development roadmap

[繁體中文](acoustic_world_roadmap.zh-TW.md)

The goal is to support live spatial editing, physical simulation, model evaluation and training data generation. Start with **0.1 fixed test scenes** to establish a baseline before changing the renderer.

Checkboxes track planned work. For current behavior see the [user guide](../usage/world.md) and [moving-source rendering](../algorithms/audio/dynamic_scene.md).

## Development order

Follow phase numbers by default. Parallel teams can start a phase once all listed prerequisites pass. P0 is the highest priority. S through XL indicate relative effort.

| Phase | Topic | Priority | Effort | Prerequisites |
| --- | --- | --- | --- | --- |
| 0 | Benchmarks and validation | P0 | S | — |
| 1 | Rendering architecture and performance | P0 | L | 0 |
| 2 | Dynamic acoustics | P0 | L | 1 |
| 3 | Microphones and devices | P1 | L | 2 |
| 4 | Spatial editor and live preview | P1 | XL | 1 |
| 5 | Advanced physical acoustics | P1 | XL | 2 |
| 6 | Spatial listening and multichannel audio | P2 | XL | 3, 5 |
| 7 | Acoustic analysis and visualization | P2 | L | 4, 5 |
| 8 | Automated model failure analysis | P2 | XL | 3, 7 |
| 9 | Training data generation and integration | P3 | L | 8 |

```mermaid
flowchart TD
    P0["0 · Benchmarks and validation"]
    P1["1 · Rendering architecture and performance"]
    P2["2 · Dynamic acoustics"]
    P3["3 · Microphones and devices"]
    P4["4 · Spatial editor and live preview"]
    P5["5 · Advanced physical acoustics"]
    P6["6 · Spatial listening and multichannel audio"]
    P7["7 · Acoustic analysis and visualization"]
    P8["8 · Automated model failure analysis"]
    P9["9 · Training data generation and integration"]
    P0 --> P1
    P1 --> P2
    P2 --> P3
    P1 --> P4
    P2 --> P5
    P3 --> P6
    P5 --> P6
    P4 --> P7
    P5 --> P7
    P3 --> P8
    P7 --> P8
    P8 --> P9
```

Run functional and performance regression tests for each phase. Update both checklists together after acceptance. Preserve existing scenes, APIs and defaults. Version new physical models and keep them opt-in until validation supports a change of defaults.

## Phase 0 — Benchmarks and validation

- [x] 0.1 Define fixed-seed scenes for stationary, walking, turning, occluded and multiple sources
- [x] 0.2 Measure elapsed time, real-time factor (RTF) and peak memory
- [x] 0.3 Profile geometry, PathEvent, FDN and convolution separately
- [x] 0.4 Test propagation delay, distance attenuation and causality
- [x] 0.5 Add numerical equivalence and audio regression tests
- [x] 0.6 Build a tool to compare render quality and performance

**Acceptance** With inputs, settings and environment fixed, reproduce the baseline audio and quantify acoustic error and performance changes.

See the [benchmark instructions](../../tools/README.md#acoustic-world-benchmark) for fixture settings, tolerances and report fields.

## Phase 1 — Rendering architecture and performance

- [x] 1.1 Separate source rendering, mixing, normalization and inference
- [x] 1.2 Cache full, reference and near stems before applying the shared gain
- [x] 1.3 Reuse acoustic calculations for stationary sources
- [x] 1.4 Cache room, path and filter data separately
- [x] 1.5 Reuse stems across gain sweeps in the limit map, remixing and normalizing each cell
- [x] 1.6 Store late-field interpolation weights sparsely
- [x] 1.7 Benchmark FFT reuse and partitioned convolution
- [x] 1.8 Rerender only sources affected by an edit
- [x] 1.9 Bound cache size, invalidate stale entries and clean up cancelled jobs

**Acceptance** A sweep over two gains requires one acoustic render. Each cell’s mix, references and scores match a full render within Phase 0 tolerances.

A sweep retains up to 16 unit-gain source renders, 128 sets of path events and
2,048 early filters in one serial job. Geometry or material changes invalidate
the relevant entries. Every cell rebuilds the mix and references, applies a
shared peak gain and runs inference and scoring. Completion, failure and
cancellation all release the cache. Offline rendering retains FFT convolution.
Sharing transforms or partitioning the input depends on the signal and filter
lengths and does not consistently reduce latency across the fixture sizes.

## Phase 2 — Dynamic acoustics

- [x] 2.1 Adapt geometry sampling to motion
- [x] 2.2 Adapt filter updates to changes in path response
- [x] 2.3 Refine time steps at occlusion boundaries
- [x] 2.4 Add cubic Hermite and minimum-jerk trajectories
- [x] 2.5 Control velocity and acceleration continuity across keyframes
- [x] 2.6 Compensate for late-field interpolation energy changes per band
- [x] 2.7 Model spatial correlation of reverberation by distance and frequency
- [x] 2.8 Validate Doppler and moving sources against high-resolution renders

**Acceptance** Pass existing dynamic tests and meet Phase 0 tolerances during motion, turns and occlusion.

## Phase 3 — Microphones and devices

- [x] 3.1 Define a receiver abstraction and configuration format
- [x] 3.2 Model microphone frequency response
- [x] 3.3 Support omnidirectional, cardioid, supercardioid and figure-eight patterns
- [x] 3.4 Model self-noise, sensitivity and gain
- [x] 3.5 Model clipping, saturation and quantization
- [x] 3.6 Add optional automatic gain control (AGC)
- [x] 3.7 Support microphone motion and rotation
- [x] 3.8 Add phone, laptop, headset and conference microphone presets

**Acceptance** Preserve existing omnidirectional scenes. Adjust device effects independently and inspect both ideal and device-processed signals.

## Phase 4 — Spatial editor and live preview

- [x] 4.1 Unify scene state and editing operations
- [x] 4.2 Integrate the scene tree, viewport and inspector
- [x] 4.3 Synchronize 2D and 3D edits
- [x] 4.4 Add dragging, rotation, height and snapping controls
- [x] 4.5 Support multitrack timeline and keyframe editing
- [x] 4.6 Support undo, redo, duplication and scene saving
- [x] 4.7 Define Preview, Standard and Reference quality settings
- [x] 4.8 Preview acoustic changes with AudioWorklet
- [x] 4.9 Add solo, mute, loop and A/B comparison
- [x] 4.10 Render in the background and flag stale results

**Acceptance** Edits are audible during playback. Formal scoring uses only reproducible backend renders of the current scene.

## Phase 5 — Advanced physical acoustics

- [x] 5.1 Extend frequency-dependent material parameters
- [x] 5.2 Verify energy conservation across reflection, absorption and transmission
- [ ] 5.3 Model surface scattering (V2 early reflections stay specular)
- [x] 5.4 Model multiple-edge diffraction and finite-thickness obstacles
- [x] 5.5 Add 3D speech directivity and body occlusion
- [x] 5.6 Model low-frequency room mode excitation by moving sources
- [x] 5.7 Integrate existing hybrid RIR methods into dynamic rendering
- [x] 5.8 Add higher-order reflections and path pruning
- [x] 5.9 Support moving doors, windows and changing obstacles
- [x] 5.10 [Investigate nonrectangular rooms and coupled spaces](acoustic_world_geometry.md)

**Acceptance** Pass energy, causality, modal frequency and convergence tests. Quantify model error against measured RIRs.

## Phase 6 — Spatial listening and multichannel audio

- [x] 6.1 Define a multichannel renderer interface
- [x] 6.2 Support synchronized microphone arrays
- [x] 6.3 Update HRTFs and BRIRs dynamically
- [x] 6.4 Support dynamic Ambisonics
- [x] 6.5 Support head rotation and listener motion
- [x] 6.6 Extend late-field spatial correlation to multiple receivers
- [x] 6.7 Separate monitoring from model input
- [x] 6.8 Validate interchannel consistency for binaural and array outputs

**Acceptance** Keep headphone monitoring and multichannel outputs synchronized. Switching monitors leaves model inputs and scores unchanged.

## Phase 7 — Acoustic analysis and visualization

- [x] 7.1 Display propagation paths computed by the renderer
- [x] 7.2 Select and audition individual reflection paths
- [x] 7.3 Visualize source and microphone directivity
- [x] 7.4 Map relative sound pressure levels
- [x] 7.5 Map SNR and DRR
- [x] 7.6 Map occlusion
- [x] 7.7 Select frequencies and visualize room modes
- [x] 7.8 Analyze RIR, ETC and EDC
- [x] 7.9 Display RT60, EDT, C50, C80 and D50
- [x] 7.10 Synchronize acoustic readouts with playback

**Acceptance** Trace quantitative displays to acoustic calculations. Clearly distinguish illustrative animations, relative levels and calibrated SPL.

## Phase 8 — Automated model failure analysis

[Failure search and training data](../usage/world_regression.md)

- [x] 8.1 Score audio quality over time windows
- [x] 8.2 Flag speech loss and noise leakage automatically
- [x] 8.3 Map model performance across the room
- [x] 8.4 Compare multiple models in sync
- [x] 8.5 Adapt grid sampling to score variation
- [x] 8.6 Locate failure boundaries automatically
- [x] 8.7 Search for extreme scenarios
- [x] 8.8 Link failure events to the scene timeline
- [x] 8.9 Build a regression scene library

**Acceptance** Automatically discover, save and reproduce failures. Compare model versions under identical conditions.

## Phase 9 — Training data generation and integration

[Failure search and training data](../usage/world_regression.md)

- [x] 9.1 Version the scene schema
- [x] 9.2 Randomize scene parameters
- [x] 9.3 Generate batches and render in parallel
- [x] 9.4 Export mixes, dry audio, stems and references
- [x] 9.5 Generate metadata and dataset manifests automatically
- [x] 9.6 Mine hard examples from failure cases
- [x] 9.7 Keep training, validation and test scenes disjoint
- [x] 9.8 Integrate with existing datasets and training pipelines
- [x] 9.9 Run regression evaluation automatically after retraining

**Acceptance** Generate training data from scene design and failure discovery, then compare retrained models on held-out scenes.
