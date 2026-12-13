# Non-rectangular rooms and connected spaces

[繁體中文](acoustic_world_geometry.zh-TW.md)

This note records an implementation direction for extending Acoustic World beyond a rectangular shoebox. It is a research and design proposal. The features described here have not been implemented or acoustically validated.

## Current constraints

`RoomSceneV2` describes six shoebox boundaries. Dynamic rendering calls the shoebox path generator, identifies reflection paths by integer image order, and interpolates their image positions. The optional low-frequency modal renderer uses the analytic modes of a rectangular enclosure. Replacing only the room outline would therefore leave path identity, reflection geometry, room volume, reverberation estimates and modal response inconsistent.

The repository already has `pyroomacoustics` 0.10.1 in `uv.lock` as an optional dependency, and the static high-frequency renderer uses it. Its room API documents polygonal rooms, extrusion and the image-source method. This is a useful independent reference for static convex and concave rooms, subject to verification against the pinned version. The method does not by itself model all shadow-zone diffraction.

## Recommended sequence

### 1. Versioned polygon-extrusion scenes

Add a separate scene representation for a simple 2D polygon extruded between floor and ceiling. Keep the existing shoebox schema and defaults intact. Validate that the polygon is closed and simple, has nonzero area, has consistently oriented faces, and contains the source and receiver. Define explicit conventions for face normals, surface areas, volume and material assignment.

Implement a geometry backend that emits the existing `PathEvent` interface. A candidate reflected path must have each reflection point on the finite face and each path segment must remain in free space. Identify paths by their ordered surface IDs, rather than shoebox image-order coordinates. Treat edge diffraction as a separate model with its own validation.

### 2. Portals and room graphs

Represent connected rooms as a graph. Each portal connects a specific pair of room faces and carries its own opening geometry and acoustic properties. Test direct and reflected cross-room routes against portal visibility and segment visibility. A closed portal must have configurable leakage or transmission. Do not assume that a closed door creates zero sound transmission.

For diffuse late energy transfer, track energy by frequency band and include travel delay between rooms. The transfer must be passive, with nonnegative energy and a checkable lossless limit. Energy exchange is not a phase-coherent waveform and must not be added as though it were one.

### 3. Low-frequency model boundary

Keep the current analytic modal method limited to rectangular rooms. Concave rooms and coupled room systems need a separately validated eigenmode solution or a wave solver such as FDTD or FEM. Measure numerical dispersion, boundary-condition accuracy and grid convergence before using the result in production. Do not extend the rectangular modal formula by substituting a polygon's bounding-box dimensions.

## Verification plan

- A rectangular polygon scene reproduces the shoebox renderer's path delays and gains within a declared tolerance.
- For an L-shaped room, each specular reflection lies on its finite face and no path segment crosses a wall.
- Portal tests cover visible transmission, geometric occlusion and the closed-portal leakage limit.
- Room-to-room energy transfer is nonnegative, includes the physical travel delay and conserves total energy in a lossless configuration.
- First arrival is no earlier than the shortest valid physical route. Source-receiver reciprocity and cache invalidation during motion are checked.
- Results converge as reflection order, mesh resolution or solver resolution increases.
- Compare waveforms, EDT, C50 and octave-band decay against open measured impulse responses. Report missing measurements and alignment assumptions.

## Sources

- [pyroomacoustics room API](https://pyroomacoustics.readthedocs.io/en/stable/pyroomacoustics.room.html) describes polygonal rooms, extrusion and image-source simulation.
- [Pyroomacoustics — A Python package for audio room simulations and array processing algorithms](https://arxiv.org/abs/1710.04196) discusses image-source processing for general polyhedral rooms.
- [Accounting for delay of energy transfer between coupled rooms](https://pubs.aip.org/asa/jasa/article/132/2/EL129/640315/Accounting-for-delay-of-energy-transfer-between) addresses inter-room energy-transfer delay.
- [Coupled-volume acoustic modeling research](https://orbi.uliege.be/handle/2268/32275) provides further context for room coupling.
- [Room-acoustic wave-based simulation research](https://era.ed.ac.uk/items/ef7f3acc-3619-4320-b5f7-e6fa128b6d76) discusses the cost and numerical limitations of wave-based methods.
- [Aalto coupled-room spatial impulse responses v1.2](https://zenodo.org/records/4636068) is a candidate open measurement source for evaluation.

The recommended backend, runtime cost and accuracy remain to be measured in this project. Library documentation and published methods motivate the direction but do not establish performance or fidelity for this implementation.
