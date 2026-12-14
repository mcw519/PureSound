/* Acoustic world screen: edit a keyframed scene on the room's floor plan,
 * render it as a cancellable server job, listen against two references and
 * sweep two parameters into a limit map.  Pure logic lives in world-model.js;
 * the renderer is puresound/audio/rir/render/dynamic.py. */
(() => {
  "use strict";

  const M = window.PureSoundWorldModel;
  const t = (key, vars) => window.PureSoundI18n.t(key, vars);
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
  const api = (...args) => window.PureSoundApp.api(...args);
  const shell = () => window.PureSoundShell;
  const fixed = (value, digits = 2) => (Number.isFinite(value) ? value.toFixed(digits) : "—");
  const round = (value, places = 3) => Math.round(value * 10 ** places) / 10 ** places;

  // Source colours follow the Pipeline room view; track colours follow the decks.
  const ROLE_COLORS = { target: "#fc4c02", interferer: "#ef2cc1", noise: "#b0782b" };
  // Texts are functions so each reads the current language when shown.
  const ROLE_NAMES = { target: () => t("Target talker"), interferer: () => t("Other talker"), noise: () => t("Noise") };
  const TRACK_COLORS = { input: "#c8f6f9", aligned: "#bdbbff", device: "#8f8cff", aicoustics: "#67e8c8", removed: "#ff9a62", target: "#7ee0a1", speech: "#8fd3ff", near: "#b5e48c", windows: "#ffd166" };
  const ENHANCEMENT_TASKS = ["voice_isolation", "noise_suppression"];
  const PRESETS = {
    approach: () => [t("Walk up and away"), t("The target talker walks up to the microphone and back while another talker stands still.")],
    exchange: () => [t("Swap near and far"), t("The two talkers cross the room, trading the near and far positions.")],
    turn: () => [t("Turn while talking"), t("The target talker stays put and turns away from the microphone and back.")],
    occlusion: () => [t("Walk behind a screen"), t("The target talker walks behind a screen that blocks the direct sound.")],
    busy: () => [t("Busy room"), t("The target talker walks past two other talkers who stand still; a fan runs and a humming machine crosses the room.")],
    typing: () => [t("Typing during a call"), t("A seated talker speaks close to the microphone with a keyboard just below it.")],
    rainy_window: () => [t("Rain by the window"), t("The talker approaches and retreats as traffic passes a rainy window.")],
    cafe: () => [t("Café conversation"), t("A second voice joins over nearby dishes and background chatter.")],
    interruption: () => [t("Phone interruption"), t("A phone rings beside the microphone as the talker turns away.")],
    lesson: () => [t("Classroom footsteps"), t("The teacher walks away while footsteps cross the classroom.")],
    roundtable: () => [t("Three-way discussion"), t("Two more voices enter from opposite sides at 25% and 55% of the scene.")],
  };
  const NOISE_NAMES = {
    "rain": () => t("Rain"),
    "keyboard": () => t("Typing"),
    "traffic": () => t("Passing traffic"),
    "cafe-dishes": () => t("Café dishes"),
    "phone-ring": () => t("Phone ringing"),
    "footsteps": () => t("Footsteps"),
    "fan": () => t("Fan"),
    "hum": () => t("Mains hum"),
    "clatter": () => t("Clatter"),
    "pink": () => t("Pink noise"),
    "rumble": () => t("Low rumble"),
    "babble": () => t("Crowd chatter"),
  };
  const MATERIALS = { classroom: () => t("Classroom"), living_room: () => t("Living room"), meeting_room: () => t("Meeting room"), office: () => t("Office") };
  // Sweep parameters change every source of one role by the same amount.
  const PARAMETERS = {
    noise_gain_change_db: () => [t("Noise level change · dB"), t("Added to the gain of every noise source.")],
    interferer_gain_change_db: () => [t("Other talker level change · dB"), t("Added to the gain of every other talker.")],
    target_distance_change_m: () => [t("Target distance change · m"), t("Moves every keyframe of every target talker away from (+) or toward (−) the microphone.")],
  };
  const ABSENT = {
    noise: () => t("The limit map changes the noise sources, but the scene has none."),
    interferer: () => t("The limit map changes the other talkers, but the scene has none."),
    target: () => t("The limit map moves the target talkers, but the scene has none."),
  };
  // What a reference keeps of each talker's sound, with training's names.
  const REFERENCES = {
    early: () => [t("Early · direct + 50 ms"), t("the direct sound and the first 50 ms of reflections")],
    direct: () => [t("Direct · direct + 6 ms"), t("the direct sound and reflections arriving within 6 ms of it")],
    full: () => [t("Full · with reverberation"), t("the complete room response including reverberation")],
    anechoic: () => [t("Anechoic · dry"), t("the dry clip aligned to the direct arrival")],
  };
  const POLICIES = {
    target: (v) => [t("Target talkers"), t("Every target talker: {reference}.", v)],
    speech: (v) => [t("All speech"), t("Every talker, target or not: {reference}.", v)],
    near: (v) => [t("Near region"), t("Every talker inside {radius} m of the microphone, faded across 0.2 m at the edge: {reference}. Silent while nobody is inside.", v)],
  };
  const SILENT = {
    target: () => t("The scene has no target talker, so there is nothing to keep: what counts is how quiet the output is."),
    speech: () => t("The scene has no talker, so there is nothing to keep: what counts is how quiet the output is."),
    near: () => t("Nobody is inside the near region, so there is nothing to keep: what counts is how quiet the output is."),
  };
  // Help tips, in words that need no acoustics: what a control or score is,
  // what changing it does and what a usual value looks like.
  const HELP = {
    preset: () => t("A ready-made scene to begin with: the room, the talkers, the noise and how they move. You can change all of it afterwards."),
    duration: () => t("How long the scene lasts. Changing it stretches or squeezes every keyframe, so each one keeps its place in the scene."),
    seed: () => t("A number that picks the random details: the exact materials this room type gets and the fine texture of the reverberation. The same number always gives the same room; the dice button tries another variation."),
    reference: () => t("Direct keeps the direct sound and reflections within 6 ms. Early keeps 50 ms by default. Full includes all reverberation. Anechoic aligns dry speech to the direct arrival. Microphone filters and gain, including AGC, apply afterward to all four scoring references. Filters can ring past the window. Render again after changing this setting."),
    roomType: () => t("Gives the walls, floor and ceiling the materials that are typical of this kind of room. Hard surfaces such as glass and concrete reflect sound and make a room echoey; soft ones such as carpet and curtains soak it up."),
    rt60: () => t("How long a sound keeps ringing after it stops: the seconds it takes to fade by 60 dB, to a millionth of its energy. There is one value per pitch, from low (125 Hz) to high (4 kHz). Under 0.5 s sounds dry, like a furnished living room; 1 s or more sounds clearly echoey. Estimated from the materials alone: obstacles and air are not counted."),
    micPosition: () => t("Where the microphone stands: X and Y on the floor plan, Z its height above the floor. You can also drag it on the plan."),
    nearRadius: () => t("Talkers within this distance of the microphone count as near. The Near region score keeps them and treats everyone farther away as interference, which is how voice-isolation models are judged. The dashed circle on the plan shows it."),
    renderer: () => t("How the sound of the room is calculated. V2 is the detailed model: every path is shaped by the materials it meets at each pitch, and panels that open and close, a moving microphone, microphone electronics, headphone tracks and the acoustic analysis all need it. Legacy is the earlier, simpler model, kept so that older scenes render as before."),
    quality: () => t("Standard is precise enough for listening and scoring. Reference recalculates more often with longer filters, to check that a result does not depend on the precision; it takes longer. Neither changes the room, its materials or the obstacles."),
    spatial: () => t("Also renders a stereo headphone mix and a four-channel surround recording (first-order Ambisonics), so you can hear where each sound comes from. The model's input and the scores stay the same; the render takes longer."),
    model: () => t("The noise-removal or voice-isolation model that cleans up what the microphone picked up. It runs on the server after the room is rendered. With none, you hear and score the microphone itself."),
    aicoustics: () => t("Runs an ai-coustics model on exactly the same microphone signal, so that its scores sit next to this model's. It needs an SDK key, and its licensing needs network access."),
    aicModel: () => t("Voice Focus keeps one main speaker and removes everything else. Multi Speaker keeps everyone who speaks."),
    aicStrength: () => t("How hard ai-coustics cleans the sound, from 0 (off) to 1 (strongest). Stronger removes more noise and may change the voice more."),
    heights: () => t("Shows each keyframe's height above the floor (Z) and its up-down tilt (pitch) in the tables. Hiding them leaves the heights as they are."),
    role: () => t("Target talker: a voice the model should keep. Other talker: a voice the model should remove, although the All speech score keeps it too. Noise: everything that is not speech."),
    audio: () => t("The recording this source plays: one of the samples or your own clip. Speech always plays whole clips, so a clip has to fit in the scene after its start time."),
    gain: () => t("Makes this source louder or quieter in the mix. +6 dB doubles its amplitude; +10 dB sounds about twice as loud and −10 dB about half."),
    start: () => t("When this source starts to play, counted from the start of the scene."),
    trajectory: () => t("How the source travels between keyframes. Linear keeps a steady speed and turns sharply at each keyframe. Smooth start and stop slows down into every keyframe and speeds up out of it, like a person walking; Minimum jerk does the same more gently still. The smoother the motion, the higher its top speed, which counts toward the 2 m/s limit."),
    repeat: () => t("Plays the clip again after it ends. Speech always plays whole clips: a repeat that would run past the end of the scene is skipped, and the rest of the scene is quiet apart from the fading reverberation."),
    loop: () => t("Plays the noise over and over until the scene ends; the last pass may stop part-way."),
    still: () => t("On: the source stays on one spot for the whole scene. Off: it follows its keyframes; switching this off adds a keyframe at the end of the scene, ready to drag."),
    keyframes: () => t("A keyframe pins where the source is and which way it faces at one moment; between keyframes it moves from one to the next. Drag the numbered points on the plan or type the values in the table. Sources move at most 2 m/s, a brisk walk."),
    sourceDirectivity: () => t("How the source spreads its sound around it. A person is loudest in front of the mouth and duller behind the head; Omnidirectional sounds the same in every direction, like many machines. The keyframes set which way it faces."),
    sourceSpl: () => t("How loud this source is, as the sound pressure level 1 m in front of it. 65 dB SPL plays the recording at its own level; each dB more or less makes this source 1 dB louder or quieter at the microphone, on top of Gain. Speech at 1 m is about 62 dB SPL at normal effort, 68 raised, 75 loud and 82 shouted."),
    obstacleSpectrum: () => t("Broadband coefficients use one value for every pitch. A material makes the obstacle let low and high sounds through differently, as real panels do."),
    obstacleHeight: () => t("Heights of the obstacle's lower and upper edges above the floor. Sound can bend under or over it unless it reaches the floor or the ceiling."),
    absorption: () => t("The share of sound hitting the surface that it soaks up, from 0 (none: everything bounces back) to 1 (all)."),
    scattering: () => t("The share of reflected sound that bounces off in all directions instead of like a mirror: 0 is a mirror, 1 fully scattered."),
    transmission: () => t("The share of sound that passes through to the other side: 0 is solid, 1 as if it were not there."),
    soundSpeed: () => t("Leave it empty to work the speed of sound out from the temperature, humidity and pressure; the faint number in the box is that value. Type a number only to force a particular speed."),
    air: () => t("Temperature, humidity and air pressure set the speed of sound and how much high pitches fade over long distances. Room conditions suit most scenes."),
    micDirectivity: () => t("Which directions the microphone hears best. Omnidirectional hears all around equally; cardioid favours the front and rejects the back, and the super- and hypercardioid patterns are narrower still; figure eight hears front and back but not the sides."),
    micCalibration: () => t("How sensitive the microphone is: it raises or lowers everything the microphone picks up, every source alike, before the sound reaches Microphone electronics. 0 dB keeps the scene's levels; +6 dB doubles the amplitude."),
    micYaw: () => t("Turns the microphone left or right. It only matters for a directional microphone."),
    micPitch: () => t("Tilts the microphone up or down. It only matters for a directional microphone."),
    devicePreset: () => t("Typical settings for a kind of device: its filters, hiss, gain and automatic volume. They illustrate the kind of device and are not measurements of a particular product. Ideal is a perfect microphone."),
    agc: () => t("Automatic gain control turns the volume up when the sound gets quiet and down when it gets loud, as phones and video calls do. It also lifts the background noise in pauses, which the model then has to handle. The scores allow for it: the clean reference gets the same volume changes."),
    low_cut_hz: () => t("Removes sound below this pitch, as most phone and laptop microphones cut out rumble. 0 turns it off."),
    high_cut_hz: () => t("Removes sound above this pitch. 0 turns it off."),
    sensitivity_db: () => t("How strongly this microphone turns sound into signal, compared with the ideal one. With the preamp gain, it sets how loud the recording is."),
    gain_db: () => t("Amplification after the microphone. Too much makes loud passages distort or clip."),
    self_noise_dbfs: () => t("The steady hiss that the microphone and its electronics add on their own, in dBFS, where 0 is the loudest a recording can hold: −90 is a faint hiss, −50 clearly audible."),
    saturation_drive_db: () => t("Pushes the signal into soft distortion, like an overdriven amplifier. 0 keeps it clean."),
    clip_level: () => t("Peaks above this level are cut flat, which sounds harsh. 1 is the loudest a recording can hold; lower values clip sooner."),
    quantization_bits: () => t("How finely the signal is stored. Fewer bits add a fine grainy noise; 16 bits is CD quality."),
    agc_target_dbfs: () => t("The level the automatic gain control aims for."),
    agc_attack_ms: () => t("How fast the automatic gain control turns the volume down when the sound gets louder."),
    agc_release_ms: () => t("How fast the automatic gain control turns the volume back up when the sound gets quieter."),
    agc_max_gain_db: () => t("The most the automatic gain control may boost a quiet signal."),
    surface: () => t("Pick a surface to see and change its material. A patch is part of a surface with its own material, such as a window or a door in a wall."),
    patchFraction: () => t("How much of the surface the patch covers, from 0 to 0.99."),
    spectrum: () => t("Which property to edit, one value per pitch band: absorption, scattering or transmission."),
    reflectionOrder: () => t("How many times sound may bounce off the walls and still be traced as a separate echo; later echoes are left to the reverberant tail. 0 keeps only the direct sound. More is more detailed, and above 2 the render takes much more time and memory."),
    occlusion: () => t("How obstacles affect the sound that passes them. Fresnel diffraction: behind an obstacle sound gets gradually quieter and duller, and low pitches bend around it. Hard blocking: an obstacle cuts off the paths through it, apart from what passes through it, and nothing bends around it. Object reflections and diffraction: sound also bounces off the obstacles and bends around their edges. Multi-edge prism diffraction: for thick obstacles, sound also finds its way around the block's corners. Ignore path blocking: obstacles have no effect."),
    geometry_step_ms: () => t("How often positions and travel times are recalculated. Smaller follows fast motion more closely and takes longer."),
    path_filter_step_ms: () => t("How often the tone of each path (walls, facing, obstacles) is recalculated. Smaller is smoother and slower; it cannot be smaller than the geometry step."),
    boundary_tail_ms: () => t("How long each wall's reflection filter may ring. Longer keeps a material's effect on low pitches more faithfully; the default suits most rooms."),
    admittance_reference_hz: () => t("The pitch around which each wall's reflection filter changes from the material's low-pitch to its high-pitch behaviour. Leave it at 1000 Hz unless you are matching another model."),
    air_filter_taps: () => t("The length of the filter that makes distant high pitches fade in air. Longer is more precise and slower."),
    prune: () => t("Skips late bounces that the reverberant tail replaces anyway, which saves time. It applies above two reflections with the reverberant tail on; switch it off only for exhaustive checks."),
    adaptive: () => t("Recalculates more often while things move or pass an obstacle's edge, and less often while they stand still."),
    airAbsorption: () => t("Air soaks up high pitches over distance, so far sounds are duller. Switch it off to compare with simpler models."),
    lateReverb: () => t("The reverberant tail: the dense echo that follows every sound and dies away. Without it only the direct sound and the traced reflections remain, which sounds unnaturally dry."),
    hybridModal: () => t("Below the crossover pitch, uses the room's own resonances, which shift as sources move, instead of the generic tail. The low end of small rooms sounds more realistic, and the render takes longer. It needs the reverberant tail."),
    modal_crossover_hz: () => t("Below this pitch the room's resonances replace the generic tail."),
    modal_limit: () => t("The most resonances calculated. More is more accurate at low pitches and slower."),
    bandEnergy: () => t("When the tail is blended between two positions, keeps the level right in each pitch band rather than only overall."),
    spatialCorrelation: () => t("Builds the tails from one shared sound field arriving from all directions, so tails at nearby positions resemble each other, as in a real room."),
    directionalDecay: () => t("Lets the tail fade at different rates in different directions, following how absorbent and scattering the surfaces are on each side. It uses each source's starting position."),
    mixing_time_ms: () => t("When the tail takes over from the separately traced echoes, counted from the direct sound."),
    transition_ms: () => t("How long the handover from the traced echoes to the tail takes."),
    fdn_delay_lines: () => t("The tail comes from a network of echoes feeding back into each other. More lines make it denser and smoother, and slower to render."),
    fdn_filter_order: () => t("How closely the tail follows each material's decay at every pitch. Higher is closer and slower."),
    late_field_order: () => t("How many bounces are counted when setting the tail's level. Keep the default unless you are testing it."),
    late_pose_spacing_m: () => t("For a moving source, a new tail is calculated each time it travels this far, and neighbouring tails are blended. Smaller is more accurate and slower."),
    late_pose_turn_deg: () => t("Likewise for turning: a new tail is calculated each time the source turns this much."),
    preview: () => t("A · Dry plays the original clips. B · Spatial approximates motion, direction, obstacles, first reflections and reverb. Loop repeats the scene. Render for microphone electronics and model processing."),
    policy: () => t("Which speech counts as wanted when the output is scored. Target talkers: only the voices whose role is Target. All speech: every talker, as noise-removal models are judged. Near region: the talkers inside the near radius, as voice-isolation models are judged. Switching re-scores the same render."),
    sweep: () => t("Each cell is this scene with one value from its column and one from its row: it is rendered, run through the model and scored once. Output SI-SDR shows how closely each cell's output matches the reference; Improvement shows how much the model improved on the microphone, green where it helped and red where it hurt. Shading compares cells within this map only."),
    analysisView: () => t("Paths and impulse response: each route the sound takes from the selected source to the microphone at the playhead, and how the sound dies away. Acoustic heatmap: how loud, clear or blocked the source would be across the room, on a grid."),
    frequency: () => t("The pitch used for the direction outlines and the heatmap. The response curves and the decay figures cover all pitches."),
    siSdrOutput: () => t("How closely the output matches the clean reference, ignoring overall loudness. At 0 dB, what differs from the reference (noise, other voices, distortion) is as strong as what matches; every 10 dB more makes it ten times weaker."),
    siSdrMicrophone: () => t("The same match for the microphone signal before the model: the starting point the model has to improve on."),
    change: () => t("How much the model improved the match: the output's score minus the microphone's. Above 0 the model helped; below 0 it made things worse."),
    stoi: () => t("Predicts how much of the speech a listener could make out, from 0 to 1. It judges intelligibility, not how pleasant the sound is."),
    pesq: () => t("Predicts the score listeners would give the sound quality on the usual 1 to 5 opinion scale; this wideband version tops out at 4.64."),
    outputLevel: () => t("There is no speech to keep against this reference, so what counts is how quiet the output is. 0 dBFS is the loudest a recording can hold; −60 dBFS is very quiet."),
    levels: () => t("How loud each source arrives at the microphone, averaged over the whole scene, in dBFS (0 is the loudest a recording can hold). Speech to noise compares all talkers with all noise; Target to other talkers compares the target talkers with the rest. Pauses count, so a talker who speaks half the time reads about 3 dB lower than while talking."),
    rtf: () => t("Real-time factor: processing time divided by the length of the audio. Below 1 is faster than real time: 0.1 means 10 s of audio take 1 s. Setup and downloads are not counted."),
    sdkDelay: () => t("How far ai-coustics' output lags behind its input. Playback and scoring make up for it."),
  };
  // Where a score sits: its range, the ticks to read it by and the better end.
  const SCALES = {
    siSdr: () => ({ min: -10, max: 30, ticks: [-10, 0, 10, 20, 30], unit: "dB", digits: 2 }),
    change: () => ({ min: -20, max: 20, ticks: [-20, -10, 0, 10, 20], unit: "dB", digits: 2, signed: true, better: "higher" }),
    stoi: () => ({ min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], digits: 3, better: "higher" }),
    pesq: () => ({ min: 1, max: 4.64, ticks: [[1, t("bad")], [2, t("poor")], [3, t("fair")], [4, t("good")], 4.64], digits: 2, better: "higher" }),
    level: () => ({ min: -90, max: 0, ticks: [-90, -60, -30, 0], unit: "dBFS", digits: 1, better: "lower" }),
  };
  // Tips in the page's own markup, and the label each explains.
  const SLOT_NAMES = {
    preview: () => t("Live preview"), policy: () => t("Score against"), sweep: () => t("Limit map"),
    analysisView: () => t("Analysis view"), frequency: () => t("Frequency · Hz"),
  };
  const helpTip = (key, name, scale = null, id = key) => window.PureSoundHelpTip.tip(HELP[key](), { name, key: id, scale });
  const labelled = (label, key, scale = null, id = key) => window.PureSoundHelpTip.labelled(label, HELP[key](), { name: label, key: id, scale });
  const PHASES = {
    preparing: () => t("Preparing"),
    geometry: () => t("Tracing paths"),
    reflections: () => t("Filtering reflections"),
    reverberation: () => t("Adding reverberation"),
    inference: () => t("Running the model"),
    aicoustics_model: () => t("Loading ai-coustics model"),
    aicoustics_inference: () => t("Running ai-coustics"),
    measurements: () => t("Scoring"),
    sweep: () => t("Sweeping"),
    complete: () => t("Done"),
  };
  const CELL_STATES = { queued: () => t("queued"), running: () => t("rendering…"), failed: () => t("failed"), cancelled: () => t("cancelled") };
  const ISSUES = {
    trajectory: (v) => t("Choose a supported trajectory for {source}.", v),
    outside: (v) => t("Keyframe {n} of {source} is outside the room.", v),
    mic: (v) => t("Keyframe {n} of {source} is closer than {limit} m to the microphone.", v),
    obstacle: (v) => t("Keyframe {n} of {source} is inside an obstacle.", v),
    start: (v) => t("The first keyframe of {source} must be at 0 s.", v),
    order: (v) => t("Keyframe {n} of {source} must come later than keyframe {previous}.", v),
    range: (v) => t("Keyframe {n} of {source} lies outside the scene's {duration} s.", v),
    speed: (v) => t("{source} moves at {speed} m/s into keyframe {n}; the limit is {limit} m/s.", v),
    crosses: (v) => t("The path of {source} into keyframe {n} crosses an obstacle.", v),
    clip: (v) => t("{source} needs {seconds} s for its complete clip. Increase the scene length to at least {end} s, start earlier, or choose a shorter recording.", v),
  };
  // Keyframe columns: field, header, step, shown only with "Height and pitch".
  const KEY_FIELDS = [
    ["time", () => t("t · s"), 0.1, false],
    ["x", () => "X · m", 0.1, false],
    ["y", () => "Y · m", 0.1, false],
    ["z", () => "Z · m", 0.1, true],
    ["yaw", () => t("Yaw · °"), 5, false],
    ["pitch", () => t("Pitch · °"), 5, true],
  ];
  // The plan's drawing size follows its box, so text keeps its size on phones.
  // Beside a result it is drawn low, so the player fits under it.
  const PLAN = { minWidth: 340, maxWidth: 820, aspect: 0.69, compact: 330, pad: 34, labelWidth: 420 };
  const OBSTACLES = 8;
  const OBSTACLE_HELP = { z_min: "obstacleHeight", absorption: "absorption", scattering: "scattering", transmission: "transmission" };
  const OPENING_COLOR = "#a78ad7";

  const state = {
    baseline: null,
    loadedReport: null,
    overview: null,
    limits: null,
    models: [],
    model: "",
    dryBlend: null,
    preset: "approach",
    scene: null,
    assets: {},
    uploads: {},
    selected: { source: 0, key: 0 },
    time: 0,
    tab: "scene",
    view: "plan",
    policy: "target",
    heights: false,
    issues: [],
    serverError: null,
    validation: 0,
    validateTimer: null,
    transform: null,
    drag: null,
    job: null,
    report: null,
    cell: null,
    deck: null,
    failureRows: [],
    failureTrack: null,
    transcriber: null,
    deviceTrack: null,
    deviceNote: null,
    deviceRun: null,
    materials: 0,
    surfaceChoice: "0",
    materialProperty: "absorption",
    obstacleIndex: 0,
    pick: null,
    mapValue: "output",
    labelCorners: [],
    planBoxes: { taken: [], frame: [0, 0, 0, 0] },
    device: null,
    room: null,
    roomShown: false,
    map: null,
    axes: [{ parameter: "noise_gain_change_db", text: "-12, -6, 0, 6" }, { parameter: "interferer_gain_change_db", text: "-6, 0, 6" }],
    wasPlaying: false,
    aicoustics: { enabled: false, key: "", model_id: "quail-vf-2.2-l-16khz", enhancement_level: 1, autoShow: false },
    mapProvider: "puresound",
    spatialMonitor: false,
  };

  /* Entry points ------------------------------------------------------------ */
  const edits = M.editHistory();
  function syncHistory() {
    $("#world-undo").disabled = Boolean(state.sweeping) || !edits.canUndo;
    $("#world-redo").disabled = Boolean(state.sweeping) || !edits.canRedo;
    $("#world-copy").disabled = Boolean(state.sweeping) || state.scene.sources.length >= state.limits.sources;
  }

  function restoreEdit(direction) {
    if (state.sweeping) return;
    const item = edits.move(direction);
    if (!item) return;
    Object.assign(state, item);
    state.materials += 1;
    changed({ settings: true, room: true, restoring: true });
  }

  let starting = null;
  function show() {
    if (state.scene) {
      drawStage();
      return Promise.resolve();
    }
    starting ??= initialize().finally(() => { starting = null; });
    return starting;
  }

  async function initialize() {
    try {
      const [overview, catalog] = await Promise.all([api("/api/world"), api("/api/models")]);
      state.overview = overview;
      state.limits = overview.limits;
      state.models = catalog.models.filter((model) => model.runnable !== false && ENHANCEMENT_TASKS.includes(model.task));
      state.model = state.models.find((model) => model.roles?.includes("default"))?.id || "";
      loadPreset("approach");
      edits.record(state);
      syncHistory();
      applyDefaultPolicy();
      wire();
      renderHelpSlots();
      renderSettings();
      renderPolicies();
      renderMap();
      refresh();
      requestAnimationFrame(tick);
    } catch (error) {
      $("#world-layout").hidden = true;
      const box = $("#world-unavailable");
      box.hidden = false;
      box.textContent = t("The acoustic world is unavailable: {reason}", { reason: error.message });
    }
  }

  function loadPreset(name) {
    state.preset = name;
    state.scene = structuredClone(state.overview.presets[name]);
    state.materials += 1; // a material draw in flight was for the scene just replaced
    state.assets = {};
    state.uploads = {};
    state.receiverSelection = state.pick = null;
    state.selected = { source: 0, key: 0 };
    state.time = 0;
    invalidateResult();
  }

  /* Events ------------------------------------------------------------------ */
  // Audition state never enters the scene, job payload, edit history or scores.
  const audition = { muted: new Set(), solo: new Set(), dry: false, loop: false, active: false };
  let preview = null;
  let analysis = null;
  let analysisRevision = 0;

  function updateAnalysis() {
    if (!analysis || !state.scene) return;
    analysis.update({
      scene: state.scene,
      revision: analysisRevision,
      sourceId: state.scene.sources[state.selected.source]?.source_id,
      time: state.time,
      active: state.tab === "scene" && shell().current() === "world",
      playing: Boolean(state.deck?.playing || audition.active),
      editing: Boolean(state.drag),
    });
  }

  function previewSchedule() {
    const urls = state.scene.sources.map(source => {
      const ref = state.assets[source.asset_id];
      if (ref?.upload_id) return "/api/world/clip/" + encodeURIComponent(ref.upload_id);
      return state.overview.assets.find(asset => asset.id === (ref?.sample || source.asset_id))?.url;
    });
    const timing = state.scene.sources.map(s => [s.source_id, s.start_s, s.role, s.repeat]);
    return { urls, signature: JSON.stringify([urls, timing, state.scene.duration_s]) };
  }

  function previewButton(active) {
    audition.active = active;
    const button = $("#world-preview");
    button.setAttribute("aria-pressed", String(active));
    button.textContent = active ? t("Stop preview") : t("Live preview");
  }

  function stopPreview() {
    const position = preview?.time() ?? state.time;
    preview?.stop();
    if (audition.active && state.report && !state.deck?.playing) state.deck?.seekTo(position);
    previewButton(false);
  }

  function previewFailed() {
    stopPreview();
    shell().toast(t("Preview unavailable. Check the audio clips and browser audio support."), true);
  }

  async function playPreview(offset) {
    state.deck?.pause();
    state.time = offset >= state.scene.duration_s ? 0 : offset;
    const { urls, signature } = previewSchedule();
    audition.signature = signature;
    previewButton(true);
    try {
      preview ??= window.WorldPreview.create({
        onError: previewFailed,
        onEnd() {
          if (audition.loop && audition.active) return playPreview(0);
          stopPreview();
          seek(state.scene.duration_s, { deck: true });
        },
      });
      await preview.play(state.scene, urls, state.time, M.previewParams(state.scene, state.time, audition));
    } catch {
      previewFailed();
    }
  }

  function wire() {
    analysis = window.PureSoundWorldAnalysis.create($("#world-analysis"), {
      api, t, scene: requestScene, assets: () => structuredClone(state.assets),
      pauseScene() {
        if (audition.active) stopPreview();
        state.deck?.pause();
        updateAnalysis();
      },
    });
    $("#world-preview").addEventListener("click", () => audition.active ? stopPreview() : playPreview(state.time));
    $("#world-loop").addEventListener("click", event => {
      audition.loop = !audition.loop;
      event.currentTarget.setAttribute("aria-pressed", String(audition.loop));
    });
    $$("[data-audition]").forEach(button => button.addEventListener("click", () => {
      audition.dry = button.dataset.audition === "dry";
      $$("[data-audition]").forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    }));
    window.addEventListener("pagehide", stopPreview);

    wireTracks();
    $("#world-undo").addEventListener("click", () => restoreEdit(-1));
    $("#world-redo").addEventListener("click", () => restoreEdit(1));
    $("#world-copy").addEventListener("click", () => {
      if (state.sweeping) return;
      const item = M.duplicateSource(state, state.limits);
      if (!item) return;
      Object.assign(state, item);
      changed({ settings: true, room: true });
    });
    $("#world-layout").addEventListener("keydown", (event) => {
      if (!(event.ctrlKey || event.metaKey) || event.altKey || event.key.toLowerCase() !== "z") return;
      if (event.target.closest("input, textarea, select, [contenteditable]")) return;
      event.preventDefault();
      restoreEdit(event.shiftKey ? 1 : -1);
    });
    wireStageLayout();
    $("#world-run").addEventListener("click", run);
    $("#world-cancel").addEventListener("click", cancel);
    $("#world-empty").addEventListener("click", run);
    $("#world-restore-render").addEventListener("click", async () => {
      if (!state.staleReport || state.job) return;
      await showResult(state.staleReport, { defaults: true });
    });
    $$("[data-world-tab]").forEach((button) => button.addEventListener("click", () => setTab(button.dataset.worldTab)));
    $$("[data-world-view]").forEach((button) => button.addEventListener("click", () => setView(button.dataset.worldView)));
    $("#world-timeline").addEventListener("input", (event) => seek(Number(event.target.value), { deck: true }));
    $("#world-monitor-select").addEventListener("click", () => state.deck?.select("headphones"));
    $("#world-play").addEventListener("click", () => {
      if (audition.active) stopPreview();
      state.deck?.toggle();
    });
    $("#world-pin").addEventListener("click", async () => {
      const report = state.report;
      if (!report || state.loadedReport !== report) return;
      if (state.baseline) {
        state.baseline = null;
        renderScores();
        if (state.deck.track("baseline")) {
          const time = state.deck.currentTime();
          const bytes = new Map(state.deck.tracks.map(track => [track.id, track.bytes]));
          await loadDeck(bytes);
          if (report === state.report) state.deck.seekTo(time);
        }
      } else {
        const track = state.deck.track(report.model ? "aligned" : "input");
        state.baseline = { report, bytes: track?.bytes };
        renderScores();
      }
    });
    $("#world-device").addEventListener("click", runOnDevice);
    $$("[data-world-policy]").forEach((group) => group.addEventListener("click", (event) => {
      const button = event.target.closest("[data-policy]");
      if (button) setPolicy(button.dataset.policy);
    }));
    $("#world-map").addEventListener("click", onMapClick);
    $("#world-map-empty").addEventListener("click", run);
    $("#world-add-obstacle").addEventListener("click", addObstacle);
    $("#world-map-value").addEventListener("click", (event) => {
      const button = event.target.closest("[data-map-value]");
      if (!button) return;
      state.mapValue = button.dataset.mapValue;
      renderMap();
    });
    const setup = $("#world-map-setup");
    setup.addEventListener("change", onSettingChange);
    setup.addEventListener("input", onSettingInput);
    $("#world-map-provider").addEventListener("change", (event) => { state.mapProvider = event.target.value; renderMap(); });
    $("#world-cell-banner").addEventListener("click", (event) => { if (event.target.closest("[data-action=back-to-map]")) setTab("map"); });
    const settings = $("#world-settings");
    settings.addEventListener("change", onSettingChange);
    settings.addEventListener("input", onSettingInput);
    settings.addEventListener("click", onSettingClick);
    const plan = $("#world-plan");
    plan.addEventListener("pointerdown", onPlanPointerDown);
    plan.addEventListener("pointermove", onPlanPointerMove);
    plan.addEventListener("pointerup", onPlanPointerUp);
    plan.addEventListener("pointercancel", onPlanPointerUp);
    plan.addEventListener("dblclick", onPlanDoubleClick);
    plan.addEventListener("keydown", onPlanKey);
    let width = 0;
    new ResizeObserver(() => {
      if (!state.scene || plan.clientWidth === width) return;
      width = plan.clientWidth;
      drawPlan();
      drawNow();
    }).observe(plan);
  }

  function wireStageLayout() {
    const dialog = $("#world-expanded");
    const stage = $(".world-stage");
    const button = $("#world-expand");
    const narrow = matchMedia("(max-width: 760px)");
    const syncTips = () => { $(".world-tips").open = !narrow.matches; };
    syncTips();
    narrow.addEventListener("change", syncTips);

    // Move the same controls and canvas into the top layer. This keeps the
    // audio clock, selection, history and pointer handlers intact.
    function label(expanded) {
      button.firstElementChild.hidden = expanded;
      button.lastElementChild.hidden = !expanded;
    }
    button.addEventListener("click", () => {
      if (dialog.open) return dialog.close();
      dialog.append(stage);
      label(true);
      dialog.showModal();
      dialog.scrollTop = 0;
      button.focus({ preventScroll: true });
    });
    dialog.addEventListener("close", () => {
      dialog.after(stage);
      label(false);
      if (!$("#screen-world").classList.contains("is-visible")) return;
      if (!$("#inspector-world").contains(document.activeElement)) {
        button.focus({ preventScroll: true });
        stage.scrollIntoView({ block: "nearest" });
      }
    });
    window.addEventListener("hashchange", () => {
      if (dialog.open) dialog.close();
    });
  }

  function setTab(tab) {
    if (tab !== "scene" && $("#world-expanded").open) $("#world-expanded").close();
    state.tab = tab;
    $$("[data-world-tab]").forEach((button) => {
      const on = button.dataset.worldTab === tab;
      button.classList.toggle("is-active", on);
      button.setAttribute("aria-selected", String(on));
    });
    $("#world-scene").hidden = tab !== "scene";
    $("#world-map-view").hidden = tab !== "map";
    updateRunButton();
    if (tab === "scene") drawStage();
    else updateAnalysis();
  }

  function setView(view) {
    state.view = view;
    $$("[data-world-view]").forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.worldView === view)));
    // An <svg> has no hidden property; the attribute is what CSS hides.
    $("#world-plan").toggleAttribute("hidden", view !== "plan");
    $("#world-3d").hidden = view !== "3d";
    $("#world-stage-title").textContent = t(view === "plan" ? "Room · seen from above" : "Room · 3-D");
    $("#world-stage-help").textContent = t(view === "plan" ? "Drag a numbered keyframe, the round handle that sets where it faces, an obstacle or the microphone. Double-click the floor to put the selected source there at the timeline's time." : "Drag a sphere to edit its nearest keyframe. Drag empty space to orbit, scroll to zoom, right-drag to pan.");
    if (view === "3d") showRoom3d();
    else drawStage();
  }

  function viBlend() {
    const model = state.models.find(item => item.id === state.model);
    if (model?.task !== "voice_isolation") return null;
    return state.dryBlend ?? model.recommended_inference?.dry_blend ?? 0.9;
  }

  function blendLabel(blend) {
    const mic = Number(((1 - blend) * 100).toFixed(4));
    return t("{mic}% microphone · {model}% model", { mic, model: Number((blend * 100).toFixed(4)) });
  }

  function resultName(model) {
    if (!model) return t("Room only, no model");
    const name = model.display_name || model.id;
    return Number.isFinite(model.dry_blend) ? `${name} · ${blendLabel(model.dry_blend)}` : name;
  }

  /* The reference the chosen model's task calls for. */
  function applyDefaultPolicy() {
    const task = state.models.find((model) => model.id === state.model)?.task;
    setPolicy(M.defaultPolicy(task, state.scene, state.overview.policy_defaults));
  }

  function setPolicy(policy) {
    state.policy = policy;
    renderPolicies();
    if (state.report) {
      renderScores();
      state.deck?.setCurves(curves(state.report));
    }
    renderMap();
  }

  /* Any edit to the scene: the last render no longer describes it. */
  function changed({ settings = false, room = false, restoring = false } = {}) {
    if (state.receiverSelection != null) {
      const last = state.scene.rir_algorithm === "v2" ? state.scene.receiver_keyframes?.length || 0 : 0;
      state.receiverSelection = Math.min(last, state.receiverSelection);
    }
    for (const set of [audition.solo, audition.muted]) {
      for (const id of set) if (!state.scene.sources.some(source => source.source_id === id)) set.delete(id);
    }
    if (audition.active && previewSchedule().signature !== audition.signature) playPreview(state.time);
    if (!restoring) edits.record(state);
    syncHistory();
    invalidateResult();
    if (settings) renderSettings();
    if (room) state.roomShown = false;
    refresh();
  }

  function refresh() {
    state.time = Math.min(state.time, state.scene.duration_s);
    validate();
    drawStage();
    updateRunButton();
  }

  function markStale(report) {
    if (!report) return;
    state.staleReport = report;
    $("#world-stale").hidden = false;
    $("#world-restore-render").disabled = Boolean(state.job);
  }

  function invalidateResult() {
    analysisRevision += 1;
    markStale(state.report);
    state.deck?.pause();
    state.deviceRun?.abort();
    state.report = null;
    state.failureRows = [];
    updateFailurePlayback();
    state.cell = null;
    state.deviceTrack = null;
    state.deviceNote = null;
    $("#world-results").hidden = true;
    $(".world-stage").classList.remove("has-result");
    $("#world-empty").hidden = false;
    $("#world-play").disabled = true;
  }

  /* A source's colour: its role's hue, lighter for each further source of the role. */
  function roleColor(scene, s) {
    return M.shadeColor(ROLE_COLORS[scene.sources[s].role], M.roleShade(scene, s));
  }

  /* Settings ---------------------------------------------------------------- */
  function qualityName() {
    const { defaults, quality } = state.limits.renderer;
    const settings = { ...defaults, ...state.scene.render_settings };
    return Object.keys(quality).find(name => Object.entries(quality[name]).every(([k, v]) => settings[k] === v)) || "custom";
  }

  function renderSettings() {
    const scene = state.scene;
    const limits = state.limits;
    const room = scene.room;
    const host = $("#world-settings");
    const scrollTop = host.scrollTop;
    const open = new Set($$("details[data-v2-group][open]", host).map((group) => group.dataset.v2Group));
    const openSections = new Set($$("details[data-settings-group][open]", host).map((group) => group.dataset.settingsGroup));
    const settingsGroup = (name, label, content) => `<details class="world-settings-group" data-settings-group="${name}"${openSections.has(name) ? " open" : ""}><summary>${esc(label)}</summary><div>${content}</div></details>`;
    const dims = room.dimensions_m;
    const mic = M.micPosition(scene);
    const blend = viBlend();
    const presetText = PRESETS[state.preset]?.();
    const presets = Object.keys(state.overview.presets).map((name) => `<option value="${esc(name)}"${name === state.preset ? " selected" : ""}>${esc(PRESETS[name]?.()[0] || name)}</option>`);
    if (!state.preset) presets.unshift(`<option value="" selected disabled>${esc(t("Imported scene"))}</option>`);
    host.innerHTML = `<fieldset class="world-settings-form" id="world-settings-form">
      <section class="inspector-section">
        <div class="field">${fieldHead("world-preset", t("Starting point"), "preset")}
          <select class="control" id="world-preset" data-inspector-focus>${presets.join("")}</select>
          <small>${esc(presetText ? presetText[1] : t("Loaded from a file."))}</small></div>
        <div class="field">${fieldHead("world-material", t("Room type"), "roomType")}
          <select class="control" id="world-material" data-scene="material">${state.overview.materials.map((name) => `<option value="${esc(name)}"${name === room.room_type ? " selected" : ""}>${esc(MATERIALS[name]?.() || name)}</option>`).join("")}</select></div>
        <div class="field">${fieldHead("world-model", t("Enhancement model"), "model")}
          <select class="control" id="world-model" data-scene="model"><option value="">${esc(t("None · room only"))}</option>${state.models.map((model) => `<option value="${esc(model.id)}"${model.id === state.model ? " selected" : ""}>${esc(model.display_name || model.id)}</option>`).join("")}</select></div>
        ${blend == null ? "" : `<div class="field">
          <label for="world-mic-mix">${esc(t("Microphone mix-in"))}</label>
          <input class="range" id="world-mic-mix" type="range" min="0" max="90" step="1" value="${Math.round((1 - blend) * 100)}" />
          <output for="world-mic-mix" id="world-mix-value">${esc(blendLabel(blend))}</output>
          <small>${esc(t("Set to 0% for model output alone. This affects rendered audio and scores."))}</small>
        </div>`}
        ${selectField("world-renderer", t("Room renderer"), scene.rir_algorithm || "legacy", [["legacy", t("Legacy")], ["v2", "V2"]], 'data-scene="renderer"', "renderer")}
      </section>
      ${settingsGroup("scene", t("Scene options"), `
        <div class="world-grid-2">
          ${numberField("world-duration", t("Length · s"), scene.duration_s, { min: 1, max: limits.duration_s, step: 0.5, attrs: 'data-scene="duration"', help: "duration" })}
          <div class="field">${fieldHead("world-seed", t("Seed"), "seed")}<span class="world-seed"><input class="control" id="world-seed" type="number" min="0" max="4294967295" step="1" value="${esc(scene.seed)}" data-scene="seed" /><button class="button button-icon" type="button" data-action="roll-seed" title="${esc(t("Another seed"))}" aria-label="${esc(t("Another seed"))}">⚄</button></span></div>
        </div>
        <div class="field">${fieldHead("world-reference", t("Reference"), "reference")}
          <select class="control" id="world-reference" data-scene="reference">${limits.reference_rir.map((name) => `<option value="${esc(name)}"${name === scene.reference_rir ? " selected" : ""}>${esc(REFERENCES[name]?.()[0] || name)}</option>`).join("")}</select>
          <small>${esc(t("What the scores compare the output with: {description}.", { description: REFERENCES[scene.reference_rir]?.()[1] || scene.reference_rir }))}</small></div>
      `)}
      ${settingsGroup("room", t("Room and microphone"), `
        <p class="world-subhead">${esc(t("Size · m"))}</p>
        <div class="world-grid-3">${[t("Width"), t("Depth"), t("Height")].map((name, axis) => numberField(`world-dim-${axis}`, name, dims[axis], { min: 1.5, max: 30, step: 0.1, attrs: `data-scene="dim" data-axis="${axis}"` })).join("")}</div>
        <p class="world-subhead">${esc(t("Microphone · m"))}${helpTip("micPosition", t("Microphone · m"))}</p>
        <div class="world-grid-3">${["X", "Y", "Z"].map((name, axis) => numberField(`world-mic-${axis}`, name, mic[axis], { min: 0.05, max: dims[axis] - 0.05, step: 0.1, attrs: `data-scene="mic" data-axis="${axis}"` })).join("")}</div>
        ${receiverPathSettings(open)}
        ${numberField("world-radius", t("Near radius · m"), scene.near_radius_m, { min: limits.near_radius_m[0], max: limits.near_radius_m[1], step: 0.1, attrs: 'data-scene="radius"', help: "nearRadius" })}
        <div class="world-rt60" id="world-rt60">${rt60Table()}</div>
      `)}
      ${scene.rir_algorithm === "v2" ? settingsGroup("simulation", t("Acoustic simulation"), `
          ${selectField("world-quality", t("Render quality"), qualityName(), [["standard", t("Standard quality")], ["reference", t("Reference quality")], ["custom", t("Custom")]], 'data-scene="quality"', "quality")}
          ${toggleRow(t("Also render headphone and surround tracks"), 'data-scene="spatial-monitor"', state.spatialMonitor, "spatial")}
          <details class="world-v2-group" data-v2-group="advanced"${open.has("advanced") ? " open" : ""}><summary>${esc(t("Advanced renderer settings"))}</summary><div><small class="field-hint">${esc(t("The defaults suit most scenes; each setting's ? says what it does."))}</small>${v2Settings(open)}</div></details>
      `) : ""}
      ${settingsGroup("sources", t("Sources"), `
        <div class="world-section-head">
          <span class="world-inline-toggle-line"><label class="world-inline-toggle"><input type="checkbox" data-action="toggle-heights"${state.heights ? " checked" : ""} /> ${esc(t("Height and pitch"))}</label>${helpTip("heights", t("Height and pitch"))}</span></div>
        ${scene.sources.map((source, s) => (s === state.selected.source ? sourceFieldset(source, s) : sourceSummary(source, s))).join("")}
        ${addSourceRow()}
      `)}
      ${settingsGroup("obstacles", t("Obstacles"), `
        ${obstacleSettings(room, open)}
        <small class="field-hint">${esc(t("On the floor plan, drag an obstacle to move it and its corners to resize it."))}</small>
      `)}
      ${settingsGroup("comparison", "ai-coustics", aicousticsSettings())}
      ${settingsGroup("files", t("Scene file"), `
        <div class="world-file-actions">
          <label class="button button-secondary button-small world-import"><input type="file" accept=".json,.zip" data-action="import" />${esc(t("Import…"))}</label>
          <button class="button button-secondary button-small" type="button" data-action="export">${esc(t("Export scene JSON"))}</button>
        </div>
        <small class="field-hint">${esc(t("A scene package (.zip) from a render brings its audio along."))}</small>
      `)}
    </fieldset>`;
    host.scrollTop = scrollTop;
    $("#world-settings-form").disabled = Boolean(state.sweeping);
    renderSweepSetup();
    markIssues();
  }

  /* The limit map's two axes, in the map's own panel. */
  function renderSweepSetup() {
    const host = $("#world-map-setup");
    host.innerHTML = `${state.axes.map((axis, a) => axisFields(axis, a)).join("")}<p class="field-hint" id="world-sweep-summary"></p>`;
    host.disabled = Boolean(state.job);
    renderSweepSummary();
  }

  /* Sabine decay time per octave band, as the server last predicted it. */
  function rt60Table() {
    const bands = Object.entries(state.scene.room.predicted_octave_rt60_s || {}).filter(([hz]) => Number(hz) <= 4000);
    if (!bands.length) return "";
    return `<table><caption>${esc(t("Reverberation time (RT60) · s"))}${helpTip("rt60", t("Reverberation time (RT60) · s"))}</caption>
      <thead><tr>${bands.map(([hz]) => `<th scope="col">${Number(hz) >= 1000 ? `${Number(hz) / 1000}k` : esc(hz)}</th>`).join("")}<th scope="col">Hz</th></tr></thead>
      <tbody><tr>${bands.map(([, seconds]) => `<td>${fixed(seconds)}</td>`).join("")}<td></td></tr></tbody></table>`;
  }

  // A control's label, with a help tip beside it; the tip stays outside the label.
  function fieldHead(id, label, help = "") {
    return `<div class="field-head"><label class="field-name" for="${esc(id)}">${esc(label)}</label>${help ? helpTip(help, label) : ""}</div>`;
  }

  function numberField(id, label, value, { min, max, step, attrs = "", help = "" }) {
    return `<div class="field">${fieldHead(id, label, help)}<input class="control" id="${esc(id)}" type="number" value="${esc(round(value))}" min="${esc(min)}" max="${esc(max)}" step="${esc(step)}" ${attrs} /></div>`;
  }

  function selectField(id, label, current, options, attrs, help = "") {
    return `<div class="field">${fieldHead(id, label, help)}<select class="control" id="${esc(id)}" ${attrs}>${options.map(([value, name]) =>
      `<option value="${esc(value)}"${String(current) === String(value) ? " selected" : ""}>${esc(name)}</option>`).join("")}</select></div>`;
  }

  function toggleRow(label, attrs, checked, help = "") {
    const row = `<label class="toggle-row"><input type="checkbox" ${attrs}${checked ? " checked" : ""} /><span class="toggle-ui"></span><span>${esc(label)}</span></label>`;
    return help ? `<div class="toggle-line">${row}${helpTip(help, label)}</div>` : row;
  }

  const DIRECTIVITY_LABELS = {
    omnidirectional: "Omnidirectional", speech_human: "Measured human speech", speech_body_3d: "3-D speech with torso shadow", speech_cardioid: "Speech cardioid",
    cardioid: "Cardioid", supercardioid: "Supercardioid", hypercardioid: "Hypercardioid", figure_eight: "Figure eight",
  };
  const directivityOptions = (names) => names.map((id) => [id, t(DIRECTIVITY_LABELS[id] || id)]);
  const acousticProperties = () => [["absorption", t("Absorption")], ["scattering", t("Scattering")], ["transmission", t("Transmission")]];
  const calculatedSpeed = (env) => 331.3 + 0.606 * env.temperature_c + 0.0124 * env.relative_humidity_percent;
  const customSpeed = (env) => env.sound_speed_m_s != null && Math.abs(env.sound_speed_m_s - calculatedSpeed(env)) > 1e-6;

  function deviceControls(scene) {
    const presets = state.limits.device_presets;
    if (!presets) return "";
    const device = { ...presets.ideal, ...scene.device };
    const preset = Object.keys(presets).find((key) => Object.entries(presets[key]).every(([k, v]) => device[k] === v));
    const fields = [
      ["low_cut_hz", t("Low cut · Hz"), 0, 7999],
      ["high_cut_hz", t("High cut · Hz"), 0, 7999],
      ["sensitivity_db", t("Relative sensitivity · dB"), -60, 60],
      ["gain_db", t("Preamp gain · dB"), -60, 60],
      ["self_noise_dbfs", t("Self-noise · dBFS"), -160, 0],
      ["saturation_drive_db", t("Saturation drive · dB"), 0, 40],
      ["clip_level", t("Clipping threshold"), 0.000001, 1],
      ["quantization_bits", t("ADC bits"), 2, 24],
      ["agc_target_dbfs", t("AGC target · dBFS"), -60, -3],
      ["agc_attack_ms", t("AGC attack · ms"), 0.1, 1000],
      ["agc_release_ms", t("AGC release · ms"), 1, 10000],
      ["agc_max_gain_db", t("AGC maximum gain · dB"), 0, 60],
    ];
    const names = [["ideal", t("Ideal")], ["smartphone", t("Smartphone")], ["laptop", t("Laptop")], ["headset", t("Headset")], ["conference", t("Conference microphone")]];
    if (!preset) names.unshift(["custom", t("Custom")]);
    return `${selectField("world-mic-device", t("Device preset"), preset || "custom", names, 'data-electronics="preset"', "devicePreset")}
      <small class="field-hint">${esc(t("0 turns a filter off. Leave an optional field empty to leave that stage out."))}</small>
      ${toggleRow(t("Automatic gain control"), 'data-electronics="agc"', device.agc, "agc")}
      <div class="world-grid-2">${fields.map(([key, label, min, max]) =>
        `<div class="field">${fieldHead(`world-device-${key}`, label, key)}<input type="number" class="control" id="world-device-${key}" data-electronics="${key}" min="${min}" max="${max}" step="${key === "quantization_bits" ? 1 : "any"}" value="${esc(device[key] ?? "")}" ${presets.ideal[key] == null ? `placeholder="${esc(t("Optional"))}"` : "required"} /></div>`
      ).join("")}</div>`;
  }

  function v2Settings(open) {
    const scene = state.scene;
    const room = scene.room;
    const env = room.environment;
    const mic = room.receivers[0];
    const spec = state.limits.renderer;
    const settings = { ...spec.defaults, ...scene.render_settings };
    const group = (id, label, body) => `<details class="world-v2-group" data-v2-group="${id}"${open.has(id) ? " open" : ""}><summary>${esc(label)}</summary><div>${body}</div></details>`;
    const knob = (name, key) => {
      const [min, max, step] = spec.ranges[key];
      return numberField(`world-v2-${key}`, name, settings[key], { min, max, step, attrs: `data-render-field="${key}"`, help: key });
    };
    const option = (name, key) => selectField(`world-v2-${key}`, name, settings[key], spec.choices[key].map((value) => [value, value]), `data-render-field="${key}"`, key);
    const envNumber = (name, key, min, max, step, help = "") => numberField(`world-env-${key}`, name, env[key], { min, max, step, attrs: `data-world-env="${key}"`, help });
    const micField = (name, key, value, min, max, help) => numberField(`world-mic-${key}`, name, value, { min, max, step: 1, attrs: `data-world-mic="${key}"`, help });
    return `${group("environment", t("Air and microphone"), `
        <div class="world-grid-2">
          ${envNumber(t("Temperature · °C"), "temperature_c", -50, 60, 0.5, "air")}
          ${envNumber(t("Relative humidity · %"), "relative_humidity_percent", 0, 100, 1)}
          ${envNumber(t("Air pressure · Pa"), "pressure_pa", 20000, 120000, "any")}
          <div class="field">${fieldHead("world-env-sound_speed_m_s", t("Sound speed · m/s"), "soundSpeed")}
            <input class="control" id="world-env-sound_speed_m_s" data-world-env="sound_speed_m_s" type="number" min="250" max="400" step="any" value="${customSpeed(env) ? esc(round(env.sound_speed_m_s)) : ""}" placeholder="${esc(round(calculatedSpeed(env), 1))}" />
          </div>
          ${selectField("world-mic-pattern", t("Microphone directivity"), mic.directivity_id, directivityOptions(spec.mic_directivities), 'data-world-mic="directivity_id"', "micDirectivity")}
          ${micField(t("Microphone calibration · dB"), "calibration_gain_db", mic.calibration_gain_db, -24, 24, "micCalibration")}
          ${micField(t("Microphone yaw · °"), "yaw", mic.pose.orientation_ypr_deg[0], -180, 180, "micYaw")}
          ${micField(t("Microphone pitch · °"), "pitch", mic.pose.orientation_ypr_deg[1], -90, 90, "micPitch")}
        </div>`)}
      ${group("electronics", t("Microphone electronics"), deviceControls(scene))}
      ${group("surfaces", t("Surface materials"), surfaceSettings(room))}
      ${group("propagation", t("Propagation and reflections"), `
        <div class="world-grid-2">
          ${numberField("world-reflection-order", t("Reflection order"), scene.max_order, { min: 0, max: state.limits.reflection_order, step: 1, attrs: 'data-scene="reflection-order"', help: "reflectionOrder" })}
          ${selectField("world-occlusion", t("Obstacle acoustics"), settings.occlusion, [["fresnel_kirchhoff", t("Fresnel diffraction")], ["visibility", t("Hard blocking")], ["interactions", t("Object reflections and diffraction")], ["prism", t("Multi-edge prism diffraction")], ["none", t("Ignore path blocking")]], 'data-render-field="occlusion"', "occlusion")}
          ${knob(t("Geometry step · ms"), "geometry_step_ms")}
          ${knob(t("Path-filter step · ms"), "path_filter_step_ms")}
          ${knob(t("Boundary filter tail · ms"), "boundary_tail_ms")}
          ${knob(t("Admittance reference · Hz"), "admittance_reference_hz")}
          ${option(t("Air filter taps"), "air_filter_taps")}
        </div>
        ${toggleRow(t("Prune high-order paths after the early fade"), 'data-render-field="prune_early_paths"', settings.prune_early_paths, "prune")}
        ${toggleRow(t("Adapt sampling to motion and occlusion"), 'data-render-field="adaptive_sampling"', settings.adaptive_sampling, "adaptive")}
        ${toggleRow(t("Apply air absorption"), 'data-render-field="air_absorption"', settings.air_absorption, "airAbsorption")}`)}
      ${group("tail", t("Reverberant tail"), `
        ${toggleRow(t("Render late reverberation"), 'data-scene="late-reverb"', scene.late_reverb, "lateReverb")}
        ${toggleRow(t("Hybrid RIR with moving low-frequency modes"), 'data-render-field="hybrid_modal"', settings.hybrid_modal, "hybridModal")}
        <div class="world-grid-2">${knob(t("Modal crossover · Hz"), "modal_crossover_hz")}${knob(t("Maximum modes"), "modal_limit")}</div>
        ${toggleRow(t("Compensate late energy by frequency band"), 'data-render-field="band_energy_compensation"', settings.band_energy_compensation, "bandEnergy")}
        ${toggleRow(t("Spatially correlated reverberation"), 'data-render-field="spatial_late_correlation"', settings.spatial_late_correlation, "spatialCorrelation")}
        ${toggleRow(t("Directional decay and wall scattering"), 'data-render-field="directional_decay"', settings.directional_decay, "directionalDecay")}
        <div class="world-grid-2">
          ${knob(t("Mixing time · ms"), "mixing_time_ms")}${knob(t("Crossfade · ms"), "transition_ms")}
          ${option(t("FDN delay lines"), "fdn_delay_lines")}${option(t("FDN filter order"), "fdn_filter_order")}
          ${knob(t("Late-field reflection order"), "late_field_order")}${knob(t("Late pose spacing · m"), "late_pose_spacing_m")}
          ${knob(t("Late pose angle · °"), "late_pose_turn_deg")}
        </div>`)}`;
  }

  function surfaceSettings(room) {
    const choices = room.surfaces.flatMap((surface, index) => [[String(index), surface.boundary],
      ...surface.patches.map((patch, p) => [`${index}:${p}`, `${surface.boundary} · ${patch.role}`])]);
    if (!choices.some(([id]) => id === state.surfaceChoice)) state.surfaceChoice = choices[0][0];
    const [index, patch] = state.surfaceChoice.split(":").map(Number);
    const surface = room.surfaces[index];
    const face = patch === undefined ? surface : surface.patches[patch];
    const material = room.materials[face.material_id];
    const spectrum = material[state.materialProperty];
    const materials = Object.entries(room.materials).map(([id, item]) => [id, item.name]);
    return `${selectField("world-surface", t("Wall, floor, ceiling or patch"), state.surfaceChoice, choices, 'data-world-surface="selection"', "surface")}
      ${selectField("world-surface-material", t("Assigned material"), face.material_id, materials, 'data-world-surface="material"')}
      ${patch === undefined ? "" : numberField("world-surface-fraction", t("Patch area fraction"), face.area_fraction,
        { min: 0, max: 0.99, step: 0.01, attrs: 'data-world-surface="fraction"', help: "patchFraction" })}
      ${selectField("world-spectrum", t("Material spectrum"), state.materialProperty, acousticProperties(), 'data-world-surface="property"', "spectrum")}
      <small class="field-hint">${esc(t("Spectrum changes apply to every surface using this material."))}</small>
      <div class="world-grid-3">${spectrum.values.map((value, band) =>
        numberField(`world-band-${band}`, `${spectrum.center_frequencies_hz[band]} Hz`, value,
          { min: 0, max: 1, step: "any", attrs: `data-world-band="${band}"` })).join("")}</div>`;
  }

  function obstacleSettings(room, open) {
    state.obstacleIndex = Math.max(0, Math.min(state.obstacleIndex, room.objects.length - 1));
    const item = room.objects[state.obstacleIndex];
    const actions = `<div class="world-file-actions"><button class="button button-secondary button-small" type="button" data-action="add-obstacle"${room.objects.length >= OBSTACLES ? " disabled" : ""}>${esc(t("+ Obstacle"))}</button>
      ${item ? `<button class="button button-secondary button-small" type="button" data-action="remove-obstacle">${esc(t("Remove obstacle"))}</button>` : ""}</div>`;
    if (!item) return actions;
    const [x, y, width, depth] = M.objectBounds(item);
    const spectral = state.scene.rir_algorithm === "v2" && item.use_material_spectrum;
    const materials = Object.entries(room.materials).map(([id, material]) => [id, material.name]);
    const fields = [["x", "X · m", x, room.dimensions_m[0]], ["y", "Y · m", y, room.dimensions_m[1]],
      ["width", t("Width"), width, room.dimensions_m[0]], ["depth", t("Depth"), depth, room.dimensions_m[1]],
      ["z_min", t("Bottom · m"), item.z_min, room.dimensions_m[2]], ["z_max", t("Top · m"), item.z_max, room.dimensions_m[2]],
      ...(spectral ? [] : acousticProperties().map(([key, label]) => [key, label, item[key], 1]))];
    return `${selectField("world-obstacle", t("Obstacle"), state.obstacleIndex, room.objects.map((entry, index) => [index, entry.object_id]), 'data-world-obstacle="selection"')}
      ${state.scene.rir_algorithm === "v2" ? selectField("world-screen-material", t("Obstacle material spectrum"),
        spectral ? item.material_id : "", [["", t("Use broadband coefficients")], ...materials], 'data-world-obstacle="spectrum"', "obstacleSpectrum") : ""}
      ${spectral ? `<small class="field-hint">${esc(t("The material sets how much sound passes through at each pitch. Its absorption and transmission together can be at most 1."))}</small>` : ""}
      <div class="world-grid-2">${fields.map(([key, label, value, max]) => numberField(`world-obstacle-${key}`, label, value,
        { min: key === "width" || key === "depth" ? 0.05 : 0, max, step: "any", attrs: `data-world-obstacle="${key}"`, help: OBSTACLE_HELP[key] })).join("")}</div>${actions}
      ${openingSettings(state.scene, item.object_id, open)}`;
  }

  function openingSettings(scene, objectId, open) {
    const keys = M.openingKeys(scene, objectId);
    const enabled = M.openingEnabled(scene);
    if (!keys.length && scene.rir_algorithm !== "v2") return "";
    const time = t("Time · s"), openness = t("Opening · %");
    return `<details class="world-v2-group" data-v2-group="openings"${open.has("openings") ? " open" : ""}><summary id="world-opening-settings">${esc(t("Vertical opening"))}</summary><div>
      <small class="field-hint">${esc(t("0% is closed and 100% fully open; between keyframes the bottom edge moves steadily."))}</small>
      ${enabled ? "" : `<small class="field-hint">${esc(t("Opening keyframes require V2 with obstacle acoustics enabled."))}</small>`}
      ${keys.length ? `<div class="world-keys-wrap"><table class="world-keys"><thead><tr><th>#</th><th>${esc(time)}</th><th>${esc(openness)}</th><th>${esc(t("Delete"))}</th></tr></thead><tbody>
        ${keys.map((key, k) => `<tr data-opening-row="${k}"><td><button type="button" class="world-key-index" data-action="seek-opening" data-opening-index="${k}" aria-label="${esc(t("Go to opening keyframe {n}", { n: k + 1 }))}">${k + 1}</button></td>
          ${[["time_s", time, key.time_s, scene.duration_s], ["openness", openness, key.openness * 100, 100]].map(([field, label, value, maximum]) =>
            `<td><input class="control world-cell-input" type="number" min="0" max="${maximum}" step="any" required value="${value}" data-opening-index="${k}" data-opening-field="${field}" aria-label="${esc(t("Opening keyframe {n}, {field}", { n: k + 1, field: label }))}"/></td>`).join("")}
          <td><button class="button button-ghost button-icon button-small" type="button" data-action="delete-opening" data-opening-index="${k}" aria-label="${esc(t("Delete keyframe {n}", { n: k + 1 }))}">×</button></td></tr>`).join("")}</tbody></table></div>` : ""}
      <button class="button button-secondary button-small" type="button" data-action="add-opening"${!enabled || (scene.opening_keyframes?.length || 0) >= M.MAX_OPENING_KEYFRAMES ? " disabled" : ""}>${esc(t("Add opening keyframe"))}</button>
      <small class="field-hint">${esc(t("Add a keyframe at the playhead, then set its opening percentage."))}</small>
    </div></details>`;
  }

  function aicousticsSettings() {
    const config = state.aicoustics;
    const cap = state.overview.aicoustics;
    return `<div class="world-aicoustics">
      ${toggleRow(t("Compare with ai-coustics"), `data-aicoustics="enabled"${cap?.available ? "" : " disabled"}`, config.enabled, "aicoustics")}
      ${cap?.available ? "" : `<small class="field-hint">${esc(t("Install aic-sdk==3.3.0 on the server to enable comparison."))}</small>`}
      <div${config.enabled ? "" : " hidden"}>
        <label class="field"><span>${esc(t("ai-coustics SDK key"))}</span><input class="control" type="password" data-aicoustics="key" value="${esc(config.key)}" autocomplete="off" spellcheck="false" /></label>
        <div class="field">${fieldHead("world-aic-model", t("ai-coustics model"), "aicModel")}<select class="control" id="world-aic-model" data-aicoustics="model">${(cap?.models || []).map((model) => `<option value="${esc(model.id)}"${model.id === config.model_id ? " selected" : ""}>${esc(model.label)}</option>`).join("")}</select></div>
        <div class="field"><div class="field-head"><label for="world-aic-level">${esc(t("Enhancement strength"))} · <output data-aicoustics-level>${fixed(config.enhancement_level, 2)}</output></label>${helpTip("aicStrength", t("Enhancement strength"))}</div><input class="range" id="world-aic-level" type="range" min="0" max="1" step="0.05" value="${config.enhancement_level}" data-aicoustics="level" /></div>
        <small class="field-hint">${esc(t("Uses the same scene input on this server. SDK licensing and usage reporting require network access. The key stays in this tab and the running job; it is excluded from saved scenes, history and exports."))}</small>
        <button type="button" class="link-button" data-aicoustics="forget">${esc(t("Forget ai-coustics key"))}</button>
      </div></div>`;
  }

  function receiverPathSettings(open) {
    const scene = state.scene;
    // Legacy still lists a path made in V2, so that its points can be removed there.
    if (scene.rir_algorithm !== "v2" && !scene.receiver_keyframes?.length) return "";
    const keys = M.receiverKeys(scene);
    const fields = KEY_FIELDS.filter(([, , , extra]) => state.heights || !extra);
    return `<details class="world-v2-group" data-v2-group="receiver-path"${open.has("receiver-path") ? " open" : ""}><summary>${esc(t("Microphone path"))}</summary><div>
      <small class="field-hint">${esc(t("The microphone starts where the room settings put it and moves in straight lines between keyframes, at most 2 m/s."))}</small>
      <div class="world-keys-wrap"><table class="world-keys"><thead><tr><th>#</th>${fields.map(([, label]) => `<th>${esc(label())}</th>`).join("")}<th>${esc(t("Delete"))}</th></tr></thead><tbody>
      ${keys.map((key, k) => {
        const values = { time: key.time_s, x: key.position_m[0], y: key.position_m[1], z: key.position_m[2], yaw: key.yaw_deg || 0, pitch: key.pitch_deg || 0 };
        return `<tr data-receiver-row="${k}"><td><button type="button" class="world-key-index" data-action="seek-receiver" data-receiver-key="${k}">${k + 1}</button></td>${fields.map(([field, label, step]) => `<td><input class="control world-cell-input" type="number" step="${step}" value="${esc(round(values[field]))}" data-receiver-key="${k}" data-field="${field}" aria-label="${esc(t("Microphone keyframe {n}, {field}", { n: k + 1, field: label() }))}"${k === 0 ? " readonly" : ""}/></td>`).join("")}<td><button class="button button-ghost button-icon button-small" type="button" data-action="delete-receiver" data-receiver-key="${k}" aria-label="${esc(t("Delete keyframe {n}", { n: k + 1 }))}"${k === 0 ? " disabled" : ""}>×</button></td></tr>`;
      }).join("")}</tbody></table></div>
      <button class="button button-secondary button-small" type="button" data-action="add-receiver"${keys.length >= 64 || scene.rir_algorithm !== "v2" ? " disabled" : ""}>${esc(t("Add microphone keyframe"))}</button>
      <small class="field-hint">${esc(t("Adds a point at the timeline position, or at the end when the timeline is at zero. The first row follows the microphone settings above."))}</small>
    </div></details>`;
  }

  function sourceFieldset(source, s) {
    const scene = state.scene;
    const still = M.isStill(source);
    const upload = state.uploads[source.asset_id];
    const reference = state.assets[source.asset_id];
    const chosen = reference?.upload_id ? "upload" : reference?.sample || source.asset_id;
    const voices = [];
    const noises = [];
    for (const asset of state.overview.assets) {
      // Keep legacy scenes selectable without listing the same recording twice.
      if (asset.id === "speaker-a-2" && chosen !== asset.id) continue;
      const noise = NOISE_NAMES[asset.id];
      const label = noise ? noise() : asset.id;
      const options = noise ? noises : voices;
      options.push(`<option value="${esc(asset.id)}"${chosen === asset.id ? " selected" : ""}>${esc(label)} · ${fixed(asset.duration_s)} s</option>`);
    }
    const samples = `<optgroup label="${esc(t("Speech"))}">${voices.join("")}</optgroup><optgroup label="${esc(t("Noise"))}">${noises.join("")}</optgroup>`;
    const uploadOption = upload ? `<option value="upload"${chosen === "upload" ? " selected" : ""}>${esc(t("Uploaded: {name}", { name: upload }))}</option>` : "";
    const fields = KEY_FIELDS.filter(([, , , extra]) => state.heights || !extra);
    const speeds = source.keyframes.map((_, k) => M.segmentSpeed(source, k)).filter((value) => value !== null);
    const top = speeds.length ? Math.max(...speeds) : 0;
    const roles = state.limits.roles.map((role) => `<button type="button" role="radio" aria-checked="${role === source.role}" data-action="set-role" data-source="${s}" data-role="${role}">${esc(ROLE_NAMES[role]())}</button>`).join("");
    const foot = still
      ? `<span class="field-hint">${esc(t("Stays at one spot; drag it on the plan to move it."))}${helpTip("keyframes", t("Keyframes"))}</span>`
      : `<button class="button button-secondary button-small" type="button" data-action="add-key" data-source="${s}">${esc(t("Add keyframe at {time} s", { time: fixed(state.time) }))}</button><span class="field-hint">${esc(t("Top speed {speed} m/s", { speed: fixed(top, 1) }))}${helpTip("keyframes", t("Keyframes"))}</span>`;
    return `<fieldset class="world-source" style="--role:${roleColor(scene, s)}">
      <legend><i></i>${esc(source.source_id)}</legend>
      <div class="world-source-head">
        <span class="world-role"><span class="segmented" role="radiogroup" aria-label="${esc(t("Role of {source}", { source: source.source_id }))}">${roles}</span>${helpTip("role", t("Role of {source}", { source: source.source_id }))}</span>
        <button class="button button-ghost button-icon button-small" type="button" data-action="remove-source" data-source="${s}" aria-label="${esc(t("Remove {source}", { source: source.source_id }))}" title="${esc(scene.sources.length > 1 ? t("Remove {source}", { source: source.source_id }) : t("A scene keeps at least one source."))}"${scene.sources.length > 1 ? "" : " disabled"}>×</button>
      </div>
      <div class="field">${fieldHead(`world-asset-${s}`, t("Audio"), "audio")}
        <select class="control" id="world-asset-${s}" data-source="${s}" data-field="asset">${samples}${uploadOption}</select>
        <label class="pipe-file"><input type="file" accept="audio/*,.wav,.flac" data-source="${s}" data-field="upload" /><span>${esc(t("Upload a clip instead…"))}</span></label></div>
      <div class="world-grid-2">
        ${numberField(`world-gain-${s}`, t("Gain · dB"), source.gain_db, { min: state.limits.gain_db[0], max: state.limits.gain_db[1], step: 1, attrs: `data-source="${s}" data-field="gain"`, help: "gain" })}
        ${numberField(`world-start-${s}`, t("Starts at · s"), source.start_s, { min: 0, max: scene.duration_s, step: 0.1, attrs: `data-source="${s}" data-field="start"`, help: "start" })}
      </div>
      <div class="field">${fieldHead(`world-trajectory-${s}`, t("Trajectory"), "trajectory")}
        <select class="control" id="world-trajectory-${s}" data-source="${s}" data-field="trajectory">
          ${[["linear", t("Linear")], ["cubic_hermite", t("Smooth start and stop")], ["minimum_jerk", t("Minimum jerk")]].map(([value, label]) => `<option value="${value}"${(source.trajectory || "linear") === value ? " selected" : ""}>${esc(label)}</option>`).join("")}
        </select></div>
      ${scene.rir_algorithm === "v2" ? sourceV2Settings(scene, source, s) : ""}
      ${toggleRow(t(source.role === "noise" ? "Loop the clip" : "Repeat complete clips"), `data-source="${s}" data-field="repeat"`, source.repeat, source.role === "noise" ? "loop" : "repeat")}
      ${toggleRow(t("Stays still"), `data-source="${s}" data-field="still"`, still, "still")}
      <div class="world-keys-wrap"><table class="world-keys"><thead><tr><th scope="col">#</th>${fields.map(([, label]) => `<th scope="col" class="num">${esc(label())}</th>`).join("")}<th scope="col"><span class="visually-hidden">${esc(t("Delete"))}</span></th></tr></thead>
        <tbody>${source.keyframes.map((key, k) => keyRow(source, s, key, k, fields)).join("")}</tbody></table></div>
      <div class="world-key-foot">${foot}</div>
    </fieldset>`;
  }

  /* A source that is not selected: one line that selects it. */
  function sourceSummary(source, s) {
    const facts = [ROLE_NAMES[source.role](), `${source.gain_db > 0 ? "+" : ""}${round(source.gain_db, 1)} dB`,
      M.isStill(source) ? t("still") : t("{count} keyframes", { count: source.keyframes.length })];
    return `<button class="world-source-summary" type="button" data-action="select-source" data-source="${s}" style="--role:${roleColor(state.scene, s)}"><i></i><strong>${esc(source.source_id)}</strong><span>${esc(facts.join(" · "))}</span></button>`;
  }

  function sourceV2Settings(scene, source, index) {
    const transducer = scene.room.sources.find((item) => item.transducer_id === source.source_id);
    return `<div class="world-grid-2">
      ${selectField(`world-source-pattern-${index}`, t("Source directivity"), transducer.directivity_id,
        directivityOptions(state.limits.renderer.source_directivities), `data-source="${index}" data-field="directivity"`, "sourceDirectivity")}
      ${numberField(`world-source-spl-${index}`, t("Source level at 1 m · dB SPL"), transducer.power_db_spl_at_1m,
        { min: 30, max: 110, step: "any", attrs: `data-source="${index}" data-field="spl"`, help: "sourceSpl" })}
    </div>`;
  }

  function addSourceRow() {
    const count = state.scene.sources.length;
    const limit = state.limits.sources;
    const full = count >= limit;
    const title = full ? ` disabled title="${esc(t("A scene holds at most {count} sources.", { count: limit }))}"` : "";
    return `<div class="world-source-add">
      <button class="button button-secondary button-small" type="button" data-action="add-source" data-kind="talker"${title}>${esc(t("+ Talker"))}</button>
      <button class="button button-secondary button-small" type="button" data-action="add-source" data-kind="noise"${title}>${esc(t("+ Noise"))}</button>
      <span class="field-hint">${esc(t("{count} of {limit} sources", { count, limit }))}</span>
    </div>`;
  }

  function keyRow(source, s, key, k, fields) {
    const values = { time: key.time_s, x: key.position_m[0], y: key.position_m[1], z: key.position_m[2], yaw: key.yaw_deg, pitch: key.pitch_deg || 0 };
    const selected = state.selected.source === s && state.selected.key === k;
    // Time zero anchors every path.
    const locked = (field) => field === "time" && k === 0;
    return `<tr data-row="${s}:${k}" class="${selected ? "is-selected" : ""}">
      <td><button class="world-key-index" type="button" data-action="select-key" data-key="${s}:${k}" aria-label="${esc(t("Select keyframe {n}", { n: k + 1 }))}">${k + 1}</button></td>
      ${fields.map(([field, label, step]) => `<td><input class="control world-cell-input" type="number" step="${step}" value="${esc(round(values[field]))}" data-key="${s}:${k}" data-field="${field}" aria-label="${esc(t("Keyframe {n}, {field}", { n: k + 1, field: label() }))}"${locked(field) ? " readonly" : ""} /></td>`).join("")}
      <td><button class="button button-ghost button-icon button-small" type="button" data-action="delete-key" data-key="${s}:${k}" aria-label="${esc(t("Delete keyframe {n}", { n: k + 1 }))}"${k === 0 ? " disabled" : ""}>×</button></td>
    </tr>`;
  }

  function axisFields(axis, a) {
    const parsed = M.parseValues(axis.text, state.limits.sweep_cells);
    const other = state.axes[1 - a].parameter;
    return `<div class="world-axis">
      <div class="field"><label for="world-axis-${a}">${esc(t(a ? "Rows ↓" : "Columns →"))}</label>
        <select class="control" id="world-axis-${a}" data-axis-index="${a}" data-field="parameter">${state.overview.sweep_parameters.map((name) => `<option value="${esc(name)}"${name === axis.parameter ? " selected" : ""}${name === other ? " disabled" : ""}>${esc(parameterName(name))}</option>`).join("")}</select>
        <small>${esc(PARAMETERS[axis.parameter]?.()[1] || "")}</small></div>
      <div class="field"><label for="world-values-${a}">${esc(t("Values"))}</label>
        <input class="control" id="world-values-${a}" value="${esc(axis.text)}" data-axis-index="${a}" data-field="values" spellcheck="false" autocomplete="off" />
        <small class="${parsed.error ? "is-error" : ""}" data-axis-note="${a}">${esc(axisNote(parsed))}</small></div>
    </div>`;
  }

  function axisNote(parsed) {
    if (!parsed.error) return t("{count} values: {values}", { count: parsed.values.length, values: parsed.values.join(", ") });
    if (parsed.error.kind === "empty") return t("Enter at least one value, separated by commas.");
    if (parsed.error.kind === "number") return t("“{value}” is not a number.", { value: parsed.error.value });
    return t("At most {count} values.", { count: parsed.error.value });
  }

  function sweepAxes() {
    return state.axes.map((axis) => ({ parameter: axis.parameter, ...M.parseValues(axis.text, state.limits.sweep_cells) }));
  }

  function renderSweepSummary() {
    const node = $("#world-sweep-summary");
    if (!node) return;
    const axes = sweepAxes();
    const cells = axes[0].values.length * axes[1].values.length;
    const over = cells > state.limits.sweep_cells;
    const absent = absentKind();
    node.classList.toggle("is-error", over || Boolean(absent));
    node.textContent = absent ? ABSENT[absent]() : axes.some((axis) => axis.error) ? "" : t(over ? "{cells} cells; the limit is {limit}." : "{cells} cells, one render of the scene each.", { cells, limit: state.limits.sweep_cells });
  }

  /* The role a sweep axis changes when the scene has no source of it. */
  function absentKind() {
    const roles = state.axes.map((axis) => state.overview.sweep_roles[axis.parameter]);
    return roles.find((role) => !state.scene.sources.some((source) => source.role === role));
  }

  function onSettingInput(event) {
    if (event.target.id === "world-mic-mix") {
      state.dryBlend = (100 - event.target.valueAsNumber) / 100;
      $("#world-mix-value").textContent = blendLabel(state.dryBlend);
      invalidateResult();
      updateRunButton();
      return;
    }
    if (event.target.dataset.aicoustics === "key") {
      state.aicoustics.key = event.target.value.trim();
      updateRunButton();
      return;
    }
    if (event.target.dataset.aicoustics === "level") {
      state.aicoustics.enhancement_level = Number(event.target.value);
      $("[data-aicoustics-level]").textContent = fixed(state.aicoustics.enhancement_level, 2);
      invalidateResult();
      updateRunButton();
      return;
    }
    const target = event.target;
    if (target.type === "number" && (target.value || target.dataset.worldEnv === "sound_speed_m_s") && target.validity.valid) {
      if (target.dataset.field === "spl") {
        onSourceChange(target, Number(target.dataset.source));
        return;
      }
      if (updateV2Setting(target, Number(target.value), { report: false })) return;
    }
    if (target.dataset.field !== "values") return;
    const a = Number(target.dataset.axisIndex);
    state.axes[a].text = target.value;
    const parsed = M.parseValues(target.value, state.limits.sweep_cells);
    const note = $(`[data-axis-note="${a}"]`);
    note.textContent = axisNote(parsed);
    note.classList.toggle("is-error", Boolean(parsed.error));
    renderSweepSummary();
    updateRunButton();
  }

  async function onSettingChange(event) {
    const target = event.target;
    if (target.dataset.aicoustics) {
      const field = target.dataset.aicoustics;
      if (field === "enabled") { state.aicoustics.enabled = target.checked; state.aicoustics.autoShow = target.checked; }
      if (field === "model") state.aicoustics.model_id = target.value;
      if (field === "key") { state.aicoustics.key = target.value.trim(); return updateRunButton(); }
      if (field === "level") state.aicoustics.enhancement_level = Number(target.value);
      invalidateResult(); renderSettings(); updateRunButton(); return;
    }
    const scene = state.scene;
    const value = Number(target.value);
    const kind = target.dataset.scene;
    try {
      if (target.dataset.electronics) {
        const key = target.dataset.electronics;
        const presets = state.limits.device_presets;
        if (!target.reportValidity()) return;
        if (key === "preset") {
          if (!presets[target.value]) return;
          scene.device = { ...presets[target.value] };
        } else {
          scene.device = { ...presets.ideal, ...scene.device, [key]: target.type === "checkbox" ? target.checked : target.value === "" ? null : value };
        }
        changed({ settings: true });
      } else if (kind === "quality") {
        const renderer = state.limits.renderer;
        if (target.value === "custom") {
          target.value = qualityName();
          $('[data-v2-group="advanced"]').open = true;
          return;
        }
        scene.render_settings = { ...renderer.defaults, ...scene.render_settings, ...renderer.quality[target.value] };
        changed({ settings: true });
        $("#world-quality").focus({ preventScroll: true });
      } else if (kind === "renderer") {
        scene.rir_algorithm = target.value;
        changed({ settings: true });
        $("#world-renderer").focus({ preventScroll: true });
      } else if (kind === "spatial-monitor") {
        state.spatialMonitor = target.checked;
      } else if (updateV2Setting(target, value)) {
        return;
      } else if (target.id === "world-preset") {
        loadPreset(target.value);
        applyDefaultPolicy();
        changed({ settings: true, room: true });
      } else if (kind === "duration") {
        if (!(value > 0)) return renderSettings();
        state.scene = M.withDuration(scene, Math.min(value, state.limits.duration_s));
        changed({ settings: true });
      } else if (kind === "seed") {
        await redrawMaterials(scene.room.room_type, Math.max(0, Math.min(4294967295, Math.round(value) || 0)));
      } else if (kind === "material") {
        await redrawMaterials(target.value, scene.seed);
      } else if (kind === "dim") {
        if (!(value > 0)) return renderSettings();
        state.scene = M.withRoomSize(scene, Number(target.dataset.axis), value);
        changed({ room: true });
      } else if (kind === "mic") {
        M.micPosition(scene)[Number(target.dataset.axis)] = value;
        changed({ room: true });
      } else if (kind === "reference") {
        scene.reference_rir = target.value;
        changed({ settings: true });
        renderPolicies();
      } else if (kind === "radius") {
        scene.near_radius_m = value;
        changed();
        renderPolicies();
      } else if (kind === "model") {
        state.model = target.value;
        invalidateResult();
        renderSettings();
        applyDefaultPolicy();
        updateRunButton();
      } else if (target.dataset.source !== undefined) {
        await onSourceChange(target, Number(target.dataset.source));
      } else if (target.dataset.receiverKey !== undefined) {
        const k = Number(target.dataset.receiverKey);
        if (k === 0 || !Number.isFinite(value)) return renderSettings();
        const key = scene.receiver_keyframes[k - 1];
        const field = target.dataset.field;
        if (field === "time") key.time_s = value;
        else if (field === "yaw") key.yaw_deg = value;
        else if (field === "pitch") key.pitch_deg = value;
        else key.position_m["xyz".indexOf(field)] = value;
        changed({ settings: field === "time", room: true });
      } else if (target.dataset.openingField) {
        const objectId = scene.room.objects[state.obstacleIndex].object_id;
        const key = M.openingKeys(scene, objectId)[Number(target.dataset.openingIndex)];
        const field = target.dataset.openingField;
        if (!target.reportValidity()) {
          target.value = field === "time_s" ? key.time_s : key.openness * 100;
          return;
        }
        key[field] = field === "time_s" ? value : value / 100;
        changed();
      } else if (target.dataset.key) {
        onKeyChange(target);
      } else if (target.dataset.field === "parameter") {
        state.axes[Number(target.dataset.axisIndex)].parameter = target.value;
        renderSettings();
        updateRunButton();
      } else if (target.dataset.action === "toggle-heights") {
        state.heights = target.checked;
        renderSettings();
      } else if (target.dataset.action === "import") {
        await importScene(target.files[0]);
      }
    } catch (error) {
      shell().toast(t(error.message), true);
    }
  }

  function updateV2Setting(target, value, { report = true } = {}) {
    const { renderField, worldEnv, worldMic, worldSurface, worldBand, worldObstacle } = target.dataset;
    const kind = target.dataset.scene;
    if (!(renderField || worldEnv || worldMic || worldSurface || worldBand !== undefined || worldObstacle
          || kind === "reflection-order" || kind === "late-reverb")) return false;
    const scene = state.scene;
    const room = scene.room;
    if (target.type === "number" && (!target.checkValidity() || (!target.value && worldEnv !== "sound_speed_m_s"))) {
      if (report) target.reportValidity();
      return true;
    }
    if (renderField) {
      scene.render_settings ||= { ...state.limits.renderer.defaults };
      scene.render_settings[renderField] = target.type === "checkbox" ? target.checked
        : renderField === "occlusion" ? target.value : value;
      $("#world-quality").value = qualityName();
    } else if (kind === "reflection-order") {
      scene.max_order = value;
    } else if (kind === "late-reverb") {
      scene.late_reverb = target.checked;
    } else if (worldEnv) {
      const air = room.environment;
      const wasCustom = customSpeed(air);
      air[worldEnv] = target.value === "" ? null : value;
      if (worldEnv !== "sound_speed_m_s" && !wasCustom) air.sound_speed_m_s = null;
      $("#world-env-sound_speed_m_s").placeholder = round(calculatedSpeed(air), 1);
    } else if (worldMic) {
      const mic = room.receivers[0];
      if (worldMic === "yaw" || worldMic === "pitch") mic.pose.orientation_ypr_deg[worldMic === "yaw" ? 0 : 1] = value;
      else mic[worldMic] = worldMic === "directivity_id" ? target.value : value;
    } else if (worldObstacle) {
      if (worldObstacle === "selection") {
        state.obstacleIndex = value;
        state.pick = value;
        drawPlan();
        renderTracks();
        drawNow();
        renderV2Selection(target);
        return true;
      }
      const item = room.objects[state.obstacleIndex];
      if (worldObstacle === "spectrum") {
        if (target.value) {
          item.material_id = target.value;
          item.use_material_spectrum = true;
        } else delete item.use_material_spectrum;
        changed({ settings: true, room: true });
        return true;
      }
      const fields = ["x", "y", "width", "depth"];
      if (fields.includes(worldObstacle)) {
        const original = M.objectBounds(item);
        const bounds = [...original];
        bounds[fields.indexOf(worldObstacle)] = value;
        if (bounds[0] + bounds[2] > room.dimensions_m[0] || bounds[1] + bounds[3] > room.dimensions_m[1]) {
          if (report) {
            shell().toast(t("The obstacle must fit inside the room."), true);
            target.value = round(original[fields.indexOf(worldObstacle)]);
          }
          return true;
        }
        state.scene = M.withObjectBounds(scene, state.obstacleIndex, bounds);
      } else item[worldObstacle] = value;
    } else {
      if (worldSurface === "selection" || worldSurface === "property") {
        if (worldSurface === "selection") state.surfaceChoice = target.value;
        else state.materialProperty = target.value;
        renderV2Selection(target);
        return true;
      }
      const [surface, patch] = state.surfaceChoice.split(":").map(Number);
      const base = room.surfaces[surface];
      const slot = patch === undefined ? base : base.patches[patch];
      if (worldSurface === "material") {
        slot.material_id = target.value;
        renderV2Selection(target);
      } else if (worldSurface === "fraction") slot.area_fraction = value;
      else room.materials[slot.material_id][state.materialProperty].values[Number(worldBand)] = value;
    }
    changed({
      settings: renderField === "occlusion",
      room: Boolean(worldObstacle || worldMic || worldSurface || worldBand !== undefined),
    });
    if (renderField === "occlusion") $("#world-occlusion")?.focus({ preventScroll: true });
    return true;
  }

  function renderV2Selection(target) {
    const restore = document.activeElement === target;
    renderSettings();
    if (restore) document.getElementById(target.id)?.focus({ preventScroll: true });
  }

  async function onSourceChange(target, s) {
    const source = state.scene.sources[s];
    const field = target.dataset.field;
    if (field === "gain") source.gain_db = Number(target.value);
    else if (field === "directivity" || field === "spl") {
      const transducer = state.scene.room.sources.find((item) => item.transducer_id === source.source_id);
      if (field === "directivity") transducer.directivity_id = target.value;
      else if (target.value && target.checkValidity()) transducer.power_db_spl_at_1m = Number(target.value);
      else { target.value = transducer.power_db_spl_at_1m; return; }
    }
    else if (field === "trajectory") {
      source.trajectory = target.value;
      return changed({ settings: true, room: true });
    }
    else if (field === "start") source.start_s = Math.max(0, Number(target.value));
    else if (field === "repeat") source.repeat = target.checked;
    else if (field === "still") {
      state.scene = M.withStill(state.scene, s, target.checked);
      state.selected = { source: s, key: 0 };
      return changed({ settings: true, room: true });
    } else if (field === "asset") {
      if (target.value === "upload") return;
      state.assets[source.asset_id] = { sample: target.value };
    } else if (field === "upload") {
      const file = target.files[0];
      if (!file) return;
      state.assets[source.asset_id] = await window.PureSoundApp.uploadDescriptor(file);
      state.uploads[source.asset_id] = file.name;
      return changed({ settings: true });
    }
    changed();
  }

  function onKeyChange(target) {
    const [s, k] = target.dataset.key.split(":").map(Number);
    const key = state.scene.sources[s].keyframes[k];
    const value = Number(target.value);
    if (!Number.isFinite(value)) return renderSettings();
    const field = target.dataset.field;
    if (field === "time") key.time_s = value;
    else if (field === "yaw") key.yaw_deg = value;
    else if (field === "pitch") key.pitch_deg = value;
    else key.position_m["xyz".indexOf(field)] = value;
    state.selected = { source: s, key: k };
    changed({ settings: field === "time", room: true });
  }

  function onSettingClick(event) {
    if (event.target.closest('[data-aicoustics="forget"]')) {
      state.aicoustics.key = ""; state.aicoustics.enabled = false;
      invalidateResult();
      renderSettings(); updateRunButton(); return;
    }
    const button = event.target.closest("button[data-action]");
    if (!button || state.sweeping) return;
    const action = button.dataset.action;
    if (action === "add-opening" || action === "delete-opening" || action === "seek-opening") {
      editOpening(action, Number(button.dataset.openingIndex));
    } else if (action === "add-receiver") {
      state.scene = M.withReceiverKeyframe(state.scene, state.time > 0 ? state.time : state.scene.duration_s);
      changed({ settings: true, room: true });
    } else if (action === "delete-receiver") {
      const k = Number(button.dataset.receiverKey);
      if (k > 0) state.scene.receiver_keyframes.splice(k - 1, 1);
      changed({ settings: true, room: true });
    } else if (action === "seek-receiver") {
      selectReceiver(Number(button.dataset.receiverKey));
    } else if (action === "roll-seed") {
      redrawMaterials(state.scene.room.room_type, Math.floor(Math.random() * 2 ** 31));
    } else if (action === "select-key") {
      const [s, k] = button.dataset.key.split(":").map(Number);
      select(s, k, { seek: true });
    } else if (action === "delete-key") {
      const [s, k] = button.dataset.key.split(":").map(Number);
      state.scene = M.withoutKeyframe(state.scene, s, k);
      state.selected = { source: s, key: Math.max(0, k - 1) };
      changed({ settings: true, room: true });
    } else if (action === "add-key") {
      addKeyframe(Number(button.dataset.source), state.time);
    } else if (action === "add-source") {
      addSource(button.dataset.kind);
    } else if (action === "remove-source") {
      removeSource(Number(button.dataset.source));
    } else if (action === "add-obstacle") {
      addObstacle();
    } else if (action === "remove-obstacle") {
      removeObstacle(state.obstacleIndex);
    } else if (action === "select-source") {
      select(Number(button.dataset.source), 0);
    } else if (action === "set-role") {
      state.scene = M.withRole(state.scene, Number(button.dataset.source), button.dataset.role);
      changed({ settings: true, room: true });
    } else if (action === "export") {
      download(new Blob([JSON.stringify({ scene: state.scene, assets: state.assets }, null, 2)], { type: "application/json" }), "scene.json");
    }
  }

  function addSource(kind) {
    const added = M.addSource(state.scene, kind, state.limits);
    if (!added) return;
    state.scene = added.scene;
    state.assets[added.scene.sources[added.index].asset_id] = { sample: added.sample };
    state.receiverSelection = state.pick = null;
    state.selected = { source: added.index, key: 0 };
    changed({ settings: true, room: true });
    $(`#world-asset-${added.index}`)?.closest("fieldset")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  /* A screen between the microphone and the selected source, where it is now. */
  function addObstacle() {
    if (state.sweeping) return;
    const source = state.scene.sources[state.selected.source];
    const added = M.addObstacle(state.scene, M.pose(source, state.time).position_m, OBSTACLES);
    if (!added) return shell().toast(t("A scene holds at most {count} obstacles.", { count: OBSTACLES }), true);
    state.scene = added.scene;
    state.obstacleIndex = added.index;
    state.pick = added.index;
    changed({ settings: true, room: true });
    // Ready for the arrow keys and Delete.
    if (state.view === "plan") $(`#world-plan [data-object="${added.index}"]`)?.focus({ preventScroll: true });
  }

  function removeObstacle(index) {
    const [object] = state.scene.room.objects.splice(index, 1);
    if (state.scene.opening_keyframes) {
      const remaining = state.scene.opening_keyframes.filter(key => key.object_id !== object.object_id);
      if (remaining.length) state.scene.opening_keyframes = remaining;
      else delete state.scene.opening_keyframes;
    }
    state.pick = null;
    changed({ settings: true, room: true });
  }

  function editOpening(action, index) {
    const scene = state.scene;
    const objectId = scene.room.objects[state.obstacleIndex].object_id;
    const keys = M.openingKeys(scene, objectId);
    if (action === "add-opening") {
      const at = Math.min(scene.duration_s, round(state.time));
      const next = M.withOpeningKeyframe(scene, objectId, at);
      index = M.openingKeys(next, objectId).findIndex(key => key.time_s === at);
      if (next !== scene) {
        state.scene = next;
        changed({ settings: true });
      }
      $(`[data-opening-index="${index}"][data-opening-field="openness"]`)?.focus();
    } else if (action === "delete-opening") {
      const all = scene.opening_keyframes;
      const position = all.indexOf(keys[index]);
      if (position < 0) return;
      all.splice(position, 1);
      if (!all.length) delete scene.opening_keyframes;
      changed({ settings: true });
      ($(`[data-opening-index="${Math.min(index, keys.length - 2)}"][data-opening-field="openness"]`) ||
        $('button[data-action="add-opening"]:enabled') || $("#world-opening-settings"))?.focus();
    } else {
      seek(keys[index].time_s, { deck: true });
    }
  }

  function removeSource(s) {
    const asset = state.scene.sources[s].asset_id;
    state.scene = M.removeSource(state.scene, s);
    if (!state.scene.sources.some((source) => source.asset_id === asset)) {
      delete state.assets[asset];
      delete state.uploads[asset];
    }
    const selected = state.selected.source;
    state.selected = selected === s ? { source: Math.min(s, state.scene.sources.length - 1), key: 0 } : { ...state.selected, source: selected > s ? selected - 1 : selected };
    changed({ settings: true, room: true });
  }

  /* A keyframe at `time`; a source that stays still moves to `position`. */
  function addKeyframe(s, time, position = null) {
    if (M.isStill(state.scene.sources[s])) {
      if (!position) return;
      moveTarget({ source: s, key: 0 }, position);
      return changed({ settings: true, room: true });
    }
    if (state.scene.sources[s].keyframes.length >= state.limits.keyframes) {
      shell().toast(t("A source can have at most {count} keyframes.", { count: state.limits.keyframes }), true);
      return;
    }
    const { scene, index } = M.withKeyframe(state.scene, s, time);
    if (position) scene.sources[s].keyframes[index].position_m.splice(0, 2, ...position);
    state.scene = scene;
    state.selected = { source: s, key: index };
    changed({ settings: true, room: true });
  }

  /* New materials for a room type and seed.  Only the room changes, so edits
   * made while the request runs are kept; a superseded answer is dropped and
   * a failure puts the panel back. */
  async function redrawMaterials(roomType, seed) {
    const ticket = ++state.materials;
    try {
      const { scene } = await api("/api/world/materials", { method: "POST", body: JSON.stringify({ scene: requestScene(), room_type: roomType, seed }) });
      if (ticket !== state.materials) return;
      Object.assign(state.scene.room, { room_type: scene.room.room_type, surfaces: scene.room.surfaces, materials: scene.room.materials });
      state.scene.seed = scene.seed;
      changed({ settings: true, room: true });
    } catch (error) {
      if (ticket !== state.materials) return;
      renderSettings();
      shell().toast(t(error.message), true);
    }
  }

  /* Selection and time ------------------------------------------------------ */
  function selectReceiver(frame) {
    state.receiverSelection = frame;
    state.pick = null;
    seek(M.receiverKeys(state.scene)[frame].time_s, { deck: true });
    drawStage();
  }

  function select(s, k, { seek: jump = false } = {}) {
    state.receiverSelection = null;
    const other = state.selected.source !== s;
    state.selected = { source: s, key: k };
    state.pick = null;
    if (other) {
      renderSettings();
      $(".world-source")?.scrollIntoView({ block: "nearest" });
    }
    $$(".world-keys tr.is-selected").forEach((row) => row.classList.remove("is-selected"));
    $(`.world-keys tr[data-row="${s}:${k}"]`)?.classList.add("is-selected");
    drawPlan();
    drawTicks();
    if (jump) seek(state.scene.sources[s].keyframes[k].time_s, { deck: true });
    else drawNow();
  }

  function seek(time, { deck = false } = {}) {
    state.time = Math.max(0, Math.min(state.scene.duration_s, time));
    if (deck && audition.active) playPreview(state.time);
    else if (deck && state.report) state.deck?.seekTo(state.time);
    drawNow();
    $$("button[data-action=add-key]").forEach((button) => { button.textContent = t("Add keyframe at {time} s", { time: fixed(state.time) }); });
  }

  function tick() {
    const playing = Boolean(state.deck?.playing && state.report);
    if (audition.active && (playing || shell().current() !== "world" || state.tab !== "scene")) stopPreview();
    const clock = audition.active ? preview.time() : state.report && state.deck ? state.deck.currentTime() : null;
    if (audition.active) preview.update(M.previewParams(state.scene, clock ?? state.time, audition));
    if (clock !== null && shell().current() === "world" && (playing || clock !== state.audioTime)) {
      state.audioTime = clock;
      state.time = Math.min(state.scene.duration_s, clock);
      drawNow();
    } else if (shell().current() === "world" && failureTrack() !== state.failureTrack) {
      drawNow();
    }
    if (playing !== state.wasPlaying) {
      state.wasPlaying = playing;
      const play = $("#world-play");
      play.textContent = playing ? "❚❚" : "▶";
      play.setAttribute("aria-label", t(playing ? "Pause" : "Play"));
    }
    updateAnalysis();
    requestAnimationFrame(tick);
  }

  /* Validation -------------------------------------------------------------- */
  function requestScene() {
    const scene = structuredClone(state.scene);
    if (scene.rir_algorithm !== "v2") {
      delete scene.device;
      for (const object of scene.room.objects) delete object.use_material_spectrum;
    }
    // The room's transducer poses record where each source starts.
    for (const source of scene.sources) {
      const transducer = scene.room.sources.find((item) => item.transducer_id === source.source_id);
      transducer.pose.position_m = [...source.keyframes[0].position_m];
    }
    return scene;
  }

  /* The editor's own checks at once, the server's a moment later. */
  function validate() {
    state.issues = [...M.keyframeIssues(state.scene, state.limits), ...M.receiverIssues(state.scene, state.limits), ...M.openingIssues(state.scene)];
    state.scene.sources.forEach((source, index) => {
      if (source.role === "noise") return;
      const ref = state.assets[source.asset_id];
      const asset = ref?.upload_id ? null : state.overview.assets.find((item) => item.id === (ref?.sample || source.asset_id));
      if (asset && Math.round(asset.duration_s * 16000) > Math.round(state.scene.duration_s * 16000) - Math.round(source.start_s * 16000)) {
        state.issues.push({ kind: "clip", source: index, seconds: asset.duration_s, end: source.start_s + asset.duration_s });
      }
    });
    markIssues();
    clearTimeout(state.validateTimer);
    const ticket = ++state.validation;
    // Dimmed until the server has predicted the decay of the scene as edited.
    $("#world-rt60")?.classList.add("is-pending");
    state.validateTimer = setTimeout(async () => {
      let error = null;
      let checked = null;
      try {
        checked = await api("/api/world/validate", { method: "POST", body: JSON.stringify({ scene: requestScene(), assets: state.assets }) });
      } catch (failure) {
        error = failure.message;
      }
      if (ticket !== state.validation) return;
      if (checked) {
        state.scene.room.predicted_octave_rt60_s = checked.scene.room.predicted_octave_rt60_s;
        const table = $("#world-rt60");
        table.innerHTML = rt60Table();
        table.classList.remove("is-pending");
      }
      state.serverError = error;
      markIssues();
      updateRunButton();
    }, 250);
  }

  function issueText(issue) {
    if (issue.opening) {
      const problem = t({
        renderer: "Opening keyframes require V2 with obstacle acoustics enabled.",
        count: "A scene can hold up to 64 opening keyframes.",
        object: "The obstacle is missing.",
        range: "Time must lie inside the scene.",
        order: "Opening keyframe times must increase for each obstacle.",
        openness: "Opening percentage must be between 0 and 100.",
      }[issue.kind]);
      return issue.objectId === undefined ? problem : t("{name} · opening keyframe {n} · {problem}", { name: issue.objectId, n: issue.key + 1, problem });
    }
    if (issue.receiver) return t("Microphone keyframe {n} · {problem}", { n: issue.key + 1, problem: t({ renderer: "Microphone motion requires V2.", count: "At most 63 microphone points can follow the start.", finite: "Use finite numbers.", outside: "Position must be inside the room.", obstacle: "Position is inside an obstacle.", range: "Time must lie inside the scene.", order: "Times must increase after zero.", speed: "Microphone speed exceeds 2 m/s.", crosses: "The microphone path crosses an obstacle." }[issue.kind]) });
    return ISSUES[issue.kind]({
      n: issue.key + 1,
      previous: issue.key,
      source: state.scene.sources[issue.source].source_id,
      limit: issue.kind === "speed" ? state.limits.speed_m_s : state.limits.min_mic_distance_m,
      speed: fixed(issue.speed, 1),
      duration: state.scene.duration_s,
      seconds: fixed(issue.seconds, 3),
      end: fixed(Math.ceil(issue.end * 10) / 10, 1),
    });
  }

  function markIssues() {
    const list = $("#world-issues");
    const messages = [...new Set(state.issues.map(issueText))];
    // The server's check repeats the editor's; it adds a line only when the
    // editor found nothing.
    if (state.serverError && !state.issues.length) messages.push(t(state.serverError));
    list.hidden = !messages.length;
    list.innerHTML = messages.map((message) => `<li>${esc(message)}</li>`).join("");
    $$(".world-keys tr.is-invalid").forEach((row) => row.classList.remove("is-invalid"));
    $$(".world-source-summary").forEach((row) => row.classList.toggle("is-invalid", state.issues.some((issue) => issue.source === Number(row.dataset.source))));
    const selectedObjectId = state.scene.room.objects[state.obstacleIndex]?.object_id;
    for (const issue of state.issues) {
      if (issue.opening) {
        if (issue.objectId === selectedObjectId) $(`.world-keys tr[data-opening-row="${issue.key}"]`)?.classList.add("is-invalid");
      } else $(issue.receiver ? `.world-keys tr[data-receiver-row="${issue.key}"]` : `.world-keys tr[data-row="${issue.source}:${issue.key}"]`)?.classList.add("is-invalid");
    }
  }

  function blocker() {
    if (state.aicoustics.enabled && !state.aicoustics.key) return t("Enter the complete ai-coustics SDK key to compare.");
    if (state.issues.length || state.serverError) return t("Fix the scene first: {problem}", { problem: state.issues.length ? issueText(state.issues[0]) : t(state.serverError) });
    if (state.tab !== "map") return "";
    const axes = sweepAxes();
    if (axes.some((axis) => axis.error)) return t("Check the limit map's values.");
    const absent = absentKind();
    if (absent) return ABSENT[absent]();
    if (axes[0].values.length * axes[1].values.length > state.limits.sweep_cells) return t("The limit map has more than {limit} cells.", { limit: state.limits.sweep_cells });
    if (!state.model) return t("Pick a model: a limit map scores a model.");
    return "";
  }

  function updateRunButton() {
    const button = $("#world-run");
    if (!state.scene) return;
    const axes = sweepAxes();
    const cells = axes[0].values.length * axes[1].values.length;
    $("#world-run-label").textContent = state.tab === "map" ? t("Run sweep · {cells} cells", { cells }) : t("Render scene");
    const reason = blocker();
    button.disabled = Boolean(reason || state.job);
    button.title = reason || t(state.tab === "map" ? "Run sweep (Ctrl+Enter)" : "Render (Ctrl+Enter)");
  }

  /* The stage: floor plan, 3-D view, timeline and readout ------------------- */
  function drawStage() {
    if (!state.scene) return;
    drawPlan();
    drawTicks();
    drawNow();
    if (state.view === "3d") showRoom3d();
  }

  function drawPlan() {
    const scene = state.scene;
    const dims = scene.room.dimensions_m;
    const svg = $("#world-plan");
    const width = Math.round(Math.min(PLAN.maxWidth, Math.max(PLAN.minWidth, svg.clientWidth || 640)));
    const sparse = width < PLAN.labelWidth;
    const height = Math.round(Math.min(width * PLAN.aspect, state.report ? PLAN.compact : Infinity));
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const T = M.planTransform(dims, width, height, PLAN.pad);
    state.transform = T;
    const mic = M.micPosition(scene);
    const step = Math.max(dims[0], dims[1]) > 14 ? 2 : 1;
    const labelEvery = Math.max(1, Math.ceil(24 / (step * T.scale)));
    const grid = [];
    for (let x = 0; x <= dims[0] + 1e-9; x += step) {
      grid.push(`<line class="world-grid-line" x1="${T.x(x)}" y1="${T.y(0)}" x2="${T.x(x)}" y2="${T.y(dims[1])}"/>`);
      if ((x / step) % labelEvery === 0) grid.push(`<text class="world-axis-label" x="${T.x(x)}" y="${T.y(0) + 15}" text-anchor="middle">${x}</text>`);
    }
    for (let y = 0; y <= dims[1] + 1e-9; y += step) {
      grid.push(`<line class="world-grid-line" x1="${T.x(0)}" y1="${T.y(y)}" x2="${T.x(dims[0])}" y2="${T.y(y)}"/>`);
      if ((y / step) % labelEvery === 0) grid.push(`<text class="world-axis-label" x="${T.x(0) - 7}" y="${T.y(y) + 4}" text-anchor="end">${y}</text>`);
    }
    const obstacles = scene.room.objects.map((object, o) => {
      const points = object.footprint.map(([x, y]) => `${T.x(x)},${T.y(y)}`).join(" ");
      const [left, bottom, wide, deep] = M.objectBounds(object);
      const name = t("{object}, {height} m high", { object: object.object_id, height: object.z_max });
      const corners = state.pick !== o ? "" : [[left, bottom], [left + wide, bottom], [left + wide, bottom + deep], [left, bottom + deep]]
        .map(([x, y], c) => `<rect class="world-corner" data-corner="${o}:${c}" x="${T.x(x) - 5}" y="${T.y(y) - 5}" width="10" height="10"/>`).join("");
      return `<polygon class="world-obstacle${state.pick === o ? " is-selected" : ""}" data-object="${o}" tabindex="0" role="button" aria-label="${esc(name)}" points="${points}"><title>${esc(name)}</title></polygon>${corners}`;
    });
    const fast = new Set(state.issues.filter((issue) => issue.kind === "speed").map((issue) => `${issue.source}:${issue.key}`));
    const selectedSource = state.pick == null && state.receiverSelection == null ? state.selected.source : -1;
    const taken = [];
    const paths = scene.sources.map((source, s) => {
      const color = roleColor(scene, s);
      const keys = source.keyframes;
      const segments = keys.slice(1).map((key, i) => {
        const a = keys[i].position_m;
        const b = key.position_m;
        return `<line class="world-path${fast.has(`${s}:${i + 1}`) ? " is-invalid" : ""}" x1="${T.x(a[0])}" y1="${T.y(a[1])}" x2="${T.x(b[0])}" y2="${T.y(b[1])}" stroke="${color}"/>`;
      }).join("");
      const handles = M.planKeyframes(keys, selectedSource === s ? state.selected.key : -1).map(({ members, selected, index: k, label, face }) => {
        const key = keys[k];
        const issue = state.issues.some((item) => item.source === s && members.includes(item.key));
        const badge = sparse && !selected && members.length > 1 ? `${k + 1}+` : face;
        const [x, y] = [T.x(key.position_m[0]), T.y(key.position_m[1])];
        const half = 5 + 3.5 * badge.length;
        const name = t("{source}, keyframe {n} at {time} s", { source: source.source_id, n: k + 1, time: fixed(key.time_s) });
        const title = members.length > 1 ? `${name} (${label})` : name;
        taken.push([x - half - 2, y - 11, x + half + 2, y + 11]);
        return { selected, svg: `<g class="world-key${selected ? " is-selected" : ""}${issue ? " is-invalid" : ""}" data-key="${s}:${k}" tabindex="0" role="button" aria-pressed="${selected}" aria-label="${esc(name)}" transform="translate(${x} ${y})"><title>${esc(title)}</title><rect x="${-half}" y="-9" width="${2 * half}" height="18" rx="9" fill="${color}"/><text y="3.5" text-anchor="middle">${badge}</text></g>` };
      });
      return { segments, handles };
    });
    // Where the selected keyframe faces: a handle to turn it, for a source
    // that radiates more one way than another.
    const chosen = scene.sources[state.selected.source];
    const facing = chosen?.keyframes[state.selected.key];
    let yawHandle = "";
    if (facing && state.receiverSelection == null && state.pick === null && scene.room.sources.find((item) => item.transducer_id === chosen.source_id)?.directivity_id !== "omnidirectional") {
      const angle = (facing.yaw_deg * Math.PI) / 180;
      const [x, y] = [T.x(facing.position_m[0]), T.y(facing.position_m[1])];
      const [hx, hy] = [x + 46 * Math.cos(angle), y - 46 * Math.sin(angle)];
      const color = roleColor(scene, state.selected.source);
      const degrees = Math.round(facing.yaw_deg);
      const angleText = sparse ? "" : `<text x="${hx + 20 * Math.cos(angle)}" y="${hy - 20 * Math.sin(angle) + 4}" text-anchor="middle">${degrees}°</text>`;
      yawHandle = `<g class="world-yaw"><line x1="${x}" y1="${y}" x2="${hx}" y2="${hy}" stroke="${color}"/><circle data-yaw="${state.selected.source}:${state.selected.key}" tabindex="0" role="slider" aria-valuemin="-180" aria-valuemax="180" aria-valuenow="${degrees}" aria-label="${esc(t("Facing of {source}, keyframe {n}", { source: chosen.source_id, n: state.selected.key + 1 }))}" cx="${hx}" cy="${hy}" r="8" fill="${color}"><title>${degrees}°</title></circle>${angleText}</g>`;
      taken.push([hx - 10, hy - 10, hx + 10, hy + 10]);
      if (!sparse) {
        const [tx, ty] = [hx + 20 * Math.cos(angle), hy - 20 * Math.sin(angle)];
        taken.push([tx - 17, ty - 9, tx + 17, ty + 7]);
      }
    }
    const radius = scene.near_radius_m * T.scale;
    // What the labels must stay clear of: every handle, then each label as it
    // is placed.  The labels that move with time are placed in drawNow.
    const [mx, my] = [T.x(mic[0]), T.y(mic[1])];
    taken.push([mx - 9, my - 9, mx + 9, my + 9]);
    for (const key of scene.receiver_keyframes || []) {
      const [x, y] = [T.x(key.position_m[0]), T.y(key.position_m[1])];
      taken.push([x - 7, y - 17, x + (sparse ? 7 : 28), y + 7]);
    }
    scene.room.objects.forEach((object) => {
      const [left, bottom, wide, deep] = M.objectBounds(object);
      taken.push([T.x(left), T.y(bottom + deep), T.x(left + wide), T.y(bottom)]);
    });
    const frame = [T.box.left + 4, T.box.top + 4, T.box.left + T.box.width - 4, T.box.top + T.box.height - 4];
    const nearText = t("near region · {radius} m", { radius: scene.near_radius_m });
    const micText = t("Mic");
    const micLabel = sparse ? null : M.placeLabel(taken, frame, mx, my, textWidth(micText, 11) + 4, 15, 0, 12, { omitIfCrowded: true });
    // An obstacle's name goes inside it when it fits, else beside it.
    const obstacleLabels = sparse ? [] : scene.room.objects.map((object) => {
      const [left, bottom, wide, deep] = M.objectBounds(object);
      const [x, y] = [T.x(left + wide / 2), T.y(bottom + deep / 2)];
      const span = textWidth(object.object_id, 10);
      if (wide * T.scale >= span + 8 && deep * T.scale >= 16) return `<text class="world-obstacle-label" x="${x}" y="${y + 4}" text-anchor="middle">${esc(object.object_id)}</text>`;
      const label = M.placeLabel(taken, frame, x, y, span + 4, 14, 0, 8, { omitIfCrowded: true });
      return label ? `<text class="world-obstacle-label" x="${label.left}" y="${label.top + 10}">${esc(object.object_id)}</text>` : "";
    });
    state.planBoxes = { taken, frame, sparse, nearText };
    const handles = paths.flatMap((path) => path.handles).sort((a, b) => Number(a.selected) - Number(b.selected));
    // Redrawing replaces every handle; the one with the keyboard focus keeps it.
    const focused = svg.contains(document.activeElement) ? document.activeElement.dataset : {};
    const held = ["key", "yaw", "object", "mic"].find((name) => focused[name] !== undefined);
    $("#world-plan").innerHTML = `
      <rect class="world-room" x="${T.box.left}" y="${T.box.top}" width="${T.box.width}" height="${T.box.height}"/>
      <g>${grid.join("")}</g>
      <circle class="world-near" cx="${T.x(mic[0])}" cy="${T.y(mic[1])}" r="${radius}"><title>${esc(nearText)}</title></circle>
      <g>${obstacles.join("")}${obstacleLabels.join("")}</g>
      <g>${paths.map((path) => path.segments).join("")}</g>
      ${scene.rir_algorithm === "v2" && scene.receiver_keyframes?.length ? `<g class="world-receiver-path"><polyline points="${M.receiverKeys(scene).map(key => `${T.x(key.position_m[0])},${T.y(key.position_m[1])}`).join(" ")}" fill="none" stroke="#6fd3db" stroke-width="1.5" stroke-dasharray="5 3"/>${scene.receiver_keyframes.map((key, k) => `<g data-mic="${k + 1}" tabindex="0" role="button" aria-pressed="${state.receiverSelection === k + 1}" aria-label="${esc(t("Microphone"))} M${k + 2}" style="cursor:grab" transform="translate(${T.x(key.position_m[0])} ${T.y(key.position_m[1])})"><circle r="5" fill="#6fd3db"/>${sparse ? "" : `<text x="8" y="-6" fill="#6fd3db" font-size="10">M${k + 2}</text>`}</g>`).join("")}</g>` : ""}
      <g id="world-plan-now" pointer-events="none"></g>
      ${yawHandle}
      <g>${handles.map((handle) => handle.svg).join("")}</g>
      <g class="world-mic" data-mic="0" tabindex="0" role="button" aria-pressed="${state.receiverSelection === 0}" aria-label="${esc(t("Microphone at {x}, {y} m", { x: fixed(mic[0], 1), y: fixed(mic[1], 1) }))}" transform="translate(${mx} ${my})"><title>${esc(t("Microphone"))}</title><circle r="7"/><circle class="world-mic-core" r="2.5"/>${micLabel ? `<text x="${micLabel.left - mx}" y="${micLabel.top - my + 11}">${esc(micText)}</text>` : ""}</g>
      <text class="world-axis-title" x="${T.box.left}" y="${T.box.top + T.box.height + 30}">X · m</text>
      <text class="world-axis-title" transform="translate(${T.box.left - 24} ${T.box.top + T.box.height / 2}) rotate(-90)" text-anchor="middle">Y · m</text>
      <g class="world-scale" transform="translate(${T.box.left + T.box.width - T.scale} ${T.box.top + T.box.height + 26})"><line x1="0" x2="${T.scale}" y1="0" y2="0"/><line x1="0" x2="0" y1="-4" y2="4"/><line x1="${T.scale}" x2="${T.scale}" y1="-4" y2="4"/><text x="${T.scale / 2}" y="-6" text-anchor="middle">1 m</text></g>`;
    if (held) svg.querySelector(`[data-${held}="${focused[held]}"]`)?.focus({ preventScroll: true });
  }

  function renderTracks() {
    const scene = state.scene;
    const tree = [[-1, t("Room")], ...scene.room.objects.map((obj, i) => [i, obj.object_id])];
    $("#world-tree").innerHTML = tree.map(([index, label]) =>
      `<button class="link-button" type="button" data-inspect-room="${index}">${esc(label)}</button>`).join("");
    const rows = scene.sources.map((source, index) => [index, source.source_id, source.keyframes, roleColor(scene, index)]);
    rows.unshift([-1, t("Microphone"), scene.rir_algorithm === "v2" ? M.receiverKeys(scene) : M.receiverKeys(scene).slice(0, 1), "#419ba6"]);
    const sourceRows = rows.map(([index, name, keys, color]) => {
      const active = state.pick == null && (state.receiverSelection != null ? index === -1 : index === state.selected.source);
      const markers = keys.map((key, k) => {
        const label = esc(t("{name} · key {key} · {time} s", { name, key: k + 1, time: fixed(key.time_s, 3) }));
        const selected = active && k === (index < 0 ? state.receiverSelection : state.selected.key);
        return `<button type="button" class="world-track-key" data-frame="${k}" style="left:${key.time_s / scene.duration_s * 100}%" title="${label}" aria-label="${label}" aria-pressed="${selected}"></button>`;
      }).join("");
      const mix = index < 0 ? "" : ["solo", "muted"].map(mode => {
        const label = esc(mode === "solo" ? t("Solo {name}", { name }) : t("Mute {name}", { name }));
        return `<button type="button" data-mix="${mode}" title="${label}" aria-label="${label}" aria-pressed="${audition[mode].has(name)}">${mode === "solo" ? "S" : "M"}</button>`;
      }).join("");
      return `<div class="world-track" data-track="${index}" style="--track:${color}"><button type="button" class="world-track-name" title="${esc(name)}" aria-pressed="${active}">${esc(name)}</button><div class="world-lane">${markers}</div><span class="world-mix">${mix}</span></div>`;
    }).join("");
    const openingRows = scene.room.objects.map((object, index) => {
      const keys = M.openingKeys(scene, object.object_id);
      if (!keys.length) return "";
      const name = t("{name} · opening", { name: object.object_id });
      const markers = keys.map((key, k) => {
        const label = esc(t("{name} · {time} s · {percent}% open", { name: object.object_id, time: fixed(key.time_s, 3), percent: round(key.openness * 100, 1) }));
        return `<button type="button" class="world-track-key" data-opening-frame="${k}" style="left:${key.time_s / scene.duration_s * 100}%" title="${label}" aria-label="${label}" aria-pressed="false"></button>`;
      }).join("");
      return `<div class="world-track world-opening-track" data-opening-track="${index}" style="--track:${OPENING_COLOR}"><button type="button" class="world-track-name" title="${esc(name)}" aria-pressed="${state.pick === index}">${esc(name)}</button><div class="world-lane">${markers}</div></div>`;
    }).join("");
    $("#world-tracks").innerHTML = sourceRows + openingRows;
  }

  function wireTracks() {
    const root = $("#world-tracks");
    let drag = null;
    function inspect(selector) {
      if ($("#world-expanded").open) $("#world-expanded").close();
      shell().openInspector("world", { focus: false });
      const field = $(selector);
      if (!field) return;
      for (let group = field.closest("details"); group; group = group.parentElement.closest("details")) {
        group.open = true;
      }
      field.scrollIntoView({ block: "nearest" });
      field.focus({ preventScroll: true });
    }
    $("#world-tree").addEventListener("click", (event) => {
      const button = event.target.closest("[data-inspect-room]");
      if (!button || state.sweeping) return;
      const index = Number(button.dataset.inspectRoom);
      pickObstacle(index < 0 ? null : index);
      inspect(index < 0 ? "#world-material" : "#world-obstacle");
    });
    function activate(track, frame, next = state.scene) {
      const edited = next !== state.scene;
      state.scene = next;
      state.pick = null;
      state.receiverSelection = track < 0 ? frame : null;
      if (track >= 0) state.selected = { source: track, key: frame };
      const keys = track < 0 ? M.receiverKeys(next) : next.sources[track].keyframes;
      state.time = keys[frame].time_s;
      if (edited) changed({ room: true, settings: true });
      else {
        renderSettings();
        drawStage();
        seek(state.time, { deck: true });
      }
      $(`[data-track="${track}"] [data-frame="${frame}"]`, root)?.focus({ preventScroll: true });
    }
    root.addEventListener("click", (event) => {
      const opening = event.target.closest("[data-opening-track]");
      if (opening && !state.sweeping) {
        const index = Number(opening.dataset.openingTrack);
        const frame = event.target.dataset.openingFrame;
        if (frame !== undefined) {
          const id = state.scene.room.objects[index].object_id;
          pickObstacle(index);
          seek(M.openingKeys(state.scene, id)[Number(frame)].time_s, { deck: true });
          $(`[data-opening-track="${index}"] [data-opening-frame="${frame}"]`, root)?.focus({ preventScroll: true });
        } else if (event.target.matches(".world-track-name")) {
          pickObstacle(index);
          inspect("#world-opening-settings");
        } else if (event.target.matches(".world-lane")) {
          const rect = event.target.getBoundingClientRect();
          seek((event.clientX - rect.left) / rect.width * state.scene.duration_s, { deck: true });
        }
        return;
      }
      const row = event.target.closest("[data-track]");
      if (!row || state.sweeping) return;
      const track = Number(row.dataset.track);
      if (event.target.dataset.mix) {
        const set = audition[event.target.dataset.mix];
        const id = state.scene.sources[track].source_id;
        if (set.has(id)) set.delete(id);
        else set.add(id);
        event.target.setAttribute("aria-pressed", String(set.has(id)));
      } else if (event.target.matches(".world-track-name")) {
        if (track >= 0) select(track, 0);
        else selectReceiver(0);
        inspect(track < 0 ? "#world-mic-0" : `#world-asset-${track}`);
      } else if (event.target.matches(".world-lane")) {
        const rect = event.target.getBoundingClientRect();
        seek((event.clientX - rect.left) / rect.width * state.scene.duration_s, { deck: true });
      } else if (event.target.matches("[data-frame]")) activate(track, Number(event.target.dataset.frame));
    });
    root.addEventListener("keydown", (event) => {
      if (state.sweeping || !event.target.matches("[data-frame]") || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
      event.preventDefault();
      const track = Number(event.target.closest("[data-track]").dataset.track);
      const frame = Number(event.target.dataset.frame);
      const keys = track < 0 ? M.receiverKeys(state.scene) : state.scene.sources[track].keyframes;
      const delta = (event.key === "ArrowLeft" ? -1 : 1) * (event.shiftKey ? 0.1 : 0.01);
      activate(track, frame, M.retimeKey(state.scene, track, frame, keys[frame].time_s + delta, event.shiftKey));
    });
    root.addEventListener("pointerdown", (event) => {
      const key = event.target.closest("[data-frame]");
      if (!key || !Number(key.dataset.frame) || state.sweeping || event.button !== 0 || drag) return;
      drag = { key, start: event.clientX, id: event.pointerId, scene: state.scene,
        track: Number(key.closest("[data-track]").dataset.track), frame: Number(key.dataset.frame),
        rect: key.parentElement.getBoundingClientRect() };
      key.setPointerCapture(event.pointerId);
    });
    root.addEventListener("pointermove", (event) => {
      if (drag?.id !== event.pointerId || Math.abs(drag.start - event.clientX) < 2 && !drag.next) return;
      const time = (event.clientX - drag.rect.left) / drag.rect.width * drag.scene.duration_s;
      drag.next = M.retimeKey(drag.scene, drag.track, drag.frame, time, event.shiftKey);
      const keys = drag.track < 0 ? M.receiverKeys(drag.next) : drag.next.sources[drag.track].keyframes;
      drag.key.style.left = keys[drag.frame].time_s / drag.scene.duration_s * 100 + "%";
      $("#world-clock").textContent = fixed(keys[drag.frame].time_s, 3) + " s";
    });
    function finish(event) {
      if (drag?.id !== event.pointerId) return;
      const { next, scene, track, frame } = drag;
      drag = null;
      if (!next) return;
      if (event.type === "pointerup" && !state.sweeping && state.scene === scene) activate(track, frame, next);
      else { renderTracks(); drawNow(); }
    }
    root.addEventListener("pointerup", finish);
    root.addEventListener("pointercancel", finish);
    root.addEventListener("lostpointercapture", finish);
  }

  function drawTicks() {
    renderTracks();
    const scene = state.scene;
    $("#world-timeline").max = scene.duration_s;
    const motion = scene.sources.flatMap((source, s) => (M.isStill(source) ? [] : source.keyframes.map((key, k) => {
      const selected = state.selected.source === s && state.selected.key === k;
      return `<i class="${selected ? "is-selected" : ""}" style="left:${(key.time_s / scene.duration_s) * 100}%;background:${roleColor(scene, s)}"></i>`;
    })));
    const openings = (scene.opening_keyframes || []).map(key => `<i style="left:${(key.time_s / scene.duration_s) * 100}%;background:${OPENING_COLOR}"></i>`);
    $("#world-ticks").innerHTML = motion.concat(openings).join("");
  }

  /* Width of a label in the plan's monospace face, close enough to keep
   * labels off each other: CJK glyphs are square, the rest 0.6 em. */
  function textWidth(text, size) {
    return [...text].reduce((sum, char) => sum + (char.codePointAt(0) > 0x2e7f ? size : size * 0.6), 0);
  }

  /* What moves with time: positions on the plan, the clock and the readout. */
  function drawNow() {
    const scene = state.scene;
    const T = state.transform;
    if (!scene || !T) return;
    $("#world-tracks").style.setProperty("--playhead", state.time / scene.duration_s * 100 + "%");
    $("#world-timeline").value = state.time;
    $("#world-clock").textContent = `${fixed(state.time)} / ${fixed(scene.duration_s)} s`;
    const states = scene.sources.map((source) => M.sourceState(scene, source, state.time));
    const receiver = M.receiverPose(scene, state.time);
    const mic = receiver.position_m;
    const occluding = (scene.render_settings?.occlusion ?? state.limits.renderer.defaults.occlusion) !== "none";
    const blocked = states.map((now) => occluding && M.sightBlocked(scene, now.position_m, state.time));
    const openings = scene.room.objects.map(object => M.opennessAt(scene, object.object_id, state.time));
    if (scene.opening_keyframes?.length) {
      openings.forEach((openness, index) => {
        const obstacle = $(`#world-plan [data-object="${index}"]`);
        if (obstacle) {
          obstacle.classList.toggle("is-open", openness > 0);
          obstacle.style.fillOpacity = 1 - openness;
        }
      });
      $$("[data-opening-track]").forEach(row => {
        const index = Number(row.dataset.openingTrack);
        const keys = M.openingKeys(scene, scene.room.objects[index].object_id);
        $$("[data-opening-frame]", row).forEach((marker, k) => {
          marker.setAttribute("aria-pressed", String(index === state.pick && Math.abs(keys[k].time_s - state.time) < 1e-8));
        });
      });
    }
    const { taken: staticBoxes, frame, sparse, nearText } = state.planBoxes;
    const taken = [...staticBoxes, ...states.map((now) => {
      const [x, y] = [T.x(now.position_m[0]), T.y(now.position_m[1])];
      return [x - 8, y - 8, x + 8, y + 8];
    })];
    state.labelCorners.length = scene.sources.length;
    const [mx, my] = [T.x(mic[0]), T.y(mic[1])];
    const selectedSource = state.pick == null && state.receiverSelection == null ? state.selected.source : -1;
    taken.push([mx - 9, my - 9, mx + 9, my + 9]);
    const failures = updateFailurePlayback();
    const sourceOrder = states.map((_, index) => index);
    if (selectedSource >= 0) sourceOrder.splice(0, 0, ...sourceOrder.splice(selectedSource, 1));
    $("#world-plan-now").innerHTML = sourceOrder.map((s) => {
      const source = scene.sources[s];
      const now = states[s];
      const yaw = (now.yaw_deg * Math.PI) / 180;
      const color = roleColor(scene, s);
      const x = T.x(now.position_m[0]);
      const y = T.y(now.position_m[1]);
      const text = `${source.source_id} · ${fixed(now.distance_m)} m`;
      const label = sparse ? null : M.placeLabel(taken, frame, x, y, textWidth(text, 11) + 4, 15, state.labelCorners[s] || 0, 13, { omitIfCrowded: true });
      if (label) state.labelCorners[s] = label.corner;
      const caption = label ? `<text x="${label.left}" y="${label.top + 11}">${esc(text)}</text>` : "";
      const sight = blocked[s] ? `<line class="world-sight" x1="${x}" y1="${y}" x2="${T.x(mic[0])}" y2="${T.y(mic[1])}"/>` : "";
      return `${sight}<g class="world-now"><line x1="${x}" y1="${y}" x2="${x + 24 * Math.cos(yaw)}" y2="${y - 24 * Math.sin(yaw)}" stroke="${color}"/><circle cx="${x}" cy="${y}" r="6" fill="${color}"/>${caption}</g>`;
    }).join("");
    if (failures.length) {
      $("#world-plan-now").insertAdjacentHTML("beforeend", `<circle class="world-failure-mic" cx="${mx}" cy="${my}" r="13" aria-hidden="true"/>`);
    }
    if (scene.rir_algorithm === "v2" && scene.receiver_keyframes?.length) {
      const yaw = receiver.yaw_deg * Math.PI / 180;
      $("#world-plan-now").innerHTML += `<g transform="translate(${T.x(mic[0])} ${T.y(mic[1])})"><title>${esc(t("Moving microphone"))}</title><circle r="8" fill="#6fd3db" stroke="#010120" stroke-width="2"/><line x1="0" y1="0" x2="${22 * Math.cos(yaw)}" y2="${-22 * Math.sin(yaw)}" stroke="#6fd3db" stroke-width="2"/></g>`;
    }
    const near = $(".world-near");
    near?.setAttribute("cx", mx);
    near?.setAttribute("cy", my);
    if (!sparse) {
      const radius = scene.near_radius_m * T.scale;
      const width = textWidth(nearText, 10) + 4;
      const options = { omitIfCrowded: true };
      const label = M.placeLabel(taken, frame, mx, my, width, 14, 0, radius + 4, { ...options, centered: true })
        || M.placeLabel(taken, frame, mx, my, width, 14, 0, 16, options);
      if (label) $("#world-plan-now").insertAdjacentHTML("beforeend", `<text class="world-near-label" x="${label.left}" y="${label.top + 10}">${esc(nearText)}</text>`);
    }
    const sourceReadouts = scene.sources.map((source, s) => {
      const now = states[s];
      const facts = [`${fixed(now.distance_m)} m`];
      if (M.isTalker(source)) {
        facts.push(t("{angle}° off the mic", { angle: Math.round(offAxis(now, mic)) }));
        facts.push(t("near weight {weight}", { weight: fixed(now.near_weight) }));
      }
      if (blocked[s]) facts.push(t("direct sound blocked"));
      return `<span class="world-readout-item"><i style="background:${roleColor(scene, s)}"></i><strong>${esc(source.source_id)}</strong>${facts.map((fact) => `<span>${esc(fact)}</span>`).join("")}</span>`;
    });
    const openingReadouts = scene.room.objects.flatMap((object, index) => M.openingKeys(scene, object.object_id).length
      ? [`<span class="world-readout-item"><i style="background:${OPENING_COLOR}"></i><strong>${esc(object.object_id)}</strong><span>${esc(t("{percent}% open", { percent: Math.round(openings[index] * 100) }))}</span></span>`]
      : []);
    const selectedReadout = [];
    if (sparse) {
      const source = scene.sources[selectedSource];
      const key = source?.keyframes[state.selected.key];
      if (key) {
        const name = t("{name} · key {key} · {time} s", { name: source.source_id, key: state.selected.key + 1, time: fixed(key.time_s, 3) });
        selectedReadout.push(`<span class="world-readout-item"><strong>${esc(name)}</strong><span>${Math.round(key.yaw_deg)}°</span></span>`);
      }
      selectedReadout.push(`<span class="world-readout-item"><span>${esc(nearText)}</span></span>`);
    }
    $("#world-readout").innerHTML = selectedReadout.concat(sourceReadouts, openingReadouts).join("");
    if (state.view === "3d" && state.roomShown) {
      state.room.updateReceiverPosition(mic, receiver);
      state.room.updateSourcePositions(states.map((now) => now.position_m), states);
      state.room.updateObstacleOpenings(openings);
      drawVolumeWaves();
    }
  }

  function drawVolumeWaves() {
    const clock = state.report && state.deck ? state.deck.currentTime() : state.time;
    state.room.updateAudioWaves(state.scene.sources.map((source) => {
      const track = state.report && state.deck?.tracks.find((item) => item.id === `source-${source.source_id}`);
      const trace = track ? state.deck.levelTrace(track) : null;
      return {
        level: M.volumeAt(trace, clock),
        fronts: M.volumeRipples(trace, clock).map((front) => ({ ...front, position: M.pose(source, Math.min(front.birth, state.scene.duration_s)).position_m })),
      };
    }));
  }

  /* Angle between where a talker faces and the direction to the microphone. */
  function offAxis(now, mic) {
    const yaw = (now.yaw_deg * Math.PI) / 180;
    const pitch = ((now.pitch_deg || 0) * Math.PI) / 180;
    const facing = [Math.cos(pitch) * Math.cos(yaw), Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch)];
    const toward = mic.map((v, i) => v - now.position_m[i]);
    const length = Math.hypot(...toward) || 1;
    const cosine = facing.reduce((sum, v, i) => sum + (v * toward[i]) / length, 0);
    return (Math.acos(Math.max(-1, Math.min(1, cosine))) * 180) / Math.PI;
  }

  // Geometry is provisional until pointerup. Keep a cancelled gesture reversible.
  function suspendScores() {
    if (!state.report) return;
    state.deck?.pause();
    $("#world-results").hidden = true;
    $("#world-play").disabled = true;
  }

  function cancelGeometry(original) {
    state.scene = original;
    if (state.report) {
      $("#world-results").hidden = false;
      $("#world-play").disabled = false;
    }
    drawStage();
  }

  function beginVolumeEdit(track) {
    if (state.sweeping || state.view !== "3d") return null;
    state.deck?.pause();
    const scene = state.scene;
    const keys = track < 0 ? M.receiverKeys(scene) : scene.sources[track].keyframes;
    const frame = keys.reduce((best, key, i) =>
      Math.abs(key.time_s - state.time) < Math.abs(keys[best].time_s - state.time) ? i : best, 0);
    if (track < 0) selectReceiver(frame);
    else select(track, frame, { seek: true });
    const start = structuredClone(keys[frame]);
    const original = structuredClone(scene);
    state.editingVolume = true;
    let moved = false;
    return {
      move(delta, dx, dy, event) {
        if (state.scene !== scene || (!moved && Math.hypot(dx, dy) < 2)) return;
        if (!moved) suspendScores();
        moved = true;
        M.dragPose(scene, track, frame, start, delta, dx, dy, event.altKey ? "height" : (event.ctrlKey || event.metaKey) ? "yaw" : "xy", event.shiftKey);
        drawNow();
      },
      end(cancelled) {
        state.editingVolume = false;
        if (!moved || state.scene !== scene) return;
        if (cancelled) {
          cancelGeometry(original);
        } else changed({ settings: true });
      },
    };
  }

  async function showRoom3d() {
    if (!state.room) {
      try {
        await import("/pipeline-room.js");
        // View and language changes can both wait on the same import. Reuse
        // the first instance instead of replacing its populated canvas.
        if (!state.room) {
          state.room = new window.PureSoundRoomView($("#world-3d"));
          state.room.enablePoseEditing(beginVolumeEdit);
        }
      } catch {
        $("#world-3d").textContent = t("The 3-D view needs WebGL, which this browser does not offer.");
        return;
      }
    }
    if (state.roomShown) return drawNow();
    const scene = state.scene;
    state.room.show({
      room_dim: scene.room.dimensions_m,
      receiver: M.receiverPose(scene, state.time).position_m,
      obstacles: scene.room.objects,
      sources: scene.sources.map((source, s) => {
        const now = M.sourceState(scene, source, state.time);
        return { label: source.source_id, position: now.position_m, roles: [M.sourceRole(scene, source)], color: roleColor(scene, s), dynamic: true, yaw_deg: now.yaw_deg, pitch_deg: now.pitch_deg, distance_m: now.distance_m };
      }),
    }, {
      colors: ROLE_COLORS,
      labels: { target: ROLE_NAMES.target(), interferer: ROLE_NAMES.interferer(), noise: ROLE_NAMES.noise(), mic: t("Microphone"), controls: `${t("drag to turn · scroll to zoom · right-drag to pan")} · ${t("After rendering, ripples show each source's level at the microphone; visual speed is slowed, not a physical wavefront.")}` },
      waves: false,
      soft: true,
    });
    state.roomShown = true;
    drawNow();
  }

  /* Plan editing ------------------------------------------------------------ */
  function planPoint(event) {
    const svg = $("#world-plan");
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const local = point.matrixTransform(svg.getScreenCTM().inverse());
    return state.transform.toMetres(local.x, local.y);
  }

  function clampToRoom([x, y]) {
    const dims = state.scene.room.dimensions_m;
    return [Math.min(dims[0] - 0.05, Math.max(0.05, x)), Math.min(dims[1] - 0.05, Math.max(0.05, y))].map((v) => Math.round(v * 100) / 100);
  }

  const HANDLES = "[data-yaw],[data-corner],[data-key],[data-mic],[data-object]";

  function dragTarget(node) {
    const data = node.dataset;
    if (data.mic !== undefined) return { mic: true, key: Number(data.mic) };
    if (data.object !== undefined) return { object: Number(data.object) };
    if (data.corner) {
      const [object, corner] = data.corner.split(":").map(Number);
      return { object, corner };
    }
    const [source, key] = (data.yaw || data.key).split(":").map(Number);
    return { source, key, yaw: Boolean(data.yaw) };
  }

  /* An obstacle picked on the plan is the one Settings shows. */
  function pickObstacle(index) {
    if (state.pick === index) return;
    state.pick = index;
    if (index !== null) state.obstacleIndex = index;
    renderTracks();
    drawPlan();
    drawNow();
    if (index !== null) renderSettings();
  }

  function onPlanPointerDown(event) {
    const node = event.target.closest(HANDLES);
    if (state.sweeping) return;
    if (state.drag || event.button !== 0) return;
    if (!node) return pickObstacle(null);
    event.preventDefault();
    const target = dragTarget(node);
    $("#world-plan").setPointerCapture(event.pointerId);
    if (target.object !== undefined) {
      pickObstacle(target.object);
      target.from = planPoint(event);
      target.bounds = M.objectBounds(state.scene.room.objects[target.object]);
    } else if (target.mic) selectReceiver(target.key);
    else if (!target.yaw) select(target.source, target.key, { seek: true });
    const start = target.object !== undefined ? null : structuredClone(target.mic
      ? M.receiverKeys(state.scene)[target.key] : state.scene.sources[target.source].keyframes[target.key]);
    state.drag = { ...target, original: structuredClone(state.scene), id: event.pointerId, start, x: event.clientX, y: event.clientY, moved: false };
  }

  function onPlanPointerMove(event) {
    const drag = state.drag;
    if (!drag || drag.id !== event.pointerId) return;
    if (!drag.moved) suspendScores();
    const point = planPoint(event);
    if (drag.yaw) turnKey(drag, yawToward(drag, point, event.shiftKey ? 15 : 1));
    else if (drag.object !== undefined) moveObstacle(drag, point);
    else {
      const delta = point.map((value, i) => value - drag.start.position_m[i]);
      M.dragPose(state.scene, drag.mic ? -1 : drag.source, drag.key, drag.start,
        delta, event.clientX - drag.x, drag.y - event.clientY, event.altKey ? "height" : (event.ctrlKey || event.metaKey) ? "yaw" : "xy", event.shiftKey);
      drawPlan();
      drawNow();
    }
    drag.moved = true;
  }

  /* The direction from a keyframe to `point`, in whole steps of degrees. */
  function yawToward(target, point, step) {
    const from = state.scene.sources[target.source].keyframes[target.key].position_m;
    const degrees = (Math.atan2(point[1] - from[1], point[0] - from[0]) * 180) / Math.PI;
    return Math.round(degrees / step) * step;
  }

  function turnKey(target, degrees) {
    state.scene.sources[target.source].keyframes[target.key].yaw_deg = M.angleDelta(0, degrees);
    drawPlan();
    drawNow();
  }

  /* Dragging the body moves an obstacle; a corner moves against the one
   * opposite, which stays where it is. */
  function moveObstacle(drag, point) {
    const [x, y, width, depth] = drag.bounds;
    let bounds = [x + point[0] - drag.from[0], y + point[1] - drag.from[1], width, depth];
    if (drag.corner !== undefined) {
      const dims = state.scene.room.dimensions_m;
      const fixedX = drag.corner === 0 || drag.corner === 3 ? x + width : x;
      const fixedY = drag.corner < 2 ? y + depth : y;
      const px = Math.min(dims[0], Math.max(0, point[0]));
      const py = Math.min(dims[1], Math.max(0, point[1]));
      bounds = [Math.min(px, fixedX), Math.min(py, fixedY), Math.abs(px - fixedX), Math.abs(py - fixedY)];
    }
    state.scene = M.withObjectBounds(state.scene, drag.object, bounds);
    drawPlan();
    drawNow();
  }

  function moveTarget(target, [x, y]) {
    if (target.mic) {
      M.receiverKeys(state.scene)[target.key].position_m.splice(0, 2, x, y);
    } else {
      state.scene.sources[target.source].keyframes[target.key].position_m.splice(0, 2, x, y);
    }
    drawPlan();
    drawNow();
  }

  function onPlanPointerUp(event) {
    const drag = state.drag;
    if (!drag || drag.id !== event.pointerId) return;
    state.drag = null;
    if (event.type === "pointercancel") {
      cancelGeometry(drag.original);
      return;
    }
    if (drag?.moved) changed({ settings: true, room: true });
  }

  function onPlanDoubleClick(event) {
    if (state.sweeping || event.target.closest(HANDLES)) return;
    const [x, y] = planPoint(event);
    const dims = state.scene.room.dimensions_m;
    if (x <= 0 || y <= 0 || x >= dims[0] || y >= dims[1]) return;
    addKeyframe(state.selected.source, state.time, clampToRoom([x, y]));
  }

  function onPlanKey(event) {
    const node = event.target.closest(HANDLES);
    if (!node) return;
    const target = dragTarget(node);
    const again = target.mic ? `[data-mic="${target.key}"]` : target.object !== undefined ? `[data-object="${target.object}"]`
      : `[data-${target.yaw ? "yaw" : "key"}="${target.source}:${target.key}"]`;
    const refocus = () => $(`#world-plan ${again}`)?.focus();
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (target.object !== undefined) pickObstacle(target.object);
      else if (target.mic) selectReceiver(target.key);
      else if (target.source !== undefined) select(target.source, target.key, { seek: true });
      return refocus();
    }
    if (state.sweeping) return;
    const steps = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
    // A keyframe turns with [ and ]; its facing handle with the arrow keys.
    const turns = target.yaw ? { ArrowLeft: 1, ArrowUp: 1, ArrowRight: -1, ArrowDown: -1 } : target.source !== undefined ? { "[": 1, "]": -1 } : {};
    if (turns[event.key]) {
      event.preventDefault();
      const key = state.scene.sources[target.source].keyframes[target.key];
      turnKey(target, key.yaw_deg + turns[event.key] * (event.shiftKey ? 15 : 5));
    } else if (target.object !== undefined && (event.key === "Delete" || event.key === "Backspace")) {
      event.preventDefault();
      return removeObstacle(target.object);
    } else if (steps[event.key]) {
      event.preventDefault();
      const size = event.shiftKey ? 0.25 : 0.05;
      const [dx, dy] = steps[event.key].map((step) => step * size);
      if (target.object !== undefined) {
        const [x, y, width, depth] = M.objectBounds(state.scene.room.objects[target.object]);
        state.scene = M.withObjectBounds(state.scene, target.object, [x + dx, y + dy, width, depth]);
      } else {
        const from = target.mic ? M.receiverKeys(state.scene)[target.key].position_m : state.scene.sources[target.source].keyframes[target.key].position_m;
        moveTarget(target, clampToRoom([from[0] + dx, from[1] + dy]));
      }
    } else return;
    changed({ settings: true, room: true });
    refocus();
  }

  /* Running ------------------------------------------------------------------ */
  function renderRequest({ sweep = false } = {}) {
    const comparison = state.aicoustics.enabled ? { enabled: true, api_key: state.aicoustics.key, model_id: state.aicoustics.model_id, enhancement_level: state.aicoustics.enhancement_level } : undefined;
    const monitor = !sweep && state.scene.rir_algorithm === "v2" && state.spatialMonitor;
    const blend = viBlend();
    return { kind: "world_render", scene: requestScene(), assets: structuredClone(state.assets), model_id: state.model || null, provider: "cpu",
      ...(blend == null ? {} : { dry_blend: blend }),
      ...(comparison ? { aicoustics: comparison } : {}), ...(monitor ? { monitor: true } : {}) };
  }

  function run() {
    if (!state.scene || state.job || blocker()) return;
    if (state.tab === "map") start({ ...renderRequest({ sweep: true }), kind: "world_sweep", axes: sweepAxes().map(({ parameter, values }) => ({ parameter, values })) });
    else start(renderRequest());
  }

  function retryCell(index) {
    if (state.job || !state.map?.request) return;
    const request = structuredClone(state.map.request);
    if (request.aicoustics?.enabled) {
      if (!state.aicoustics.key) return shell().toast(t("Enter the complete ai-coustics SDK key to compare."), true);
      request.aicoustics.api_key = state.aicoustics.key;
    }
    start({ ...request, cell_indices: [index] });
  }

  const isFinal = (status) => ["succeeded", "failed", "cancelled"].includes(status);

  async function start(request) {
    const sweep = request.kind === "world_sweep";
    const submitted = sweep ? null : M.renderIdentity(request);
    state.sweeping = sweep;
    state.deck?.pause();
    state.job = "starting";
    setBusy(true);
    shell().setState("world", { state: "run", label: t("Starting…"), progress: 0 });
    const began = performance.now();
    try {
      const job = await api("/api/jobs", { method: "POST", body: JSON.stringify(request) });
      state.job = job.job_id;
      if (sweep && !request.cell_indices) {
        const saved = structuredClone(request);
        if (saved.aicoustics) delete saved.aicoustics.api_key;
        state.map = { axes: request.axes, cells: [], request: saved };
      }
      if (sweep) state.map.job_id = job.job_id;
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 400));
        const status = await api(`/api/jobs/${encodeURIComponent(job.job_id)}?summary=1`);
        const final = isFinal(status.status);
        if (sweep && status.result?.cells) showMap(status.result, { running: !final });
        if (!final) {
          shell().setState("world", { state: "run", label: PHASES[status.phase]?.() || t("Working"), progress: status.progress || 0 });
          continue;
        }
        const seconds = ((performance.now() - began) / 1000).toFixed(1);
        if (status.status === "failed") throw new Error(status.error || t("The render failed."));
        if (status.status === "cancelled") {
          shell().setState("world", { state: "idle" });
          shell().toast(t("Cancelled."));
        } else if (sweep) {
          shell().setState("world", { state: "ok", label: t("Swept {cells} cells in {seconds} s.", { cells: status.result.cells.length, seconds }) });
        } else {
          if (submitted !== M.renderIdentity(renderRequest()) || state.drag || state.editingVolume) {
            markStale(status.result);
            shell().setState("world", { state: "idle" });
            break;
          }
          await showResult(status.result, { keepEditor: true });
          shell().setState("world", { state: "ok", label: t("Rendered in {seconds} s.", { seconds }) });
        }
        break;
      }
    } catch (error) {
      shell().setState("world", { state: "err", label: t(error.message) });
    } finally {
      state.job = null;
      state.sweeping = false;
      setBusy(false);
      if (state.map) {
        state.map.running = false;
        renderMap();
      }
    }
  }

  function cancel() {
    state.deviceRun?.abort();
    if (state.job && state.job !== "starting") api(`/api/jobs/${encodeURIComponent(state.job)}/cancel`, { method: "POST", body: "{}" }).catch(() => null);
  }

  function setBusy(busy) {
    syncHistory();
    $("#world-run").classList.toggle("is-loading", busy);
    $("#world-cancel").hidden = !busy;
    const form = $("#world-settings-form");
    if (form) form.disabled = state.sweeping;
    $("#world-restore-render").disabled = busy;
    $("#world-empty").disabled = busy;
    $("#world-map-setup").disabled = busy;
    $("#world-add-obstacle").disabled = state.sweeping;
    $("#world-layout").classList.toggle("is-busy", state.sweeping);
    updateRunButton();
  }

  /* Result ------------------------------------------------------------------- */
  function warnAboutScattering() {
    shell().toast(t("This scene used surface scattering. New renders use specular early reflections and may sound different."));
  }

  async function showResult(report, { cell = null, defaults = false, keepEditor = false } = {}) {
    state.staleReport = null;
    $("#world-stale").hidden = true;
    if (!keepEditor) {
      if (report.scattering_removed) warnAboutScattering();
      stopPreview();
      state.scene = structuredClone(report.scene);
      state.materials += 1;
      state.model = report.model?.id || "";
      state.dryBlend = report.model?.dry_blend ?? null;
      if (!cell) state.spatialMonitor = Boolean(report.monitor);
      Object.assign(state.aicoustics, M.comparisonSettings(report));
      // The audio behind each asset as rendered; older reports do not record it.
      if (report.assets) {
        state.assets = structuredClone(report.assets);
        state.uploads = Object.fromEntries(Object.entries(report.assets).filter(([, ref]) => ref.upload_id).map(([id, ref]) => [id, ref.filename || ref.upload_id]));
      }
      if (defaults) applyDefaultPolicy();
      state.receiverSelection = state.pick = null;
      state.selected = { source: 0, key: 0 };
      state.roomShown = false;
      edits.record(state, !cell && !defaults);
      syncHistory();
      renderSettings();
      validate();
    }
    state.report = report;
    state.cell = cell;
    $(".world-stage").classList.add("has-result");
    drawStage();
    state.deviceTrack = null;
    state.deviceNote = null;
    $("#world-empty").hidden = true;
    $("#world-results").hidden = false;
    $("#world-play").disabled = false;
    const pack = report.output_urls?.["scene-package"];
    $("#world-edit-package").hidden = !pack || !report.run_id;
    $("#world-edit-package").href = pack && report.run_id ? `/api/runs/${encodeURIComponent(report.run_id)}/scene-edit` : "#";
    $("#world-package").hidden = !pack;
    $("#world-package").href = pack || "#";
    renderResultText();
    await loadDeck();
    if (state.report === report) updateDeviceButton();
  }

  /* The result's words: title, cell banner, scores and notes. */
  function renderResultText() {
    const report = state.report;
    const cell = state.cell;
    const title = resultName(report.model);
    $("#world-result-title").textContent = report.scene?.rir_algorithm === "v2" ? `${title} · V2` : title;
    const banner = $("#world-cell-banner");
    banner.hidden = !cell;
    banner.innerHTML = cell ? `<span>${esc(t("Limit-map cell: {x} × {y}", { x: axisValue(0, cell.x), y: axisValue(1, cell.y) }))}</span><button class="link-button" type="button" data-action="back-to-map">${esc(t("Back to the map"))}</button>` : "";
    renderScores();
  }

  function axisValue(a, value) {
    return `${parameterName(state.map?.axes?.[a]?.parameter)} ${value}`;
  }

  function renderPolicies() {
    $$("[data-world-policy]").forEach((group) => {
      group.innerHTML = Object.entries(POLICIES).map(([key, text]) => `<button type="button" role="radio" data-policy="${key}" aria-checked="${key === state.policy}">${esc(text()[0])}</button>`).join("");
    });
    const scene = state.scene;
    const reference = REFERENCES[scene?.reference_rir]?.()[1] || "";
    $("#world-policy-help").textContent = POLICIES[state.policy]({ radius: scene?.near_radius_m ?? 1, reference })[1];
  }

  function improvement(metrics) {
    const before = metrics?.input?.si_sdr_db;
    const after = metrics?.output?.si_sdr_db;
    return Number.isFinite(before) && Number.isFinite(after) ? after - before : null;
  }

  function renderInterpretation(report) {
    const summary = $("#world-interpretation");
    const policies = [state.policy, ...Object.keys(POLICIES).filter(key => key !== state.policy)];
    const phrases = policies.flatMap(key => {
      const delta = improvement(report.metrics[key]);
      if (delta == null) return [];
      const values = { goal: POLICIES[key]()[0], amount: fixed(Math.abs(delta)) };
      if (values.amount === "0.00") return [t("{goal} unchanged", values)];
      return [delta > 0 ? t("{goal} improved by {amount} dB", values) : t("{goal} declined by {amount} dB", values)];
    });
    summary.hidden = !report.model || !phrases.length;
    summary.textContent = summary.hidden ? "" : t("How closely the model matches each reference compared with the microphone (SI-SDR) · {results}", { results: phrases.join(" · ") });
  }

  function renderBaseline(report) {
    const pin = $("#world-pin");
    const baseline = state.baseline;
    pin.disabled = state.loadedReport !== report;
    pin.textContent = baseline ? t("Clear baseline") : t("Pin as baseline");
    const host = $("#world-baseline");
    host.hidden = !baseline;
    if (!baseline) return;
    if (baseline.report === report) {
      host.textContent = t("Baseline saved in this tab. Edit the scene and render again to compare.");
      return;
    }
    const previous = baseline.report;
    const name = resultName(previous.model);
    host.innerHTML = `<p class="eyebrow">${esc(t("Baseline"))} · ${esc(name)} · ${esc(POLICIES[state.policy]()[0])}</p>`;
    const before = previous.metrics[state.policy];
    const after = report.metrics[state.policy];
    const compatible = previous.scene.reference_rir === report.scene.reference_rir &&
      (state.policy !== "near" || previous.scene.near_radius_m === report.scene.near_radius_m);
    if (!compatible || !before?.output || !after?.output) {
      host.insertAdjacentHTML("beforeend", `<p class="field-hint">${esc(t("Score changes require matching reference settings and a scored reference in both renders."))}</p>`);
    } else {
      const rows = [
        ["SI-SDR · dB", before.output.si_sdr_db, after.output.si_sdr_db, 2],
        ["STOI", before.output.stoi, after.output.stoi, 3],
        ["PESQ-WB", before.output.pesq_wb, after.output.pesq_wb, 3],
      ];
      if (previous.model && report.model) rows.splice(1, 0, [t("Improvement · dB"), improvement(before), improvement(after), 2]);
      const body = rows.map(([label, a, b, digits]) => {
        const delta = Number.isFinite(a) && Number.isFinite(b) ? b - a : null;
        return `<tr><th scope="row">${esc(label)}</th><td>${fixed(a, digits)}</td><td>${fixed(b, digits)}</td><td>${delta > 0 ? "+" : ""}${fixed(delta, digits)}</td></tr>`;
      }).join("");
      const headings = [t("Metric"), t("Baseline"), t("Current"), t("Change")];
      host.insertAdjacentHTML("beforeend", `<div class="world-comparison-scroll"><table><thead><tr>${headings.map(label => `<th>${esc(label)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div><p class="field-hint">${esc(t("Change is calculated before rounding."))}</p>`);
    }
    if (report.scene.duration_s !== previous.scene.duration_s || !baseline.bytes) {
      host.insertAdjacentHTML("beforeend", `<p class="field-hint">${esc(t("Audio comparison needs both recordings and equal scene lengths."))}</p>`);
    }
  }

  function renderScores() {
    const report = state.report;
    const metrics = report.metrics[state.policy];
    const modelRun = Boolean(report.model);
    const stats = [];
    const notes = [];
    if (!modelRun) notes.push(t("No model ran: the output is the microphone itself, so these scores describe the input."));
    if (!metrics) {
      notes.push(t("This render has no such reference; render the scene again to score against it."));
    } else if (metrics.output) {
      const before = metrics.input?.si_sdr_db;
      const after = metrics.output.si_sdr_db;
      const change = improvement(metrics);
      stats.push(stat(t("Output match · SI-SDR"), `${fixed(after)} dB`, "", "siSdrOutput", { ...SCALES.siSdr(), better: "higher", value: after }));
      if (modelRun) {
        stats.push(stat(t("Microphone match · SI-SDR"), `${fixed(before)} dB`, "", "siSdrMicrophone", { ...SCALES.siSdr(), value: before }),
          stat(t("Improvement"), `${change > 0 ? "+" : ""}${fixed(change)} dB`, change > 0.5 ? "is-good" : change < -0.5 ? "is-bad" : "", "change", { ...SCALES.change(), value: change }));
      }
      stats.push(stat(t("Intelligibility · STOI"), fixed(metrics.output.stoi, 3), "", "stoi", { ...SCALES.stoi(), value: metrics.output.stoi }),
        stat(t("Sound quality · PESQ-WB"), fixed(metrics.output.pesq_wb), "", "pesq", { ...SCALES.pesq(), value: metrics.output.pesq_wb }));
      if (metrics.unavailable?.stoi === "insufficient_frames") {
        notes.push(t("STOI needs more speech in the reference after silence is removed."));
      }
    } else {
      stats.push(stat(t("Reference"), t("silent")), stat(t("Output level"), `${fixed(report.output_rms_dbfs, 1)} dBFS`, "", "outputLevel", { ...SCALES.level(), value: report.output_rms_dbfs }));
      notes.push(SILENT[state.policy]());
    }
    if (state.deviceNote) notes.push(t("On this device the output differs from the server's by {difference} dB (how loud the difference is next to the output; more negative is closer), at {rtf}× real time on {threads} threads.", state.deviceNote));
    renderInterpretation(report);
    renderBaseline(report);
    $("#world-stats").innerHTML = stats.join("");
    $("#world-result-note").textContent = notes.join(" ");
    renderFailures(report, metrics);
    renderLevels();
    renderComparison();
  }

  function renderFailures(report, metrics) {
    const host = $("#world-failures");
    const models = [
      [report.model?.display_name || report.model?.id, "aligned", metrics],
      ["ai-coustics", "aicoustics", report.comparisons?.aicoustics?.metrics?.[state.policy]],
    ];
    const rows = models.flatMap(([name, track, scores]) => !name ? [] :
      (scores?.failure_intervals || []).map(event => ({ ...event, name, track })));
    state.failureRows = rows;
    state.failureTrack = null;
    host.hidden = !rows.length;
    host.replaceChildren();
    if (!rows.length) {
      drawNow();
      return;
    }
    const note = document.createElement("p");
    note.className = "field-hint";
    note.textContent = t("Moments worth a listen, found by comparing the output with the reference. What leaks through may be noise, other voices or reverberation. Select one to play it.");
    host.append(note);
    for (const event of rows) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button button-secondary button-small";
      button.textContent = event.name + " · " + failureLabel(event) + " · " + fixed(event.start_s) + "–" + fixed(event.end_s) + " s";
      button.addEventListener("click", () => {
        if (state.report !== report || !state.deck?.track(event.track)?.buffer) return;
        state.deck.pause();
        state.deck.setTrackVisible(event.track, true);
        state.deck.select(event.track);
        state.deck.seekTo(event.start_s);
        seek(event.start_s);
        state.deck.play();
      });
      event.button = button;
      host.append(button);
    }
    drawNow();
  }

  function failureLabel(event) {
    return t(event.kind === "speech_loss" ? "Possible speech loss" : "Possible noise leakage");
  }

  function failureTrack() {
    if (!state.report || state.report !== state.loadedReport || audition.active) return null;
    const track = state.deck?.selectedId;
    return track === "aligned" || track === "aicoustics" ? track : null;
  }

  function updateFailurePlayback() {
    const track = failureTrack();
    const ticks = $("#world-failure-ticks");
    const status = $("#world-failure-status");
    if (state.failureTrack !== track || (!track && !ticks.hidden)) {
      state.failureTrack = track;
      const duration = state.scene.duration_s;
      const spans = state.failureRows.filter(event => event.track === track && event.start_s < duration);
      ticks.innerHTML = spans.map(event => {
        const left = 100 * event.start_s / duration;
        const width = 100 * (Math.min(event.end_s, duration) - event.start_s) / duration;
        const type = event.kind === "speech_loss" ? "is-loss" : "is-leakage";
        return `<span class="${type}" style="left:${left}%;width:${width}%"></span>`;
      }).join("");
      ticks.hidden = !spans.length;
      status.hidden = !spans.length;
    }
    const active = M.activeFailures(state.failureRows, track, state.deck?.currentTime() ?? state.time);
    for (const event of state.failureRows) {
      if (event.button.hasAttribute("aria-current") === active.includes(event)) continue;
      if (active.includes(event)) event.button.setAttribute("aria-current", "true");
      else event.button.removeAttribute("aria-current");
    }
    const label = active.length ? active.map(event => t("{kind} at the microphone · {start}–{end} s", {
      kind: failureLabel(event), start: fixed(event.start_s), end: fixed(event.end_s),
    })).join(" · ") : t("Model failure intervals");
    if (status.textContent !== label) status.textContent = label;
    status.classList.toggle("is-active", Boolean(active.length));
    return active;
  }

  /* How loud each source is at the microphone, and the mixture's ratios. */
  function renderLevels() {
    const levels = state.report.levels;
    const host = $("#world-levels");
    host.hidden = !levels;
    if (!levels) return;
    const scene = state.report.scene;
    const sources = scene.sources.map((source, s) => `<span class="world-readout-item"><i style="background:${roleColor(scene, s)}"></i><strong>${esc(source.source_id)}</strong><span>${fixed(levels.sources_dbfs[source.source_id], 1)} dBFS</span></span>`);
    const ratios = [[t("Speech to noise"), levels.speech_to_noise_db], [t("Target to other talkers"), levels.target_to_interferer_db]]
      .filter(([, value]) => Number.isFinite(value)).map(([name, value]) => `<span class="world-readout-item"><strong>${esc(name)}</strong><span>${fixed(value, 1)} dB</span></span>`);
    const heading = t("Levels at the microphone · whole-scene average");
    host.innerHTML = `<p class="world-policy-label">${labelled(heading, "levels")}</p><div class="world-readout">${sources.join("")}${ratios.join("")}</div>`;
  }

  function renderComparison() {
    const comparison = state.report?.comparisons?.aicoustics;
    const host = $("#world-comparison");
    host.hidden = !comparison;
    if (!comparison) return;
    if (comparison.status !== "succeeded") {
      host.innerHTML = `<p class="form-note is-error">${esc(t("ai-coustics comparison unavailable: {reason}", { reason: t(comparison.error || "Unknown error") }))}</p>`;
      return;
    }
    const rows = [
      { label: state.report.model?.display_name || t("Microphone"), metrics: state.report.metrics[state.policy], rtf: state.report.processing?.rtf, delay: null },
      { label: `ai-coustics · ${comparison.display_name}`, metrics: comparison.metrics[state.policy], rtf: comparison.rtf, delay: comparison.audio_delay_ms },
    ];
    const body = rows.map((row) => {
      const out = row.metrics?.output;
      const change = Number.isFinite(out?.si_sdr_db) && Number.isFinite(row.metrics?.input?.si_sdr_db) ? out.si_sdr_db - row.metrics.input.si_sdr_db : null;
      return `<tr><th scope="row">${esc(row.label)}</th><td>${fixed(out?.si_sdr_db)}</td><td>${fixed(change)}</td><td>${fixed(out?.stoi, 3)}</td><td>${fixed(out?.pesq_wb)}</td><td>${fixed(row.rtf, 3)}</td><td>${fixed(row.delay, 1)}</td></tr>`;
    }).join("");
    host.innerHTML = `<p class="eyebrow">${esc(t("Same input · same reference"))}</p><div class="world-comparison-scroll"><table><caption>${esc(t("Score against"))} · ${esc(POLICIES[state.policy]()[0])}</caption><thead><tr><th>${esc(t("Model"))}</th>${[["SI-SDR · dB", "siSdrOutput"], [t("Improvement · dB"), "change"], ["STOI", "stoi"], ["PESQ-WB", "pesq"], ["RTF", "rtf"], [t("SDK delay · ms"), "sdkDelay"]].map(([name, key]) => `<th>${labelled(name, key, null, `comparison-${key}`)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>
      ${rows[0].metrics?.output ? "" : `<p class="field-hint">${esc(t("Silent reference · output level: PureSound {local} dBFS · ai-coustics {other} dBFS", { local: fixed(state.report.output_rms_dbfs, 1), other: fixed(comparison.output_rms_dbfs, 1) }))}</p>`}`;
  }

  function stat(label, value, tone = "", help = "", scale = null) {
    return `<div class="stat ${tone}"><span>${help ? labelled(label, help, scale) : esc(label)}</span><strong>${esc(value)}</strong></div>`;
  }

  /* Tips in the page's own markup: filled here, so they follow the language. */
  function renderHelpSlots() {
    $$("[data-world-help]").forEach((slot, index) => {
      const key = slot.dataset.worldHelp;
      slot.innerHTML = helpTip(key, SLOT_NAMES[key](), null, `${key}-${index}`);
    });
  }

  async function loadDeck(cached = new Map()) {
    state.loadedReport = null;
    $("#world-pin").disabled = true;
    const report = state.report;
    const scene = report.scene;
    const urls = report.output_urls;
    state.deck ??= new window.PureSoundCompareDeck($("#world-deck"), { listening: true });
    const modelRun = Boolean(report.model);
    const comparison = report.comparisons?.aicoustics;
    const monitoring = M.spatialMonitorTracks(report);
    $("#world-monitor-result").hidden = !monitoring.length;
    $("#world-monitor-select").disabled = true;
    const tracks = [
      // Labels are English keys: the deck translates them and follows a language switch.
      { id: "input", label: "Microphone", color: TRACK_COLORS.input, hint: "what the microphone picked up", levelReference: true, url: urls.input },
      urls.ideal && { id: "ideal", label: "Ideal microphone", color: TRACK_COLORS.speech, hint: "before microphone electronics", defaultVisible: true, url: urls.ideal },
      modelRun && { id: "aligned", label: "Model output", color: TRACK_COLORS.aligned, hint: report.model.display_name || report.model.id, url: urls.aligned },
      state.baseline && state.baseline.report !== report && state.baseline.report.scene.duration_s === scene.duration_s &&
        { id: "baseline", label: "Baseline output", hint: state.baseline.report.model?.display_name || "Microphone", color: TRACK_COLORS.windows, data: state.baseline.bytes },
      state.deviceTrack,
      modelRun && { id: "removed", label: "Removed", color: TRACK_COLORS.removed, hint: "microphone − output", diagnostic: true, url: urls.removed },
      comparison?.status === "succeeded" && { id: "aicoustics", label: "ai-coustics", color: TRACK_COLORS.aicoustics, hint: comparison.display_name, defaultVisible: true, url: urls.aicoustics },
      comparison?.status === "succeeded" && { id: "aicoustics-removed", label: "ai-coustics removed", color: TRACK_COLORS.removed, hint: "microphone − ai-coustics", diagnostic: true, url: urls["aicoustics-removed"] },
      ...M.referenceTracks(report, TRACK_COLORS),
      ...monitoring,
      ...scene.sources.map((source, s) => ({ id: `source-${source.source_id}`, label: source.source_id, color: roleColor(scene, s), hint: "this source alone, at the microphone", url: urls[`source-${source.source_id}`] })),
    ].filter((track) => track && (track.url || track.data));
    const preferred = modelRun ? "aligned" : "input";
    const comparing = tracks.some(track => track.id === "baseline");
    state.deck.setTracks(tracks, { reveal: comparing ? [preferred, "baseline"] : [] });
    await Promise.allSettled(tracks.map((track) => state.deck.loadTrack(track.id, cached.get(track.id) || track.data || track.url)));
    if (state.report !== report) return;
    state.loadedReport = report;
    $("#world-pin").disabled = false;
    $("#world-monitor-select").disabled = !state.deck.track("headphones")?.buffer;
    if (comparison?.status === "succeeded" && state.aicoustics.autoShow) {
      state.deck.setTrackVisible("aicoustics", true);
      state.aicoustics.autoShow = false;
    }
    state.deck.select(state.deck.visibleTracks.has(preferred) ? preferred : [...state.deck.visibleTracks][0]);
    state.deck.setCurves(curves(report));
    drawNow();
    if (window.PureSoundTranscribe) {
      state.transcriber ??= new window.PureSoundTranscribe($("#world-transcribe"), state.deck);
      state.transcriber.refresh();
    }
  }

  /* Lanes under the deck: the score per second and each talker's distance. */
  function curves(report) {
    const metrics = report.metrics[state.policy];
    const modelRun = Boolean(report.model);
    const list = [];
    if (metrics?.output) {
      const values = metrics.windows.map((window) => (modelRun ? window.improvement_db : window.input_si_sdr_db) ?? NaN);
      list.push(modelRun
        ? { label: t("Improvement"), hint: t("per 1 s window, −12 to +12 dB; shaded where the reference is silent"), values, hopSeconds: 0.5, offsetSeconds: 0.5, range: [-12, 12], gaps: true, color: TRACK_COLORS.windows }
        : { label: t("Microphone match · SI-SDR"), hint: t("per 1 s window, −20 to +20 dB; shaded where the reference is silent"), values, hopSeconds: 0.5, offsetSeconds: 0.5, range: [-20, 20], gaps: true, color: TRACK_COLORS.windows });
    }
    const comparison = report.comparisons?.aicoustics?.metrics?.[state.policy];
    if (comparison?.output) list.push({
      label: t("ai-coustics improvement"), hint: t("per 1 s window, −12 to +12 dB; shaded where the reference is silent"),
      values: comparison.windows.map((window) => window.improvement_db ?? NaN),
      hopSeconds: 0.5, offsetSeconds: 0.5, range: [-12, 12], gaps: true, color: TRACK_COLORS.aicoustics,
    });
    const times = report.timeline.times_s;
    const hop = 0.05;
    const grid = Array.from({ length: Math.floor(report.scene.duration_s / hop) + 1 }, (_, i) => i * hop);
    const top = Math.ceil(Math.max(1, ...Object.values(report.timeline.sources).flatMap((source) => source.distance_m)));
    report.scene.sources.forEach((source, s) => {
      const track = report.timeline.sources[source.source_id];
      if (!track || !M.isTalker(source)) return;
      list.push({
        label: t("Distance · {source}", { source: source.source_id }),
        hint: t("metres from the microphone, 0 to {top} m", { top }),
        values: grid.map((time) => interpolate(times, track.distance_m, time)),
        hopSeconds: hop,
        range: [0, top],
        color: roleColor(report.scene, s),
      });
    });
    return list;
  }

  function interpolate(xs, ys, x) {
    if (x <= xs[0]) return ys[0];
    for (let i = 1; i < xs.length; i++) {
      if (xs[i] >= x) return ys[i - 1] + ((ys[i] - ys[i - 1]) * (x - xs[i - 1])) / (xs[i] - xs[i - 1] || 1);
    }
    return ys[ys.length - 1];
  }

  /* On this device: the same model in this browser, as one more track. */
  async function updateDeviceButton() {
    const button = $("#world-device");
    const model = state.report?.model?.id;
    button.hidden = !window.PureSoundDevice || !model;
    if (button.hidden) return;
    state.device ??= await window.PureSoundDevice.status().catch(() => null);
    const device = state.device;
    const usable = Boolean(device?.ready && device.models.includes(model));
    button.disabled = !usable;
    button.title = usable
      ? t("Run the same model in this browser and compare it with the server's output.")
      : device?.ready ? t("{model} has no build for this device.", { model }) : device?.reason || t("On-device inference is unavailable here.");
  }

  async function runOnDevice() {
    const report = state.report;
    const model = report?.model?.id;
    if (!model || state.deviceRun) return;
    const button = $("#world-device");
    button.classList.add("is-loading");
    state.deviceRun = new AbortController();
    $("#world-cancel").hidden = false;
    try {
      const samplesOf = async (url) => (await window.PureSoundDevice.decode(await (await fetch(url)).blob(), { sampleRate: 16000 })).samples;
      const result = await window.PureSoundDevice.process(await samplesOf(report.output_urls.input), {
        model,
        sampleRate: 16000,
        dryBlend: report.model.dry_blend,
        signal: state.deviceRun.signal,
        onProgress: (fraction, phase) => shell().setState("world", { state: "run", label: t(phase === "load" ? "Loading the model on this device" : "Running on this device"), progress: fraction }),
      });
      const difference = nrmsDb(result.output, await samplesOf(report.output_urls.aligned));
      if (state.report !== report) {
        shell().setState("world", { state: "idle" });
        return;
      }
      const wav = window.PureSoundPipelineModel.encodeFloatWav(result.output, 16000);
      state.deviceTrack = { id: "device", label: "This device", color: TRACK_COLORS.device, hint: "the same model in this browser", data: new Blob([wav], { type: "audio/wav" }) };
      state.deviceNote = { difference: fixed(difference, 1), rtf: fixed(result.rtf), threads: result.threads };
      await loadDeck();
      state.deck.select("device");
      renderScores();
      shell().setState("world", { state: "ok", label: t("Ran on this device.") });
    } catch (error) {
      shell().setState("world", { state: error.cancelled ? "idle" : "err", label: error.cancelled ? "" : t(error.message) });
    } finally {
      state.deviceRun = null;
      button.classList.remove("is-loading");
      $("#world-cancel").hidden = !state.job;
    }
  }

  function nrmsDb(estimate, reference) {
    const length = Math.min(estimate.length, reference.length);
    let error = 0;
    let energy = 0;
    for (let i = 0; i < length; i++) {
      error += (estimate[i] - reference[i]) ** 2;
      energy += reference[i] ** 2;
    }
    return 10 * Math.log10(Math.max(error, 1e-20) / Math.max(energy, 1e-20));
  }

  /* Limit map ------------------------------------------------------------------ */
  function showMap(result, { running }) {
    const previous = state.map?.cells?.length ? state.map : null;
    const merged = M.mergeCells(previous, result);
    state.map = {
      ...merged,
      request: state.map?.request || result.request,
      job_id: state.map?.job_id || result.job_id,
      running,
    };
    renderMap();
  }

  function cellScore(cell) {
    const full = cell.result?.metrics?.[state.policy];
    const local = full?.output?.si_sdr_db ?? cell.si_sdr_db?.[state.policy] ?? null;
    const other = cell.result?.comparisons?.aicoustics?.metrics?.[state.policy]?.output?.si_sdr_db ?? cell.aicoustics_si_sdr_db?.[state.policy] ?? null;
    const input = full?.input?.si_sdr_db ?? cell.input_si_sdr_db?.[state.policy] ?? null;
    const output = state.mapProvider === "aicoustics" ? other : local;
    const finite = (a, b) => (Number.isFinite(a) && Number.isFinite(b) ? a - b : null);
    if (state.mapProvider === "difference") return { output: null, change: finite(other, local) };
    return { output, change: finite(output, input) };
  }

  function parameterName(parameter) {
    return PARAMETERS[parameter]?.()[0] || parameter || "";
  }

  function renderMap() {
    const map = state.map;
    const compared = Boolean(map?.request?.aicoustics?.enabled || map?.cells?.some((cell) => cell.result?.comparisons?.aicoustics || cell.aicoustics_status));
    $("#world-map-provider-row").hidden = !compared;
    if (!compared) state.mapProvider = "puresound";
    $("#world-map-provider").value = state.mapProvider;
    const has = Boolean(map?.axes && map.cells?.length);
    $("#world-map-empty").hidden = has;
    $("#world-map").hidden = !has;
    $("#world-map-legend").hidden = !has;
    $("#world-map-value").hidden = !has;
    $("#world-map-title").textContent = "";
    if (!has) return;
    const [across, down] = map.axes;
    // A difference between the two providers is a change too: it has a sign.
    const signed = state.mapValue === "change" || state.mapProvider === "difference";
    const pick = $("#world-map-value");
    pick.hidden = state.mapProvider === "difference";
    $$("[data-map-value]", pick).forEach((button) => button.setAttribute("aria-pressed", String(button.dataset.mapValue === state.mapValue)));
    const scores = new Map(map.cells.map((cell) => [cell.index, cellScore(cell)]));
    const shown = (score) => (signed ? score.change : score.output);
    const values = [...scores.values()].map(shown);
    const done = map.cells.filter((cell) => cell.status === "succeeded").length;
    const failed = map.cells.filter((cell) => cell.status === "failed").length;
    const rendering = map.running ? map.cells.find((cell) => cell.status === "queued")?.index : undefined;
    $("#world-map-title").textContent = `${parameterName(across.parameter)} × ${parameterName(down.parameter)} · ${t("{done} of {total} cells", { done, total: map.cells.length })}${failed ? ` · ${t("{count} failed", { count: failed })}` : ""}`;
    if (Number.isFinite(map.request?.dry_blend)) $("#world-map-title").textContent += ` · ${blendLabel(map.request.dry_blend)}`;
    const grid = $("#world-map");
    grid.style.setProperty("--columns", across.values.length);
    const plus = (value, digits = 1) => `${value > 0 ? "+" : ""}${fixed(value, digits)}`;
    const head = `<div class="world-map-corner"><span>${esc(parameterName(across.parameter))} →</span><span>${esc(parameterName(down.parameter))} ↓</span></div>${across.values.map((value) => `<div class="world-map-head">${esc(value)}</div>`).join("")}`;
    const rows = down.values.map((rowValue, row) => `<div class="world-map-head is-row">${esc(rowValue)}</div>${across.values.map((_, column) => {
      const index = column * down.values.length + row;
      const cell = map.cells.find((item) => item.index === index);
      if (!cell) return `<div class="world-map-cell is-missing"></div>`;
      const score = scores.get(index);
      const value = shown(score);
      const shade = signed ? M.signedShade(value, values) : M.shade(value, values);
      const status = index === rendering ? "running" : cell.status;
      const main = !Number.isFinite(value) ? esc(t(state.mapProvider === "puresound" ? "silent reference" : "no comparison score")) : signed ? `Δ ${plus(value)} dB` : `${fixed(value, 1)} dB`;
      const other = state.mapProvider === "difference" ? null : signed ? score.output : score.change;
      const second = !Number.isFinite(other) ? "" : `<small>${signed ? `${esc(t("output"))} ${fixed(other, 1)} dB` : `Δ ${plus(other)} dB`}</small>`;
      const body = status === "succeeded" ? `<strong>${main}</strong>${second}` : `<small>${esc(CELL_STATES[status]?.() || status)}</small>`;
      const comparisonFailed = (cell.result?.comparisons?.aicoustics?.status || cell.aicoustics_status) === "failed";
      const retry = ["failed", "cancelled"].includes(status) || comparisonFailed ? `<button class="button button-ghost button-small" type="button" data-retry="${index}">${esc(t("Retry"))}</button>` : "";
      const error = cell.error || cell.result?.comparisons?.aicoustics?.error || cell.aicoustics_error;
      const label = t("Open cell {x} × {y}", { x: axisValue(0, cell.x), y: axisValue(1, cell.y) });
      const tone = shade === null ? "" : signed ? ` is-${shade < 0 ? "loss" : "gain"}` : "";
      const depth = shade === null ? "" : ` style="--shade:${Math.round(signed ? Math.abs(shade) * 60 : 10 + shade * 60)}%"`;
      return `<div class="world-map-cell is-${esc(status)}${tone}"${depth}${error ? ` title="${esc(t(error))}"` : ""}><button class="world-map-open" type="button" data-cell="${index}" aria-label="${esc(label)}"${status === "succeeded" ? "" : " disabled"}>${body}</button>${retry}</div>`;
    }).join("")}`).join("");
    // Each poll redraws the map; keep the keyboard where it was.
    const focused = document.activeElement?.closest?.("#world-map [data-cell], #world-map [data-retry]");
    const focusKey = focused ? (focused.dataset.cell !== undefined ? `[data-cell="${focused.dataset.cell}"]` : `[data-retry="${focused.dataset.retry}"]`) : null;
    grid.innerHTML = head + rows;
    if (focusKey) grid.querySelector(focusKey)?.focus();
    const finite = values.filter(Number.isFinite);
    const legend = $("#world-map-legend");
    legend.classList.toggle("is-signed", signed);
    const reach = Math.max(0, ...finite.map(Math.abs));
    legend.innerHTML = !finite.length ? "" : signed
      ? `<span>${esc(t("worse"))} −${fixed(reach, 1)} dB</span><i></i><span>+${fixed(reach, 1)} dB ${esc(t("better"))}</span>`
      : `<span>${esc(t("lower"))} ${fixed(Math.min(...finite), 1)} dB</span><i></i><span>${fixed(Math.max(...finite), 1)} dB ${esc(t("higher"))}</span>`;
  }

  async function onMapClick(event) {
    const retry = event.target.closest("[data-retry]");
    if (retry) return retryCell(Number(retry.dataset.retry));
    const open = event.target.closest("[data-cell]");
    if (!open) return;
    const index = Number(open.dataset.cell);
    let cell = state.map.cells.find((item) => item.index === index);
    if (!cell.result && state.map.job_id) {
      const full = await api(`/api/jobs/${encodeURIComponent(state.map.job_id)}`).catch(() => null);
      cell = full?.result?.cells?.find((item) => item.index === index) || cell;
    }
    if (!cell.result) return shell().toast(t("This cell opens once the sweep has finished."));
    setTab("scene");
    await showResult(cell.result, { cell });
    $(".world-stage").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  /* Files ------------------------------------------------------------------------ */
  function download(blob, name) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  }

  async function importScene(file) {
    if (!file) return;
    const assets = {};
    const uploads = {};
    let data;
    if (/\.zip$/i.test(file.name)) data = await readPackage(file, assets, uploads);
    else {
      data = JSON.parse(await file.text());
      // A package's scene.json points at audio files inside the package.
      if (Object.values(data.assets || {}).some((asset) => asset?.sha256)) throw new Error(t("This scene.json belongs to a scene package; import the .zip to bring its audio along."));
      Object.assign(assets, data.assets || {});
    }
    const { scene, scattering_removed } = await api("/api/world/validate", { method: "POST", body: JSON.stringify({ scene: data.scene ?? data, assets }) });
    state.scene = scene;
    state.materials += 1;
    state.assets = assets;
    state.uploads = uploads;
    state.preset = "";
    state.receiverSelection = state.pick = null;
    state.selected = { source: 0, key: 0 };
    applyDefaultPolicy();
    changed({ settings: true, room: true });
    if (scattering_removed) warnAboutScattering();
    else shell().toast(t("Scene imported."));
  }

  async function readPackage(file, assets, uploads) {
    const { readScenePackage } = await import("/world-package.mjs");
    const { scene, clips } = await readScenePackage(file, t);
    for (const { id, name, bytes } of clips) {
      assets[id] = await window.PureSoundApp.uploadDescriptor(new File([bytes], name, { type: "audio/wav" }));
      uploads[id] = name;
    }
    return { scene };
  }

  /* Language and public API ------------------------------------------------------- */
  window.addEventListener("puresound:lang", () => {
    renderHelpSlots();
    if (!state.scene) return;
    renderSettings();
    renderPolicies();
    previewButton(audition.active);
    setView(state.view);
    state.roomShown = false;
    drawStage();
    updateRunButton();
    renderMap();
    analysis?.relabel();
    if (state.report) {
      renderResultText();
      state.deck?.setCurves(curves(state.report));
      updateDeviceButton();
    }
  });

  window.PureSoundWorld = {
    show,
    run,
    async open(result) {
      await show();
      if (result.cells) {
        if (result.scattering_removed || result.request?.scattering_removed) warnAboutScattering();
        state.map = null;
        showMap(result, { running: false });
        setTab("map");
      } else {
        setTab("scene");
        await showResult(result, { defaults: true });
      }
    },
  };
})();
