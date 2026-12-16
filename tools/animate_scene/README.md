# animate_scene

Overlays authored animations (shots) on a research scene without editing it. Python 3, stdlib only.

```
python3 -I tools/animate_scene/animate_scene.py scenes/cornell-box/animation/cornell-box.shots.json [--out DIR] [--check]
python3 -I tools/animate_scene/self_test.py
```

The recipe (`scenes/<scene>/animation/<scene>.shots.json`) names a source `.gltf` or `.glb`, ops that prepare it, and
shots. The output, `<scene>_animated.gltf`, references the source's buffers unchanged and appends one buffer,
`<scene>_animation.bin`. Each shot is one glTF animation, so a viewer plays one by name or all in order.
`animate_scene.py` documents the recipe format; the cornell-box recipe is the worked example.

- **Ops:** `select` (alias a node set, with `except`), `pivot` (insert one parent over one or more sibling nodes at a
  point or a mesh-bounds anchor, so doors, wheels and arms turn about it; the targets' rest world matrices are unchanged,
  bit for bit in float32, since the point is rounded to a multiple of 2^-10), `unshare` (give some nodes their own copy
  of a material, cloning a shared mesh), `add_light`, `scatter_lights` (seeded coloured point lights on ring nodes, so a
  few rotation channels move hundreds of lights), `hide` (`KHR_node_visibility` hidden at rest).
- **Channels:** node `translation`/`rotation`/`scale` use core channels. Materials, lights, cameras and node `visible`
  use `KHR_animation_pointer` (`visible` is STEP, with `true`/`false` keys). Interpolation is `STEP`, `LINEAR`, or
  `CUBICSPLINE` (`"ease": "in_out"` for zero tangents, `"smooth"` for Catmull-Rom with resting ends, or explicit
  `[t, value, in, out]` keys). A key value may be `"rest"`; `"relative": true` offsets translations and premultiplies
  rotations. `"roll": {"follow": NODE, "radius": R}` makes wheel rotations that roll without slipping along the
  follow node's translation channel in the same shot. A shot's `duration` pads every channel with hold keys so all
  shots span `[0, duration]`.
- **Camera moves** (`"camera": [...]`): dolly, truck, pedestal, pan, tilt, whip_pan, orbit, push_in, dolly_zoom,
  handheld (seeded, deterministic), hold, and `cut` (STEP poses, as offsets from the stock pose or `eye`/`target`). All are relative to the stock camera pose in its
  parent's space. A camera that has a `matrix` is decomposed to TRS first (a mirror takes its sign on the x scale).
- Output is deterministic: two runs give byte-identical files.

`--check` runs, in order: the Khronos glTF Validator (a `gltf_validator` binary, or the `gltf-validator` npm package
under `npm root -g`; override with `GLTF_VALIDATOR_JS`); a read-back of every authored key and segment midpoint through
`reference.py`; a comparison of every source node's rest world matrix with the overlay's; and a determinism rebuild.

`reference.py` is the glTF animation sampler evaluator, vendored from bourbon's `tools/gltf-anim-oracle`. The viewer's
`--anim-dump-at` is checked against it there (`check_shots.py FILE`).

## Shots

The starter set: at least one shot per motion class (camera, rigid, hierarchy, emitter, moving light, material, cut,
sun).

| Scene | Shot | Motion |
|---|---|---|
| cornell-box | `switch` | the ceiling emitter is off, switches on at 1 s (STEP), then dims from 2.5 s |
| | `light-walk` | the emitter slides across the ceiling and back |
| | `wall-paint` | the left wall's base colour fades red to blue and back |
| | `tumble` | the tall box turns ±35° about its vertical axis (a pivot at the bottom centre) |
| | `dolly`, `orbit` | camera-only baselines from the stock camera |
| veach-ajar | `door-swing` | the door (and its handle) opens wide about the hinges, swings almost shut, and returns to ajar |
| lamp | `articulate` | base swivel, shoulder, elbow and head turn in sequence (nested pivots), carrying the bulb |
| | `switch` | the bulb is off, switches on at 1 s |
| veach-mis | `roughness-sweep` | the four plates go mirror-smooth, then rough, then back |
| | `emitter-sweep` | the three sphere emitters dim and recover in turn |
| glass-of-water | `ice-drop` | the floor ice cube falls (exact parabolas), bounces twice and settles, untilting |
| breakfast-room | `cut` | a STEP cut to a window-side three-quarter view at 3 s and back at 6 s |
| | `sun-sweep` | the sun swings ±20° in azimuth, moving the blind-striped patches over the walls |
| classroom | `sun-sweep` | the sun swings ±25° in azimuth across the windows |
| | `swarm` | 500 coloured point lights on ten rings orbit the room (hidden in every other shot) |
| classroom2 | `rows-on` | the six ceiling lamps (each unshared) switch on one after another, front row first |
| bmw-m6 | `drive-by` | the car crosses the frame at constant speed, its wheels rolling at speed / radius |

Play one with `gltfview FILE -- --animation switch`, or all with `--all-animations`. For a converged reference of
frame N use `--anim-time T --anim-pause`. The viewer's own light hides the scene's emitters: pass
`--light-intensity 0` (and `--pathtrace-environment 0` when path tracing). The pbrt scenes' directional suns are
10 lx, invisible unless the loader is given `--punctual-emission-units` (lamp, breakfast-room, classroom); the
environment maps are passed as `--environment` the way `pathtrace-bench.py` does.

**A `.glb` source** (classroom2): a `.gltf` cannot reference a `.glb`'s embedded buffer, so the tool writes it out as
`<scene>_source.bin` beside the overlay. That copy (97 MB for classroom2) is not committed: run the tool on the recipe
to recreate it before loading the overlay. gltfview reads the stock `.glb` itself with the loader option
`--type binary`.

Run without `--animation`, every overlay renders byte-identically to its stock scene in the raster and path-traced
paths.
