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

- **Ops:** `select` (alias a node set), `pivot` (insert a parent at a point or a mesh-bounds anchor, so doors, wheels
  and arms turn about it; the target's rest world matrix is unchanged), `unshare` (give some nodes their own copy of a
  material, cloning a shared mesh), `add_light`.
- **Channels:** node `translation`/`rotation`/`scale` use core channels. Materials, lights and cameras use
  `KHR_animation_pointer`. Interpolation is `STEP`, `LINEAR`, or `CUBICSPLINE` (`"ease": "in_out"` for zero tangents,
  `"smooth"` for Catmull-Rom with resting ends). A key value may be `"rest"`; `"relative": true` offsets translations
  and premultiplies rotations. A shot's `duration` pads every channel with hold keys so all shots span `[0, duration]`.
- **Camera moves** (`"camera": [...]`): dolly, truck, pedestal, pan, tilt, whip_pan, orbit, push_in, dolly_zoom,
  handheld (seeded, deterministic), hold, and `cut` (STEP poses). All are relative to the stock camera pose in its
  parent's space. A camera that has a `matrix` is decomposed to TRS first (a mirror takes its sign on the x scale).
- Output is deterministic: two runs give byte-identical files.

`--check` runs, in order: the Khronos glTF Validator (a `gltf_validator` binary, or the `gltf-validator` npm package
under `npm root -g`; override with `GLTF_VALIDATOR_JS`); a read-back of every authored key and segment midpoint through
`reference.py`; a comparison of every source node's rest world matrix with the overlay's; and a determinism rebuild.

`reference.py` is the glTF animation sampler evaluator, vendored from bourbon's `tools/gltf-anim-oracle`. The viewer's
`--anim-dump-at` is checked against it there (`check_shots.py FILE`).

## Shots

| Scene | Shot | Motion |
|---|---|---|
| cornell-box | `switch` | the ceiling emitter is off, switches on at 1 s (STEP), then dims from 2.5 s |
| | `light-walk` | the emitter slides across the ceiling and back |
| | `wall-paint` | the left wall's base colour fades red to blue and back |
| | `tumble` | the tall box turns ±35° about its vertical axis (a pivot at the bottom centre) |
| | `dolly`, `orbit` | camera-only baselines from the stock camera |

Play one with `gltfview FILE -- --animation switch`, or all with `--all-animations`. For a converged reference of
frame N use `--anim-time T --anim-pause`. The viewer's own light hides the scene's emitters: pass
`--light-intensity 0` (and `--pathtrace-environment 0` when path tracing) to see the shots.
