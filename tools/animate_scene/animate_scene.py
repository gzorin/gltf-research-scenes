#!/usr/bin/env python3
"""Overlays authored animations on a research scene without editing it.

  animate_scene.py RECIPE.shots.json [--out DIR] [--check]

The recipe (JSON) names a source .gltf or .glb, ops that prepare the scene (select,
pivot, unshare, add_light, scatter_lights, hide) and shots. The output is `<name>_animated.gltf`, which
references the source's buffers and appends one buffer, `<name>_animation.bin`, so
the upstream files stay untouched. Each shot becomes one glTF animation; play one
with `--animation NAME` or all in order with `--all-animations`. Stdlib only.

Recipe:
  {"source": "../gltf/x_extended.gltf", "output": "../gltf/x_animated.gltf",
   "ops": [{"op": "pivot", "node": "08_Door", "at": {"bbox": "08_Door", "anchor": [1, 0, 0]}}],
   "shots": [{"name": "door-swing", "duration": 6,
              "channels": [{"target": {"node": "08_Door_pivot", "path": "rotation"},
                            "ease": "in_out",
                            "keys": [[0, "rest"], [3, {"axis": [0, 1, 0], "degrees": 90}], [6, "rest"]]}],
              "camera": [{"node": "Camera", "segments": [{"kind": "dolly", "distance": -1, "duration": 6}]}]}]}

Paths in the recipe are relative to the recipe's directory.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gltfdoc  # noqa: E402
import moves  # noqa: E402
import ops  # noqa: E402
import shots  # noqa: E402


def build(recipe_path, out_dir=None):
    """Writes the overlay and returns (output path, expected), where `expected` lists
    each animation's (name, channels) with a channel as (target key, times, interpolation,
    values), padding included, for check.py."""
    recipe_path = os.path.abspath(recipe_path)
    recipe_dir = os.path.dirname(recipe_path)
    with open(recipe_path) as f:
        recipe = json.load(f)

    doc = gltfdoc.Doc.load(os.path.join(recipe_dir, recipe['source']))
    ctx = ops.Context(doc)
    for op in recipe.get('ops', []):
        ops.apply_op(ctx, op)

    abin = gltfdoc.AnimationBin(doc.model)
    animations = doc.model.setdefault('animations', [])
    names = {a.get('name') for a in animations}
    accessor_cache = {}
    expected = []

    if not recipe.get('shots'):
        raise ValueError('the recipe has no shots')
    for shot in recipe['shots']:
        if shot['name'] in names:
            raise ValueError(f"animation name {shot['name']!r} is used twice")
        names.add(shot['name'])

        channels = []
        for spec in shot.get('channels', []):
            channels += shots.channels_from_spec(ctx, spec, channels)
        for camera in shot.get('camera', []):
            channels += moves.build_camera(ctx, camera)

        animations.append(shots.build_animation(ctx, abin, shot['name'], channels, shot.get('duration'),
                                                accessor_cache))
        expected.append((shot['name'], [(c.target.key, list(c.times), c.interpolation, [list(v) for v in c.values])
                                        for c in channels]))

    output = os.path.join(recipe_dir, recipe['output'])
    if out_dir is not None:
        output = os.path.join(os.path.abspath(out_dir), os.path.basename(output))
    doc.save(output, abin)
    return output, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('recipe')
    parser.add_argument('--out', help='write the overlay here instead of the recipe\'s output directory')
    parser.add_argument('--check', action='store_true', help='validate and cross-check the result')
    args = parser.parse_args()

    output, expected = build(args.recipe, args.out)
    print(f'wrote {output}: {len(expected)} animations')
    if args.check:
        import check
        sys.exit(0 if check.check_all(args.recipe, output, expected) else 1)


if __name__ == '__main__':
    main()
