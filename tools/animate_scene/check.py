"""Checks an overlay written by animate_scene.py. Stdlib only, plus `node` (or a
`gltf_validator` binary) for the Khronos validator.

  1. The Khronos glTF Validator reports no errors.
  2. The vendored reference evaluator (reference.py, written from the spec) reads
     every authored key back: at each key time, and at the midpoint of each
     LINEAR or STEP segment, it returns what the recipe authored.
  3. At rest the overlay is the source scene: every source node has the same world
     matrix, so pivots, decomposed matrices and added nodes move nothing.
  4. Building twice gives byte-identical files.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import gltfdoc
import reference
import xform

TOLERANCE = 1e-5

NODE_SCRIPT = r"""
const fs = require('fs'), path = require('path');
const validator = require(process.argv[1]);
const file = process.argv[2];
validator.validateBytes(new Uint8Array(fs.readFileSync(file)), {
  uri: path.basename(file),
  externalResourceFunction: (uri) => new Promise((resolve, reject) => {
    fs.readFile(path.resolve(path.dirname(file), decodeURIComponent(uri)),
                (error, data) => error ? reject(error) : resolve(new Uint8Array(data)));
  }),
}).then((report) => console.log(JSON.stringify(report)), (error) => { console.error(error); process.exit(2); });
"""


def validator_report(gltf_path):
    binary = shutil.which('gltf_validator')
    if binary:
        result = subprocess.run([binary, '--stdout', '--validate-resources', '--no-write-timestamp',
                                 '--no-absolute-path', gltf_path], capture_output=True, text=True)
        return json.loads(result.stdout)

    module = os.environ.get('GLTF_VALIDATOR_JS')
    if not module:
        root = subprocess.run(['npm', 'root', '-g'], capture_output=True, text=True).stdout.strip()
        module = os.path.join(root, '@gltf-transform/cli/node_modules/gltf-validator/index.js')
    if not os.path.exists(module):
        raise RuntimeError('no validator: install gltf_validator or set GLTF_VALIDATOR_JS to gltf-validator/index.js')

    result = subprocess.run(['node', '-e', NODE_SCRIPT, module, gltf_path], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)


def check_validator(output):
    issues = validator_report(output)['issues']
    for message in issues['messages']:
        if message['severity'] <= 1:
            print(f"  {['error', 'warning'][message['severity']]} {message['code']} {message['pointer']}: {message['message']}")
    ok = issues['numErrors'] == 0
    print(f"validator: {issues['numErrors']} errors, {issues['numWarnings']} warnings, {issues['numInfos']} infos"
          f" -> {'ok' if ok else 'FAIL'}")
    return ok


def _distance(a, b, rotation):
    if rotation:
        return min(max(abs(x - y) for x, y in zip(a, b)), max(abs(x + y) for x, y in zip(a, b)))
    return max(abs(x - y) for x, y in zip(a, b))


def _probes(times, values, interpolation, rotation):
    """(time, authored value, label): each key, and the midpoint of each STEP or LINEAR segment."""
    for k, t in enumerate(times):
        yield t, values[k], 'key'
        if k + 1 == len(times) or interpolation == 'CUBICSPLINE':
            continue

        mid = (t + times[k + 1]) / 2.0
        if interpolation == 'STEP':
            yield mid, values[k], 'step mid'
        elif rotation:
            yield mid, xform.quat_normalize([a + b for a, b in zip(values[k], values[k + 1])]), 'slerp mid'
        else:
            yield mid, [(a + b) / 2.0 for a, b in zip(values[k], values[k + 1])], 'lerp mid'


def check_authored_keys(output, expected):
    """Reads each shot back through reference.py's own decoding and evaluation."""
    model = reference.load_model(output)
    failures = 0
    checked = 0
    for name, channels in expected:
        index = next(i for i, a in enumerate(model['animations']) if a.get('name') == name)
        sequence = reference.Sequence(model, [index], False)
        for channel_json, (key, times, interpolation, values) in zip(model['animations'][index]['channels'], channels):
            resolved, _ = reference.channel_target(channel_json)
            stored_times, stored_values, stored_interpolation = sequence.channels[0][resolved]
            rotation = key[0] == 'node' and key[2] == 'rotation'
            if stored_interpolation != interpolation or stored_times != times:
                failures += 1
                print(f'  {name} {key}: stored {stored_interpolation} {stored_times}, authored {interpolation} {times}')
                continue

            for t, want, label in _probes(times, values, interpolation, rotation):
                got = reference.evaluate_sampler(stored_times, stored_values, stored_interpolation, rotation, t)
                checked += 1
                # Values are stored as float32, so the tolerance scales with magnitudes above 1.
                if _distance(got, want, rotation) > TOLERANCE * max(1.0, max(abs(x) for x in want)):
                    failures += 1
                    print(f'  {name} {key} t={t} {label}: got {got}, authored {want}')

    print(f'authored keys: {checked} probes, {failures} failures -> {"ok" if failures == 0 else "FAIL"}')
    return failures == 0


def world_matrices(model):
    parents = {}
    for i, node in enumerate(model['nodes']):
        for child in node.get('children', []):
            parents[child] = i

    cache = {}

    def world(i):
        if i not in cache:
            node = model['nodes'][i]
            if 'matrix' in node:
                local = xform.from_gltf(node['matrix'])
            else:
                local = reference.trs_matrix(*reference.node_rest(node))
            cache[i] = local if i not in parents else xform.mat_mul(world(parents[i]), local)
        return cache[i]

    return [world(i) for i in range(len(model['nodes']))]


def check_rest_world(source, output):
    stock = world_matrices(gltfdoc.Doc.load(source).model)
    overlay = world_matrices(reference.load_model(output))
    worst = 0.0
    for i, m in enumerate(stock):
        worst = max(worst, max(abs(m[r][c] - overlay[i][r][c]) for r in range(4) for c in range(4)))

    ok = worst < TOLERANCE
    print(f'rest world matrices: max difference {worst:.2e} over {len(stock)} source nodes -> {"ok" if ok else "FAIL"}')
    return ok


def check_deterministic(recipe):
    import animate_scene
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('a', 'b'):
            animate_scene.build(recipe, os.path.join(tmp, name))

        first, second = (sorted(os.listdir(os.path.join(tmp, name))) for name in ('a', 'b'))
        same = first == second
        for name in first if same else []:
            with open(os.path.join(tmp, 'a', name), 'rb') as f, open(os.path.join(tmp, 'b', name), 'rb') as g:
                same = same and f.read() == g.read()

    print(f'deterministic: {"ok" if same else "FAIL"}')
    return same


def check_all(recipe, output, expected):
    with open(recipe) as f:
        source = os.path.join(os.path.dirname(os.path.abspath(recipe)), json.load(f)['source'])
    results = [check_validator(output), check_authored_keys(output, expected), check_rest_world(source, output),
               check_deterministic(recipe)]
    return all(results)


if __name__ == '__main__':
    print('run through animate_scene.py --check', file=sys.stderr)
    sys.exit(2)
