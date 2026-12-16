"""Camera move vocabulary, relative to a camera node's own pose in its parent's space.

A camera block is {"node": NAME, "start": T, "key_rate": 30, "segments": [...]} or
{"node": NAME, "cut": [...]}. Segments run back to back, each starting where the last
ended. Translation, rotation and (for dolly_zoom) yfov become LINEAR channels baked
at `key_rate` keys per second; a segment that is a straight, uneased line (or a pan
or tilt of at most 90 degrees) keeps just its two end keys. A cut block makes STEP
channels. The camera looks down its local -Z, with +Y up.
"""

import math
import random

import ops
import shots
import xform

EASES = {
    'linear': lambda s: s,
    'in_out': lambda s: s * s * (3.0 - 2.0 * s),
    'in': lambda s: s * s,
    'out': lambda s: 1.0 - (1.0 - s) * (1.0 - s),
}

UP = [0.0, 1.0, 0.0]


class Pose:
    def __init__(self, position, rotation, yfov):
        self.position = list(position)
        self.rotation = list(rotation)
        self.yfov = yfov

    def copy(self):
        return Pose(self.position, self.rotation, self.yfov)

    def axis(self, local):
        return xform.quat_rotate(self.rotation, local)


def _add(a, b, scale=1.0):
    return [a[i] + scale * b[i] for i in range(3)]


def _turned(pose, local_axis, angle):
    result = pose.copy()
    result.rotation = xform.quat_normalize(xform.quat_mul(pose.rotation, xform.quat_from_axis_angle(local_axis, angle)))
    return result


def _straight(offset):
    return lambda start, s: Pose(_add(start.position, offset, s), start.rotation, start.yfov)


def _segment_function(start, seg):
    """(function s -> Pose, exact) for one segment, where `exact` says two end keys
    reproduce it under LINEAR interpolation."""
    kind = seg['kind']
    if kind == 'hold':
        return (lambda start, s: start.copy()), True
    if kind == 'dolly':
        return _straight([x * seg['distance'] for x in start.axis([0.0, 0.0, -1.0])]), True
    if kind == 'truck':
        return _straight([x * seg['distance'] for x in start.axis([1.0, 0.0, 0.0])]), True
    if kind == 'pedestal':
        return _straight([x * seg['distance'] for x in UP]), True
    if kind == 'push_in':
        target = seg['target']
        goal = _add(target, _add(start.position, target, -1.0), seg['fraction'])
        return _straight(_add(goal, start.position, -1.0)), True
    if kind in ('pan', 'whip_pan', 'tilt'):
        angle = math.radians(seg['degrees'])
        axis = [1.0, 0.0, 0.0] if kind == 'tilt' else [0.0, 1.0, 0.0]
        return (lambda start, s: _turned(start, axis, angle * s)), abs(angle) <= math.pi / 2.0
    if kind == 'orbit':
        centre = seg['center']
        angle = math.radians(seg['degrees'])
        axis = seg.get('axis', UP)

        def orbit(start, s):
            q = xform.quat_from_axis_angle(axis, angle * s)
            result = start.copy()
            result.position = _add(centre, xform.quat_rotate(q, _add(start.position, centre, -1.0)))
            result.rotation = xform.quat_normalize(xform.quat_mul(q, start.rotation))
            return result

        return orbit, False
    if kind == 'dolly_zoom':
        # The subject, `subject_distance` ahead, keeps its size as the camera moves.
        distance = seg['distance']
        subject = seg['subject_distance']
        forward = start.axis([0.0, 0.0, -1.0])
        assert subject - distance > 0.0, 'dolly_zoom would pass the subject'

        def dolly_zoom(start, s):
            result = start.copy()
            result.position = _add(start.position, forward, distance * s)
            result.yfov = 2.0 * math.atan(math.tan(start.yfov / 2.0) * subject / (subject - distance * s))
            return result

        return dolly_zoom, False
    if kind == 'handheld':
        return _handheld(seg), False
    raise ValueError(f'unknown camera move {kind!r}')


def _handheld(seg):
    """Band-limited noise: a few sinusoids per axis with seeded phases, frequencies
    below `frequency_hz`. Position in metres along the camera's axes, rotation in
    degrees about them."""
    rng = random.Random(seg.get('seed', 0))
    top = seg.get('frequency_hz', 3.0)
    waves = [[(rng.uniform(0.3 * top, top), rng.uniform(0.0, 2.0 * math.pi)) for _ in range(4)] for _ in range(6)]
    position_amp = seg.get('position', 0.0)
    rotation_amp = math.radians(seg.get('rotation_degrees', 0.0))
    duration = seg['duration']

    def noise(axis, seconds):
        return sum(math.sin(2.0 * math.pi * f * seconds + p) for f, p in waves[axis]) / 2.0

    def handheld(start, s):
        seconds = s * duration
        local = [position_amp * noise(i, seconds) for i in range(3)]
        result = start.copy()
        result.position = _add(start.position, start.axis(local))
        angles = [rotation_amp * noise(3 + i, seconds) for i in range(3)]
        for axis_vector, angle in zip(([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), angles):
            result = _turned(result, axis_vector, angle)
        return result

    return handheld


def _segment_poses(start, seg, key_rate):
    """[(seconds into the segment, Pose)], the last one the segment's end."""
    function, exact = _segment_function(start, seg)
    duration = seg['duration']
    ease = EASES[seg.get('ease', 'in_out' if seg['kind'] == 'whip_pan' else 'linear')]
    if exact and seg.get('ease', 'linear') == 'linear' and seg['kind'] != 'whip_pan':
        count = 1
    else:
        count = max(1, math.ceil(duration * key_rate))
    if seg['kind'] == 'hold':
        count = 1

    return [(duration * i / count, function(start, ease(i / count))) for i in range(count + 1)]


def _channels_for(ctx, camera_node, samples, interpolation):
    """Channels for translation, rotation and yfov from [(time, Pose)], skipping any
    that never leaves the camera's rest value."""
    node = ctx.model['nodes'][camera_node]
    seconds = [shots.float32(t) for t, _ in samples]
    poses = [p for _, p in samples]
    channels = []

    def vary(rest, values):
        return any(max(abs(a - b) for a, b in zip(rest, v)) > 1e-9 for v in values)

    translations = [p.position for p in poses]
    rest_t = node.get('translation', [0.0, 0.0, 0.0])
    if vary(rest_t, translations):
        channels.append(shots.Channel(shots.Target(list(rest_t), node=camera_node, path='translation'),
                                      interpolation, list(seconds), translations))

    rotations = shots._continuous([p.rotation for p in poses])
    rest_r = node.get('rotation', [0.0, 0.0, 0.0, 1.0])
    if vary(rest_r, rotations) and vary([-x for x in rest_r], rotations):
        channels.append(shots.Channel(shots.Target(list(rest_r), node=camera_node, path='rotation'),
                                      interpolation, list(seconds), rotations))

    yfovs = [[p.yfov] for p in poses]
    if poses[0].yfov is not None and vary([poses[0].yfov], yfovs):
        camera = node['camera']
        pointer = f'/cameras/{camera}/perspective/yfov'
        ctx.doc.use_extension('KHR_animation_pointer')
        channels.append(shots.Channel(shots.Target([poses[0].yfov], pointer=pointer), interpolation, list(seconds), yfovs))
    return channels


def _rest_pose(ctx, camera_node):
    ops.ensure_trs(ctx, camera_node)
    node = ctx.model['nodes'][camera_node]
    yfov = None
    if 'camera' in node:
        yfov = ctx.model['cameras'][node['camera']]['perspective']['yfov']
    return Pose(node.get('translation', [0.0, 0.0, 0.0]), node.get('rotation', [0.0, 0.0, 0.0, 1.0]), yfov)


def build_camera(ctx, spec):
    node = ops.resolve_one(ctx, spec['node'])
    pose = _rest_pose(ctx, node)
    clock = float(spec.get('start', 0.0))

    if 'cut' in spec:
        return _build_cut(ctx, node, pose, spec['cut'])

    key_rate = spec.get('key_rate', 30)
    samples = [(clock, pose.copy())]
    if clock > 0.0:
        samples.insert(0, (0.0, pose.copy()))

    for seg in spec['segments']:
        for seconds, sampled in _segment_poses(pose, seg, key_rate)[1:]:
            samples.append((clock + seconds, sampled))
        clock += seg['duration']
        pose = samples[-1][1]

    return _channels_for(ctx, node, samples, 'LINEAR')


def _look_at(eye, target):
    """The rotation that points a camera at `eye` down -Z at `target`, +Y up."""
    back = [eye[i] - target[i] for i in range(3)]
    norm = math.sqrt(sum(x * x for x in back))
    z = [x / norm for x in back]
    x = [UP[1] * z[2] - UP[2] * z[1], UP[2] * z[0] - UP[0] * z[2], UP[0] * z[1] - UP[1] * z[0]]
    norm = math.sqrt(sum(c * c for c in x))
    assert norm > 1e-6, 'look_at along the vertical'
    x = [c / norm for c in x]
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    return xform.quat_from_matrix3([[x[i], y[i], z[i]] for i in range(3)])


def _build_cut(ctx, node, rest, cuts):
    """Each cut {"at": T, "pose": {dolly, truck, pedestal, pan, tilt}} jumps to the
    stock pose moved by those offsets (metres along the camera's axes, degrees), or
    with {"at": T, "eye": P, "target": Q} to a camera at P looking at Q (both in the
    camera's parent space)."""
    samples = []
    for cut in cuts:
        if 'eye' in cut:
            samples.append((float(cut['at']), Pose(cut['eye'], _look_at(cut['eye'], cut['target']), rest.yfov)))
            continue
        offsets = cut.get('pose', {})
        pose = rest.copy()
        pose.position = _add(pose.position, rest.axis([0.0, 0.0, -1.0]), offsets.get('dolly', 0.0))
        pose.position = _add(pose.position, rest.axis([1.0, 0.0, 0.0]), offsets.get('truck', 0.0))
        pose.position = _add(pose.position, UP, offsets.get('pedestal', 0.0))
        pose = _turned(pose, [0.0, 1.0, 0.0], math.radians(offsets.get('pan', 0.0)))
        pose = _turned(pose, [1.0, 0.0, 0.0], math.radians(offsets.get('tilt', 0.0)))
        samples.append((float(cut['at']), pose))

    if samples[0][0] > 0.0:
        samples.insert(0, (0.0, rest.copy()))
    return _channels_for(ctx, node, samples, 'STEP')
