"""Channels: target resolution, key parsing, tangents, and writing a shot as a glTF
animation. Node T/R/S use core channels; everything else uses KHR_animation_pointer."""

import math
import struct

import ops
import reference
import xform

NODE_WIDTH = {'translation': 3, 'rotation': 4, 'scale': 3}
ACCESSOR_TYPE = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}

# Rests for properties a file may leave out, by their path below the owning object.
DEFAULTS = dict(reference.MATERIAL_FACTORS)
DEFAULTS.update({
    'emissiveFactor': [0.0, 0.0, 0.0],
    'extensions/KHR_materials_emissive_strength/emissiveStrength': [1.0],
})
LIGHT_DEFAULTS = {'color': [1.0, 1.0, 1.0], 'intensity': [1.0], 'range': [0.0],
                  'spot/innerConeAngle': [0.0], 'spot/outerConeAngle': [math.pi / 4.0]}


class Target:
    def __init__(self, rest, node=None, path=None, pointer=None):
        self.rest = rest
        self.node = node
        self.path = path
        self.pointer = pointer

    @property
    def key(self):
        return ('node', self.node, self.path) if self.pointer is None else ('pointer', self.pointer)

    @property
    def is_rotation(self):
        return self.pointer is None and self.path == 'rotation'

    @property
    def is_visibility(self):
        return self.pointer is not None and self.pointer.endswith('/KHR_node_visibility/visible')

    @property
    def width(self):
        return len(self.rest)


class Channel:
    """`values` holds one value per key; `tangents` is None or a (in, out) pair of
    per-key lists, and then the interpolation is CUBICSPLINE."""

    def __init__(self, target, interpolation, times, values, tangents=None):
        self.target = target
        self.interpolation = interpolation
        self.times = times
        self.values = values
        self.tangents = tangents


def float32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def _pointer_tokens(pointer):
    tokens = reference.parse_json_pointer(pointer)
    assert tokens, f'bad pointer {pointer!r}'
    return tokens


def _pointer_rest(model, pointer):
    tokens = _pointer_tokens(pointer)
    if tokens[0] == 'materials':
        below = '/'.join(tokens[2:])
        value = reference.json_at(model['materials'][int(tokens[1])], below)
        default = DEFAULTS.get(below)
    elif tokens[:3] == ['extensions', 'KHR_lights_punctual', 'lights']:
        below = '/'.join(tokens[4:])
        light = model['extensions']['KHR_lights_punctual']['lights'][int(tokens[3])]
        value = reference.json_at(light, below)
        default = LIGHT_DEFAULTS.get(below)
    elif tokens[0] == 'cameras':
        value = reference.json_at(model['cameras'][int(tokens[1])], '/'.join(tokens[2:]))
        default = {'perspective/znear': [0.01], 'perspective/zfar': [0.0]}.get('/'.join(tokens[2:]))
    else:
        raise ValueError(f'pointer {pointer!r} is not one this tool authors')

    if value is None:
        if default is None:
            raise KeyError(f'pointer {pointer!r} names no property and has no default')
        return list(default)
    return [float(x) for x in value] if isinstance(value, list) else [float(value)]


def _materialize(ctx, pointer, rest):
    """Writes the animated material property (and its extension) into the model when
    the file leaves it out, so the pointer resolves to something that exists."""
    tokens = _pointer_tokens(pointer)
    if tokens[0] != 'materials':
        return

    material = ctx.model['materials'][int(tokens[1])]
    below = tokens[2:]
    for i, token in enumerate(below[:-1]):
        material = material.setdefault(token, {})
        if token == 'extensions' and i + 1 < len(below) - 1:
            ctx.doc.use_extension(below[i + 1])

    if below[-1] not in material:
        material[below[-1]] = rest if len(rest) > 1 else rest[0]


def _light_index(ctx, light):
    lights = ctx.model['extensions']['KHR_lights_punctual']['lights']
    if isinstance(light, int):
        return light
    return ops.find_named({'lights': lights}, 'lights', light)


def resolve_targets(ctx, spec):
    model = ctx.model
    if 'node' in spec and spec['path'] == 'visible':
        targets = []
        for index in ops.resolve_nodes(ctx, spec['node']):
            visible = model['nodes'][index].get('extensions', {}).get('KHR_node_visibility', {}).get('visible', True)
            targets.append(Target([1.0 if visible else 0.0],
                                  pointer=f'/nodes/{index}/extensions/KHR_node_visibility/visible'))
        ctx.doc.use_extension('KHR_node_visibility')
        ctx.doc.use_extension('KHR_animation_pointer')
        return targets

    if 'node' in spec:
        path = spec['path']
        assert path in NODE_WIDTH, f"node path must be one of {sorted(NODE_WIDTH) + ['visible']}"
        targets = []
        for index in ops.resolve_nodes(ctx, spec['node']):
            ops.ensure_trs(ctx, index)
            rest = ctx.model['nodes'][index]
            default = {'translation': [0.0, 0.0, 0.0], 'rotation': [0.0, 0.0, 0.0, 1.0], 'scale': [1.0, 1.0, 1.0]}
            targets.append(Target(list(rest.get(path, default[path])), node=index, path=path))
        return targets

    if 'pointer' in spec:
        pointer = spec['pointer']
    elif 'material' in spec:
        pointer = f"/materials/{ops.find_named(model, 'materials', spec['material'])}/{spec['path']}"
    elif 'camera' in spec:
        pointer = f"/cameras/{ops.find_named(model, 'cameras', spec['camera'])}/{spec['path']}"
    elif 'light' in spec:
        pointer = f"/extensions/KHR_lights_punctual/lights/{_light_index(ctx, spec['light'])}/{spec['path']}"
    else:
        raise ValueError(f'target needs node, material, camera, light or pointer: {spec!r}')

    if reference.pointer_target(reference.parse_json_pointer(pointer)) is None:
        raise ValueError(f'pointer {pointer!r} is not one Bourbon plays')

    rest = _pointer_rest(model, pointer)
    _materialize(ctx, pointer, rest)
    ctx.doc.use_extension('KHR_animation_pointer')
    return [Target(rest, pointer=pointer)]


def parse_value(raw, target):
    if raw == 'rest':
        return list(target.rest)
    if isinstance(raw, dict):
        assert target.is_rotation, 'axis/degrees values are for rotations'
        return xform.quat_from_axis_angle(raw['axis'], math.radians(raw['degrees']))

    value = [float(x) for x in raw] if isinstance(raw, list) else [float(raw)]
    if len(value) != target.width:
        raise ValueError(f'{target.key}: value {raw!r} has {len(value)} components, expected {target.width}')
    return xform.quat_normalize(value) if target.is_rotation else value


def _apply_relative(target, value):
    if target.pointer is None and target.path == 'translation':
        return [target.rest[i] + value[i] for i in range(3)]
    if target.is_rotation:
        return xform.quat_mul(value, target.rest)
    raise ValueError('"relative" applies to node translation and rotation only')


def _continuous(quats):
    result = [quats[0]]
    for q in quats[1:]:
        dot = sum(a * b for a, b in zip(result[-1], q))
        result.append([-x for x in q] if dot < 0.0 else q)
    return result


def _hermite_tangents(times, values, mode):
    count = len(times)
    zero = [0.0] * len(values[0])
    if mode == 'zero' or count == 1:
        return [list(zero) for _ in values], [list(zero) for _ in values]

    slopes = []
    for i in range(count):
        if i == 0 or i == count - 1:
            slopes.append(list(zero))
            continue
        span = times[i + 1] - times[i - 1]
        slopes.append([(values[i + 1][c] - values[i - 1][c]) / span for c in range(len(zero))])
    return slopes, [list(s) for s in slopes]


def _sample(channel, t):
    values = channel.values
    if channel.interpolation == 'CUBICSPLINE':
        values = [v for i in range(len(channel.values))
                  for v in (channel.tangents[0][i], channel.values[i], channel.tangents[1][i])]
    return reference.evaluate_sampler(channel.times, values, channel.interpolation, channel.target.is_rotation, t)


def _roll_channels(ctx, spec, built):
    """Rotation channels that roll the selected nodes (wheels) without slipping as the
    `follow` node's translation channel in the same shot moves them: each step d
    turns them by |up x d| / radius about up x d, in the follow node's frame (its rest
    rotation is taken as fixed). Keys fall on the follow channel's keys and a
    `key_rate` grid, refined so no step exceeds 30 degrees; exact for a straight LINEAR
    path, sampled for a curved or cubic one."""
    roll = spec['roll']
    follow = ops.resolve_one(ctx, roll['follow'])
    found = [c for c in built if c.target.key == ('node', follow, 'translation')]
    if not found:
        raise ValueError(f"roll: no translation channel for {roll['follow']!r} earlier in the shot")
    path = found[0]
    radius = float(roll['radius'])
    up = roll.get('up', [0.0, 1.0, 0.0])
    to_local = xform.quat_conjugate(ctx.model['nodes'][follow].get('rotation', [0.0, 0.0, 0.0, 1.0]))

    start, end = path.times[0], path.times[-1]
    rate = roll.get('key_rate', 30)
    grid = [start + (end - start) * i / max(1, math.ceil((end - start) * rate))
            for i in range(max(1, math.ceil((end - start) * rate)) + 1)]
    times = sorted({float32(t) for t in grid + path.times})

    def step(a, b):
        d = xform.quat_rotate(to_local, [b[i] - a[i] for i in range(3)])
        axis = [up[1] * d[2] - up[2] * d[1], up[2] * d[0] - up[0] * d[2], up[0] * d[1] - up[1] * d[0]]
        return axis, math.sqrt(sum(x * x for x in axis)) / radius

    refined = [times[0]]
    for a, b in zip(times, times[1:]):
        _, angle = step(_sample(path, a), _sample(path, b))
        parts = max(1, math.ceil(angle / math.radians(30.0)))
        refined += [float32(a + (b - a) * j / parts) for j in range(1, parts)] + [b]

    channels = []
    for target in resolve_targets(ctx, spec['target']):
        assert target.is_rotation, 'roll drives node rotations'
        q = list(target.rest)
        values = [q]
        for a, b in zip(refined, refined[1:]):
            axis, angle = step(_sample(path, a), _sample(path, b))
            if angle > 0.0:
                q = xform.quat_normalize(xform.quat_mul(xform.quat_from_axis_angle(axis, angle), q))
            values.append(q)
        channels.append(Channel(target, 'LINEAR', list(refined), _continuous(values)))
    return channels


def channels_from_spec(ctx, spec, built=()):
    """One Channel per target the spec resolves to (a node selector may match many).
    `built` holds the shot's channels so far, which a `roll` spec follows."""
    if 'roll' in spec:
        return _roll_channels(ctx, spec, built)

    keys = spec['keys']
    ease = spec.get('ease')
    interpolation = {'in_out': 'CUBICSPLINE', 'smooth': 'CUBICSPLINE'}.get(ease, spec.get('interpolation', 'LINEAR'))
    tangent_mode = {'in_out': 'zero', 'smooth': 'catmull'}.get(ease, spec.get('tangents', 'zero'))
    assert interpolation in ('STEP', 'LINEAR', 'CUBICSPLINE'), interpolation
    explicit = interpolation == 'CUBICSPLINE' and any(len(k) == 4 for k in keys)

    channels = []
    for target in resolve_targets(ctx, spec['target']):
        assert not target.is_visibility or interpolation == 'STEP', 'visibility channels are STEP'
        times = [float32(float(k[0])) for k in keys]
        values = [parse_value(k[1], target) for k in keys]
        if spec.get('relative'):
            values = [_apply_relative(target, v) for v in values]
        if target.is_rotation:
            values = _continuous(values)

        tangents = None
        if explicit:
            tangents = ([[float(x) for x in k[2]] for k in keys], [[float(x) for x in k[3]] for k in keys])
        elif interpolation == 'CUBICSPLINE':
            tangents = _hermite_tangents(times, values, tangent_mode)

        channels.append(Channel(target, interpolation, times, values, tangents))
    return channels


def validate(channels):
    seen = set()
    for channel in channels:
        key = channel.target.key
        if key in seen:
            raise ValueError(f'two channels in one shot target {key}')
        seen.add(key)

        times = channel.times
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError(f'{key}: key times must strictly increase: {times}')
        if channel.interpolation == 'CUBICSPLINE' and len(times) < 2:
            raise ValueError(f'{key}: CUBICSPLINE needs two keys')


def pad_to_duration(channel, duration):
    """Adds hold keys so the channel spans [0, duration]; a shot plays from its first
    key to its last, so every shot must reach the same ends."""
    zero = [0.0] * channel.target.width
    cubic = channel.interpolation == 'CUBICSPLINE'
    if channel.times[-1] < duration:
        channel.times.append(float32(duration))
        channel.values.append(list(channel.values[-1]))
        if cubic:
            channel.tangents[1][-1] = list(zero)  # the last key's out tangent was unused
            channel.tangents[0].append(list(zero))
            channel.tangents[1].append(list(zero))
    if channel.times[0] > 0.0:
        channel.times.insert(0, 0.0)
        channel.values.insert(0, list(channel.values[0]))
        if cubic:
            channel.tangents[0][0] = list(zero)  # the first key's in tangent was unused
            channel.tangents[0].insert(0, list(zero))
            channel.tangents[1].insert(0, list(zero))
    assert channel.times[-1] <= duration + 1e-6, f'{channel.target.key} runs past the shot duration {duration}'


def build_animation(ctx, abin, name, channels, duration, accessor_cache):
    validate(channels)
    samplers = []
    out_channels = []
    for channel in channels:
        if duration is not None:
            pad_to_duration(channel, duration)

        key = tuple(channel.times)
        if key not in accessor_cache:
            accessor_cache[key] = abin.add_floats(channel.times, 'SCALAR', len(channel.times), with_bounds=True)

        if channel.target.is_visibility:
            output = abin.add_bytes([1 if value[0] else 0 for value in channel.values])
        elif channel.interpolation == 'CUBICSPLINE':
            flat = []
            for i, value in enumerate(channel.values):
                flat += channel.tangents[0][i] + value + channel.tangents[1][i]
            output = abin.add_floats(flat, ACCESSOR_TYPE[channel.target.width], 3 * len(channel.values))
        else:
            flat = [x for value in channel.values for x in value]
            output = abin.add_floats(flat, ACCESSOR_TYPE[channel.target.width], len(channel.values))
        samplers.append({'input': accessor_cache[key], 'output': output, 'interpolation': channel.interpolation})

        target = channel.target
        if target.pointer is None:
            target_json = {'node': target.node, 'path': target.path}
        else:
            target_json = {'path': 'pointer', 'extensions': {'KHR_animation_pointer': {'pointer': target.pointer}}}
        out_channels.append({'sampler': len(samplers) - 1, 'target': target_json})

    return {'name': name, 'samplers': samplers, 'channels': out_channels}
