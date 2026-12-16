#!/usr/bin/env python3
# Stdlib only.
#
# Independent reference implementation of the glTF 2.0 animation sampler
# evaluation rules -- STEP, LINEAR (lerp / slerp-shortest-path), CUBICSPLINE
# (tangent-scaled Hermite, renormalized for rotations), and clamping outside
# a sampler's keyframe range. Written from the spec, not from Bourbon's C++
# evaluator (examples/sg/AnimationClip.cpp), so the two can be compared as an
# oracle pair. generate_fixtures.py drives this module to produce the fixture
# files tests/GltfAnimation/animation-eval-test.cpp checks against.
#
# Reused by the series' An8 shot-authoring tool for the same evaluation.
#
# Vendored unchanged from bourbon3 tools/gltf-anim-oracle/reference.py at commit
# 23ed735a5; the bourbon-side copy is the one the viewer's --anim-dump-at is
# checked against.

import base64
import json
import math
import os
import re
import struct

COMPONENT_FORMATS = {
    5120: ('b', 1),  # BYTE
    5121: ('B', 1),  # UNSIGNED_BYTE
    5122: ('h', 2),  # SHORT
    5123: ('H', 2),  # UNSIGNED_SHORT
    5125: ('I', 4),  # UNSIGNED_INT
    5126: ('f', 4),  # FLOAT
}

TYPE_COMPONENTS = {
    'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16,
}


def load_model(gltf_path):
    with open(gltf_path) as f:
        model = json.load(f)

    base_dir = os.path.dirname(gltf_path)
    buffers = []
    for buffer in model.get('buffers', []):
        uri = buffer['uri']
        if uri.startswith('data:'):
            _, encoded = uri.split(',', 1)
            buffers.append(base64.b64decode(encoded))
        else:
            with open(os.path.join(base_dir, uri), 'rb') as f:
                buffers.append(f.read())

    model['_buffers'] = buffers
    return model


def accessor_byte_stride(model, accessor):
    view = model['bufferViews'][accessor['bufferView']]
    _, component_size = COMPONENT_FORMATS[accessor['componentType']]
    num_components = TYPE_COMPONENTS[accessor['type']]
    explicit = view.get('byteStride', 0)
    return explicit if explicit else component_size * num_components


def read_raw_components(model, accessor_index):
    accessor = model['accessors'][accessor_index]
    if accessor.get('sparse', {}).get('count', 0) > 0:
        raise NotImplementedError('sparse accessors are not supported by this reference evaluator')

    view = model['bufferViews'][accessor['bufferView']]
    buffer = model['_buffers'][view['buffer']]
    base = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
    stride = accessor_byte_stride(model, accessor)
    fmt, _ = COMPONENT_FORMATS[accessor['componentType']]
    num_components = TYPE_COMPONENTS[accessor['type']]

    result = []
    for i in range(accessor['count']):
        offset = base + i * stride
        result.append(struct.unpack_from('<' + fmt * num_components, buffer, offset))

    return result, accessor['componentType']


def normalize_component(value, component_type):
    if component_type == 5120:  # BYTE
        return max(value / 127.0, -1.0)
    if component_type == 5121:  # UNSIGNED_BYTE
        return value / 255.0
    if component_type == 5122:  # SHORT
        return max(value / 32767.0, -1.0)
    if component_type == 5123:  # UNSIGNED_SHORT
        return value / 65535.0
    return float(value)


def decode_float_accessor(model, accessor_index):
    raw, component_type = read_raw_components(model, accessor_index)
    assert component_type == 5126, 'keyframe times must be FLOAT'
    return [c[0] for c in raw]


def decode_keyframe_accessor(model, accessor_index):
    raw, component_type = read_raw_components(model, accessor_index)
    if component_type == 5126:
        return [list(c) for c in raw]
    return [[normalize_component(x, component_type) for x in c] for c in raw]


def decode_boolean_accessor(model, accessor_index):
    """A KHR_animation_pointer boolean output: unnormalized SCALAR UNSIGNED_BYTE,
    true for any non-zero byte. None for an accessor of another type."""
    accessor = model['accessors'][accessor_index]
    if accessor['type'] != 'SCALAR' or accessor['componentType'] != 5121 or accessor.get('normalized', False):
        return None
    raw, _ = read_raw_components(model, accessor_index)
    return [[1.0 if c[0] != 0 else 0.0] for c in raw]


def locate_segment(times, t):
    if t <= times[0]:
        return 0, 0, 0.0
    if t >= times[-1]:
        last = len(times) - 1
        return last, last, 0.0

    for i in range(1, len(times)):
        if t < times[i]:
            k0, k1 = i - 1, i
            return k0, k1, (t - times[k0]) / (times[k1] - times[k0])

    last = len(times) - 1  # unreachable given the checks above
    return last, last, 0.0


def lerp_vec(a, b, u):
    return [a[i] + u * (b[i] - a[i]) for i in range(len(a))]


def scale_vec(v, s):
    return [x * s for x in v]


def quat_dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def quat_normalize(a):
    n = math.sqrt(quat_dot(a, a))
    return [x / n for x in a]


def align_shortest_path(q0, q1):
    return [-x for x in q1] if quat_dot(q0, q1) < 0.0 else q1


def slerp(q0, q1, u):
    # The standard quaternion slerp formula (Shoemake 1985): weight each
    # endpoint by sin((1-u)*theta)/sin(theta) and sin(u*theta)/sin(theta),
    # theta the angle between them, falling back to a plain lerp as theta ->
    # 0 where that ratio is ill-conditioned.
    q1 = align_shortest_path(q0, q1)
    dot = max(-1.0, min(1.0, quat_dot(q0, q1)))

    if dot > 1.0 - 1e-7:
        return quat_normalize(lerp_vec(q0, q1, u))

    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    scale0 = math.sin((1.0 - u) * theta) / sin_theta
    scale1 = math.sin(u * theta) / sin_theta
    return [scale0 * q0[i] + scale1 * q1[i] for i in range(4)]


def hermite(v0, m0, v1, m1, u):
    u2 = u * u
    u3 = u2 * u
    h00 = 2 * u3 - 3 * u2 + 1
    h10 = u3 - 2 * u2 + u
    h01 = -2 * u3 + 3 * u2
    h11 = u3 - u2
    return [h00 * v0[i] + h10 * m0[i] + h01 * v1[i] + h11 * m1[i] for i in range(len(v0))]


def evaluate_sampler(times, values, interpolation, is_rotation, t):
    k0, k1, u = locate_segment(times, t)

    if interpolation == 'STEP':
        return list(values[k0])

    if interpolation == 'LINEAR':
        if is_rotation:
            # The spec requires the interpolated quaternion to be normalized;
            # slerp's weighted sum isn't exactly unit length unless both
            # keyframes already are, and authored keyframes aren't always.
            return quat_normalize(slerp(values[k0], values[k1], u))
        return lerp_vec(values[k0], values[k1], u)

    if interpolation == 'CUBICSPLINE':
        dt = times[k1] - times[k0]
        in0, v0, out0 = values[3 * k0], values[3 * k0 + 1], values[3 * k0 + 2]
        in1, v1, out1 = values[3 * k1], values[3 * k1 + 1], values[3 * k1 + 2]

        if is_rotation:
            sign = -1.0 if quat_dot(v0, v1) < 0.0 else 1.0
            v1 = [sign * x for x in v1]
            in1 = [sign * x for x in in1]
            return quat_normalize(hermite(v0, scale_vec(out0, dt), v1, scale_vec(in1, dt), u))

        return hermite(v0, scale_vec(out0, dt), v1, scale_vec(in1, dt), u)

    raise ValueError(f'unknown interpolation "{interpolation}"')


def evaluate(gltf_path, animation_index, target_node, path, t):
    """value = f(channel, t) for the channel in animation `animation_index` that
    targets (`target_node`, `path`). `path` is "translation", "rotation", or
    "scale". Returns the raw glTF component order (x, y, z[, w])."""
    model = load_model(gltf_path)
    animation = model['animations'][animation_index]
    channel = next(
        c for c in animation['channels']
        if c['target'].get('node') == target_node and c['target']['path'] == path)
    sampler = animation['samplers'][channel['sampler']]

    times = decode_float_accessor(model, sampler['input'])
    values = decode_keyframe_accessor(model, sampler['output'])
    interpolation = sampler.get('interpolation', 'LINEAR')

    return evaluate_sampler(times, values, interpolation, path == 'rotation', t)


# ---- Sequences and hierarchy (An2) ------------------------------------------
#
# The playback semantics the viewer implements: the chosen animations play one
# after the other on a clock that runs from 0 to the sum of their durations (an
# animation's duration being its first key to its last). A property some chosen
# animation drives but the active one doesn't takes its node's rest value. The
# sequence either wraps (loop) or holds the last animation's final pose, and at a
# boundary the later animation is the active one, except that the last owns the
# end. An animation with no duration occupies no time.

def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def trs_matrix(translation, rotation, scale):
    x, y, z, w = rotation
    rot = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ]
    m = [[0.0] * 4 for _ in range(4)]
    for i in range(3):
        for j in range(3):
            m[i][j] = rot[i][j] * scale[j]
        m[i][3] = translation[i]
    m[3][3] = 1.0
    return m


def node_rest(node):
    return (node.get('translation', [0.0, 0.0, 0.0]),
            node.get('rotation', [0.0, 0.0, 0.0, 1.0]),
            node.get('scale', [1.0, 1.0, 1.0]))


def parent_of(model, node_index):
    for i, node in enumerate(model['nodes']):
        if node_index in node.get('children', []):
            return i
    return None


def parse_json_pointer(pointer):
    """RFC 6901 reference tokens of `pointer`, or None if it is not a pointer to a
    member (no leading '/', or a '~' not followed by 0 or 1)."""
    if not pointer.startswith('/'):
        return None
    tokens = pointer[1:].split('/')
    if any(re.search(r'~(?![01])', token) for token in tokens):
        return None
    return [token.replace('~1', '/').replace('~0', '~') for token in tokens]


def pointer_target(tokens):
    """('node', i, property), ('camera', i, property), ('light', i, property),
    ('material', i, property), ('texture', i, (texture, property)) or
    ('visibility', i, 'visible') for a pointer
    this loader plays, else None. A light's spot cone angles are
    'spot/innerConeAngle' and 'spot/outerConeAngle'; a material's emission is
    'emissiveFactor' and 'emissiveStrength', its other factors are named by their
    path below the material (MATERIAL_FACTORS), and a texture transform by the
    texture's path below the material (TEXTURE_SLOTS) and 'offset', 'rotation' or
    'scale'."""
    if tokens is None or not all(t.isascii() for t in tokens):
        return None
    if len(tokens) == 3 and tokens[0] == 'nodes' and tokens[1].isdigit() and tokens[2] in ('translation', 'rotation', 'scale'):
        return ('node', int(tokens[1]), tokens[2])
    if len(tokens) == 5 and tokens[0] == 'nodes' and tokens[1].isdigit() \
            and tokens[2:] == ['extensions', 'KHR_node_visibility', 'visible']:
        return ('visibility', int(tokens[1]), 'visible')
    if len(tokens) == 4 and tokens[:1] == ['cameras'] and tokens[1].isdigit() and tokens[2] == 'perspective' \
            and tokens[3] in ('yfov', 'znear', 'zfar'):
        return ('camera', int(tokens[1]), tokens[3])
    if tokens[:3] == ['extensions', 'KHR_lights_punctual', 'lights'] and len(tokens) in (5, 6) and tokens[3].isdigit():
        prop = '/'.join(tokens[4:])
        if prop in ('color', 'intensity', 'range', 'spot/innerConeAngle', 'spot/outerConeAngle'):
            return ('light', int(tokens[3]), prop)
    if len(tokens) == 3 and tokens[0] == 'materials' and tokens[1].isdigit() and tokens[2] == 'emissiveFactor':
        return ('material', int(tokens[1]), 'emissiveFactor')
    if len(tokens) == 5 and tokens[0] == 'materials' and tokens[1].isdigit() \
            and tokens[2:] == ['extensions', 'KHR_materials_emissive_strength', 'emissiveStrength']:
        return ('material', int(tokens[1]), 'emissiveStrength')
    if len(tokens) >= 3 and tokens[0] == 'materials' and tokens[1].isdigit():
        below = '/'.join(tokens[2:])
        if below in MATERIAL_FACTORS:
            return ('material', int(tokens[1]), below)
        if tokens[-3:-1] == ['extensions', 'KHR_texture_transform'] and tokens[-1] in ('offset', 'rotation', 'scale'):
            texture = '/'.join(tokens[2:-3])
            if texture in TEXTURE_SLOTS:
                return ('texture', int(tokens[1]), (texture, tokens[-1]))
    return None


# A material's factors other than its emission, with glTF's defaults, in the order
# Sequence.material() returns them.
MATERIAL_FACTORS = {
    'pbrMetallicRoughness/baseColorFactor': [1.0, 1.0, 1.0, 1.0],
    'pbrMetallicRoughness/metallicFactor': [1.0],
    'pbrMetallicRoughness/roughnessFactor': [1.0],
    'alphaCutoff': [0.5],
    'extensions/KHR_materials_transmission/transmissionFactor': [0.0],
    'extensions/KHR_materials_ior/ior': [1.5],
    'extensions/KHR_materials_clearcoat/clearcoatFactor': [0.0],
    'extensions/KHR_materials_clearcoat/clearcoatRoughnessFactor': [0.0],
    'extensions/KHR_materials_sheen/sheenColorFactor': [0.0, 0.0, 0.0],
    'extensions/KHR_materials_sheen/sheenRoughnessFactor': [0.0],
    'extensions/KHR_materials_specular/specularFactor': [1.0],
    'extensions/KHR_materials_specular/specularColorFactor': [1.0, 1.0, 1.0],
}

# The textures whose transform the loader plays, in the order of the loader's
# TextureSlot.
TEXTURE_SLOTS = [
    'pbrMetallicRoughness/baseColorTexture',
    'pbrMetallicRoughness/metallicRoughnessTexture',
    'normalTexture',
    'emissiveTexture',
    'extensions/KHR_materials_transmission/transmissionTexture',
    'extensions/KHR_materials_sheen/sheenColorTexture',
    'extensions/KHR_materials_clearcoat/clearcoatTexture',
    'extensions/KHR_materials_clearcoat/clearcoatRoughnessTexture',
    'extensions/KHR_materials_specular/specularColorTexture',
]


def json_at(value, path):
    """The member of `value` at the '/'-separated `path`, or None."""
    for key in path.split('/'):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def channel_target(channel):
    """(target, spelled_by_pointer) for a channel of a model this loader plays, or
    None for one it skips."""
    target = channel['target']
    if target['path'] == 'pointer':
        if 'node' in target:
            return None
        pointer = target.get('extensions', {}).get('KHR_animation_pointer', {}).get('pointer')
        resolved = pointer_target(parse_json_pointer(pointer)) if isinstance(pointer, str) else None
        return (resolved, True) if resolved else None
    if target['path'] in ('translation', 'rotation', 'scale') and 'node' in target:
        return (('node', target['node'], target['path']), False)
    return None


class Sequence:
    def __init__(self, model, clip_indices, loop):
        self.model = model
        self.clip_indices = clip_indices
        self.loop = loop
        self.channels = []  # per clip: {(kind, index, property): (times, values, interpolation)}
        self.spans = []     # per clip: (start, end, offset)

        offset = 0.0
        for clip_index in clip_indices:
            animation = model['animations'][clip_index]
            table = {}
            spelled = {}
            for channel in animation['channels']:
                resolved = channel_target(channel)
                if resolved is None:
                    continue
                key, by_pointer = resolved
                if key in table and spelled[key] == by_pointer:
                    continue  # the same spelling twice: the first stands
                sampler = animation['samplers'][channel['sampler']]
                interpolation = sampler.get('interpolation', 'LINEAR')
                if key[0] == 'visibility':
                    # A boolean plays only STEP, from unsigned bytes; anything else is skipped.
                    values = decode_boolean_accessor(model, sampler['output'])
                    if interpolation != 'STEP' or values is None:
                        continue
                else:
                    values = decode_keyframe_accessor(model, sampler['output'])
                table[key] = (decode_float_accessor(model, sampler['input']), values, interpolation)
                spelled[key] = by_pointer  # a core and a pointer channel: the later wins
            self.channels.append(table)

            firsts = [times[0] for times, _, _ in table.values()]
            lasts = [times[-1] for times, _, _ in table.values()]
            start, end = (min(firsts), max(lasts)) if table else (0.0, 0.0)
            self.spans.append((start, end, offset))
            offset += end - start

        self.duration = offset

    def active(self, t):
        if self.loop and self.duration > 0:
            t = t % self.duration
        else:
            t = max(0.0, min(t, self.duration))

        for i, (start, end, offset) in enumerate(self.spans):
            if end - start > 0 and t < offset + (end - start):
                return i, start + (t - offset)

        return len(self.spans) - 1, self.spans[-1][1]

    def pose(self, node_index, t):
        rest = node_rest(self.model['nodes'][node_index])
        clip, local = self.active(t)
        result = []
        for path_index, path in enumerate(('translation', 'rotation', 'scale')):
            value = rest[path_index]
            entry = self.channels[clip].get(('node', node_index, path))
            if entry:
                times, values, interpolation = entry
                value = evaluate_sampler(times, values, interpolation, path == 'rotation', local)
            result.append(value)
        return result

    def camera(self, camera_index, t):
        """(yfov, znear, zfar) of perspective camera `camera_index` at `t`."""
        perspective = self.model['cameras'][camera_index]['perspective']
        clip, local = self.active(t)
        result = []
        for name, rest in (('yfov', perspective['yfov']), ('znear', perspective['znear']),
                           ('zfar', perspective.get('zfar', 0.0))):
            value = rest
            entry = self.channels[clip].get(('camera', camera_index, name))
            if entry:
                times, values, interpolation = entry
                value = evaluate_sampler(times, values, interpolation, False, local)[0]
            result.append(value)
        return result

    def light(self, light_index, t):
        """(r, g, b, intensity, range, inner, outer) of punctual light `light_index` at
        `t`, in glTF units. A light that is not a spot has glTF's default cone angles."""
        light = self.model['extensions']['KHR_lights_punctual']['lights'][light_index]
        spot = light.get('spot', {})
        rests = (('color', light.get('color', [1.0, 1.0, 1.0])), ('intensity', [light.get('intensity', 1.0)]),
                 ('range', [light.get('range', 0.0)]), ('spot/innerConeAngle', [spot.get('innerConeAngle', 0.0)]),
                 ('spot/outerConeAngle', [spot.get('outerConeAngle', math.pi / 4)]))
        clip, local = self.active(t)
        result = []
        for name, rest in rests:
            value = rest
            entry = self.channels[clip].get(('light', light_index, name))
            if entry:
                times, values, interpolation = entry
                value = evaluate_sampler(times, values, interpolation, False, local)
            result += list(value)
        return result

    def emission(self, material_index, t):
        """(r, g, b, strength) of material `material_index`'s emission at `t`. The
        strength is 1 without KHR_materials_emissive_strength."""
        material = self.model['materials'][material_index]
        strength = material.get('extensions', {}).get('KHR_materials_emissive_strength', {}).get('emissiveStrength', 1.0)
        rests = (('emissiveFactor', material.get('emissiveFactor', [0.0, 0.0, 0.0])), ('emissiveStrength', [strength]))
        clip, local = self.active(t)
        result = []
        for name, rest in rests:
            value = rest
            entry = self.channels[clip].get(('material', material_index, name))
            if entry:
                times, values, interpolation = entry
                value = evaluate_sampler(times, values, interpolation, False, local)
            result += list(value)
        return result

    def evaluate_or(self, key, rest, t):
        clip, local = self.active(t)
        entry = self.channels[clip].get(key)
        if not entry:
            return list(rest)
        times, values, interpolation = entry
        return evaluate_sampler(times, values, interpolation, False, local)

    def material(self, material_index, t):
        """Material `material_index`'s factors other than its emission at `t`, in
        MATERIAL_FACTORS' order; a factor absent from the file takes glTF's default."""
        material = self.model['materials'][material_index]
        result = []
        for name, default in MATERIAL_FACTORS.items():
            rest = json_at(material, name)
            rest = default if rest is None else (rest if isinstance(rest, list) else [rest])
            result += self.evaluate_or(('material', material_index, name), rest, t)
        return result

    def texture_transform(self, material_index, texture, t):
        """(offset x, offset y, rotation, scale x, scale y) of the KHR_texture_transform
        of the texture at path `texture` below material `material_index`, at `t`."""
        info = json_at(self.model['materials'][material_index], texture)
        transform = json_at(info, 'extensions/KHR_texture_transform') or {}
        rests = (('offset', transform.get('offset', [0.0, 0.0])), ('rotation', [transform.get('rotation', 0.0)]),
                 ('scale', transform.get('scale', [1.0, 1.0])))
        result = []
        for name, rest in rests:
            result += self.evaluate_or(('texture', material_index, (texture, name)), rest, t)
        return result

    def visible(self, node_index, t):
        """Node `node_index`'s own KHR_node_visibility `visible` at `t`, before its
        ancestors'; true where the file leaves it out."""
        node = self.model['nodes'][node_index]
        rest = node.get('extensions', {}).get('KHR_node_visibility', {}).get('visible', True)
        return self.evaluate_or(('visibility', node_index, 'visible'), [1.0 if rest else 0.0], t)[0] != 0.0

    def world(self, node_index, t):
        node = self.model['nodes'][node_index]
        if 'matrix' in node:
            m = node['matrix']  # column-major
            local = [[m[c * 4 + r] for c in range(4)] for r in range(4)]
        else:
            local = trs_matrix(*self.pose(node_index, t))

        parent = parent_of(self.model, node_index)
        if parent is None:
            return local
        return mat_mul(self.world(parent, t), local)
