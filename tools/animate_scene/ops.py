"""Recipe operations that edit the glTF model before shots are authored: select,
pivot, unshare and add_light. Each takes the build Context and the op's dict."""

import colorsys
import copy
import fnmatch
import math
import random

import xform


class Context:
    def __init__(self, doc):
        self.doc = doc
        self.aliases = {}  # recipe alias -> node indices

    @property
    def model(self):
        return self.doc.model


def resolve_nodes(ctx, spec):
    """Node indices for `spec`: an alias, a node-name glob, or {"mesh": glob} /
    {"material": glob} for the nodes whose mesh (or any primitive's material) has a
    matching name. A spec that matches nothing is an error."""
    nodes = ctx.model['nodes']
    if isinstance(spec, list):
        found = [i for item in spec for i in resolve_nodes(ctx, item)]
    elif isinstance(spec, dict):
        found = _select_by_property(ctx, spec)
    elif spec in ctx.aliases:
        found = list(ctx.aliases[spec])
    else:
        found = [i for i, n in enumerate(nodes) if fnmatch.fnmatchcase(n.get('name', ''), spec)]

    if not found:
        raise KeyError(f'no node matches {spec!r}')
    return sorted(set(found))


def _select_by_property(ctx, spec):
    model = ctx.model
    if 'mesh' in spec:
        meshes = {i for i, m in enumerate(model.get('meshes', []))
                  if fnmatch.fnmatchcase(m.get('name', ''), spec['mesh'])}
        return [i for i, n in enumerate(model['nodes']) if n.get('mesh') in meshes]

    assert 'material' in spec, 'a node selector needs "mesh" or "material"'
    materials = {i for i, m in enumerate(model.get('materials', []))
                 if fnmatch.fnmatchcase(m.get('name', ''), spec['material'])}
    meshes = {i for i, m in enumerate(model.get('meshes', []))
              if any(p.get('material') in materials for p in m['primitives'])}
    return [i for i, n in enumerate(model['nodes']) if n.get('mesh') in meshes]


def resolve_one(ctx, spec):
    found = resolve_nodes(ctx, spec)
    if len(found) != 1:
        raise KeyError(f'{spec!r} matches {len(found)} nodes, expected one')
    return found[0]


def find_named(model, key, name):
    found = [i for i, item in enumerate(model.get(key, [])) if item.get('name') == name]
    if len(found) != 1:
        raise KeyError(f'{key} name {name!r} matches {len(found)} entries')
    return found[0]


def ensure_trs(ctx, node_index):
    """Replaces a node's `matrix` with the equivalent TRS, since a node animated by a
    channel must not carry one."""
    node = ctx.model['nodes'][node_index]
    if 'matrix' not in node:
        return

    translation, rotation, scale = xform.decompose(xform.from_gltf(node['matrix']))
    del node['matrix']
    if any(translation):
        node['translation'] = translation
    if rotation != [0.0, 0.0, 0.0, 1.0]:
        node['rotation'] = rotation
    if scale != [1.0, 1.0, 1.0]:
        node['scale'] = scale


def local_matrix(node):
    if 'matrix' in node:
        return xform.from_gltf(node['matrix'])

    return xform.compose(node.get('translation', [0.0, 0.0, 0.0]), node.get('rotation', [0.0, 0.0, 0.0, 1.0]),
                         node.get('scale', [1.0, 1.0, 1.0]))


def mesh_bounds_in_parent(ctx, node_index):
    """The axis-aligned bounds, in the node's parent space, of the node's own mesh."""
    model = ctx.model
    node = model['nodes'][node_index]
    assert 'mesh' in node, 'bbox anchors need a node with a mesh'
    lows, highs = [], []
    for primitive in model['meshes'][node['mesh']]['primitives']:
        accessor = model['accessors'][primitive['attributes']['POSITION']]
        lows.append(accessor['min'])
        highs.append(accessor['max'])

    low = [min(v[i] for v in lows) for i in range(3)]
    high = [max(v[i] for v in highs) for i in range(3)]
    matrix = local_matrix(node)
    corners = [xform.transform_point(matrix, [(high if (c >> i) & 1 else low)[i] for i in range(3)])
               for c in range(8)]
    return [min(p[i] for p in corners) for i in range(3)], [max(p[i] for p in corners) for i in range(3)]


def resolve_point(ctx, spec):
    """A point in parent space: [x, y, z], or {"bbox": node, "anchor": [ax, ay, az]}
    with each anchor in -1 (min), 0 (centre) or 1 (max) of that node's own mesh."""
    if isinstance(spec, list):
        return [float(x) for x in spec]

    low, high = mesh_bounds_in_parent(ctx, resolve_one(ctx, spec['bbox']))
    return [(low[i] + high[i]) / 2.0 + spec['anchor'][i] * (high[i] - low[i]) / 2.0 for i in range(3)]


def op_select(ctx, op):
    """Aliases the nodes `nodes` selects, less any `except` selects."""
    found = resolve_nodes(ctx, op['nodes'])
    if 'except' in op:
        excluded = set(resolve_nodes(ctx, op['except']))
        found = [i for i in found if i not in excluded]
    ctx.aliases[op['as']] = found


def op_pivot(ctx, op):
    """Inserts one parent at `at` for the nodes `node` selects, which must share a
    parent, so rotating or scaling the new node turns them about that point. At rest
    their world matrices are unchanged. The point is rounded to a multiple of 2^-10,
    so the pivot's and targets' translations are exact in float32 and a viewer
    composes the stock world matrices bit for bit."""
    model = ctx.model
    nodes = model['nodes']
    targets = resolve_nodes(ctx, op['node'])
    at = [round(x * 1024.0) / 1024.0 for x in resolve_point(ctx, op['at'])]
    parent = ctx.doc.parent_of(targets[0])
    assert all(ctx.doc.parent_of(t) == parent for t in targets), f"pivot {op['node']!r}: the nodes have different parents"

    pivot_index = len(nodes)
    default_name = nodes[targets[0]].get('name', 'node') + '_pivot'
    nodes.append({'name': op.get('name', default_name), 'translation': at, 'children': list(targets)})

    if parent is None:
        for scene in model.get('scenes', []):
            kept = [i for i in scene.get('nodes', []) if i not in targets]
            if len(kept) != len(scene.get('nodes', [])):
                scene['nodes'] = kept + [pivot_index]
    else:
        children = nodes[parent]['children']
        first = min(children.index(t) for t in targets)
        children[:] = [c for c in children if c not in targets]
        children.insert(first, pivot_index)

    for target in targets:
        node = nodes[target]
        if 'matrix' in node:
            for i in range(3):
                node['matrix'][12 + i] -= at[i]
        else:
            node['translation'] = [node.get('translation', [0.0, 0.0, 0.0])[i] - at[i] for i in range(3)]

    ctx.aliases[op.get('as', nodes[pivot_index]['name'])] = [pivot_index]


def op_unshare(ctx, op):
    """Gives `nodes` their own copy of material `material`, cloning a mesh they share
    with other nodes so the others keep the original."""
    model = ctx.model
    source = find_named(model, 'materials', op['material'])
    node_indices = resolve_nodes(ctx, op['nodes'])
    new_name = op['as']
    assert all(m.get('name') != new_name for m in model['materials']), f'material {new_name!r} exists'

    clone = copy.deepcopy(model['materials'][source])
    clone['name'] = new_name
    model['materials'].append(clone)
    clone_index = len(model['materials']) - 1

    cloned_meshes = {}
    for index in node_indices:
        node = model['nodes'][index]
        mesh = node['mesh']
        users = [i for i, n in enumerate(model['nodes']) if n.get('mesh') == mesh]
        if any(i not in node_indices for i in users):
            if mesh not in cloned_meshes:
                copied = copy.deepcopy(model['meshes'][mesh])
                copied['name'] = f"{copied.get('name', 'mesh')}.{new_name}"
                model['meshes'].append(copied)
                cloned_meshes[mesh] = len(model['meshes']) - 1
            node['mesh'] = cloned_meshes[mesh]
            mesh = node['mesh']

        for primitive in model['meshes'][mesh]['primitives']:
            if primitive.get('material') == source:
                primitive['material'] = clone_index


def op_add_light(ctx, op):
    """Appends a KHR_lights_punctual light and a node that carries it, as a child of
    `parent` (default: the root of the default scene)."""
    model = ctx.model
    kind = op['type']
    assert kind in ('point', 'spot', 'directional'), kind
    light = {'name': op['name'], 'type': kind, 'color': op.get('color', [1.0, 1.0, 1.0]),
             'intensity': op['intensity']}
    if 'range' in op:
        light['range'] = op['range']
    if kind == 'spot':
        light['spot'] = {'innerConeAngle': math.radians(op.get('inner_degrees', 0.0)),
                         'outerConeAngle': math.radians(op.get('outer_degrees', 45.0))}

    extension = model.setdefault('extensions', {}).setdefault('KHR_lights_punctual', {'lights': []})
    extension['lights'].append(light)
    ctx.doc.use_extension('KHR_lights_punctual')

    node = {'name': op.get('node_name', op['name']), 'extensions': {'KHR_lights_punctual': {
        'light': len(extension['lights']) - 1}}}
    if 'position' in op:
        node['translation'] = [float(x) for x in op['position']]
    if 'rotation' in op:
        node['rotation'] = xform.quat_normalize([float(x) for x in op['rotation']])

    model['nodes'].append(node)
    index = len(model['nodes']) - 1
    _attach_to_root(ctx, [index], op.get('parent'))

    ctx.aliases[op.get('as', op['name'])] = [index]


def op_scatter_lights(ctx, op):
    """Appends `count` point lights on `rings` ring nodes about `center`, so rotating
    a ring moves its lights. Ring k is `<name>_ring_<k>`; its lights sit at seeded
    radii in `radius`, heights in `height` (relative to the centre) and angles, with
    seeded hues at full saturation scaled to `intensity` candela."""
    rng = random.Random(op.get('seed', 0))
    model = ctx.model
    name = op['name']
    count = op['count']
    ring_count = op['rings']
    low_radius, high_radius = op['radius']
    low_height, high_height = op['height']

    extension = model.setdefault('extensions', {}).setdefault('KHR_lights_punctual', {'lights': []})
    ctx.doc.use_extension('KHR_lights_punctual')
    rings = []
    for k in range(ring_count):
        model['nodes'].append({'name': f'{name}_ring_{k}', 'translation': [float(x) for x in op['center']],
                               'children': []})
        rings.append(len(model['nodes']) - 1)

    for i in range(count):
        radius = rng.uniform(low_radius, high_radius)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        height = rng.uniform(low_height, high_height)
        color = list(colorsys.hsv_to_rgb(rng.random(), 1.0, 1.0))
        light = {'name': f'{name}_{i}', 'type': 'point', 'color': color, 'intensity': op['intensity']}
        if 'range' in op:
            light['range'] = op['range']
        extension['lights'].append(light)
        model['nodes'].append({'name': f'{name}_{i}', 'translation': [radius * math.cos(angle), height,
                                                                      radius * math.sin(angle)],
                               'extensions': {'KHR_lights_punctual': {'light': len(extension['lights']) - 1}}})
        model['nodes'][rings[i % ring_count]]['children'].append(len(model['nodes']) - 1)

    _attach_to_root(ctx, rings, op.get('parent'))
    ctx.aliases[op.get('as', name)] = rings


def _attach_to_root(ctx, indices, parent_spec):
    model = ctx.model
    if parent_spec is not None:
        model['nodes'][resolve_one(ctx, parent_spec)].setdefault('children', []).extend(indices)
        return

    scene = model['scenes'][model.get('scene', 0)]
    if len(scene['nodes']) == 1:
        model['nodes'][scene['nodes'][0]].setdefault('children', []).extend(indices)
    else:
        scene['nodes'].extend(indices)


def op_hide(ctx, op):
    """Marks nodes hidden at rest (KHR_node_visibility), so only a shot that shows
    them makes their subtrees visible."""
    for index in resolve_nodes(ctx, op['nodes']):
        ctx.model['nodes'][index].setdefault('extensions', {})['KHR_node_visibility'] = {'visible': False}
    ctx.doc.use_extension('KHR_node_visibility')


OPS = {'select': op_select, 'hide': op_hide, 'pivot': op_pivot, 'unshare': op_unshare, 'add_light': op_add_light,
       'scatter_lights': op_scatter_lights}


def apply_op(ctx, op):
    handler = OPS.get(op['op'])
    if handler is None:
        raise ValueError(f"unknown op {op['op']!r}")
    handler(ctx, op)
