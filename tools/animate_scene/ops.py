"""Recipe operations that edit the glTF model before shots are authored: select,
pivot, unshare and add_light. Each takes the build Context and the op's dict."""

import copy
import fnmatch
import math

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
    ctx.aliases[op['as']] = resolve_nodes(ctx, op['nodes'])


def op_pivot(ctx, op):
    """Inserts a parent at `at` for `node`, so rotating or scaling the new node turns
    the target about that point. At rest the target's world matrix is unchanged."""
    model = ctx.model
    nodes = model['nodes']
    target = resolve_one(ctx, op['node'])
    at = resolve_point(ctx, op['at'])
    parent = ctx.doc.parent_of(target)

    pivot_index = len(nodes)
    nodes.append({'name': op.get('name', nodes[target].get('name', 'node') + '_pivot'),
                  'translation': at, 'children': [target]})

    if parent is None:
        for scene in model.get('scenes', []):
            scene['nodes'] = [pivot_index if i == target else i for i in scene.get('nodes', [])]
    else:
        children = nodes[parent]['children']
        children[children.index(target)] = pivot_index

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
    if 'parent' in op:
        parent = resolve_one(ctx, op['parent'])
        model['nodes'][parent].setdefault('children', []).append(index)
    else:
        scene = model['scenes'][model.get('scene', 0)]
        root = scene['nodes'][0] if len(scene['nodes']) == 1 else None
        if root is None:
            scene['nodes'].append(index)
        else:
            model['nodes'][root].setdefault('children', []).append(index)

    ctx.aliases[op.get('as', op['name'])] = [index]


OPS = {'select': op_select, 'pivot': op_pivot, 'unshare': op_unshare, 'add_light': op_add_light}


def apply_op(ctx, op):
    handler = OPS.get(op['op'])
    if handler is None:
        raise ValueError(f"unknown op {op['op']!r}")
    handler(ctx, op)
