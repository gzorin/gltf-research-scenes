"""Reading a .gltf or .glb, and writing the overlay: a .gltf that keeps the source's
buffers by reference and appends one buffer of animation data. Stdlib only."""

import json
import os
import struct

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

FLOAT = 5126
UNSIGNED_BYTE = 5121


class Doc:
    def __init__(self, model, source_dir, embedded_bin=None):
        self.model = model
        self.source_dir = source_dir
        # A .glb's BIN chunk is buffer 0 and has no uri; it is written out beside the overlay.
        self.embedded_bin = embedded_bin

    @staticmethod
    def load(path):
        path = os.path.abspath(path)
        with open(path, 'rb') as f:
            data = f.read()

        if path.endswith('.glb'):
            return Doc._load_glb(data, os.path.dirname(path))

        return Doc(json.loads(data), os.path.dirname(path))

    @staticmethod
    def _load_glb(data, source_dir):
        magic, version, length = struct.unpack_from('<III', data, 0)
        assert magic == GLB_MAGIC and version == 2 and length == len(data), 'not a glTF 2 binary'
        offset = 12
        model = None
        embedded_bin = None
        while offset < length:
            chunk_length, chunk_type = struct.unpack_from('<II', data, offset)
            body = data[offset + 8:offset + 8 + chunk_length]
            if chunk_type == CHUNK_JSON:
                model = json.loads(body)
            elif chunk_type == CHUNK_BIN and embedded_bin is None:
                embedded_bin = bytes(body)
            offset += 8 + chunk_length

        assert model is not None, 'glb has no JSON chunk'
        return Doc(model, source_dir, embedded_bin)

    def node_index(self, name):
        found = [i for i, n in enumerate(self.model['nodes']) if n.get('name') == name]
        if len(found) != 1:
            raise KeyError(f'node name "{name}" matches {len(found)} nodes')
        return found[0]

    def parent_of(self, node_index):
        for i, node in enumerate(self.model['nodes']):
            if node_index in node.get('children', []):
                return i
        return None

    def use_extension(self, name):
        used = self.model.setdefault('extensionsUsed', [])
        if name not in used:
            used.append(name)

    def save(self, out_path, animation_bin):
        """Writes `out_path` (a .gltf) and the animation buffer beside it as
        `<stem>_animation.bin`. Source buffers are referenced by relative uri."""
        out_dir = os.path.dirname(os.path.realpath(out_path))
        stem = os.path.splitext(os.path.basename(out_path))[0]
        stem = stem[:-len('_animated')] if stem.endswith('_animated') else stem
        os.makedirs(out_dir, exist_ok=True)

        model = json.loads(json.dumps(self.model))
        for index, buffer in enumerate(model.get('buffers', [])):
            if 'uri' not in buffer:
                assert index == 0 and self.embedded_bin is not None
                source_name = f'{stem}_source.bin'
                with open(os.path.join(out_dir, source_name), 'wb') as f:
                    f.write(self.embedded_bin)
                buffer['uri'] = source_name
            elif not buffer['uri'].startswith('data:'):
                absolute = os.path.realpath(os.path.join(self.source_dir, buffer['uri']))
                buffer['uri'] = os.path.relpath(absolute, out_dir).replace(os.sep, '/')

        bin_name = f'{stem}_animation.bin'
        model.setdefault('buffers', []).append({'uri': bin_name, 'byteLength': len(animation_bin.data)})
        buffer_index = len(model['buffers']) - 1
        for view in animation_bin.views:
            model['bufferViews'].append({'buffer': buffer_index, **view})
        for accessor in animation_bin.accessors:
            model['accessors'].append(accessor)

        with open(os.path.join(out_dir, bin_name), 'wb') as f:
            f.write(bytes(animation_bin.data))
        with open(out_path, 'w') as f:
            json.dump(model, f, indent=1)
            f.write('\n')


class AnimationBin:
    """Accumulates the appended buffer. Views and accessors are indexed from where
    the source's end, so a handle returned here is final once the Doc saves."""

    def __init__(self, model):
        self.data = bytearray()
        self.views = []
        self.accessors = []
        self.view_base = len(model.get('bufferViews', []))
        self.accessor_base = len(model.get('accessors', []))

    def add_floats(self, flat, accessor_type, count, with_bounds=False):
        """A FLOAT accessor of `count` elements over the flat float list. Returns its
        accessor index in the saved file."""
        raw = struct.pack(f'<{len(flat)}f', *flat)
        return self._add(raw, FLOAT, accessor_type, count, flat if with_bounds else None)

    def add_bytes(self, values):
        """A SCALAR UNSIGNED_BYTE accessor (a KHR_animation_pointer boolean)."""
        return self._add(bytes(values), UNSIGNED_BYTE, 'SCALAR', len(values), None)

    def _add(self, raw, component_type, accessor_type, count, bounds_source):
        while len(self.data) % 4:
            self.data.append(0)

        self.views.append({'byteOffset': len(self.data), 'byteLength': len(raw)})
        self.data += raw
        accessor = {'bufferView': self.view_base + len(self.views) - 1, 'componentType': component_type,
                    'count': count, 'type': accessor_type}
        if bounds_source is not None:
            width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[accessor_type]
            columns = [[float(struct.unpack('<f', struct.pack('<f', bounds_source[i * width + c]))[0])
                        for i in range(count)] for c in range(width)]
            accessor['min'] = [min(c) for c in columns]
            accessor['max'] = [max(c) for c in columns]

        self.accessors.append(accessor)
        return self.accessor_base + len(self.accessors) - 1
