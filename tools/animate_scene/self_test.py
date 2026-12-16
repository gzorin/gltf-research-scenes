#!/usr/bin/env python3
"""Self-checks for the ops, moves and transforms that the committed recipes do not
all reach. Run: python3 -I tools/animate_scene/self_test.py (stdlib unittest)."""

import copy
import json
import math
import os
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import animate_scene  # noqa: E402
import check  # noqa: E402
import gltfdoc  # noqa: E402
import moves  # noqa: E402
import ops  # noqa: E402
import reference  # noqa: E402
import shots  # noqa: E402
import xform  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def synthetic_scene():
    """A root holding a door (with a matrix), two nodes that share one mesh and one
    material, and a camera."""
    position = {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
                'min': [0.0, 0.0, 0.0], 'max': [2.0, 3.0, 1.0]}
    door_matrix = xform.to_gltf(xform.compose([1.0, 0.0, 5.0], xform.quat_from_axis_angle([0, 1, 0], 0.4), [1, 1, 1]))
    return {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [5]}],
        'nodes': [
            {'name': 'door', 'mesh': 0, 'matrix': door_matrix},
            {'name': 'lamp_a', 'mesh': 1}, {'name': 'lamp_b', 'mesh': 1},
            {'name': 'camera', 'camera': 0, 'translation': [0, 1, 6]},
            {'name': 'unused'},
            {'name': 'root', 'children': [0, 1, 2, 3]},
        ],
        'meshes': [{'name': 'door', 'primitives': [{'attributes': {'POSITION': 0}, 'material': 0}]},
                   {'name': 'lamp', 'primitives': [{'attributes': {'POSITION': 0}, 'material': 1}]}],
        'materials': [{'name': 'wood'}, {'name': 'bulb', 'emissiveFactor': [1, 1, 1]}],
        'cameras': [{'name': 'camera', 'type': 'perspective', 'perspective': {'yfov': 0.5, 'znear': 0.1}}],
        'accessors': [position],
        'bufferViews': [{'buffer': 0, 'byteLength': 36}],
        'buffers': [{'uri': 'scene.bin', 'byteLength': 36}],
    }


def write_scene(directory, model, recipe):
    with open(os.path.join(directory, 'scene.gltf'), 'w') as f:
        json.dump(model, f)
    with open(os.path.join(directory, 'scene.bin'), 'wb') as f:
        f.write(struct.pack('<9f', 0, 0, 0, 2, 0, 0, 0, 3, 1))

    recipe = dict(recipe, source='scene.gltf', output='out/scene_animated.gltf')
    path = os.path.join(directory, 'scene.shots.json')
    with open(path, 'w') as f:
        json.dump(recipe, f)
    return path


class TransformTests(unittest.TestCase):
    def test_round_trip_random_and_mirrored(self):
        rng = random.Random(7)
        for mirror in (False, True):
            for _ in range(200):
                q = xform.quat_normalize([rng.gauss(0, 1) for _ in range(4)])
                s = [rng.uniform(0.2, 3.0) for _ in range(3)]
                if mirror:
                    s[rng.randrange(3)] *= -1.0
                m = xform.compose([rng.uniform(-5, 5) for _ in range(3)], q, s)
                t2, q2, s2 = xform.decompose(m)
                m2 = xform.compose(t2, q2, s2)
                self.assertLess(max(abs(m[i][j] - m2[i][j]) for i in range(4) for j in range(4)), 1e-9)
                self.assertEqual(xform.determinant3(m) < 0, min(s2) < 0)

    def test_shear_is_rejected(self):
        m = xform.identity()
        m[0][1] = 0.5
        with self.assertRaises(ValueError):
            xform.decompose(m)


class OpsTests(unittest.TestCase):
    def build(self, recipe, model=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        model = model or synthetic_scene()
        path = write_scene(tmp.name, model, recipe)
        output, expected = animate_scene.build(path)
        return output, expected, tmp.name

    def test_pivot_keeps_rest_pose_and_door_swings_about_hinge(self):
        recipe = {'ops': [{'op': 'pivot', 'node': 'door', 'at': [1.0, 0.0, 5.0]}],
                  'shots': [{'name': 'swing', 'duration': 2, 'channels': [{
                      'target': {'node': 'door_pivot', 'path': 'rotation'}, 'ease': 'in_out',
                      'keys': [[0, 'rest'], [2, {'axis': [0, 1, 0], 'degrees': 90}]]}]}]}
        output, expected, directory = self.build(recipe)
        self.assertTrue(check.check_rest_world(os.path.join(directory, 'scene.gltf'), output))
        self.assertTrue(check.check_authored_keys(output, expected))

        model = reference.load_model(output)
        pivot = next(i for i, n in enumerate(model['nodes']) if n.get('name') == 'door_pivot')
        door = next(i for i, n in enumerate(model['nodes']) if n.get('name') == 'door')
        hinge = [model['nodes'][pivot]['translation'][i] for i in range(3)]
        sequence = reference.Sequence(model, [0], False)
        # A point at the hinge does not move; the far edge swings a quarter turn.
        stock = xform.from_gltf(synthetic_scene()['nodes'][0]['matrix'])
        corner = xform.transform_point(stock, [0.0, 0.0, 0.0])
        self.assertLess(max(abs(a - b) for a, b in zip(corner, hinge)), 1e-6)
        world = sequence.world(door, 2.0)
        moved = xform.transform_point(world, [0.0, 0.0, 0.0])
        self.assertLess(max(abs(a - b) for a, b in zip(moved, hinge)), 1e-6)
        far = xform.transform_point(world, [2.0, 0.0, 0.0])
        self.assertAlmostEqual(math.dist(far, hinge), 2.0, places=5)

    def test_bbox_anchor_is_in_parent_space(self):
        ctx = ops.Context(gltfdoc.Doc(synthetic_scene(), '.'))
        self.assertEqual(ops.resolve_point(ctx, {'bbox': 'lamp_a', 'anchor': [1, -1, 0]}), [2.0, 0.0, 0.5])
        self.assertEqual(ops.resolve_point(ctx, {'bbox': 'lamp_a', 'anchor': [0, 0, 0]}), [1.0, 1.5, 0.5])

    def test_unshare_clones_mesh_for_shared_node_only(self):
        recipe = {'ops': [{'op': 'unshare', 'material': 'bulb', 'nodes': 'lamp_a', 'as': 'bulb_a'}],
                  'shots': [{'name': 'switch', 'duration': 1, 'channels': [{
                      'target': {'material': 'bulb_a', 'path': 'emissiveFactor'}, 'interpolation': 'STEP',
                      'keys': [[0, [0, 0, 0]], [1, 'rest']]}]}]}
        output, expected, _ = self.build(recipe)
        model = reference.load_model(output)
        by_name = {n['name']: n for n in model['nodes']}
        self.assertNotEqual(by_name['lamp_a']['mesh'], by_name['lamp_b']['mesh'])
        a_material = model['meshes'][by_name['lamp_a']['mesh']]['primitives'][0]['material']
        b_material = model['meshes'][by_name['lamp_b']['mesh']]['primitives'][0]['material']
        self.assertEqual(model['materials'][a_material]['name'], 'bulb_a')
        self.assertEqual(model['materials'][b_material]['name'], 'bulb')
        self.assertTrue(check.check_authored_keys(output, expected))

    def test_add_light_and_pointer_on_missing_extension(self):
        recipe = {'ops': [{'op': 'add_light', 'name': 'torch', 'type': 'spot', 'intensity': 50, 'position': [0, 2, 0],
                           'outer_degrees': 30}],
                  'shots': [{'name': 'pulse', 'duration': 2, 'channels': [
                      {'target': {'light': 'torch', 'path': 'intensity'}, 'ease': 'in_out',
                       'keys': [[0, 50], [1, 200], [2, 50]]},
                      {'target': {'material': 'wood',
                                  'path': 'extensions/KHR_materials_emissive_strength/emissiveStrength'},
                       'keys': [[0, 1], [2, 3]]}]}]}
        output, expected, _ = self.build(recipe)
        model = reference.load_model(output)
        self.assertIn('KHR_materials_emissive_strength', model['extensionsUsed'])
        self.assertEqual(model['materials'][0]['extensions']['KHR_materials_emissive_strength'],
                         {'emissiveStrength': 1.0})
        self.assertEqual(model['extensions']['KHR_lights_punctual']['lights'][0]['spot']['outerConeAngle'],
                         math.radians(30))
        self.assertTrue(check.check_validator(output))
        self.assertTrue(check.check_authored_keys(output, expected))

    def test_cubic_hold_padding_does_not_overshoot(self):
        recipe = {'shots': [{'name': 'late', 'duration': 4, 'channels': [{
            'target': {'node': 'lamp_a', 'path': 'translation'}, 'ease': 'smooth',
            'keys': [[1, [0, 0, 0]], [2, [1, 0, 0]], [3, [0, 0, 0]]]}]}]}
        output, expected, _ = self.build(recipe)
        sequence = reference.Sequence(reference.load_model(output), [0], False)
        for t in [i * 0.05 for i in range(81)]:
            value = sequence.pose(1, t)[0]
            self.assertTrue(-1e-6 <= value[0] <= 1.1, (t, value))
        self.assertEqual(sequence.pose(1, 0.5)[0], [0.0, 0.0, 0.0])
        self.assertEqual(sequence.pose(1, 3.9)[0], [0.0, 0.0, 0.0])
        self.assertTrue(check.check_authored_keys(output, expected))

    def test_same_target_twice_is_an_error(self):
        spec = {'target': {'node': 'lamp_a', 'path': 'translation'}, 'keys': [[0, [0, 0, 0]], [1, [1, 0, 0]]]}
        with self.assertRaises(ValueError):
            self.build({'shots': [{'name': 'x', 'channels': [spec, copy.deepcopy(spec)]}]})

    def test_non_increasing_times_are_an_error(self):
        with self.assertRaises(ValueError):
            self.build({'shots': [{'name': 'x', 'channels': [{
                'target': {'node': 'lamp_a', 'path': 'translation'}, 'keys': [[1, [0, 0, 0]], [1, [1, 0, 0]]]}]}]})


class MoveTests(unittest.TestCase):
    def camera(self, segments_or_cut, duration=4):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        block = {'node': 'camera'}
        block.update(segments_or_cut)
        path = write_scene(tmp.name, synthetic_scene(),
                           {'shots': [{'name': 'move', 'duration': duration, 'camera': [block]}]})
        output, expected = animate_scene.build(path)
        self.assertTrue(check.check_authored_keys(output, expected))
        return reference.Sequence(reference.load_model(output), [0], False), reference.load_model(output)

    def test_dolly_moves_along_the_view_axis(self):
        sequence, _ = self.camera({'segments': [{'kind': 'dolly', 'distance': 2, 'duration': 4}]})
        self.assertEqual(len(sequence.channels[0]), 1)  # translation only; rotation never leaves rest
        end = sequence.pose(3, 4.0)[0]
        self.assertAlmostEqual(end[2], 4.0, places=5)
        self.assertAlmostEqual(sequence.pose(3, 2.0)[0][2], 5.0, places=5)

    def test_orbit_keeps_distance_and_faces_the_centre(self):
        sequence, _ = self.camera({'segments': [{'kind': 'orbit', 'center': [0, 1, 0], 'degrees': 60,
                                                 'duration': 4, 'ease': 'in_out'}]})
        for t in (0.0, 1.3, 2.0, 4.0):
            translation, rotation, _ = sequence.pose(3, t)
            self.assertAlmostEqual(math.dist(translation, [0, 1, 0]), 6.0, places=4)
            gaze = xform.quat_rotate(rotation, [0, 0, -1])
            toward = [(0.0 - translation[i]) / 6.0 for i in range(3)]
            toward[1] = 0.0
            self.assertLess(max(abs(a - b) for a, b in zip(gaze, toward)), 1e-3)

    def test_dolly_zoom_keeps_subject_size(self):
        sequence, model = self.camera({'segments': [{'kind': 'dolly_zoom', 'distance': 2, 'subject_distance': 5,
                                                     'duration': 4}]})
        for t in (0.0, 1.0, 2.5, 4.0):
            z = sequence.pose(3, t)[0][2]
            yfov = sequence.camera(0, t)[0]
            subject = z - (6.0 - 5.0)  # the subject sits at z = 1
            self.assertAlmostEqual(subject * math.tan(yfov / 2.0), 5.0 * math.tan(0.25), places=3)

    def test_handheld_is_deterministic_and_bounded(self):
        block = {'segments': [{'kind': 'handheld', 'duration': 4, 'position': 0.02, 'rotation_degrees': 0.5,
                               'seed': 3}]}
        first, _ = self.camera(block)
        second, _ = self.camera(block)
        for t in (0.0, 0.7, 2.2, 4.0):
            self.assertEqual(first.pose(3, t), second.pose(3, t))
            self.assertLess(max(abs(v - r) for v, r in zip(first.pose(3, t)[0], [0, 1, 6])), 0.05)

    def test_cut_is_a_step(self):
        sequence, _ = self.camera({'cut': [{'at': 0}, {'at': 2, 'pose': {'truck': 1.5, 'pan': 30}}]})
        self.assertEqual(sequence.pose(3, 1.99)[0], [0.0, 1.0, 6.0])
        moved = sequence.pose(3, 2.0)
        self.assertAlmostEqual(moved[0][0], 1.5, places=5)
        self.assertNotEqual(moved[1], [0.0, 0.0, 0.0, 1.0])


class SourceTests(unittest.TestCase):
    def test_mirrored_camera_matrix_decomposes_and_keeps_its_world_matrix(self):
        model = synthetic_scene()
        mirror = xform.compose([1.0, 2.0, 3.0], xform.quat_from_axis_angle([0, 1, 0], 0.7), [-1.0, 1.0, 1.0])
        model['nodes'][3] = {'name': 'camera', 'camera': 0, 'matrix': xform.to_gltf(mirror)}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_scene(tmp, model, {'shots': [{'name': 'dolly', 'duration': 2, 'camera': [
                {'node': 'camera', 'segments': [{'kind': 'dolly', 'distance': 1, 'duration': 2}]}]}]})
            output, _ = animate_scene.build(path)
            self.assertTrue(check.check_rest_world(os.path.join(tmp, 'scene.gltf'), output))

    def test_glb_source_round_trips(self):
        glb = os.path.join(ROOT, 'scenes', 'classroom2', 'gltf', 'classroom2.glb')
        if not os.path.exists(glb):
            self.skipTest('classroom2.glb not present')

        doc = gltfdoc.Doc.load(glb)
        target = next(n.get('name') for n in doc.model['nodes'] if n.get('name') and 'mesh' in n and 'matrix' not in n)
        recipe = {'source': glb, 'output': 'classroom2_animated.gltf', 'shots': [{
            'name': 'nudge', 'duration': 1,
            'channels': [{'target': {'node': target, 'path': 'translation'}, 'relative': True,
                          'keys': [[0, [0, 0, 0]], [1, [0, 0.1, 0]]]}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'classroom2.shots.json')
            with open(path, 'w') as f:
                json.dump(recipe, f)
            output, expected = animate_scene.build(path)
            self.assertTrue(os.path.exists(os.path.join(tmp, 'classroom2_source.bin')))
            self.assertTrue(check.check_validator(output))
            self.assertTrue(check.check_authored_keys(output, expected))


if __name__ == '__main__':
    unittest.main()
