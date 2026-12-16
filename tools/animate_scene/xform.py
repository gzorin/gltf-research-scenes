"""Matrix, TRS and quaternion helpers. Stdlib only.

Matrices are row-major 4x4 lists of lists, as in reference.py; glTF's column-major
`matrix` arrays convert at the boundary. Quaternions are (x, y, z, w).
"""

import math


def identity():
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def from_gltf(flat):
    return [[flat[c * 4 + r] for c in range(4)] for r in range(4)]


def to_gltf(m):
    return [m[r][c] for c in range(4) for r in range(4)]


def translation_matrix(t):
    m = identity()
    for i in range(3):
        m[i][3] = t[i]
    return m


def quat_normalize(q):
    n = math.sqrt(sum(x * x for x in q))
    return [x / n for x in q]


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz]


def quat_conjugate(q):
    return [-q[0], -q[1], -q[2], q[3]]


def quat_from_axis_angle(axis, angle):
    n = math.sqrt(sum(x * x for x in axis))
    s = math.sin(angle / 2.0) / n
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2.0)]


def quat_rotate(q, v):
    p = quat_mul(quat_mul(q, [v[0], v[1], v[2], 0.0]), quat_conjugate(q))
    return p[:3]


def quat_to_matrix3(q):
    x, y, z, w = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def quat_from_matrix3(r):
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = [(r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25 * s]
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        q = [0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s]
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        q = [(r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s]
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
        q = [(r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s, (r[1][0] - r[0][1]) / s]
    return quat_normalize(q)


def compose(translation, rotation, scale):
    m = identity()
    r = quat_to_matrix3(rotation)
    for i in range(3):
        for j in range(3):
            m[i][j] = r[i][j] * scale[j]
        m[i][3] = translation[i]
    return m


def determinant3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def decompose(m, tolerance=1e-5):
    """(translation, rotation, scale) of an affine matrix with no shear. A mirror
    (negative determinant) takes its sign on x's scale. Raises ValueError for a
    matrix with shear or perspective."""
    if any(abs(m[3][j] - (1.0 if j == 3 else 0.0)) > tolerance for j in range(4)):
        raise ValueError('matrix has a projective part')

    columns = [[m[i][j] for i in range(3)] for j in range(3)]
    scale = [math.sqrt(sum(x * x for x in c)) for c in columns]
    if min(scale) < 1e-12:
        raise ValueError('matrix has a zero scale')

    if determinant3(m) < 0.0:
        scale[0] = -scale[0]

    axes = [[x / scale[j] for x in columns[j]] for j in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            if abs(sum(axes[i][k] * axes[j][k] for k in range(3))) > tolerance:
                raise ValueError('matrix has shear')

    rotation_matrix = [[axes[j][i] for j in range(3)] for i in range(3)]
    return [m[0][3], m[1][3], m[2][3]], quat_from_matrix3(rotation_matrix), scale


def transform_point(m, p):
    return [sum(m[i][k] * p[k] for k in range(3)) + m[i][3] for i in range(3)]
