import logging

import bpy
import gin
import numpy as np
from geomdl import utilities
from scipy.interpolate import BSpline

logger = logging.getLogger(__name__)


def build_knot_vector(degree, n_ctrl):
    return utilities.generate_knot_vector(degree, n_ctrl)


def _basis_matrix(params, knot_vector, degree, n_ctrl):
    kv = np.array(knot_vector)
    B = BSpline.design_matrix(np.array(params), kv, degree).toarray()
    return B


def _get_mesh_vertices(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    verts = np.array([v.co for v in mesh.vertices], dtype=np.float64)
    eval_obj.to_mesh_clear()
    return verts


def _map_to_lattice_coords(verts, mins, maxs):
    extent = maxs - mins
    extent = np.where(extent < 1e-9, 1.0, extent)
    return (verts - mins) / extent


def _initial_control_points(n_u, n_v, n_w, mins, maxs):
    P = np.zeros((n_u, n_v, n_w, 3), dtype=np.float64)
    for i, u in enumerate(np.linspace(0, 1, n_u)):
        for j, v in enumerate(np.linspace(0, 1, n_v)):
            for k, w in enumerate(np.linspace(0, 1, n_w)):
                P[i, j, k] = mins + np.array([u, v, w]) * (maxs - mins)
    return P


def _compute_rational_basis(N_u, N_v, N_w, W):
    numerator = np.einsum('vi,vj,vk,ijk->vijk', N_u, N_v, N_w, W)
    denom = numerator.sum(axis=(1, 2, 3), keepdims=True)
    denom = np.where(denom < 1e-12, 1.0, denom)
    return numerator / denom


def _lattice_index(i, j, k, n_v, n_w):
    return i * n_v * n_w + j * n_w + k


def _create_lattice_mesh(n_u, n_v, n_w, P0):
    verts = []
    edges = []

    for i in range(n_u):
        for j in range(n_v):
            for k in range(n_w):
                verts.append(P0[i, j, k].tolist())

    for i in range(n_u):
        for j in range(n_v):
            for k in range(n_w):
                idx = _lattice_index(i, j, k, n_v, n_w)
                if i + 1 < n_u:
                    edges.append((idx, _lattice_index(i + 1, j, k, n_v, n_w)))
                if j + 1 < n_v:
                    edges.append((idx, _lattice_index(i, j + 1, k, n_v, n_w)))
                if k + 1 < n_w:
                    edges.append((idx, _lattice_index(i, j, k + 1, n_v, n_w)))

    mesh = bpy.data.meshes.new("SPD_Lattice_Mesh")
    mesh.from_pydata(verts, edges, [])
    mesh.update()

    obj = bpy.data.objects.new("SPD_Lattice", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _keyframe_lattice_mesh(lattice_obj, P_t, n_u, n_v, n_w, frame):
    mesh = lattice_obj.data
    for i in range(n_u):
        for j in range(n_v):
            for k in range(n_w):
                idx = _lattice_index(i, j, k, n_v, n_w)
                mesh.vertices[idx].co = P_t[i, j, k].tolist()
                mesh.vertices[idx].keyframe_insert('co', frame=frame)


def _apply_shape_key(obj, verts_3d, name, frame, n_frames):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name='Basis', from_mix=False)

    sk = obj.shape_key_add(name=name, from_mix=False)
    for vi, co in enumerate(verts_3d):
        sk.data[vi].co = co.tolist()

    sk.value = 0.0
    if frame > 0:
        sk.keyframe_insert('value', frame=frame - 1)
    sk.value = 1.0
    sk.keyframe_insert('value', frame=frame)
    sk.value = 0.0
    if frame < n_frames - 1:
        sk.keyframe_insert('value', frame=frame + 1)


@gin.configurable
def spd_deform(
    obj,
    n_u=4,
    n_v=4,
    n_w=4,
    n_t=6,
    degree_u=3,
    degree_v=3,
    degree_w=3,
    degree_t=3,
    A=0.1,
    n_frames=24,
    W=None,
    seed=0,
):
    logger.info(f"Animating {obj.name} with SPD: lattice=({n_u},{n_v},{n_w}), n_t={n_t}, A={A}")

    verts = _get_mesh_vertices(obj)

    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)

    uvw = _map_to_lattice_coords(verts, mins, maxs)
    u_verts = uvw[:, 0]
    v_verts = uvw[:, 1]
    w_verts = uvw[:, 2]

    kv_u = build_knot_vector(degree_u, n_u)
    kv_v = build_knot_vector(degree_v, n_v)
    kv_w = build_knot_vector(degree_w, n_w)
    kv_t = build_knot_vector(degree_t, n_t)

    N_u = _basis_matrix(u_verts, kv_u, degree_u, n_u)
    N_v = _basis_matrix(v_verts, kv_v, degree_v, n_v)
    N_w = _basis_matrix(w_verts, kv_w, degree_w, n_w)

    t_params = np.linspace(0.0, 1.0, n_frames)
    N_t = _basis_matrix(t_params, kv_t, degree_t, n_t)

    if W is None:
        W = np.ones((n_u, n_v, n_w), dtype=np.float64)
    else:
        W = np.array(W, dtype=np.float64).reshape(n_u, n_v, n_w)

    R = _compute_rational_basis(N_u, N_v, N_w, W)
    P0 = _initial_control_points(n_u, n_v, n_w, mins, maxs)

    rng = np.random.default_rng(seed)
    Q = rng.uniform(-A, A, size=(n_u, n_v, n_w, n_t, 3))

    # Prevent surface self-intersection on thin objects (rugs, blankets):
    # along a thin axis, each control layer may close at most 90% of its
    # rest gap to the layer below; separating is unrestricted. Ordered
    # control layers keep the interpolated surfaces ordered (B-splines are
    # variation-diminishing), so pass-through is impossible while all other
    # motion (bend, shear, squash, balloon) is left untouched.
    extent = maxs - mins
    for axis in range(3):
        if extent[axis] < 0.25 * extent.max():
            comp = np.moveaxis(Q[..., axis], axis, 0)  # view into Q
            spacing = extent[axis] / (comp.shape[0] - 1)
            for k in range(1, comp.shape[0]):
                diff = comp[k] - comp[k - 1]
                comp[k] = comp[k - 1] + np.maximum(diff, -0.9 * spacing)
    lattice_obj = _create_lattice_mesh(n_u, n_v, n_w, P0)
    lattice_obj.hide_viewport = True
    lattice_obj.hide_render = True

    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = n_frames

    for f in range(n_frames):
        Nt_f = N_t[f]
        delta = np.einsum('s,ijksd->ijkd', Nt_f, Q)
        P_t = P0 + delta

        new_verts = np.einsum('vijk,ijkd->vd', R, P_t)

        _apply_shape_key(obj, new_verts, f'frame_{f:04d}', f + 1, n_frames)
        _keyframe_lattice_mesh(lattice_obj, P_t, n_u, n_v, n_w, f + 1)
        logger.info(f"  frame {f}/{n_frames - 1} done")

    bpy.context.view_layer.update()
    logger.info(f"Animation done: {n_frames} shape keys on '{obj.name}'")
