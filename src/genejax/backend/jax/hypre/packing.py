"""Binary serialization for static HYPRE field-model registration."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from genejax.field_solver.stage.policies import FieldSolvePolicy
from genejax.model.policies import HyprePolicy

MODEL_BLOB_MAGIC = 0x474A4859  # "GJHY"
MODEL_BLOB_VERSION = 1
HEADER_FORMAT = "<2Iq12id12i6d"  # 168 bytes; verified by static_assert in hypre_protocol.hpp
_KRYLOV_MAP = {"auto": 0, "pcg": 1, "bicgstab": 2}


def pack_model_blob(
    model_id: int,
    static: Any,
    caches: Any | None,
    solve_policy: FieldSolvePolicy,
    hypre_policy: HyprePolicy,
    *,
    trace: bool = False,
    rz_groups: tuple[np.ndarray, ...] | None = None,
    rz_rank: int = 0,
    rz_color: int = -1,
    owned_ids: np.ndarray | None = None,
    owned_valid: np.ndarray | None = None,
    width: int | None = None,
    xi_override: np.ndarray | None = None,
) -> bytes:
    """Serialize static mesh and equation metadata into ``ModelRegHeader`` + arrays."""
    arrays = static.field_solver_arrays
    lvl0 = arrays["levels"][0]
    n_pts = int(arrays["n_points"])
    inner0 = np.asarray(lvl0["inner0"], dtype=np.int32)
    boundary0 = np.asarray(arrays["boundary0"], dtype=np.int32)
    boundary_rhs = np.asarray(arrays["boundary_rhs"], dtype=np.float64)
    fes0 = np.asarray(lvl0["fes"], dtype=np.int32) - 1
    spacing = float(lvl0["spacing"])
    two_h2_inv = 1.0 / (2.0 * spacing * spacing)
    n_inner = int(inner0.shape[0])
    n_bnd = int(boundary0.shape[0])

    if caches is not None:
        qn_xi = np.asarray(caches.quasineutrality["xi_levels"][0], dtype=np.float64)
        qn_lam = np.asarray(caches.quasineutrality["lambda_levels"][0], dtype=np.float64)
        ohm_co = np.asarray(caches.ohm["co_levels"][0], dtype=np.float64)
        ohm_xi = np.asarray(caches.ohm["xi_levels"][0], dtype=np.float64)
        amp_lam = qn_lam
    else:
        qn_xi = (
            np.ones((n_inner,), dtype=np.float64)
            if xi_override is None
            else np.asarray(xi_override, dtype=np.float64)
        )
        qn_lam = np.zeros((n_inner,), dtype=np.float64)
        ohm_co = np.ones((n_pts,), dtype=np.float64)
        ohm_xi = qn_xi
        amp_lam = qn_lam

    # Point classification: 0=ghost, 1=active (inner with xi>0), 2=boundary, 3=target (xi==0)
    pt_to_inner = np.full((n_pts,), -1, dtype=np.int32)
    pt_to_inner[inner0] = np.arange(n_inner, dtype=np.int32)
    pt_kind = np.zeros((n_pts,), dtype=np.int8)
    pt_fixed_val = np.zeros((n_pts,), dtype=np.float64)
    pt_kind[boundary0] = 2
    pt_fixed_val[boundary0] = boundary_rhs

    is_active_inner = qn_xi > 0.0
    act_inner_mask = np.zeros((n_pts,), dtype=bool)
    act_inner_mask[inner0[is_active_inner]] = True
    tgt_inner_idx = np.flatnonzero(~is_active_inner).astype(np.int32)
    tgt_pts = inner0[tgt_inner_idx]
    pt_kind[inner0[is_active_inner]] = 1
    pt_kind[tgt_pts] = 3
    pt_fixed_val[tgt_pts] = qn_lam[tgt_inner_idx]

    rz_size = 1 if rz_groups is None else len(rz_groups)
    pt_to_owner = np.full((n_pts,), -1, dtype=np.int32)
    pt_to_loc_act = np.full((n_pts,), -1, dtype=np.int32)
    prefix_act = np.zeros((rz_size + 1,), dtype=np.int32)

    if rz_groups is None:
        act_pts_all = inner0[is_active_inner]
        pt_to_owner[act_pts_all] = 0
        pt_to_loc_act[act_pts_all] = np.arange(len(act_pts_all), dtype=np.int32)
        prefix_act[1] = len(act_pts_all)

        loc_act_inner = np.flatnonzero(is_active_inner).astype(np.int32)
        loc_act_pt = inner0[loc_act_inner]
        loc_act_packed = loc_act_pt.copy()

        loc_bnd_pt = boundary0
        loc_bnd_packed = boundary0.copy()
        loc_bnd_rhs = boundary_rhs

        loc_tgt_inner = tgt_inner_idx
        loc_tgt_pt = tgt_pts
        loc_tgt_packed = tgt_pts.copy()
        loc_tgt_lam = qn_lam[tgt_inner_idx]
        eff_width = n_pts
    else:
        assert owned_ids is not None and owned_valid is not None and width is not None
        for r, grp in enumerate(rz_groups):
            grp_arr = np.asarray(grp, dtype=np.int32)
            r_act = grp_arr[act_inner_mask[grp_arr]]
            pt_to_owner[r_act] = r
            pt_to_loc_act[r_act] = np.arange(len(r_act), dtype=np.int32)
            prefix_act[r + 1] = prefix_act[r] + len(r_act)

        valid_slots = np.flatnonzero(owned_valid[rz_rank]).astype(np.int32)
        valid_pts = np.asarray(owned_ids[rz_rank, valid_slots], dtype=np.int32)
        pt_to_slot = np.full((n_pts,), -1, dtype=np.int32)
        pt_to_slot[valid_pts] = valid_slots

        r_grp = np.asarray(rz_groups[rz_rank], dtype=np.int32)
        loc_act_pt = r_grp[act_inner_mask[r_grp]]
        loc_act_inner = pt_to_inner[loc_act_pt]
        loc_act_packed = pt_to_slot[loc_act_pt]

        loc_bnd_mask = pt_kind[valid_pts] == 2
        loc_bnd_pt = valid_pts[loc_bnd_mask]
        loc_bnd_packed = valid_slots[loc_bnd_mask]
        loc_bnd_rhs = pt_fixed_val[loc_bnd_pt]

        loc_tgt_mask = pt_kind[valid_pts] == 3
        loc_tgt_pt = valid_pts[loc_tgt_mask]
        loc_tgt_packed = valid_slots[loc_tgt_mask]
        loc_tgt_inner = pt_to_inner[loc_tgt_pt]
        loc_tgt_lam = pt_fixed_val[loc_tgt_pt]
        eff_width = int(width)

    loc_act = int(loc_act_inner.shape[0])
    loc_act_fes = np.ascontiguousarray(fes0[loc_act_inner], dtype=np.int32)
    loc_qn_xi = np.ascontiguousarray(qn_xi[loc_act_inner], dtype=np.float64)
    loc_qn_lam = np.ascontiguousarray(qn_lam[loc_act_inner], dtype=np.float64)
    loc_ohm_xi = np.ascontiguousarray(ohm_xi[loc_act_inner], dtype=np.float64)
    loc_amp_lam = np.ascontiguousarray(amp_lam[loc_act_inner], dtype=np.float64)

    if loc_act > 0:
        coc = ohm_co[loc_act_fes[:, 4]]
        ohm_base_diag = np.zeros((loc_act,), dtype=np.float64)
        for d in range(4):
            ohm_base_diag += (ohm_co[loc_act_fes[:, d]] + coc) * two_h2_inv
    else:
        ohm_base_diag = np.zeros((0,), dtype=np.float64)

    header = struct.pack(
        HEADER_FORMAT,
        MODEL_BLOB_MAGIC,
        MODEL_BLOB_VERSION,
        int(model_id),
        n_pts,
        n_inner,
        n_bnd,
        int(tgt_pts.shape[0]),
        int(prefix_act[-1]),
        eff_width,
        rz_size,
        int(rz_rank),
        int(rz_color),
        loc_act,
        int(loc_bnd_pt.shape[0]),
        int(loc_tgt_pt.shape[0]),
        spacing,
        int(hypre_policy.coarsen_type),
        int(hypre_policy.interp_type),
        int(hypre_policy.relax_type),
        int(hypre_policy.num_sweeps),
        int(hypre_policy.max_coarse_size),
        int(_KRYLOV_MAP[hypre_policy.krylov]),
        int(solve_policy.maxiter),
        int(hypre_policy.amg_reuse_max_steps),
        int(hypre_policy.gpu_aware_mpi),
        int(hypre_policy.umpire_pool_mb),
        int(bool(trace)),
        0,  # pad0
        float(hypre_policy.relax_weight),
        float(hypre_policy.strong_threshold),
        float(solve_policy.tol),
        float(solve_policy.atol),
        float(hypre_policy.tol_safety_factor),
        float(hypre_policy.amg_refresh_iter_ratio),
    )

    parts = [
        header,
        np.ascontiguousarray(prefix_act, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_to_owner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_to_loc_act, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_to_inner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(pt_kind, dtype=np.int8).tobytes(),
        np.ascontiguousarray(pt_fixed_val, dtype=np.float64).tobytes(),
        loc_act_fes.tobytes(),
        np.ascontiguousarray(loc_act_inner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_act_pt, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_act_packed, dtype=np.int32).tobytes(),
        loc_qn_xi.tobytes(),
        loc_qn_lam.tobytes(),
        loc_ohm_xi.tobytes(),
        loc_amp_lam.tobytes(),
        np.ascontiguousarray(ohm_co, dtype=np.float64).tobytes(),
        np.ascontiguousarray(ohm_base_diag, dtype=np.float64).tobytes(),
        np.ascontiguousarray(loc_bnd_packed, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_bnd_pt, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_bnd_rhs, dtype=np.float64).tobytes(),
        np.ascontiguousarray(loc_tgt_packed, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_tgt_pt, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_tgt_inner, dtype=np.int32).tobytes(),
        np.ascontiguousarray(loc_tgt_lam, dtype=np.float64).tobytes(),
    ]
    return b"".join(parts)
