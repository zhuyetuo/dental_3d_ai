"""评分卡邻接给了牙冠网格时：缝按确定的点量（换采样种子不变、等于表面间真实距离），压进不算颈缘线附近。"""
import numpy as np
import pytest
import trimesh

from dental_ai.crown_quality import proximal

UP = np.array([0., 0., 1.])


def _plane(x: float, z0: float, z1: float, half: float = 0.8):
    v = [[x, -half, z0], [x, half, z0], [x, half, z1], [x, -half, z1]]
    return trimesh.Trimesh(vertices=np.array(v), faces=[[0, 1, 2], [0, 2, 3]], process=False)


def _pts(mesh, seed):
    return np.asarray(trimesh.sample.sample_surface(mesh, 20000, seed=seed)[0])


def test_mesh_gap_exact_and_seed_independent():
    crown = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    plane = _plane(1.02, -0.8, 0.8)
    gaps = [proximal(_pts(crown, s), float(crown.area), plane, UP, mesh=crown)["gap"] for s in range(4)]
    assert max(gaps) - min(gaps) < 0.002
    assert gaps[0] == pytest.approx(0.02, abs=0.003)


def test_mesh_depth_skips_margin_line():
    # 开口的牙冠（颈缘在 z = -0.5），邻牙只在颈缘那一圈和它叠 0.12：颈缘线由预备体定，不算牙冠压进
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    keep = sphere.triangles_center[:, 2] > -0.5
    crown = sphere.submesh([np.flatnonzero(keep)], append=True)
    plane = _plane(0.75, -0.55, -0.35)
    pts = _pts(crown, 0)
    assert proximal(pts, float(crown.area), plane, UP, mesh=crown, margin_band=0.0)["gap"] < -0.05
    assert proximal(pts, float(crown.area), plane, UP, mesh=crown)["gap"] > -0.03
