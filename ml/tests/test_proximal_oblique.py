"""评分卡邻接：斜着贴的接触面上，逐格比较会把没穿入的误报成压进；精确复核后按真实情况报。"""
import numpy as np
import pytest
import trimesh

from dental_ai.crown_quality import proximal


def _scene(offset: float):
    # 牙冠：2 mm 方块绕 y 轴转 60°，+x 面的法向和水平面成 60°（接触方向是水平的 x）；
    # 邻牙：和这个面平行的开放平面，沿法向偏 offset（> 0 有缝，< 0 压进）
    rot = trimesh.transformations.rotation_matrix(np.radians(-60), [0, 1, 0])
    crown = trimesh.creation.box(extents=[2., 2., 2.])
    crown.apply_transform(rot)
    n = rot[:3, :3] @ np.array([1., 0., 0.])
    u = rot[:3, :3] @ np.array([0., 1., 0.])
    w = rot[:3, :3] @ np.array([0., 0., 1.])
    c = n * (1.0 + offset)
    half = 0.8
    v = [c - half * u - half * w, c + half * u - half * w, c + half * u + half * w, c - half * u + half * w]
    plane = trimesh.Trimesh(vertices=np.array(v), faces=[[0, 1, 2], [0, 2, 3]], process=False)
    pts = np.asarray(trimesh.sample.sample_surface(crown, 30000, seed=0)[0])
    return pts, float(crown.area), plane


def test_oblique_gap_not_reported_as_penetration():
    pts, area, plane = _scene(0.05)
    assert proximal(pts, area, plane, np.array([0., 0., 1.]), exact=False)["gap"] < -0.03  # 原来的逐格比较：误报压进
    assert proximal(pts, area, plane, np.array([0., 0., 1.]))["gap"] == pytest.approx(0.05, abs=0.01)


def test_oblique_real_penetration_still_reported():
    pts, area, plane = _scene(-0.1)
    # 沿法向压进 0.1 mm，沿水平的接触方向量是 0.1 / cos60° = 0.2 mm
    assert proximal(pts, area, plane, np.array([0., 0., 1.]))["gap"] == pytest.approx(-0.2, abs=0.03)
