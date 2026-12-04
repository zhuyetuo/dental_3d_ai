"""第二版预备体模拟（simulate_preparation_v2）在合成牙弓上的基本性质。"""
import numpy as np
import pytest

from dental_ai.synthetic import _gsmooth, simulate_preparation_v2, synthetic_arch


@pytest.fixture(scope="module")
def arch():
    return synthetic_arch("lower", resolution=0.3, band=9.0)


def _frame(mesh, labels):
    from dental_ai.geometry import estimate_arch_frame

    return estimate_arch_frame(mesh, labels, "lower").occlusal


def test_v2_keeps_topology_and_reduces(arch):
    mesh, labels = arch
    prep, truth = simulate_preparation_v2(mesh, labels, "lower", 46, occlusal=1.5, axial=0.8)
    assert len(prep.vertices) == len(mesh.vertices)
    assert len(truth) > 20
    up = _frame(mesh, labels)
    t = labels == 46
    v0, v1 = np.asarray(mesh.vertices)[t], np.asarray(prep.vertices)[t]
    # 咬合面磨低了：最高点至少低 1 mm
    assert (v0 @ up).max() - (v1 @ up).max() > 1.0
    # 其他牙一点没动
    other = (labels != 46)
    assert np.allclose(np.asarray(mesh.vertices)[other], np.asarray(prep.vertices)[other])


def test_v2_no_outward_growth(arch):
    """磨牙只会往里收：每个顶点到牙轴的水平距离不变大（容许 0.05 mm 平滑误差）。"""
    mesh, labels = arch
    prep, _ = simulate_preparation_v2(mesh, labels, "lower", 46)
    up = _frame(mesh, labels)
    t = labels == 46
    v0, v1 = np.asarray(mesh.vertices)[t], np.asarray(prep.vertices)[t]
    ax = v0.mean(0)

    def rad(p):
        d = p - ax
        return np.linalg.norm(d - np.outer(d @ up, up), axis=1)

    assert (rad(v1) - rad(v0)).max() < 0.05


def test_v2_flatter_occlusal_than_flatten0(arch):
    """flatten=1 的咬合面高度起伏比 flatten=0 小。"""
    mesh, labels = arch
    up = _frame(mesh, labels)
    t = labels == 46
    spread = []
    for fl in (0.0, 1.0):
        prep, _ = simulate_preparation_v2(mesh, labels, "lower", 46, flatten=fl, flatten_sigma=2.0)
        h = np.asarray(prep.vertices)[t] @ up
        top = h > np.percentile(h, 80)
        spread.append(np.std(h[top]))
    assert spread[1] < spread[0]


def test_gsmooth_constant_and_resolution_free():
    rng = np.random.default_rng(0)
    p = rng.uniform(-5, 5, (4000, 3))
    out = _gsmooth(p, np.full(len(p), 3.0), p[:50], sigma=1.0)
    assert np.allclose(out, 3.0)
    # 线性场在内部点上基本保持（对称加权）
    val = p[:, 0] * 2.0
    q = rng.uniform(-2, 2, (50, 3))
    out = _gsmooth(p, val, q, sigma=0.8)
    assert np.abs(out - q[:, 0] * 2.0).max() < 0.35
