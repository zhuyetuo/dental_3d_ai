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


def test_retract_lowers_margin(arch):
    """排龈：本牙多出一圈根面（原来是牙龈），牙颈线往根方下移约 depth，别的牙不动；预备体颈缘线随之变低。"""
    from dental_ai.synthetic import retract_gingiva

    mesh, labels = arch
    up = _frame(mesh, labels)
    m2, l2 = retract_gingiva(mesh, labels, "lower", 46, depth=1.5)
    assert len(m2.vertices) == len(mesh.vertices) and len(m2.faces) == len(mesh.faces)
    gained = (l2 == 46) & (labels == 0)
    assert gained.sum() > 20 and ((l2 != labels) == gained).all()
    t0 = labels == 46
    h0 = np.asarray(mesh.vertices)[t0] @ up
    h1 = np.asarray(m2.vertices)[l2 == 46] @ up
    assert h1.min() < h0.min() - 0.4  # 牙颈线起伏大，最低点按各方位中位数算，只看确实往下长了
    teeth = (labels > 0) & (labels != 46)
    assert np.allclose(np.asarray(mesh.vertices)[teeth], np.asarray(m2.vertices)[teeth])
    _, tr0 = simulate_preparation_v2(mesh, labels, "lower", 46)
    _, tr1, l3 = simulate_preparation_v2(mesh, labels, "lower", 46, retract=1.5, return_labels=True)
    assert (l3 == l2).all()
    assert np.median(tr0 @ up) - np.median(tr1 @ up) > 0.8


def test_fill_proximal_consistent(arch):
    """补邻面：只追加本牙顶点 / 三角形，原来的顶点不动，标签长度跟着变。"""
    mesh, labels = arch
    p0, _, l0 = simulate_preparation_v2(mesh, labels, "lower", 46, retract=1.5, return_labels=True)
    p1, tr, l1 = simulate_preparation_v2(mesh, labels, "lower", 46, retract=1.5, fill_proximal=True, return_labels=True)
    assert len(l1) == len(p1.vertices) >= len(p0.vertices)
    assert np.allclose(np.asarray(p1.vertices)[: len(p0.vertices)], np.asarray(p0.vertices))
    assert (l1[len(l0):] == 46).all() and len(tr) > 20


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


def test_anterior_mode_keeps_height(arch):
    """前牙模式：切端沿牙轴截短，不按“朝上的面算咬合面”整颗压低——比后牙做法高，且切端确实磨掉了。"""
    mesh, labels = arch
    up = _frame(mesh, labels)
    t = labels == 41
    top0 = (np.asarray(mesh.vertices)[t] @ up).max()
    tops = {}
    for ant in (False, True):
        prep, truth = simulate_preparation_v2(mesh, labels, "lower", 41, anterior=ant, incisal=1.0, incisal_min_thick=0.0)
        tops[ant] = (np.asarray(prep.vertices)[t] @ up).max()
        assert len(truth) > 20
    assert top0 - tops[True] > 0.9
    assert tops[True] > tops[False]


def test_prep_kw_v2_by_tooth():
    from dental_ai.synthetic import REAL_PREP_KW_V2, prep_kw_v2

    assert prep_kw_v2(11)["anterior"] is True and prep_kw_v2(43)["anterior"] is True
    assert prep_kw_v2(16) == REAL_PREP_KW_V2 and "anterior" not in prep_kw_v2(45)


def test_anterior_margin_on_surface_one_ring(arch):
    """前牙真值颈缘按定义取：每个方位一个点、都在本牙网格顶点上（不混进远处的标签尾巴），绕牙一圈，不补邻面。"""
    from scipy.spatial import cKDTree

    mesh, labels = arch
    up = _frame(mesh, labels)
    prep, truth, lab = simulate_preparation_v2(mesh, labels, "lower", 41, anterior=True, retract=0.75, fill_proximal=True,
                                               return_labels=True)
    assert len(lab) == len(prep.vertices) == len(mesh.vertices)  # 前牙不补邻面：没有追加顶点
    tv = np.asarray(prep.vertices)[lab == 41]
    assert cKDTree(tv).query(truth)[0].max() < 1e-9
    c = tv.mean(0)
    d = truth - c
    u = np.cross(up, [1.0, 0, 0]); u /= np.linalg.norm(u)
    w = np.cross(up, u)
    th = np.sort(np.arctan2(d @ w, d @ u))
    gaps = np.diff(np.concatenate([th, [th[0] + 2 * np.pi]]))
    assert gaps.max() < np.pi / 2  # 绕牙一圈，没有缺一大段
