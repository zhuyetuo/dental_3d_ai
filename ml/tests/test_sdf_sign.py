"""sdf_crown._poisson_sign：开口浅壳、法线朝里时也不能内外标反。"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dental_ai.generation import sdf_crown as sc  # noqa: E402


def _cap(zmin: float, r: float = 5.0, n: int = 40000):
    """球冠（只留 y > zmin*r 的部分），模拟开口牙面。"""
    v = np.random.default_rng(0).normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    v = v[v[:, 1] > zmin]
    return torch.tensor(v * r, dtype=torch.float32), torch.tensor(v, dtype=torch.float32)


@pytest.mark.parametrize("zmin", [-1.0, 0.0, 0.3])
@pytest.mark.parametrize("flip_normals", [False, True])
def test_outside_is_positive(zmin, flip_normals):
    old = sc.GRID
    sc.set_grid(64)
    try:
        p, n = _cap(zmin)
        s = sc._poisson_sign(p, -n if flip_normals else n, "cpu")
        g = sc.GRID - 1
        assert all(float(s[i, j, k]) > 0 for i in (0, g) for j in (0, g) for k in (0, g))
        # 壳顶往里 1 mm 在内部，往外 1 mm 在外部
        at = lambda y: float(s[sc.GRID // 2, int((y + sc.HALF) / sc.VOX), sc.GRID // 2])  # noqa: E731
        assert at(4.0) < 0 < at(6.0)
    finally:
        sc.set_grid(old)
