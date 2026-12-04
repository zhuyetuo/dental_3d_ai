"""CPU-only 冒烟单测：验证三条原生 3D CAD 分支（A: VoxelCrownV2, B: VecSet+DiT, C: NeuralFFD）
的前向输出形状、反向梯度有限性及 torch 延迟导入兼容性（不占用 GPU）。"""

import pytest

torch = pytest.importorskip("torch")


def test_branch_a_voxel_crown_v2_forward_backward():
    from dental_ai.generation.voxel_crown_v2 import build_v2_model, fdi_to_class

    assert fdi_to_class(16) == 5
    assert fdi_to_class(26) == 5
    assert fdi_to_class(46) == 13
    assert fdi_to_class(35) == 12

    model = build_v2_model(f0=8, attn_heads=2, attn_layers=1)
    x = torch.randn(1, 3, 32, 32, 32)
    fdi = torch.tensor([13], dtype=torch.long)
    logit, feat = model(x, fdi)
    assert logit.shape == (1, 4, 32, 32, 32)
    idx = [torch.randint(0, 32, (16, 3))]
    ref = model.refine_points(feat, logit, idx, grid=32)
    pos, nrm = ref[0]
    assert pos.shape == (16, 3) and nrm.shape == (16, 3)
    loss = logit.pow(2).mean() + pos.pow(2).mean() + nrm.pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_branch_b_vecset_vae_and_dit_forward_backward():
    from dental_ai.generation.vecset_dit import build_cond_dit, build_vecset_vae

    vae = build_vecset_vae(n_lat=16, d_lat=8, dim=32, heads=2, depth=2)
    pts = torch.randn(2, 64, 3) * 3.0
    nrm = torch.nn.functional.normalize(torch.randn(2, 64, 3), dim=-1)
    q = torch.randn(2, 32, 3) * 3.0
    pred_sdf, mu, logvar = vae(pts, nrm, q)
    assert pred_sdf.shape == (2, 32)
    assert mu.shape == (2, 16, 8)
    (pred_sdf.pow(2).mean() + mu.pow(2).mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in vae.parameters() if p.grad is not None)

    dit = build_cond_dit(n_lat=16, d_lat=8, dim=32, heads=2, depth=2, n_cond=16)
    z_t = torch.randn(2, 16, 8)
    t = torch.rand(2)
    ctx_pts = torch.randn(2, 48, 3) * 4.0
    ctx_type = torch.randint(0, 3, (2, 48))
    fdi = torch.tensor([5, 13], dtype=torch.long)
    v_pred = dit(z_t, t, ctx_pts, ctx_type, fdi)
    assert v_pred.shape == (2, 16, 8)
    v_pred.pow(2).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in dit.parameters() if p.grad is not None)
    sampled = dit.sample_flow(ctx_pts, ctx_type, fdi, steps=2)
    assert sampled.shape == (2, 16, 8)


def test_branch_c_neural_ffd_forward_backward():
    from dental_ai.generation.neural_ffd import build_neural_ffd, ffd_total_loss

    model = build_neural_ffd(ctrl_grid=6, dim=32, heads=2)
    tv = torch.randn(2, 64, 3) * 3.0
    gt = torch.randn(2, 64, 3) * 3.0
    ctx_pts = torch.randn(2, 48, 3) * 4.0
    ctx_type = torch.randint(0, 3, (2, 48))
    fdi = torch.tensor([5, 12], dtype=torch.long)
    v_out, ctrl, fine = model(tv, ctx_pts, ctx_type, fdi)
    assert v_out.shape == (2, 64, 3)
    assert ctrl.shape == (2, 3, 6, 6, 6)
    loss, parts = ffd_total_loss(v_out, gt, ctrl, fine, ctx_pts, ctx_type)
    loss.backward()
    assert "cd" in parts and "sm" in parts and "occ" in parts
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
