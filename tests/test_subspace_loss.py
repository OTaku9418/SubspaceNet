"""子空间正交性/极点模长约束训练损失的单元测试与数值回归测试。

覆盖核心正确性与边界稳定性（全部纯内存运行、不写盘）：
1. 标称 ULA 导向矢量与 SystemModel.steering_vec(nominal=True) 逐点一致；
2. 理想无失配协方差 R_z = A R_S A^H + sigma^2 I 上 orth/proj 辅助项均归零；
3. Us 等价重写与显式 U_n / P_A = A(A^H A)^{-1} A^H 公式在前向与 dL/dRz 梯度上一致；
4. 噪声特征值严格 6 重简并 (lambda_3=...=lambda_8=1.0) 时反向传播梯度有限无 NaN；
5. 极端端射双源 [74.5°, 89.8°] 下 orth/proj 前向与梯度均有限无 NaN；
6. beta=0.0 时 SubspaceRMSPELoss 与 RMSPELoss 前向与梯度逐位一致；
7. 遵循输入张量所在设备（模块级 device 常量被指错也不报错）；
8. batch-sum 可加性（与 RMSPELoss 归约口径一致）；
9. reproduce_array_mismatch 的 checkpoint_tag 向后兼容与多臂隔离及非法参数拦截；
10. root_music_with_selected_roots 与 root_music 逐位一致且选中根模长在 [0, 1)。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import reproduce_array_mismatch as ram
import src.criterions as criterions
from src.criterions import (
    RMSPELoss,
    SubspaceOrthogonalLoss,
    SubspaceRMSPELoss,
    _orthonormalize_columns,
    nominal_ula_steering,
)
from src.models import root_music, root_music_with_selected_roots
from src.system_model import SystemModel, SystemModelParams
from src.utils import set_unified_seed

N = 8
M = 2


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous()
    if t.is_complex():
        t = torch.view_as_real(t)
    t = t.reshape(-1)
    if t.dtype == torch.float64:
        return t.view(torch.int64)
    return t.view(torch.int32)


def _random_hermitian_psd(batch: int, n: int, seed: int = 0, dtype=torch.complex64) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    re = torch.randn(batch, n, n, generator=g, dtype=real_dtype)
    im = torch.randn(batch, n, n, generator=g, dtype=real_dtype)
    K = torch.complex(re, im)
    eye = torch.eye(n, dtype=dtype).unsqueeze(0)
    return torch.matmul(K.conj().transpose(-2, -1), K) + eye


def test_nominal_steering_matches_system_model():
    params = (
        SystemModelParams()
        .set_parameter("N", N)
        .set_parameter("M", M)
        .set_parameter("T", 100)
        .set_parameter("signal_type", "NarrowBand")
    )
    sm = SystemModel(params)
    rng = np.random.default_rng(7)
    doa_np = rng.uniform(-np.pi / 2 + 0.05, np.pi / 2 - 0.05, size=(5, M))
    A_torch = nominal_ula_steering(torch.tensor(doa_np, dtype=torch.float64), num_sensors=N)
    assert A_torch.shape == (5, N, M)
    for b in range(5):
        ref = np.stack([sm.steering_vec(np.array(doa_np[b, m]), nominal=True) for m in range(M)], axis=1)
        got = A_torch[b].numpy()
        assert np.max(np.abs(got - ref)) < 1e-12


@pytest.mark.parametrize("mode", ["orth", "proj"])
def test_subspace_loss_zero_on_ideal_covariance(mode: str):
    doa = torch.deg2rad(torch.tensor([[-42.3, 18.7], [-70.0, 62.5], [-10.0, 12.0]], dtype=torch.float64))
    A = nominal_ula_steering(doa, num_sensors=N).to(torch.complex64)
    # 两个不同功率的非相干源 + 各向同性白噪，理想信号子空间精确等于 col(A)
    Rs = torch.diag(torch.tensor([10.0, 5.0], dtype=torch.complex64)).unsqueeze(0).expand(3, -1, -1)
    eye = torch.eye(N, dtype=torch.complex64).unsqueeze(0)
    Rz = A @ Rs @ A.conj().transpose(-2, -1) + eye

    loss_fn = SubspaceOrthogonalLoss(mode=mode)
    val = loss_fn(Rz, doa)
    assert val.item() < 1e-5, f"mode={mode}: 理想协方差上子空间正交损失应归零，实得 {val.item()}"


@pytest.mark.parametrize("mode", ["orth", "proj"])
def test_us_formulation_matches_explicit_un_and_pa(mode: str):
    doa = torch.deg2rad(torch.tensor([[-35.0, 22.0], [-5.0, 48.0], [-65.0, -25.0]], dtype=torch.float64))
    # 用 float64/complex128 检验解析等价与梯度精度
    Rz_a = _random_hermitian_psd(batch=3, n=N, seed=11, dtype=torch.complex128).requires_grad_(True)
    Rz_b = Rz_a.detach().clone().requires_grad_(True)

    got_loss = SubspaceOrthogonalLoss(mode=mode)(Rz_a, doa)
    got_loss.backward()

    # 显式按定义基于 U_n 与 A / P_A = A (A^H A)^{-1} A^H 计算
    _, evecs = torch.linalg.eigh(Rz_b)
    Un = evecs[:, :, : N - M]  # 升序前 N-M 列为噪声子空间
    A = nominal_ula_steering(doa, num_sensors=N)
    if mode == "orth":
        UnH_A = Un.conj().transpose(-2, -1) @ A
        ref_loss = ((UnH_A.real.square() + UnH_A.imag.square()).sum(dim=(-2, -1)) / (N * M)).sum()
    else:
        AhA_inv = torch.linalg.inv(A.conj().transpose(-2, -1) @ A)
        P_A = A @ AhA_inv @ A.conj().transpose(-2, -1)
        F_n = Un @ Un.conj().transpose(-2, -1)
        # Tr(U_n^H P_A U_n) = Tr(P_A U_n U_n^H)
        tr = torch.einsum("bij,bji->b", P_A, F_n).real
        ref_loss = (tr / M).sum()
    ref_loss.backward()

    assert torch.allclose(got_loss.detach(), ref_loss.detach(), atol=1e-10, rtol=1e-10)
    assert torch.allclose(Rz_a.grad, Rz_b.grad, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("mode", ["orth", "proj"])
def test_gradient_finite_under_degenerate_noise_floor(mode: str):
    """6 个噪声特征值严格简并 (=1.0) 且偏离真值 (loss > 0, 非零梯度) 时必须无 NaN。"""
    doa_true = torch.deg2rad(torch.tensor([[-30.0, 25.0], [10.0, 55.0]], dtype=torch.float64))
    doa_shifted = torch.deg2rad(torch.tensor([[-22.0, 31.0], [18.0, 46.0]], dtype=torch.float64))
    A_s = nominal_ula_steering(doa_shifted, num_sensors=N).to(torch.complex64)
    Rs = torch.diag(torch.tensor([12.0, 6.0], dtype=torch.complex64)).unsqueeze(0).expand(2, -1, -1)
    Rz = (A_s @ Rs @ A_s.conj().transpose(-2, -1) + torch.eye(N, dtype=torch.complex64).unsqueeze(0))
    Rz = Rz.detach().requires_grad_(True)

    loss = SubspaceOrthogonalLoss(mode=mode)(Rz, doa_true)
    assert loss.item() > 0.05, "偏离真值时损失应显著大于 0，否则测不到非平凡梯度"
    loss.backward()
    assert Rz.grad is not None
    assert torch.isfinite(Rz.grad.real).all() and torch.isfinite(Rz.grad.imag).all()
    assert Rz.grad.abs().max().item() > 1e-4


@pytest.mark.parametrize("mode", ["orth", "proj"])
def test_endfire_closely_spaced_stability(mode: str):
    """极端端射且满足 gap=15° 的近距信源 [74.5°, 89.8°]（Δsinθ≈0.036）下无 NaN/Inf。"""
    doa = torch.deg2rad(torch.tensor([[74.5, 89.8], [-89.7, -74.2]], dtype=torch.float64))
    # 模拟 training.py 给 DOA 挂 requires_grad=True 的历史写法
    doa_var = doa.clone().requires_grad_(True)
    Rz = _random_hermitian_psd(batch=2, n=N, seed=23, dtype=torch.complex64).requires_grad_(True)

    loss = SubspaceOrthogonalLoss(mode=mode)(Rz, doa_var)
    assert torch.isfinite(loss)
    loss.backward()
    assert Rz.grad is not None
    assert torch.isfinite(Rz.grad.real).all() and torch.isfinite(Rz.grad.imag).all()
    assert doa_var.grad is None, "真实角度标签应已 detach，不应对 DOA 产生梯度"


@pytest.mark.parametrize("mode", ["orth", "proj"])
def test_beta_zero_matches_rmspe_bitwise(mode: str):
    set_unified_seed(17)
    doa = torch.rand(8, M, dtype=torch.float64) * np.pi - np.pi / 2
    pred_a = (torch.rand(8, M, dtype=torch.float32) * np.pi - np.pi / 2).requires_grad_(True)
    pred_b = pred_a.detach().clone().requires_grad_(True)
    Rz = _random_hermitian_psd(batch=8, n=N, seed=31, dtype=torch.complex64).requires_grad_(True)

    loss_ref = RMSPELoss()(pred_a, doa)
    loss_ref.backward()

    loss_new, l_rmspe, l_sub = SubspaceRMSPELoss(beta=0.0, mode=mode)(
        pred_b, doa, Rz, return_components=True
    )
    loss_new.backward()

    assert torch.equal(_bits(loss_ref), _bits(loss_new))
    assert torch.equal(_bits(loss_ref), _bits(l_rmspe))
    assert torch.equal(_bits(pred_a.grad), _bits(pred_b.grad))
    assert Rz.grad is None, "beta=0.0 时不应沿辅助子空间分支给 Rz 反传梯度"
    assert torch.isfinite(l_sub) and l_sub.item() >= 0.0


def test_subspace_loss_follows_tensor_device():
    orig = criterions.device
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        doa = torch.rand(4, M, device=dev, dtype=torch.float64) * np.pi - np.pi / 2
        pred = torch.rand(4, M, device=dev, dtype=torch.float32) * np.pi - np.pi / 2
        Rz = _random_hermitian_psd(batch=4, n=N, seed=5, dtype=torch.complex64).to(dev)
        crit = SubspaceRMSPELoss(beta=0.2, mode="orth")
        expected = crit(pred, doa, Rz).item()
        criterions.device = torch.device("cpu")
        got = crit(pred, doa, Rz).item()
        assert abs(got - expected) < 1e-6
    finally:
        criterions.device = orig


@pytest.mark.parametrize("mode", ["orth", "proj"])
def test_batch_sum_additivity(mode: str):
    doa = torch.deg2rad(
        torch.tensor([[-40.0, 20.0], [-10.0, 50.0], [5.0, 70.0], [-75.0, 15.0]], dtype=torch.float64)
    )
    Rz = _random_hermitian_psd(batch=4, n=N, seed=9, dtype=torch.complex64)
    crit = SubspaceOrthogonalLoss(mode=mode)
    batched = crit(Rz, doa).item()
    summed = sum(crit(Rz[i : i + 1], doa[i : i + 1]).item() for i in range(4))
    assert abs(batched - summed) < 1e-5


def test_checkpoint_tag_and_loss_config_validation():
    # 老 loss (rmspe) 保持与历史权重名逐字一致
    legacy = ram.checkpoint_tag("gain_phase", 0.5, arch="base", seed=1234, loss="rmspe", beta=0.0, epochs=40)
    assert legacy == "gain_phase_severity_u=0p5_base_s1234"
    legacy_smoke = ram.checkpoint_tag("gain_phase", 0.5, arch="res", seed=2024, loss="rmspe", beta=0.0, smoke=True)
    assert legacy_smoke == "gain_phase_severity_u=0p5_res_s2024_smoke"

    # 新 loss 完整隔离 loss / beta / epochs / val_metric / smoke
    t_orth = ram.checkpoint_tag(
        "gain_phase", 0.5, arch="base", seed=1234, loss="subspace_orth", beta=0.1, epochs=40, val_metric="total"
    )
    assert t_orth == "gain_phase_severity_u=0p5_base_s1234_subspace_orth_b0p1_ep40"
    t_orth_valrmspe = ram.checkpoint_tag(
        "gain_phase", 0.5, arch="base", seed=1234, loss="subspace_orth", beta=0.1, epochs=40, val_metric="rmspe"
    )
    assert t_orth_valrmspe == "gain_phase_severity_u=0p5_base_s1234_subspace_orth_b0p1_ep40_valrmspe"
    t_proj_80 = ram.checkpoint_tag(
        "gain_phase", 0.5, arch="base", seed=1234, loss="subspace_proj", beta=0.5, epochs=80, val_metric="total"
    )
    assert t_proj_80 == "gain_phase_severity_u=0p5_base_s1234_subspace_proj_b0p5_ep80"
    assert len({legacy, t_orth, t_orth_valrmspe, t_proj_80}) == 4

    # 参数解析与非法组合拦截
    assert ram.resolve_loss_config("rmspe", None, "total") == ("rmspe", 0.0, "total")
    assert ram.resolve_loss_config("subspace_orth", None, "total") == ("subspace_orth", 0.1, "total")
    assert ram.resolve_loss_config("subspace_proj", 0.0, "rmspe") == ("subspace_proj", 0.0, "rmspe")
    with pytest.raises(ValueError):
        ram.resolve_loss_config("rmspe", 0.1, "total")
    with pytest.raises(ValueError):
        ram.resolve_loss_config("subspace_orth", -0.05, "total")


def test_root_music_with_selected_roots_bitwise_matches_root_music():
    Rz = _random_hermitian_psd(batch=6, n=N, seed=42, dtype=torch.complex64)
    doa_ref, all_ref, roots_ref = root_music(Rz, M, 6)
    doa_new, all_new, roots_new, selected = root_music_with_selected_roots(Rz, M, 6)

    assert torch.equal(_bits(doa_ref), _bits(doa_new))
    assert torch.equal(_bits(all_ref), _bits(all_new))
    assert torch.equal(_bits(roots_ref), _bits(roots_new))
    assert selected.shape == (6, M)
    mags = torch.abs(selected)
    assert torch.all((mags >= 0.0) & (mags < 1.0))


@pytest.mark.parametrize("num_sources", [2, 3])
def test_orthonormalize_columns_matches_qr_projector_even_at_endfire(num_sources: int):
    if num_sources == 2:
        doa = torch.deg2rad(
            torch.tensor([[-40.0, 20.0], [74.5, 89.8], [-89.7, -74.2]], dtype=torch.float64)
        )
    else:
        doa = torch.deg2rad(
            torch.tensor([[-50.0, 5.0, 60.0], [55.0, 74.5, 89.8]], dtype=torch.float64)
        )
    A = nominal_ula_steering(doa, num_sensors=N)
    Q_mgs = _orthonormalize_columns(A)
    Q_qr, _ = torch.linalg.qr(A, mode="reduced")

    eye = torch.eye(num_sources, dtype=A.dtype).unsqueeze(0)
    ortho_err = (Q_mgs.conj().transpose(-2, -1) @ Q_mgs - eye).abs().max().item()
    P_mgs = Q_mgs @ Q_mgs.conj().transpose(-2, -1)
    P_qr = Q_qr @ Q_qr.conj().transpose(-2, -1)
    proj_err = (P_mgs - P_qr).abs().max().item()

    assert ortho_err < 1e-13, f"M={num_sources}: ||Q^H Q - I|| = {ortho_err:.3e}"
    assert proj_err < 1e-13, f"M={num_sources}: ||P_mgs - P_qr|| = {proj_err:.3e}"


def test_training_params_cosine_scheduler_trajectory():
    """CosineAnnealingLR 从 lr=1e-3 经 80 轮平滑衰减到 eta_min=1e-5，默认 StepLR 保持兼容。"""
    from src.models import ModelGenerator
    from src.training import TrainingParams

    params = (
        SystemModelParams()
        .set_parameter("N", N)
        .set_parameter("M", M)
        .set_parameter("T", 100)
        .set_parameter("snr", 10)
        .set_parameter("signal_type", "NarrowBand")
        .set_parameter("signal_nature", "non-coherent")
    )
    mg = (
        ModelGenerator()
        .set_model_type("SubspaceNet")
        .set_diff_method("root_music")
        .set_tau(8)
        .set_model(params)
    )

    # 默认 step 调度向后兼容
    tp_step = (
        TrainingParams()
        .set_epochs(80)
        .set_model(model=mg)
        .set_optimizer("Adam", learning_rate=1e-3, weight_decay=1e-9)
        .set_schedular(80, 0.2)
    )
    assert isinstance(tp_step.schedular, torch.optim.lr_scheduler.StepLR)

    # cosine 调度按 T_max=80 平滑降到 1e-5
    tp_cos = (
        TrainingParams()
        .set_epochs(80)
        .set_model(model=mg)
        .set_optimizer("Adam", learning_rate=1e-3, weight_decay=1e-9)
        .set_schedular(scheduler_type="cosine", eta_min=1e-5)
    )
    assert isinstance(tp_cos.schedular, torch.optim.lr_scheduler.CosineAnnealingLR)
    lrs = [tp_cos.optimizer.param_groups[0]["lr"]]
    for _ in range(80):
        tp_cos.optimizer.step()
        tp_cos.schedular.step()
        lrs.append(tp_cos.optimizer.param_groups[0]["lr"])
    assert abs(lrs[0] - 1e-3) < 1e-12
    assert abs(lrs[40] - 0.5 * (1e-3 + 1e-5)) < 1e-10
    assert abs(lrs[80] - 1e-5) < 1e-12
    assert all(lrs[i] >= lrs[i + 1] - 1e-15 for i in range(80))

    with pytest.raises(ValueError):
        tp_cos.set_schedular(scheduler_type="unknown")
    with pytest.raises(ValueError):
        tp_cos.set_schedular(scheduler_type="cosine", eta_min=-1e-5)
    with pytest.raises(ValueError):
        tp_cos.set_schedular(scheduler_type="step", hold_epochs=10)
    with pytest.raises(ValueError):
        tp_cos.set_schedular(scheduler_type="cosine", hold_epochs=80)

    # WSD (hold_epochs=50 + 30 ep cosine) 轨迹：前 50 轮恒定 1e-3，第 65 轮中点，第 80 轮达 1e-5
    tp_wsd = (
        TrainingParams()
        .set_epochs(80)
        .set_model(model=mg)
        .set_optimizer("Adam", learning_rate=1e-3, weight_decay=1e-9)
        .set_schedular(scheduler_type="cosine", eta_min=1e-5, hold_epochs=50)
    )
    wsd_lrs = [tp_wsd.optimizer.param_groups[0]["lr"]]
    for _ in range(80):
        tp_wsd.optimizer.step()
        tp_wsd.schedular.step()
        wsd_lrs.append(tp_wsd.optimizer.param_groups[0]["lr"])
    assert all(abs(lr - 1e-3) < 1e-12 for lr in wsd_lrs[:51])
    assert abs(wsd_lrs[65] - 0.5 * (1e-3 + 1e-5)) < 1e-10
    assert abs(wsd_lrs[80] - 1e-5) < 1e-12
    assert all(wsd_lrs[i] >= wsd_lrs[i + 1] - 1e-15 for i in range(80))


def test_scheduler_config_and_checkpoint_tag_isolation():
    """默认 step(80,0.2) 权重名零改动，非默认调度追加独立后缀防串用。"""
    import reproduce_array_mismatch as ram

    assert ram.resolve_scheduler_config() == ("step", 80, 0.2, 1e-5, 0)
    assert ram.resolve_scheduler_config("cosine", min_lr=1e-5) == ("cosine", 80, 0.2, 1e-5, 0)
    assert ram.resolve_scheduler_config("cosine", min_lr=1e-5, hold_epochs=50, epochs=80) == (
        "cosine", 80, 0.2, 1e-5, 50
    )
    with pytest.raises(ValueError):
        ram.resolve_scheduler_config("cosine", min_lr=1e-2)
    with pytest.raises(ValueError):
        ram.resolve_scheduler_config("step", sched_step=0)
    with pytest.raises(ValueError):
        ram.resolve_scheduler_config("step", sched_gamma=1.5)
    with pytest.raises(ValueError):
        ram.resolve_scheduler_config("step", hold_epochs=10)
    with pytest.raises(ValueError):
        ram.resolve_scheduler_config("cosine", hold_epochs=80, epochs=80)

    # 历史缓存 100% 兼容
    assert (
        ram.checkpoint_tag("gain_phase", 1.0, "base", 1234, loss="rmspe", epochs=80)
        == "gain_phase_severity_u=1p0_base_s1234"
    )
    assert (
        ram.checkpoint_tag(
            "gain_phase", 1.0, "base", 1234,
            loss="subspace_proj", beta=0.25, epochs=80,
        )
        == "gain_phase_severity_u=1p0_base_s1234_subspace_proj_b0p25_ep80"
    )
    # Cosine 调度隔离
    assert (
        ram.checkpoint_tag(
            "gain_phase", 1.0, "base", 1234,
            loss="subspace_proj", beta=0.25, epochs=80,
            scheduler="cosine", min_lr=1e-5,
        )
        == "gain_phase_severity_u=1p0_base_s1234_subspace_proj_b0p25_ep80_cos_min1em05"
    )
    # WSD (hold_epochs=50) 隔离
    assert (
        ram.checkpoint_tag(
            "gain_phase", 1.0, "base", 1234,
            loss="subspace_proj", beta=0.25, epochs=80,
            scheduler="cosine", min_lr=1e-5, hold_epochs=50,
        )
        == "gain_phase_severity_u=1p0_base_s1234_subspace_proj_b0p25_ep80_cos_h50_min1em05"
    )
    # rmspe + cosine 也不碰撞旧缓存
    assert (
        ram.checkpoint_tag(
            "gain_phase", 1.0, "base", 1234,
            loss="rmspe", epochs=80, scheduler="cosine", min_lr=1e-5,
        )
        == "gain_phase_severity_u=1p0_base_s1234_ep80_cos_min1em05"
    )
    # 自定义 StepLR 同样隔离
    assert (
        ram.checkpoint_tag(
            "gain_phase", 1.0, "base", 1234,
            loss="subspace_proj", beta=0.25, epochs=80,
            scheduler="step", sched_step=30, sched_gamma=0.5,
        )
        == "gain_phase_severity_u=1p0_base_s1234_subspace_proj_b0p25_ep80_step30g0p5"
    )


def test_spacing_mode_additive_vs_scaled():
    """验证 spacing_mode='additive' (x_m = m*d + δ_m) 与 'scaled' ((d+δ_m)*m) 的公式与缓存隔离。"""
    import reproduce_array_mismatch as ram
    from src.system_model import SystemModel, SystemModelParams, mismatch_suffix

    theta = np.array([0.4])
    p_scaled = (
        SystemModelParams()
        .set_parameter("N", 8).set_parameter("M", 2).set_parameter("T", 100)
        .set_parameter("eta", 0.1).set_parameter("bias", 0.0)
        .set_parameter("spacing_mode", "scaled")
    )
    p_add = (
        SystemModelParams()
        .set_parameter("N", 8).set_parameter("M", 2).set_parameter("T", 100)
        .set_parameter("eta", 0.1).set_parameter("bias", 0.0)
        .set_parameter("spacing_mode", "additive")
    )
    assert mismatch_suffix(p_scaled) == ""
    assert mismatch_suffix(p_add) == "_pos=additive"

    # 用同一个随机种子抽出完全相同的 mis_distance, 检验相位公式
    np.random.seed(2026)
    sv_scaled = SystemModel(p_scaled).steering_vec(theta)
    np.random.seed(2026)
    sv_add = SystemModel(p_add).steering_vec(theta)
    np.random.seed(2026)
    _bias = np.random.uniform(low=0.0, high=0.0, size=1)
    delta = np.random.uniform(low=-0.1, high=0.1, size=8)
    _noise = np.sqrt(0.0) * np.random.randn(8)
    m = np.arange(8, dtype=float)
    exp_scaled = np.exp(-2j * np.pi * (0.5 + delta) * m * np.sin(theta))
    exp_add = np.exp(-2j * np.pi * (0.5 * m + delta) * np.sin(theta))
    np.testing.assert_allclose(sv_scaled, exp_scaled, atol=1e-12)
    np.testing.assert_allclose(sv_add, exp_add, atol=1e-12)
    # 确认 m=0 在 scaled 下相位恒 0, 在 additive 下允许独立偏移 δ_0
    assert abs(np.angle(sv_scaled[0])) < 1e-12
    assert abs(np.angle(sv_add[0]) - np.angle(exp_add[0])) < 1e-12
    assert not np.allclose(sv_scaled, sv_add)

    # eta=0 时两者逐位一致
    p_z_scaled = ram.params_for("spacing", 0.0)
    p_z_add = ram.params_for("spacing_pos", 0.0)
    assert p_z_add.spacing_mode == "additive"
    assert p_z_add.shared_array_mismatch is False
    np.random.seed(7)
    sv0_s = SystemModel(p_z_scaled).steering_vec(theta)
    np.random.seed(7)
    sv0_a = SystemModel(p_z_add).steering_vec(theta)
    np.testing.assert_array_equal(sv0_s, sv0_a)

    # 非法 spacing_mode 报错
    p_bad = SystemModelParams().set_parameter("N", 8).set_parameter("M", 2).set_parameter("spacing_mode", "bad")
    with pytest.raises(ValueError):
        SystemModel(p_bad).steering_vec(theta)

    # 权重名与原 spacing 隔离
    assert ram.checkpoint_tag("spacing_pos", 0.05, "base", 1234) == "spacing_pos_eta=0p05_base_s1234"
    assert (
        ram.checkpoint_tag("spacing_pos", 0.05, "base", 1234, loss="subspace_proj", beta=0.25, epochs=80)
        == "spacing_pos_eta=0p05_base_s1234_subspace_proj_b0p25_ep80"
    )

    # spacing_pos_shared (shared_array_mismatch=True + additive) 完整隔离
    p_shared = ram.params_for("spacing_pos_shared", 0.10)
    assert p_shared.spacing_mode == "additive"
    assert p_shared.shared_array_mismatch is True
    assert mismatch_suffix(p_shared) == "_sg=0p0_sphi=0p0_share=1_pos=additive"
    assert ram.datasets_dir("spacing_pos_shared") != ram.datasets_dir("spacing_pos")
    assert (
        ram.checkpoint_tag("spacing_pos_shared", 0.10, "base", 1234)
        == "spacing_pos_shared_eta=0p1_base_s1234"
    )




