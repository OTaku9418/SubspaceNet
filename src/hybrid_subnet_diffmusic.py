"""Scheme 1: Physically Parameterized Hybrid SubspaceNet + Diff-MUSIC.

Decouples covariance denoising (SubspaceNet CNN) from physical array manifold
calibration (Diff-MUSIC physical parameters ``zeta = (p_hat, g_hat)``):

1. Frozen-CNN modes (zero CNN weight updates):
   - Unsupervised: pass frozen ``SubspaceNet`` noise subspaces ``U_N(R_z)`` to
     ``Diff-MUSIC (L_UL+nodil)`` to calibrate physical parameters with zero labels.
   - Supervised: pass frozen ``U_N(R_z)`` to ``Diff-MUSIC (L_SL,P)``.

2. Physically-Aligned Hybrid Co-Adaptation (``train_hybrid_subnet_diffmusic_batched``):
   - Stage 1: Lock physical array manifold ``(p_hat, g_hat)`` via fast
     ``Diff-MUSIC (L_SL,P)`` on raw ``X_cal`` (keeps physical coordinates uncorrupted
     by the pre-trained CNN's nominal-ULA bias).
   - Stage 2a: Adapt ``BatchedSubspaceNet`` directly to the locked physical manifold
     using Algorithm-2 differentiable MUSIC RMSPE loss (computed strictly through
     the complementary signal subspace ``U_s`` via ``||U_N^H a||^2 = 1 - ||U_s^H a||^2``
     so ``dL/dU_N == 0`` identically) plus physical-manifold ``SubspaceProj(p_hat, g_hat)``
     and ``L2-SP`` regularization.
   - Stage 2b (``Hybrid-Gated``): Select per-array convex covariance fusion weight
     ``w_k in [0, 1]`` for ``R_hyb = (1 - w_k) R_z_norm + w_k R_x_norm`` minimizing
     actual DOA RMSPE on an internal calibration validation split (zero test leakage).
   - Inference: Algorithm 2 ``predict_diff_music_batched`` on ``U_N(R_hyb)`` with
     calibrated physical manifold ``(p_hat, g_hat)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import torch

from src.criterions import _orthonormalize_columns
from src.diff_music import (
    DiffMusicConfig,
    _diff_music_doas_from_spectrum,
    build_steering_for_sample_angles,
    build_steering_from_pos,
    calibrate_diff_music_batched,
    noise_subspace_from_cov,
    predict_diff_music_batched,
)
from src.models import SubspaceNet
from src.subnet_finetune import (
    BatchedSubspaceNet,
    _l2_sp_penalty_sum,
    _per_array_grad_clip,
)


@dataclass
class HybridConfig:
    """Configuration for Scheme-1 Hybrid SubspaceNet + Diff-MUSIC."""

    tau: int = 8
    n_sensors: int = 8
    n_sources: int = 2
    d_lambda: float = 0.5
    sign: int = -1
    calibrate_pos: bool = True
    calibrate_gain: bool = False
    # Stage 1 (Diff-MUSIC physical lock on raw X_cal)
    init_epochs: int = 160
    init_lr: float = 1e-2
    init_batch_size: int = 64
    # Stage 2a (CNN adaptation to locked physical manifold via Alg-2 RMSPE + physical proj)
    epochs: int = 50
    batch_size: int = 128
    lr_cnn: float = 5e-4
    lr_cnn_min: float = 2e-5
    l2_sp: float = 5e-4
    proj_beta: float = 0.25
    grad_clip: float = 5.0
    dropout_p: float = 0.2
    train_grid_step_deg: float = 0.5
    train_window_half_deg: float = 3.0
    min_peak_sep_deg: float = 4.0
    softmax_temp: float = 5.0
    # Stage 2b (Internal val DOA-RMSPE gate selection for R_hyb = (1 - w) R_z + w R_x)
    val_frac: float = 0.15
    gate_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97, 1.0)
    # Diff-MUSIC inference readout
    eval_grid_step_deg: float = 0.25
    window_half_deg_eval: float = 1.5


def _trace_normalize_cov(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Hermitize and normalize ``R (..., N, N)`` so average diagonal entry equals 1."""
    R_h = 0.5 * (R + R.conj().transpose(-1, -2))
    tr_mean = R_h.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1, keepdim=True).unsqueeze(-1)
    return R_h / tr_mean.clamp_min(eps)


def compute_empirical_cov_normalized(X_np: np.ndarray, device: str = "cuda") -> torch.Tensor:
    """Compute trace-normalized Hermitian sample covariances ``(..., N, N)`` in complex128."""
    X_t = torch.as_tensor(X_np, dtype=torch.complex128, device=device)
    T = float(X_t.shape[-1])
    R_x = torch.matmul(X_t, X_t.conj().transpose(-1, -2)) / T
    return _trace_normalize_cov(R_x)


def extract_frozen_subnet_covs(
    X_ac: torch.Tensor,
    state_dict: dict[str, torch.Tensor],
    tau: int,
    n_sources: int,
    device: str = "cuda",
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen ``SubspaceNet`` on ``X_ac (K, S, tau, 2N, N)`` -> ``(Rz_norm, U_N)``."""
    dev = torch.device(device)
    model = SubspaceNet(tau=tau, M=n_sources, diff_method="root_music").to(dev)
    model.load_state_dict(state_dict)
    model.eval()

    K, S, _, two_N, N = X_ac.shape
    flat = X_ac.reshape(K * S, tau, two_N, N)
    rz_chunks = []
    with torch.no_grad():
        for st in range(0, K * S, batch_size):
            ed = min(st + batch_size, K * S)
            xb = flat[st:ed].to(device=dev, dtype=torch.float32)
            x = model.anti_rectifier(model.conv1(xb))
            x = model.anti_rectifier(model.conv2(x))
            x = model.anti_rectifier(model.conv3(x))
            x = model.anti_rectifier(model.deconv2(x))
            x = model.anti_rectifier(model.deconv3(x))
            x = model.DropOut(x)
            Rx = model.deconv4(x)
            Rx_v = Rx.view(Rx.size(0), two_N, N)
            Kx = torch.complex(Rx_v[:, :N, :], Rx_v[:, N:, :]).to(torch.complex128)
            eye = torch.eye(N, device=dev, dtype=torch.complex128).unsqueeze(0)
            # Matches src.utils.gram_diagonal_overload (K^H K + I)
            Rz = torch.matmul(Kx.conj().transpose(-2, -1), Kx) + eye
            rz_chunks.append(_trace_normalize_cov(Rz))

    Rz_all = torch.cat(rz_chunks, dim=0).reshape(K, S, N, N)
    U_N_all = noise_subspace_from_cov(Rz_all, n_sources)
    return Rz_all, U_N_all


def physical_subspace_loss_per_array(
    R_cov: torch.Tensor,
    theta_rad: torch.Tensor,
    pos_lambda: torch.Tensor,
    gain_complex: torch.Tensor | None = None,
    sign: int = -1,
    slp_weight: float = 0.0,
    eps: float = 1e-7,
    U_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Physical-manifold subspace projection + optional complementary log-MUSIC loss.

    Strictly differentiates through signal subspace ``U_s`` (``dL/dU_N == 0``)
    so ``torch.linalg.eigh`` never encounters degenerate noise-floor gradients.
    """
    K, B, N, _ = R_cov.shape
    M = int(theta_rad.shape[-1])
    if U_s is None:
        R_h = 0.5 * (R_cov + R_cov.conj().transpose(-1, -2))
        _, eigvecs = torch.linalg.eigh(R_h)
        U_s = eigvecs[..., :, -M:]

    A_phys = build_steering_for_sample_angles(
        pos_lambda, theta_rad, sign=sign, gain_complex=gain_complex
    )

    Q_A = _orthonormalize_columns(A_phys.reshape(K * B, N, M)).reshape(K, B, N, M)
    proj_q = torch.matmul(U_s.conj().transpose(-2, -1), Q_A)
    sig_e = (proj_q.real.square() + proj_q.imag.square()).sum(dim=(-2, -1))
    l_proj = torch.clamp(1.0 - sig_e / float(M), min=0.0)

    if slp_weight > 0.0:
        proj_a = torch.matmul(U_s.conj().transpose(-2, -1), A_phys)
        col_sig_e = (proj_a.real.square() + proj_a.imag.square()).sum(dim=-2)
        denom = (1.0 - col_sig_e).clamp_min(eps)
        l_slp = torch.log(denom).mean(dim=-1)
        l_tot = l_proj + float(slp_weight) * l_slp
    else:
        l_tot = l_proj

    return l_tot.mean(dim=-1), l_proj.mean(dim=-1)


def _per_array_rmspe_rad(est_rad: torch.Tensor, true_rad: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant RMSPE in radians averaged over ``B`` -> shape ``(K,)``."""
    M = int(true_rad.shape[-1])
    if M == 1:
        d = torch.remainder(est_rad - true_rad + math.pi / 2.0, math.pi) - math.pi / 2.0
        return torch.sqrt((d * d).mean(dim=-1) + 1e-12).mean(dim=-1)
    if M == 2:
        d0 = torch.remainder(est_rad - true_rad + math.pi / 2.0, math.pi) - math.pi / 2.0
        d1 = torch.remainder(torch.flip(est_rad, dims=[-1]) - true_rad + math.pi / 2.0, math.pi) - math.pi / 2.0
        e0 = torch.sqrt((d0 * d0).mean(dim=-1) + 1e-12)
        e1 = torch.sqrt((d1 * d1).mean(dim=-1) + 1e-12)
        return torch.minimum(e0, e1).mean(dim=-1)
    es = torch.sort(est_rad, dim=-1).values
    ts = torch.sort(true_rad, dim=-1).values
    d = torch.remainder(es - ts + math.pi / 2.0, math.pi) - math.pi / 2.0
    return torch.sqrt((d * d).mean(dim=-1) + 1e-12).mean(dim=-1)


def _rmspe_deg_per_array_np(preds_deg: np.ndarray, gts_deg: np.ndarray) -> np.ndarray:
    """Fast vectorized per-array RMSPE in degrees for ``M=2`` (or general fallback)."""
    p_rad = np.deg2rad(preds_deg)
    t_rad = np.deg2rad(gts_deg)
    M = int(t_rad.shape[-1])
    if M == 2:
        d0 = ((p_rad - t_rad) + np.pi / 2.0) % np.pi - np.pi / 2.0
        d1 = ((p_rad[..., ::-1] - t_rad) + np.pi / 2.0) % np.pi - np.pi / 2.0
        e0 = np.sqrt(np.mean(d0 * d0, axis=-1))
        e1 = np.sqrt(np.mean(d1 * d1, axis=-1))
        return np.rad2deg(np.minimum(e0, e1).mean(axis=-1))
    d = ((np.sort(p_rad, axis=-1) - np.sort(t_rad, axis=-1)) + np.pi / 2.0) % np.pi - np.pi / 2.0
    return np.rad2deg(np.sqrt(np.mean(d * d, axis=-1)).mean(axis=-1))


def run_frozen_hybrid_batched(
    X_cal_ac: torch.Tensor,
    X_test_ac: torch.Tensor,
    base_state_dict: dict[str, torch.Tensor],
    dm_cfg: DiffMusicConfig,
    y_cal_rad: np.ndarray | None = None,
    tau: int = 8,
    device: str = "cuda",
    seed: int = 101,
) -> dict:
    """Zero-retrain Frozen SubNet front-end + Diff-MUSIC physical manifold back-end."""
    t0 = time.perf_counter()
    _, U_N_cal = extract_frozen_subnet_covs(
        X_cal_ac, base_state_dict, tau=tau, n_sources=dm_cfg.n_sources, device=device
    )
    _, U_N_test = extract_frozen_subnet_covs(
        X_test_ac, base_state_dict, tau=tau, n_sources=dm_cfg.n_sources, device=device
    )
    cal = calibrate_diff_music_batched(
        X_cal=None,
        cfg=dm_cfg,
        y_cal_rad=y_cal_rad,
        device=device,
        seed=seed,
        U_N_cal=U_N_cal,
    )
    preds_deg = predict_diff_music_batched(
        X_test=None,
        pos_lambda=cal["pos_hat"],
        cfg=dm_cfg,
        device=device,
        gain_complex=cal["gain_hat"] if dm_cfg.calibrate_gain else None,
        U_N_test=U_N_test,
    )
    elapsed = time.perf_counter() - t0
    return {
        "preds_deg": preds_deg,
        "pos_hat": cal["pos_hat"],
        "gain_hat": cal["gain_hat"],
        "elapsed_sec": round(elapsed, 2),
        "loss_init": round(float(cal["loss_history"][0]), 4),
        "loss_final": round(float(cal["loss_history"][-1]), 4),
    }


def train_hybrid_subnet_diffmusic_batched(
    X_cal_raw: np.ndarray,
    X_cal_ac: torch.Tensor,
    Y_cal_rad: np.ndarray,
    X_test_raw: np.ndarray,
    X_test_ac: torch.Tensor,
    base_state_dict: dict[str, torch.Tensor],
    cfg: HybridConfig,
    device: str = "cuda",
    seed: int = 2000,
) -> dict:
    """Train & evaluate Scheme-1 Physically-Aligned Hybrid SubspaceNet + Diff-MUSIC.

    Returns predictions for BOTH:
      - ``preds_pure_deg``: pure CNN surrogate covariance aligned to locked physical ``(p_hat, g_hat)``
      - ``preds_gated_deg``: internal-val-RMSPE gated convex blend ``(1 - w_k) R_z + w_k R_x``
    """
    dev = torch.device(device)
    X_cal_ac = X_cal_ac.to(device=dev, dtype=torch.float32)
    X_test_ac = X_test_ac.to(device=dev, dtype=torch.float32)
    Y_cal_t = torch.as_tensor(Y_cal_rad, dtype=torch.float64, device=dev)
    K, S_cal, N, _T = X_cal_raw.shape
    M = int(cfg.n_sources)

    t0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Stage 1: Lock exact physical manifold (p_hat, g_hat) on raw X_cal
    # ------------------------------------------------------------------
    dm_cfg = DiffMusicConfig(
        n_sensors=N,
        n_sources=M,
        d_lambda=cfg.d_lambda,
        sign=cfg.sign,
        loss_mode="sl_p",
        epochs=cfg.init_epochs if S_cal >= 100 else min(400, cfg.init_epochs * 3),
        batch_size=min(cfg.init_batch_size, S_cal),
        lr=cfg.init_lr,
        lr_gain=cfg.init_lr * 2.0,
        calibrate_pos=cfg.calibrate_pos,
        calibrate_gain=cfg.calibrate_gain,
        eval_grid_step_deg=cfg.eval_grid_step_deg,
        window_half_deg_eval=cfg.window_half_deg_eval,
        min_peak_sep_deg=cfg.min_peak_sep_deg,
        softmax_temp=cfg.softmax_temp,
    )
    cal1 = calibrate_diff_music_batched(
        X_cal_raw, dm_cfg, y_cal_rad=Y_cal_rad, device=dev, seed=seed + 1
    )
    pos_locked = torch.tensor(cal1["pos_hat"], device=dev, dtype=torch.float64)
    gain_locked = (
        torch.tensor(cal1["gain_hat"], device=dev, dtype=torch.complex128)
        if cfg.calibrate_gain
        else None
    )

    # Precompute trace-normalized empirical covariances R_x for cal and test
    R_x_cal = compute_empirical_cov_normalized(X_cal_raw, device=str(dev))
    R_x_test = compute_empirical_cov_normalized(X_test_raw, device=str(dev))

    # Internal train/val split for honest DOA-RMSPE gate selection (zero test leakage)
    if cfg.val_frac > 0.0 and S_cal >= 16:
        n_val = max(4, int(round(S_cal * cfg.val_frac)))
        X_tr, Y_tr = X_cal_ac[:, :-n_val], Y_cal_t[:, :-n_val]
        X_va, Y_va, Rx_va = X_cal_ac[:, -n_val:], Y_cal_t[:, -n_val:], R_x_cal[:, -n_val:]
    else:
        X_tr, Y_tr = X_cal_ac, Y_cal_t
        X_va, Y_va, Rx_va = X_cal_ac, Y_cal_t, R_x_cal
    Y_va_deg = np.rad2deg(Y_va.detach().cpu().numpy())

    n_tr = int(X_tr.shape[1])
    bs = min(int(cfg.batch_size), n_tr)

    # ------------------------------------------------------------------
    # Stage 2a: Adapt CNN to LOCKED physical manifold via Alg-2 RMSPE + physical proj
    # ------------------------------------------------------------------
    model = BatchedSubspaceNet(k_models=K, tau=cfg.tau, n_sources=M, dropout_p=cfg.dropout_p).to(dev)
    model.load_from_single_state_dict(base_state_dict)
    init_cnn_params = [p.detach().clone() for p in model.parameters()] if cfg.l2_sp > 0.0 else None

    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr_cnn), weight_decay=1e-9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(cfg.epochs)), eta_min=float(cfg.lr_cnn_min)
    )

    # Precompute constant physical steering dictionary A_grid (K, N, G) on locked (pos, gain)
    n_grid = int(round(180.0 / float(cfg.train_grid_step_deg)))
    theta_grid_rad = torch.linspace(
        -math.pi / 2.0, math.pi / 2.0, n_grid + 1, device=dev, dtype=torch.float64
    )[:-1]
    A_grid = build_steering_from_pos(pos_locked, theta_grid_rad, sign=cfg.sign, gain_complex=gain_locked)
    half_bins = max(1, int(round(float(cfg.train_window_half_deg) / float(cfg.train_grid_step_deg))))
    min_sep_bins = max(1, int(round(float(cfg.min_peak_sep_deg) / float(cfg.train_grid_step_deg))))

    g_rng = torch.Generator(device=dev)
    g_rng.manual_seed(int(seed) + 17)
    k_idx = torch.arange(K, device=dev).unsqueeze(1)
    loss_hist: list[float] = []

    for _ep in range(int(cfg.epochs)):
        model.train()
        perms = torch.argsort(torch.rand((K, n_tr), generator=g_rng, device=dev), dim=1)
        ep_loss = 0.0
        n_steps = 0
        for st in range(0, n_tr, bs):
            idx = perms[:, st : st + bs]
            xb = X_tr[k_idx, idx]
            yb = Y_tr[k_idx, idx]

            opt.zero_grad(set_to_none=True)
            Rz = _trace_normalize_cov(model.forward_covariance(xb).to(torch.complex128))
            R_h = 0.5 * (Rz + Rz.conj().transpose(-1, -2))
            _, eigv = torch.linalg.eigh(R_h)
            U_s = eigv[..., :, -M:]  # (K, B, N, M)

            # Complementary MUSIC spectrum strictly through U_s (dL/dU_N == 0!)
            proj_g = torch.einsum("ksnm,kng->ksmg", U_s.conj(), A_grid)
            denom_g = (1.0 - (proj_g.real.square() + proj_g.imag.square()).sum(dim=2)).clamp_min(1e-7)
            spec = 1.0 / denom_g

            est_rad = _diff_music_doas_from_spectrum(
                spec, theta_grid_rad, M, half_bins=half_bins, min_sep_bins=min_sep_bins,
                softmax_temp=cfg.softmax_temp,
            )
            l_rmspe_k = _per_array_rmspe_rad(est_rad, yb)
            _, l_proj_k = physical_subspace_loss_per_array(
                Rz, yb, pos_locked, gain_complex=gain_locked, sign=cfg.sign, slp_weight=0.0, U_s=U_s
            )
            tot_k = l_rmspe_k + float(cfg.proj_beta) * l_proj_k
            loss = tot_k.sum()
            if init_cnn_params is not None and cfg.l2_sp > 0.0:
                loss = loss + float(cfg.l2_sp) * _l2_sp_penalty_sum(model, init_cnn_params)

            try:
                loss.backward()
                _per_array_grad_clip(model, cfg.grad_clip)
                opt.step()
                ep_loss += float(tot_k.mean().item())
                n_steps += 1
            except RuntimeError:
                opt.zero_grad(set_to_none=True)

        sched.step()
        if n_steps > 0:
            loss_hist.append(ep_loss / n_steps)

    # ------------------------------------------------------------------
    # Stage 2b: Honest internal-validation DOA-RMSPE gate selection w_k in [0, 1]
    # ------------------------------------------------------------------
    model.eval()
    with torch.no_grad():
        Rz_va = _trace_normalize_cov(model.forward_covariance(X_va).to(torch.complex128))
        best_val_k = np.full((K,), np.inf, dtype=np.float64)
        best_w_k = np.zeros((K,), dtype=np.float64)
        for w in cfg.gate_grid:
            R_blend = (1.0 - float(w)) * Rz_va + float(w) * Rx_va
            U_va = noise_subspace_from_cov(R_blend, M)
            pv_deg = predict_diff_music_batched(
                X_test=None,
                pos_lambda=pos_locked,
                cfg=dm_cfg,
                device=dev,
                gain_complex=gain_locked,
                U_N_test=U_va,
            )
            ek = _rmspe_deg_per_array_np(pv_deg, Y_va_deg)
            better = ek < best_val_k
            best_val_k = np.where(better, ek, best_val_k)
            best_w_k = np.where(better, float(w), best_w_k)

        S_test = X_test_ac.shape[1]
        Rz_test_chunks = []
        for st in range(0, S_test, 100):
            ed = min(st + 100, S_test)
            Rz_test_chunks.append(
                _trace_normalize_cov(model.forward_covariance(X_test_ac[:, st:ed]).to(torch.complex128))
            )
        Rz_test = torch.cat(Rz_test_chunks, dim=1)
        w_view = torch.tensor(best_w_k, device=dev, dtype=torch.float64).view(K, 1, 1, 1)
        R_gated_test = (1.0 - w_view) * Rz_test + w_view * R_x_test

        U_N_pure = noise_subspace_from_cov(Rz_test, M)
        U_N_gated = noise_subspace_from_cov(R_gated_test, M)

    preds_pure = predict_diff_music_batched(
        X_test=None,
        pos_lambda=pos_locked,
        cfg=dm_cfg,
        device=dev,
        gain_complex=gain_locked,
        U_N_test=U_N_pure,
    )
    preds_gated = predict_diff_music_batched(
        X_test=None,
        pos_lambda=pos_locked,
        cfg=dm_cfg,
        device=dev,
        gain_complex=gain_locked,
        U_N_test=U_N_gated,
    )
    elapsed = time.perf_counter() - t0

    return {
        "preds_pure_deg": preds_pure,
        "preds_gated_deg": preds_gated,
        "pos_hat": cal1["pos_hat"],
        "gain_hat": cal1["gain_hat"],
        "gate_w_mean": round(float(best_w_k.mean()), 4),
        "gate_w_med": round(float(np.median(best_w_k)), 4),
        "elapsed_sec": round(elapsed, 2),
        "loss_init": round(loss_hist[0], 4) if loss_hist else float("nan"),
        "loss_final": round(loss_hist[-1], 4) if loss_hist else float("nan"),
    }
