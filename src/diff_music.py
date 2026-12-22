"""Physically Parameterized Differentiable MUSIC (diffMUSIC) for Uncalibrated Arrays.

Reference:
    Baptiste Chatelier, Jose Miguel Mateos-Ramos, Vincent Corlay, Christian Hager,
    Matthieu Crussiere, Henk Wymeersch, and Luc Le Magoarou, "Physically
    Parameterized Differentiable MUSIC for DoA Estimation with Uncalibrated
    Arrays," Proc. IEEE Int. Conf. Commun. (ICC), pp. 3858-3863, June 2025
    (arXiv:2411.15144v3).

Implemented for narrowband multi-snapshot ULA calibration under sensor position
mismatch and/or complex per-element gain-phase errors (Eq. 2), fully batched
across ``K`` independent physical arrays simultaneously on CUDA or CPU:
    - Algorithm 1: Precomputed sample-covariance EVD -> noise subspace ``U_N``
      (independent of tunable physical parameters ``zeta``, computed once; also
      accepts external ``U_N_cal`` / ``U_N_test`` such as SubspaceNet surrogate
      covariance subspaces).
    - Algorithm 2: Differentiable MUSIC peak estimation via local angular window
      mask ``Pi_L(theta_g, theta_peak)`` and softmax convex combination (Eq. 13).
    - Three training objectives:
        * ``"ul"``   : Unsupervised Jain's Index peak-sharpness loss (Eqs. 16-17).
        * ``"sl_p"`` : Supervised spectrum maximization at true DOAs (Eq. 15).
        * ``"sl_theta"``: Supervised RMSPE loss through Algorithm 2 (Eq. 14).
    - Oracle evaluation ``"phys"``: diffMUSIC evaluated with true physical array
      coordinates and gains (paper's ``dM (phys.)`` benchmark).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch


DiffMusicLoss = Literal["ul", "sl_p", "sl_theta"]


@dataclass
class DiffMusicConfig:
    """Configuration for batched Diff-MUSIC array calibration & inference."""

    n_sensors: int = 8
    n_sources: int = 2
    d_lambda: float = 0.5
    sign: int = -1  # -1 matches src/system_model.py (-2j*pi); +1 matches paper
    # Angular grid for MUSIC spectrum ([-90, 90) deg)
    grid_step_deg: float = 0.5
    eval_grid_step_deg: float = 0.25
    # Algorithm 2 window width L (odd number of grid points around each peak)
    window_half_deg_ul: float = 4.0  # angular mask half-width for UL Jain's index
    window_half_deg_eval: float = 1.5  # narrow window around peak for off-grid dM readout
    min_peak_sep_deg: float = 4.0
    # Training hyperparameters (per-array optimization, batched over K arrays)
    loss_mode: DiffMusicLoss = "ul"
    epochs: int = 200
    batch_size: int = 64
    lr: float = 5e-3
    lr_gain: float | None = None  # optional separate lr for complex gains (defaults to 2*lr)
    lr_min_ratio: float = 0.1
    # What physical parameters to calibrate (Eq. 2: zeta = ({g_i}, {p_i}))
    calibrate_pos: bool = True
    calibrate_gain: bool = False
    # Physical parameter constraints
    anchor_mean_pos: bool = True  # remove translation gauge (strictly spectrum-invariant)
    nodilation_ul: bool = True  # remove runaway uniform-stretch gauge under Jain's Index L_UL
    phase_gauge_ul: bool = True  # remove unidentifiable linear phase ramp under L_UL
    max_pos_offset_lambda: float = 0.45
    min_gain_amp: float = 0.25
    max_gain_amp: float = 2.5
    spectrum_eps: float = 1e-9
    # Softmax temperature on log-spectrum (or normalized spectrum) for Eq. (13)
    softmax_temp: float = 5.0
    sl_p_use_log: bool = True  # -log(P_MUSIC) = log(||U_N^H a||^2) avoids 1/d^2 explosion


def compute_noise_subspace(
    X_batch: torch.Tensor,
    n_sources: int,
) -> torch.Tensor:
    """Precompute noise subspace eigenvectors ``U_N`` of shape ``(..., N, N - M)``."""
    T = float(X_batch.shape[-1])
    N = int(X_batch.shape[-2])
    R_x = torch.matmul(X_batch, X_batch.conj().transpose(-1, -2)) / T
    R_x = 0.5 * (R_x + R_x.conj().transpose(-1, -2))
    # eigh returns eigenvalues in ascending order -> first N - M cols span noise subspace
    _, eigvecs = torch.linalg.eigh(R_x)
    return eigvecs[..., : N - n_sources].contiguous()


def noise_subspace_from_cov(
    R_batch: torch.Tensor,
    n_sources: int,
) -> torch.Tensor:
    """Extract noise subspace ``U_N (..., N, N - M)`` from covariance matrices ``R (..., N, N)``."""
    N = int(R_batch.shape[-1])
    R_h = 0.5 * (R_batch + R_batch.conj().transpose(-1, -2))
    _, eigvecs = torch.linalg.eigh(R_h)
    return eigvecs[..., : N - n_sources].contiguous()


def build_steering_from_pos(
    pos_lambda: torch.Tensor,
    theta_rad: torch.Tensor,
    sign: int = -1,
    gain_complex: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build normalized steering matrix ``(K, N, G)`` from positions ``(K, N)`` & optional gains ``(K, N)``."""
    N = pos_lambda.shape[-1]
    sin_t = torch.sin(theta_rad)  # (G,)
    phase = (float(sign) * 2.0 * math.pi) * pos_lambda.unsqueeze(-1) * sin_t.view(1, 1, -1)
    A = torch.exp(1j * phase.to(torch.complex128))
    if gain_complex is not None:
        g = gain_complex.to(device=A.device, dtype=torch.complex128)
        g_norm = torch.sqrt((g.real * g.real + g.imag * g.imag).sum(dim=-1, keepdim=True)).clamp_min(1e-12)
        return (g / g_norm).unsqueeze(-1) * A
    return A / math.sqrt(float(N))


def build_steering_for_sample_angles(
    pos_lambda: torch.Tensor,
    theta_rad: torch.Tensor,
    sign: int = -1,
    gain_complex: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build normalized steering tensors ``(K, S, N, M)`` for per-sample angles ``(K, S, M)``."""
    N = pos_lambda.shape[-1]
    sin_t = torch.sin(theta_rad)  # (K, S, M)
    phase = (
        (float(sign) * 2.0 * math.pi)
        * pos_lambda.unsqueeze(1).unsqueeze(-1)
        * sin_t.unsqueeze(-2)
    )
    A = torch.exp(1j * phase.to(torch.complex128))
    if gain_complex is not None:
        g = gain_complex.to(device=A.device, dtype=torch.complex128)
        g_norm = torch.sqrt((g.real * g.real + g.imag * g.imag).sum(dim=-1, keepdim=True)).clamp_min(1e-12)
        return (g / g_norm).unsqueeze(1).unsqueeze(-1) * A
    return A / math.sqrt(float(N))


def music_spectrum_from_subspace(
    U_N: torch.Tensor,
    A_grid: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Evaluate MUSIC spectrum ``(K, S, G)`` from ``U_N (K, S, N, D)`` & ``A_grid (K, N, G)``."""
    proj = torch.einsum("ksnd,kng->ksdg", U_N.conj(), A_grid)
    denom = (proj.real * proj.real + proj.imag * proj.imag).sum(dim=2).clamp_min(eps)
    return 1.0 / denom


def _find_top_m_peaks_batch(
    spectrum: torch.Tensor,
    n_sources: int,
    min_sep_bins: int,
) -> torch.Tensor:
    """Find ``M`` peak bin indices of shape ``(..., M)`` on circular ``[-90, 90)`` grid."""
    with torch.no_grad():
        orig_shape = spectrum.shape[:-1]
        G = int(spectrum.shape[-1])
        flat = spectrum.reshape(-1, G)
        B = int(flat.shape[0])

        if G >= 3:
            left = torch.roll(flat, shifts=1, dims=-1)
            right = torch.roll(flat, shifts=-1, dims=-1)
            is_peak = (flat >= left) & (flat >= right)
        else:
            is_peak = torch.ones_like(flat, dtype=torch.bool)

        min_val = flat.min(dim=-1, keepdim=True).values - 1.0
        peak_scores = torch.where(is_peak, flat, min_val - 1.0 / (flat.clamp_min(1e-12) + 1.0))

        grid_idx = torch.arange(G, device=flat.device).unsqueeze(0)  # (1, G)
        selected = torch.empty((B, n_sources), device=flat.device, dtype=torch.long)
        work = peak_scores.clone()
        fallback = flat.clone()

        for m in range(n_sources):
            idx_m = work.argmax(dim=-1)
            best_score = work.gather(1, idx_m.unsqueeze(1)).squeeze(1)
            need_fb = best_score <= min_val.squeeze(1)
            if torch.any(need_fb):
                fb_idx = fallback.argmax(dim=-1)
                idx_m = torch.where(need_fb, fb_idx, idx_m)
            selected[:, m] = idx_m

            raw_d = (grid_idx - idx_m.unsqueeze(1)).abs()
            dist = torch.minimum(raw_d, G - raw_d)
            sup = dist < max(int(min_sep_bins), 1)
            work = work.masked_fill(sup, -1e30)
            fallback = fallback.masked_fill(sup, -1e30)

        return selected.reshape(*orig_shape, n_sources)


def _extract_windows(
    spectrum: torch.Tensor,
    theta_grid_rad: torch.Tensor,
    peak_idx: torch.Tensor,
    half_bins: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather circular local windows ``(..., M, L)`` around ``peak_idx`` (unwrapped angles)."""
    G = int(spectrum.shape[-1])
    offsets = torch.arange(-half_bins, half_bins + 1, device=spectrum.device, dtype=torch.long)
    win_idx = torch.remainder(peak_idx.unsqueeze(-1) + offsets, G)
    M = int(peak_idx.shape[-1])
    spec_exp = spectrum.unsqueeze(-2).expand(*spectrum.shape[:-1], M, G)
    spec_win = torch.gather(spec_exp, dim=-1, index=win_idx)
    theta_center = theta_grid_rad[peak_idx].unsqueeze(-1)
    theta_raw = theta_grid_rad[win_idx]
    delta_ang = torch.remainder(theta_raw - theta_center + math.pi / 2.0, math.pi) - math.pi / 2.0
    theta_win = theta_center + delta_ang
    return spec_win, theta_win


def _jains_index_loss(spec_win: torch.Tensor) -> torch.Tensor:
    """Unsupervised Jain's Index loss (Eqs. 16-17): lower = sharper peak in window."""
    L = float(spec_win.shape[-1])
    s_norm = spec_win / spec_win.amax(dim=-1, keepdim=True).clamp_min(1e-12)
    num = s_norm.sum(dim=-1).pow(2)
    den = (L * s_norm.pow(2).sum(dim=-1)).clamp_min(1e-12)
    ji = num / den
    return ji.sum(dim=-1).mean()


def _diff_music_doas_from_spectrum(
    spectrum: torch.Tensor,
    theta_grid_rad: torch.Tensor,
    n_sources: int,
    half_bins: int,
    min_sep_bins: int,
    softmax_temp: float = 5.0,
) -> torch.Tensor:
    """Algorithm 2: Differentiable off-grid DOA readout ``(..., M)`` in radians (Eq. 13)."""
    peak_idx = _find_top_m_peaks_batch(spectrum, n_sources, min_sep_bins)
    spec_win, theta_win = _extract_windows(spectrum, theta_grid_rad, peak_idx, half_bins)
    log_win = torch.log(spec_win.clamp_min(1e-12))
    weights = torch.softmax(float(softmax_temp) * (log_win - log_win.amax(dim=-1, keepdim=True)), dim=-1)
    est = (weights * theta_win).sum(dim=-1)
    return torch.remainder(est + math.pi / 2.0, math.pi) - math.pi / 2.0


def _remove_mean_and_slope_1d(vec: torch.Tensor) -> torch.Tensor:
    n = vec.shape[-1]
    idx = torch.arange(n, device=vec.device, dtype=vec.dtype)
    c = idx - idx.mean()
    denom = (c * c).sum().clamp_min(1e-12)
    mean_v = vec.mean(dim=-1, keepdim=True)
    slope = (vec * c).sum(dim=-1, keepdim=True) / denom
    return vec - (mean_v + slope * c)


def _project_delta_p(delta_p: torch.Tensor, cfg: DiffMusicConfig) -> torch.Tensor:
    out = delta_p
    if cfg.nodilation_ul and cfg.loss_mode == "ul":
        out = _remove_mean_and_slope_1d(out)
    elif cfg.anchor_mean_pos:
        out = out - out.mean(dim=-1, keepdim=True)
    return out.clamp(-cfg.max_pos_offset_lambda, cfg.max_pos_offset_lambda)


def _project_gain_params(
    log_amp: torch.Tensor,
    phase_rad: torch.Tensor,
    cfg: DiffMusicConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gauge-project per-element log-amplitude and phase parameters."""
    # Remove mean log-amplitude (global scale invariance of steering vector)
    la = (log_amp - log_amp.mean(dim=-1, keepdim=True)).clamp(
        math.log(cfg.min_gain_amp), math.log(cfg.max_gain_amp)
    )
    if cfg.phase_gauge_ul and cfg.loss_mode == "ul":
        # Remove global phase AND unidentifiable linear phase ramp under unsupervised L_UL
        ph = _remove_mean_and_slope_1d(phase_rad)
    else:
        ph = phase_rad - phase_rad.mean(dim=-1, keepdim=True)
    ph = ph.clamp(-math.pi, math.pi)
    return la, ph


def _gain_from_log_amp_phase(log_amp: torch.Tensor, phase_rad: torch.Tensor) -> torch.Tensor:
    amp = torch.exp(log_amp)
    return torch.complex(amp * torch.cos(phase_rad), amp * torch.sin(phase_rad))


def _rmspe_loss_rad(est_rad: torch.Tensor, true_rad: torch.Tensor) -> torch.Tensor:
    """Differentiable permutation-invariant RMSPE loss (Eq. 14) for small M (e.g. M=2)."""
    M = int(true_rad.shape[-1])
    if M == 1:
        diff = torch.remainder(est_rad - true_rad + math.pi / 2.0, math.pi) - math.pi / 2.0
        return torch.sqrt((diff * diff).mean(dim=-1) + 1e-12).mean()
    if M == 2:
        d0 = torch.remainder(est_rad - true_rad + math.pi / 2.0, math.pi) - math.pi / 2.0
        est_swap = torch.flip(est_rad, dims=[-1])
        d1 = torch.remainder(est_swap - true_rad + math.pi / 2.0, math.pi) - math.pi / 2.0
        e0 = torch.sqrt((d0 * d0).mean(dim=-1) + 1e-12)
        e1 = torch.sqrt((d1 * d1).mean(dim=-1) + 1e-12)
        return torch.minimum(e0, e1).mean()
    e_s = torch.sort(est_rad, dim=-1).values
    t_s = torch.sort(true_rad, dim=-1).values
    diff = torch.remainder(e_s - t_s + math.pi / 2.0, math.pi) - math.pi / 2.0
    return torch.sqrt((diff * diff).mean(dim=-1) + 1e-12).mean()


def calibrate_diff_music_batched(
    X_cal: np.ndarray | torch.Tensor | None,
    cfg: DiffMusicConfig,
    y_cal_rad: np.ndarray | torch.Tensor | None = None,
    device: str | torch.device | None = None,
    seed: int = 0,
    U_N_cal: np.ndarray | torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Calibrate ``K`` independent physical arrays in parallel via Diff-MUSIC.

    Args:
        X_cal: Calibration snapshots ``(K, S_cal, N, T)`` (optional if ``U_N_cal`` given).
        cfg: ``DiffMusicConfig``.
        y_cal_rad: Ground-truth DOAs in radians ``(K, S_cal, M)`` for ``sl_p`` / ``sl_theta``.
        device: Target torch device.
        seed: Random seed for mini-batch shuffling.
        U_N_cal: Optional precomputed noise subspaces ``(K, S_cal, N, N - M)`` (e.g. from
            SubspaceNet surrogate covariances). When provided, ``X_cal`` is ignored.

    Returns:
        Dict containing ``pos_hat (K, N)``, ``delta_p_hat (K, N)``, ``gain_hat (K, N)``,
        ``loss_history``.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if U_N_cal is not None:
        U_N_all = torch.as_tensor(U_N_cal, dtype=torch.complex128, device=dev)
        if U_N_all.ndim == 3:
            U_N_all = U_N_all.unsqueeze(0)
        K, S_cal, N, _D = U_N_all.shape
    else:
        if X_cal is None:
            raise ValueError("Either X_cal or U_N_cal must be provided")
        X_t = torch.as_tensor(X_cal, dtype=torch.complex128, device=dev)
        if X_t.ndim == 3:
            X_t = X_t.unsqueeze(0)
        K, S_cal, N, _T = X_t.shape
        with torch.no_grad():
            U_N_all = compute_noise_subspace(X_t, cfg.n_sources)

    if N != cfg.n_sensors:
        raise ValueError(f"Expected n_sensors={cfg.n_sensors}, got {N}")
    if not cfg.calibrate_pos and not cfg.calibrate_gain:
        raise ValueError("At least one of calibrate_pos or calibrate_gain must be True")

    y_t = None
    if cfg.loss_mode in ("sl_p", "sl_theta"):
        if y_cal_rad is None:
            raise ValueError(f"y_cal_rad is required for loss_mode={cfg.loss_mode!r}")
        y_t = torch.as_tensor(y_cal_rad, dtype=torch.float64, device=dev)
        if y_t.ndim == 2:
            y_t = y_t.unsqueeze(0)

    pos_nom = torch.arange(N, device=dev, dtype=torch.float64) * float(cfg.d_lambda)
    delta_p = torch.zeros((K, N), device=dev, dtype=torch.float64, requires_grad=cfg.calibrate_pos)
    log_amp = torch.zeros((K, N), device=dev, dtype=torch.float64, requires_grad=cfg.calibrate_gain)
    phase_rad = torch.zeros((K, N), device=dev, dtype=torch.float64, requires_grad=cfg.calibrate_gain)

    param_groups = []
    if cfg.calibrate_pos:
        param_groups.append({"params": [delta_p], "lr": float(cfg.lr)})
    if cfg.calibrate_gain:
        lr_g = float(cfg.lr_gain) if cfg.lr_gain is not None else float(cfg.lr) * 2.0
        param_groups.append({"params": [log_amp, phase_rad], "lr": lr_g})

    n_grid = int(round(180.0 / float(cfg.grid_step_deg)))
    theta_grid_rad = torch.linspace(
        -math.pi / 2.0, math.pi / 2.0, n_grid + 1, device=dev, dtype=torch.float64
    )[:-1]
    half_bins = max(1, int(round(float(cfg.window_half_deg_ul) / float(cfg.grid_step_deg))))
    min_sep_bins = max(1, int(round(float(cfg.min_peak_sep_deg) / float(cfg.grid_step_deg))))

    optimizer = torch.optim.Adam(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(cfg.epochs), 1), eta_min=float(cfg.lr) * float(cfg.lr_min_ratio)
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    bs = min(int(cfg.batch_size), S_cal)
    loss_hist: list[float] = []

    for _ep in range(int(cfg.epochs)):
        perm = torch.randperm(S_cal, generator=gen)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, S_cal, bs):
            b_idx = perm[start : start + bs].to(dev)
            U_b = U_N_all[:, b_idx]

            optimizer.zero_grad(set_to_none=True)
            dp_eff = _project_delta_p(delta_p, cfg) if cfg.calibrate_pos else delta_p
            pos_cur = pos_nom.unsqueeze(0) + dp_eff

            if cfg.calibrate_gain:
                la_eff, ph_eff = _project_gain_params(log_amp, phase_rad, cfg)
                g_cur = _gain_from_log_amp_phase(la_eff, ph_eff)
            else:
                g_cur = None

            if cfg.loss_mode == "sl_p":
                y_b = y_t[:, b_idx]
                A_true = build_steering_for_sample_angles(
                    pos_cur, y_b, sign=cfg.sign, gain_complex=g_cur
                )
                proj = torch.einsum("ksnd,ksnm->ksdm", U_b.conj(), A_true)
                denom = (proj.real * proj.real + proj.imag * proj.imag).sum(dim=2).clamp_min(cfg.spectrum_eps)
                if cfg.sl_p_use_log:
                    loss = torch.log(denom).sum(dim=-1).mean()
                else:
                    loss = -(1.0 / denom).sum(dim=-1).mean()
            elif cfg.loss_mode == "ul":
                A_grid = build_steering_from_pos(
                    pos_cur, theta_grid_rad, sign=cfg.sign, gain_complex=g_cur
                )
                spec = music_spectrum_from_subspace(U_b, A_grid, eps=cfg.spectrum_eps)
                peak_idx = _find_top_m_peaks_batch(spec, cfg.n_sources, min_sep_bins)
                spec_win, _ = _extract_windows(spec, theta_grid_rad, peak_idx, half_bins)
                loss = _jains_index_loss(spec_win)
            elif cfg.loss_mode == "sl_theta":
                y_b = y_t[:, b_idx]
                A_grid = build_steering_from_pos(
                    pos_cur, theta_grid_rad, sign=cfg.sign, gain_complex=g_cur
                )
                spec = music_spectrum_from_subspace(U_b, A_grid, eps=cfg.spectrum_eps)
                est_rad = _diff_music_doas_from_spectrum(
                    spec,
                    theta_grid_rad,
                    cfg.n_sources,
                    half_bins=half_bins,
                    min_sep_bins=min_sep_bins,
                    softmax_temp=cfg.softmax_temp,
                )
                loss = _rmspe_loss_rad(est_rad, y_b)
            else:
                raise ValueError(f"Unknown loss_mode={cfg.loss_mode!r}")

            loss.backward()
            optimizer.step()
            with torch.no_grad():
                if cfg.calibrate_pos:
                    delta_p.copy_(_project_delta_p(delta_p, cfg))
                if cfg.calibrate_gain:
                    la_p, ph_p = _project_gain_params(log_amp, phase_rad, cfg)
                    log_amp.copy_(la_p)
                    phase_rad.copy_(ph_p)
            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        loss_hist.append(ep_loss / max(n_batches, 1))

    with torch.no_grad():
        dp_final = _project_delta_p(delta_p, cfg) if cfg.calibrate_pos else delta_p
        pos_final = pos_nom.unsqueeze(0) + dp_final
        if cfg.calibrate_gain:
            la_f, ph_f = _project_gain_params(log_amp, phase_rad, cfg)
            gain_final = _gain_from_log_amp_phase(la_f, ph_f)
        else:
            gain_final = torch.ones((K, N), device=dev, dtype=torch.complex128)

    return {
        "pos_hat": pos_final.detach().cpu().numpy(),
        "delta_p_hat": dp_final.detach().cpu().numpy(),
        "gain_hat": gain_final.detach().cpu().numpy(),
        "loss_history": np.asarray(loss_hist, dtype=np.float64),
    }


def predict_diff_music_batched(
    X_test: np.ndarray | torch.Tensor | None,
    pos_lambda: np.ndarray | torch.Tensor,
    cfg: DiffMusicConfig,
    device: str | torch.device | None = None,
    eval_batch_size: int = 100,
    gain_complex: np.ndarray | torch.Tensor | None = None,
    U_N_test: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Evaluate Algorithm 2 diffMUSIC DOA estimates ``(K, S_test, M)`` in degrees.

    Args:
        X_test: Test snapshots ``(K, S_test, N, T)`` (optional if ``U_N_test`` provided).
        pos_lambda: Physical or learned sensor positions in wavelengths, ``(K, N)`` or ``(N,)``.
        cfg: ``DiffMusicConfig``.
        gain_complex: Optional complex gains ``(K, N)`` or ``(N,)``.
        U_N_test: Optional precomputed noise subspaces ``(K, S_test, N, N - M)``.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if U_N_test is not None:
        U_all = torch.as_tensor(U_N_test, dtype=torch.complex128, device=dev)
        if U_all.ndim == 3:
            U_all = U_all.unsqueeze(0)
        K, S_test, N, _D = U_all.shape
        X_t = None
    else:
        if X_test is None:
            raise ValueError("Either X_test or U_N_test must be provided")
        X_t = torch.as_tensor(X_test, dtype=torch.complex128, device=dev)
        if X_t.ndim == 3:
            X_t = X_t.unsqueeze(0)
        K, S_test, N, _T = X_t.shape
        U_all = None

    pos_t = torch.as_tensor(pos_lambda, dtype=torch.float64, device=dev)
    if pos_t.ndim == 1:
        pos_t = pos_t.unsqueeze(0).expand(K, N)

    g_t = None
    if gain_complex is not None:
        g_t = torch.as_tensor(gain_complex, dtype=torch.complex128, device=dev)
        if g_t.ndim == 1:
            g_t = g_t.unsqueeze(0).expand(K, N)

    step = float(cfg.eval_grid_step_deg)
    n_grid = int(round(180.0 / step))
    theta_grid_rad = torch.linspace(
        -math.pi / 2.0, math.pi / 2.0, n_grid + 1, device=dev, dtype=torch.float64
    )[:-1]
    half_bins = max(1, int(round(float(cfg.window_half_deg_eval) / step)))
    min_sep_bins = max(1, int(round(float(cfg.min_peak_sep_deg) / step)))

    out_deg = np.empty((K, S_test, cfg.n_sources), dtype=np.float64)
    with torch.no_grad():
        A_grid = build_steering_from_pos(
            pos_t, theta_grid_rad, sign=cfg.sign, gain_complex=g_t
        )
        for start in range(0, S_test, eval_batch_size):
            end = min(start + eval_batch_size, S_test)
            if U_all is not None:
                U_b = U_all[:, start:end]
            else:
                U_b = compute_noise_subspace(X_t[:, start:end], cfg.n_sources)
            spec = music_spectrum_from_subspace(U_b, A_grid, eps=cfg.spectrum_eps)
            est_rad = _diff_music_doas_from_spectrum(
                spec,
                theta_grid_rad,
                cfg.n_sources,
                half_bins=half_bins,
                min_sep_bins=min_sep_bins,
                softmax_temp=cfg.softmax_temp,
            )
            est_deg = torch.rad2deg(est_rad).cpu().numpy()
            out_deg[:, start:end, :] = np.sort(est_deg, axis=-1)
    return out_deg
