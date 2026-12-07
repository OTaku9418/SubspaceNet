"""Sparse Bayesian Array Calibration (SBAC) for DOA estimation under array mismatch.

Reference:
    Zhang-Meng Liu and Yi-Yu Zhou, "A Unified Framework and Sparse Bayesian
    Perspective for Direction-of-Arrival Estimation in the Presence of Array
    Imperfections," IEEE Transactions on Signal Processing, vol. 61, no. 15,
    pp. 3786-3798, Aug. 2013.

Supported perturbation types:
    - ``"gain_phase"`` (Type II): diagonal complex gain/phase matrix
      ``C = diag([1, 1 + c_1, ..., 1 + c_{N-1}])`` (exact linear model, Eq. (5)).
      Optional ``phase_gauge="ramp"`` projects the estimated phase vector onto
      the zero-mean, zero-linear-slope subspace matching ``apply_phase_gauge``.
    - ``"location"`` (Type III): real sensor location errors along the ULA axis
      ``d_tilde = [0, c_1, ..., c_{N-1}]`` in units of wavelength (Eq. (6)).
      Supports ``linearize_mode="fixed"`` (faithful Eq. (6) first-order Taylor
      around nominal ULA) and ``linearize_mode="iterative"`` (sequential Taylor
      re-linearization around the current exact manifold estimate), plus
      optional ``location_gauge="nodilation"`` to remove the unidentifiable 1D
      ULA shift + uniform-stretch nullspace mode.

Algebraic & computational notes:
    1. Every EM expectation in Appendix A Eqs. (44)-(49) depends on the snapshots
       ``X`` exclusively through the ``N x N`` sample covariance
       ``R_x = (1 / T) X X^H``, eliminating snapshot-loop cost.
    2. For both Type II and Type III, ``G_p`` has a single nonzero entry at
       ``(p + 1, p + 1)``, making ``<sum Q_t^H Q_t>`` strictly diagonal and
       eliminating any ``L x L`` posterior matrix construction. All iterations
       operate purely on ``(B, N, N)`` and ``(B, N, L)`` complex128 tensors and
       run batched on GPU or CPU.
    3. ``gamma_update="fixed_point"`` uses the MacKay/Tipping fixed-point rule
       ``gamma_l <- gamma_l * p_l / v_l`` (sharing exact stationary points with
       EM Eq. (18)) on scale-normalized ``R_x``, matching Figs. 4-5 in ~2x fewer
       iterations; ``gamma_update="em"`` implements literal Eq. (18).
    4. Section III-C off-grid refinement (Eq. (19) / Appendix B Eqs. (50)-(51))
       maximizes the exact concentrated likelihood ratio ``r(theta) / q(theta)``
       instead of ``|dL/dtheta|^{-1}`` in Eq. (20), avoiding division-by-zero
       spikes and false selection of local likelihood minima / saddle points.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch


PerturbationMode = Literal["gain_phase", "location"]
LinearizeMode = Literal["fixed", "iterative"]
PhaseGaugeMode = Literal["none", "ramp"]
LocationGaugeMode = Literal["none", "nodilation"]
GammaUpdateMode = Literal["fixed_point", "em"]
GammaInitMode = Literal["scaled", "ones"]


@dataclass
class SBACConfig:
    """Configuration for SBAC estimation."""

    mode: PerturbationMode = "gain_phase"
    n_sensors: int = 8
    n_sources: int = 2
    d_lambda: float = 0.5
    sign: int = -1  # -1 matches src/system_model.py (-2j*pi); +1 matches paper (+2j*pi)
    grid_step_deg: float = 1.0
    include_end_90: bool = False  # False -> [-90, ..., +89] (L=180, no +-90 dup at d=0.5)
    tol: float = 1e-4
    max_iter: int = 1500
    normalize_rx: bool = True  # scale-invariant EM on R_x / mean(diag(R_x))
    gamma_update: GammaUpdateMode = "fixed_point"
    gamma_init_mode: GammaInitMode = "scaled"  # "scaled" -> 1/L; "ones" -> 1.0
    sigma2_init_scale: float = 0.005  # fraction of mean diag(R_x); avoids sigma2=0 deadlock
    sigma2_min: float = 1e-8
    jitter: float = 1e-9
    linearize_mode: LinearizeMode = "fixed"  # Type III: "fixed" (paper Eq. 6) or "iterative"
    max_loc_step_lambda: float = 0.05  # trust-region clip per iter in iterative Type III
    max_loc_abs_lambda: float = 0.45  # physical safeguard for Type III position error [lambda]
    phase_gauge: PhaseGaugeMode = "none"  # Type II: "none" (paper) or "ramp" (zero-slope)
    location_gauge: LocationGaugeMode = "none"  # Type III: "none" (paper) or "nodilation"
    refine_step_deg: float = 0.01
    refine_half_window_deg: float = 1.5
    min_peak_sep_deg: float = 4.0
    cluster_max_half_bins: int = 4
    cluster_rel_thresh: float = 1e-3


def build_angle_grid_deg(step_deg: float = 1.0, include_end_90: bool = False) -> np.ndarray:
    """Return 1D DOA grid in degrees covering [-90, 90) or [-90, 90]."""
    if step_deg <= 0:
        raise ValueError(f"step_deg must be > 0, got {step_deg}")
    n_steps = int(round(180.0 / step_deg))
    if include_end_90:
        return np.linspace(-90.0, 90.0, n_steps + 1, dtype=np.float64)
    return np.linspace(-90.0, 90.0, n_steps, endpoint=False, dtype=np.float64)


def build_ula_manifold(
    theta_rad: torch.Tensor,
    pos_lambda: torch.Tensor,
    sign: int = -1,
) -> torch.Tensor:
    """Compute ULA steering matrix of shape ``(..., N, L)``."""
    sin_t = torch.sin(theta_rad)
    phase = (float(sign) * 2.0 * math.pi) * pos_lambda.unsqueeze(-1) * sin_t.unsqueeze(-2)
    return torch.exp(1j * phase.to(torch.complex128))


def _remove_mean_and_slope(vec: torch.Tensor) -> torch.Tensor:
    """Project real tensor ``(..., N)`` onto the zero-mean, zero-linear-slope subspace."""
    n = vec.shape[-1]
    if n < 2:
        return vec
    idx = torch.arange(n, device=vec.device, dtype=torch.float64)
    centered = idx - idx.mean()
    denom = float((centered * centered).sum().item())
    mean_v = vec.mean(dim=-1, keepdim=True)
    slope = ((vec * centered).sum(dim=-1, keepdim=True)) / denom
    return vec - (mean_v + slope * centered)


def _project_gain_phase_ramp(g_full: torch.Tensor) -> torch.Tensor:
    """Project complex gain vector ``(B, N)`` onto zero-mean, zero-slope phase gauge.

    Normalizes mean amplitude to 1 (preventing scale drift against ``gamma``)
    and removes the unidentifiable constant + linear phase ramp across sensors
    after circular-mean centering to avoid branch-cut discontinuities at +-pi.
    """
    amp = torch.abs(g_full).clamp_min(1e-6)
    amp = amp / amp.mean(dim=-1, keepdim=True)
    u_phase = g_full / torch.abs(g_full).clamp_min(1e-12).to(torch.complex128)
    mean_dir = u_phase.mean(dim=-1, keepdim=True)
    mean_dir = mean_dir / torch.abs(mean_dir).clamp_min(1e-12)
    phi = torch.angle(u_phase * mean_dir.conj())
    phi_proj = _remove_mean_and_slope(phi)
    return amp.to(torch.complex128) * torch.exp(1j * phi_proj.to(torch.complex128))


def _safe_cholesky_solve(
    sigma_x: torch.Tensor,
    rhs: torch.Tensor,
    jitter: float = 1e-9,
) -> torch.Tensor:
    """Solve ``sigma_x @ X = rhs`` for Hermitian PSD batch ``sigma_x (B, N, N)``."""
    n = sigma_x.shape[-1]
    eye = torch.eye(n, device=sigma_x.device, dtype=sigma_x.dtype).unsqueeze(0)
    mat = 0.5 * (sigma_x + sigma_x.conj().transpose(-1, -2))
    chol, info = torch.linalg.cholesky_ex(mat)
    if torch.any(info != 0):
        diag_scale = mat.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        scale = jitter
        for _ in range(6):
            bad = info != 0
            if not torch.any(bad):
                break
            mat_try = mat[bad] + (scale * diag_scale[bad].unsqueeze(-1)) * eye
            chol_try, info_try = torch.linalg.cholesky_ex(mat_try)
            chol = chol.clone()
            chol[bad] = chol_try
            info = info.clone()
            info[bad] = info_try
            scale *= 10.0
        if torch.any(info != 0):
            out = torch.cholesky_solve(rhs, chol)
            bad = info != 0
            out[bad] = torch.linalg.solve(
                mat[bad] + (1e-4 * diag_scale[bad].unsqueeze(-1)) * eye, rhs[bad]
            )
            return out
    return torch.cholesky_solve(rhs, chol)


def sample_covariance(X: torch.Tensor) -> torch.Tensor:
    """Compute sample covariance ``R_x = (1 / T) X X^H`` for ``X`` of shape ``(..., N, T)``."""
    X_c = X.to(torch.complex128)
    T = X_c.shape[-1]
    R = (X_c @ X_c.conj().transpose(-1, -2)) / float(T)
    return 0.5 * (R + R.conj().transpose(-1, -2))


def sbac_em_batched(
    R_x: torch.Tensor,
    cfg: SBACConfig,
) -> dict[str, torch.Tensor]:
    """Run batched SBAC iterations on GPU or CPU.

    Args:
        R_x: Complex sample covariance tensor of shape ``(B, N, N)``.
        cfg: ``SBACConfig`` instance.

    Returns:
        Dict with keys ``gamma``, ``c``, ``c_full``, ``sigma2``, ``iters``,
        ``converged``, ``grid_deg``.
    """
    if R_x.ndim == 2:
        R_x = R_x.unsqueeze(0)
    if R_x.ndim != 3 or R_x.shape[1] != cfg.n_sensors or R_x.shape[2] != cfg.n_sensors:
        raise ValueError(
            f"Expected R_x shape (B, {cfg.n_sensors}, {cfg.n_sensors}), got {tuple(R_x.shape)}"
        )
    if cfg.mode not in ("gain_phase", "location"):
        raise ValueError(f"Unsupported mode={cfg.mode!r}; expected 'gain_phase' or 'location'")
    if cfg.mode == "location" and cfg.linearize_mode not in ("fixed", "iterative"):
        raise ValueError(f"Unsupported linearize_mode={cfg.linearize_mode!r}")
    if cfg.gamma_update not in ("fixed_point", "em"):
        raise ValueError(f"Unsupported gamma_update={cfg.gamma_update!r}")

    device = R_x.device
    R_raw = 0.5 * (R_x.to(torch.complex128) + R_x.to(torch.complex128).conj().transpose(-1, -2))
    B, N, _ = R_raw.shape

    mean_diag = R_raw.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1).clamp_min(1e-12)  # (B,)
    if cfg.normalize_rx:
        scale_rx = mean_diag
        R_work = R_raw / scale_rx.view(B, 1, 1)
    else:
        scale_rx = torch.ones(B, device=device, dtype=torch.float64)
        R_work = R_raw

    grid_deg_np = build_angle_grid_deg(cfg.grid_step_deg, cfg.include_end_90)
    grid_deg = torch.as_tensor(grid_deg_np, device=device, dtype=torch.float64)
    theta_rad = torch.deg2rad(grid_deg)
    sin_theta = torch.sin(theta_rad)
    L = int(grid_deg.shape[0])

    pos_nom = torch.arange(N, device=device, dtype=torch.float64) * float(cfg.d_lambda)
    A0 = build_ula_manifold(theta_rad, pos_nom, sign=cfg.sign)  # (N, L)
    d_factor = (1j * float(cfg.sign) * 2.0 * math.pi) * sin_theta.to(torch.complex128)  # (L,)
    Phi0 = A0 * d_factor.unsqueeze(0)  # (N, L)

    work_diag_mean = R_work.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1)  # (B,)
    if cfg.gamma_init_mode == "scaled":
        gamma = (work_diag_mean / float(L)).view(B, 1).expand(B, L).clone()
    else:
        gamma = torch.ones((B, L), device=device, dtype=torch.float64)
    sigma2 = (float(cfg.sigma2_init_scale) * work_diag_mean).clamp_min(cfg.sigma2_min)

    if cfg.mode == "gain_phase":
        c_full = torch.zeros((B, N), device=device, dtype=torch.complex128)
        A_prime = A0.unsqueeze(0).expand(B, N, L).clone()
    else:
        c_full = torch.zeros((B, N), device=device, dtype=torch.float64)
        A_prime = A0.unsqueeze(0).expand(B, N, L).clone()

    eye_N = torch.eye(N, device=device, dtype=torch.complex128).unsqueeze(0)
    active = torch.ones(B, device=device, dtype=torch.bool)
    iters = torch.zeros(B, device=device, dtype=torch.int64)
    converged = torch.zeros(B, device=device, dtype=torch.bool)

    A0_b_template = A0.unsqueeze(0)  # (1, N, L)
    Phi0_b_template = Phi0.unsqueeze(0)  # (1, N, L)

    for _it in range(1, cfg.max_iter + 1):
        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            break

        R_a = R_work[idx]  # (Ba, N, N)
        gam_a = gamma[idx]  # (Ba, L)
        sig2_a = sigma2[idx]  # (Ba,)
        Ap_a = A_prime[idx]  # (Ba, N, L)
        Ba = idx.numel()

        # --- E-step (no L x L matrix formed) ---
        Ap_G = Ap_a * gam_a.unsqueeze(1)  # (Ba, N, L)
        Sigma_x = sig2_a.view(Ba, 1, 1) * eye_N + torch.bmm(Ap_G, Ap_a.conj().transpose(-1, -2))
        Sigma_x = 0.5 * (Sigma_x + Sigma_x.conj().transpose(-1, -2))

        Z = _safe_cholesky_solve(Sigma_x, Ap_a, jitter=cfg.jitter)  # Sigma_x^{-1} A' : (Ba, N, L)
        H = R_a - Sigma_x  # (Ba, N, N) Hermitian

        # --- M-step for gamma ---
        RZ = torch.bmm(R_a, Z)  # (Ba, N, L)
        p_l = (Z.conj() * RZ).real.sum(dim=1).clamp_min(0.0)  # (Ba, L)
        v_l = (Ap_a.conj() * Z).real.sum(dim=1).clamp_min(0.0)  # (Ba, L)
        if cfg.gamma_update == "fixed_point":
            gam_new = (gam_a * p_l / v_l.clamp_min(1e-15)).clamp_min(0.0)
        else:
            gam_sq = gam_a * gam_a
            gam_new = (gam_sq * p_l + (gam_a - gam_sq * v_l).clamp_min(0.0)).clamp_min(0.0)

        # --- M-step for perturbation c (Eq. 16 + Eqs. 46-48) ---
        ZG = Z * gam_a.unsqueeze(1)  # W^H = Sigma_x^{-1} A' Gamma : (Ba, N, L)

        if cfg.mode == "gain_phase":
            A_base = A0_b_template.expand(Ba, N, L)
            P_AZ = torch.bmm(A_base, ZG.conj().transpose(-1, -2))
            diag_A0_G = (
                gam_a.unsqueeze(1) * (A_base.real * A_base.real + A_base.imag * A_base.imag)
            ).sum(dim=-1)
            P_H_PH = torch.bmm(torch.bmm(P_AZ, H), P_AZ.conj().transpose(-1, -2))
            den = (diag_A0_G + P_H_PH.diagonal(dim1=-2, dim2=-1).real).clamp_min(1e-12)
            num_x = (R_a * P_AZ.conj()).sum(dim=-1)
            g_new = num_x / den.to(torch.complex128)
            if cfg.phase_gauge == "ramp":
                g_new = _project_gain_phase_ramp(g_new)
            else:
                g_new[:, 0] = 1.0 + 0.0j
            c_new_full = g_new - 1.0
            Ap_new = g_new.unsqueeze(-1) * A_base
            c_full[idx] = c_new_full
        else:
            if cfg.linearize_mode == "fixed":
                A_base = A0_b_template.expand(Ba, N, L)
                Phi_cur = Phi0_b_template.expand(Ba, N, L)
            else:
                A_base = Ap_a
                Phi_cur = Ap_a * d_factor.view(1, 1, L)

            P_PhiZ = torch.bmm(Phi_cur, ZG.conj().transpose(-1, -2))
            P_AZ = torch.bmm(A_base, ZG.conj().transpose(-1, -2))

            phi_abs2 = Phi_cur.real * Phi_cur.real + Phi_cur.imag * Phi_cur.imag
            diag_Phi_G = (gam_a.unsqueeze(1) * phi_abs2).sum(dim=-1)
            PPhi_H_PPhiH = torch.bmm(torch.bmm(P_PhiZ, H), P_PhiZ.conj().transpose(-1, -2))
            den = (diag_Phi_G + PPhi_H_PPhiH.diagonal(dim1=-2, dim2=-1).real).clamp_min(1e-12)

            term_x = (R_a * P_PhiZ.conj()).sum(dim=-1)
            diag_A_G_PhiH = (gam_a.unsqueeze(1) * (A_base * Phi_cur.conj())).sum(dim=-1)
            PA_H_PPhiH = torch.bmm(torch.bmm(P_AZ, H), P_PhiZ.conj().transpose(-1, -2))
            term_a = diag_A_G_PhiH + PA_H_PPhiH.diagonal(dim1=-2, dim2=-1)

            step_c = (term_x - term_a).real / den
            if cfg.location_gauge == "none":
                step_c[:, 0] = 0.0

            if cfg.linearize_mode == "fixed":
                c_new_full = step_c.clamp(-cfg.max_loc_abs_lambda, cfg.max_loc_abs_lambda)
                if cfg.location_gauge == "nodilation":
                    c_new_full = _remove_mean_and_slope(c_new_full)
                else:
                    c_new_full[:, 0] = 0.0
                Ap_new = A_base + c_new_full.unsqueeze(-1).to(torch.complex128) * Phi_cur
            else:
                delta_c = step_c.clamp(-cfg.max_loc_step_lambda, cfg.max_loc_step_lambda)
                c_new_full = (c_full[idx] + delta_c).clamp(
                    -cfg.max_loc_abs_lambda, cfg.max_loc_abs_lambda
                )
                if cfg.location_gauge == "nodilation":
                    c_new_full = _remove_mean_and_slope(c_new_full)
                else:
                    c_new_full[:, 0] = 0.0
                pos_cur = pos_nom.unsqueeze(0) + c_new_full
                Ap_new = build_ula_manifold(theta_rad.unsqueeze(0), pos_cur, sign=cfg.sign)
            c_full[idx] = c_new_full

        # --- M-step for sigma^2 (Eq. 17 + Eq. 49 with updated A'_new) ---
        P_newZ = torch.bmm(Ap_new, ZG.conj().transpose(-1, -2))
        tr_Rx = R_a.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
        tr_cross = (P_newZ * R_a.conj()).real.sum(dim=(-1, -2))
        ap_abs2 = Ap_new.real * Ap_new.real + Ap_new.imag * Ap_new.imag
        tr_ApG = (gam_a.unsqueeze(1) * ap_abs2).sum(dim=(-1, -2))
        Pnew_H_PnewH = torch.bmm(torch.bmm(P_newZ, H), P_newZ.conj().transpose(-1, -2))
        tr_ApH = Pnew_H_PnewH.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1)
        resid = (tr_Rx - 2.0 * tr_cross + tr_ApG + tr_ApH).clamp_min(0.0)
        sig2_new = (resid / float(N)).clamp_min(cfg.sigma2_min)

        # --- Convergence check ---
        rel_diff = torch.linalg.vector_norm(gam_new - gam_a, dim=-1) / (
            torch.linalg.vector_norm(gam_a, dim=-1).clamp_min(1e-12)
        )
        done_a = rel_diff < float(cfg.tol)

        gamma[idx] = gam_new
        sigma2[idx] = sig2_new
        A_prime[idx] = Ap_new
        iters[idx] = _it
        if torch.any(done_a):
            done_idx = idx[done_a]
            converged[done_idx] = True
            active[done_idx] = False

    # Restore original covariance scale to gamma and sigma2
    gamma_out = gamma * scale_rx.view(B, 1)
    sigma2_out = sigma2 * scale_rx

    return {
        "gamma": gamma_out,
        "c": c_full[:, 1:],
        "c_full": c_full,
        "sigma2": sigma2_out,
        "iters": iters,
        "converged": converged,
        "grid_deg": grid_deg,
    }


def _find_peak_clusters_circular(
    gamma_1d: np.ndarray,
    grid_deg: np.ndarray,
    n_sources: int,
    include_end_90: bool = False,
    min_peak_sep_deg: float = 4.0,
    max_half_bins: int = 4,
    rel_thresh: float = 1e-3,
) -> list[dict]:
    """Locate up to ``n_sources`` spectral peaks and their adjacent bin clusters."""
    g = np.asarray(gamma_1d, dtype=np.float64).ravel()
    L = g.size
    if L == 0 or float(np.max(g)) <= 0.0:
        return []

    circular = not include_end_90
    step_deg = float(abs(grid_deg[1] - grid_deg[0])) if L > 1 else 1.0

    peaks: list[int] = []
    for i in range(L):
        val = g[i]
        if val <= 0.0:
            continue
        left = g[(i - 1) % L] if circular else (g[i - 1] if i > 0 else -np.inf)
        right = g[(i + 1) % L] if circular else (g[i + 1] if i < L - 1 else -np.inf)
        if val >= left and val >= right and (val > left or val > right):
            peaks.append(i)
    if not peaks:
        peaks = [int(np.argmax(g))]

    candidates: list[dict] = []
    for p in peaks:
        peak_val = g[p]
        thresh = peak_val * rel_thresh
        cluster = [p]
        prev_val = peak_val
        for s in range(1, max_half_bins + 1):
            j = (p - s) % L if circular else p - s
            if j < 0 or j >= L or j in cluster:
                break
            if g[j] <= prev_val and g[j] >= thresh:
                cluster.append(j)
                prev_val = g[j]
            else:
                break
        prev_val = peak_val
        for s in range(1, max_half_bins + 1):
            j = (p + s) % L if circular else p + s
            if j < 0 or j >= L or j in cluster:
                break
            if g[j] <= prev_val and g[j] >= thresh:
                cluster.append(j)
                prev_val = g[j]
            else:
                break
        power = float(np.sum(g[cluster]))
        candidates.append(
            {
                "peak_idx": p,
                "peak_deg": float(grid_deg[p]),
                "cluster": sorted(set(cluster)),
                "power": power,
            }
        )

    candidates.sort(key=lambda item: item["power"], reverse=True)

    selected: list[dict] = []
    for cand in candidates:
        too_close = False
        for chosen in selected:
            diff = abs(((cand["peak_deg"] - chosen["peak_deg"] + 90.0) % 180.0) - 90.0)
            if diff < min_peak_sep_deg:
                too_close = True
                break
        if not too_close:
            selected.append(cand)
            if len(selected) == n_sources:
                break

    if len(selected) > 1:
        peak_angles = [item["peak_deg"] for item in selected]
        for k, item in enumerate(selected):
            kept = []
            for idx_b in item["cluster"]:
                deg_b = float(grid_deg[idx_b])
                dists = [abs(((deg_b - pa + 90.0) % 180.0) - 90.0) for pa in peak_angles]
                if int(np.argmin(dists)) == k:
                    kept.append(idx_b)
            if item["peak_idx"] not in kept:
                kept.append(item["peak_idx"])
            item["cluster"] = sorted(set(kept))

    for item in selected:
        p_deg = item["peak_deg"]
        offsets = [((float(grid_deg[b]) - p_deg + 90.0) % 180.0) - 90.0 for b in item["cluster"]]
        item["lo_off"] = min(offsets) - 0.5 * step_deg
        item["hi_off"] = max(offsets) + 0.5 * step_deg

    return selected


def _calibrated_steering_np(
    theta_deg: np.ndarray,
    cfg: SBACConfig,
    c_full_1d: np.ndarray,
) -> np.ndarray:
    """Evaluate exact calibrated steering matrix ``(N, G)`` in NumPy complex128."""
    theta_rad = np.deg2rad(np.asarray(theta_deg, dtype=np.float64).ravel())
    sin_t = np.sin(theta_rad)
    pos_nom = np.arange(cfg.n_sensors, dtype=np.float64) * float(cfg.d_lambda)
    if cfg.mode == "gain_phase":
        phase = (float(cfg.sign) * 2.0 * np.pi) * pos_nom[:, None] * sin_t[None, :]
        A = np.exp(1j * phase)
        g = (1.0 + np.asarray(c_full_1d, dtype=np.complex128)).reshape(-1, 1)
        return g * A
    pos_cal = pos_nom + np.asarray(c_full_1d, dtype=np.float64).ravel()
    phase = (float(cfg.sign) * 2.0 * np.pi) * pos_cal[:, None] * sin_t[None, :]
    return np.exp(1j * phase)


def refine_doa_single(
    R_x_np: np.ndarray,
    gamma_np: np.ndarray,
    c_full_np: np.ndarray,
    sigma2: float,
    grid_deg: np.ndarray,
    cfg: SBACConfig,
) -> np.ndarray:
    """Section III-C off-grid refined DOA estimation via exact concentrated ML."""
    clusters = _find_peak_clusters_circular(
        gamma_np,
        grid_deg,
        n_sources=cfg.n_sources,
        include_end_90=cfg.include_end_90,
        min_peak_sep_deg=cfg.min_peak_sep_deg,
        max_half_bins=cfg.cluster_max_half_bins,
        rel_thresh=cfg.cluster_rel_thresh,
    )
    if not clusters:
        return np.empty(0, dtype=np.float64)

    N = cfg.n_sensors
    L = int(grid_deg.shape[0])
    A_cal_grid = _calibrated_steering_np(grid_deg, cfg, c_full_np)  # (N, L)
    eye_N = np.eye(N, dtype=np.complex128)
    R_x = 0.5 * (R_x_np + R_x_np.conj().T)

    refined = []
    for item in clusters:
        keep = np.ones(L, dtype=bool)
        keep[np.asarray(item["cluster"], dtype=int)] = False
        A_mk = A_cal_grid[:, keep]
        g_mk = gamma_np[keep]
        Sigma_mk = (
            float(max(sigma2, cfg.sigma2_min)) * eye_N
            + (A_mk * g_mk[None, :]) @ A_mk.conj().T
        )
        Sigma_mk = 0.5 * (Sigma_mk + Sigma_mk.conj().T)
        min_diag = max(float(np.mean(np.real(np.diag(Sigma_mk)))) * 1e-9, cfg.sigma2_min)
        try:
            L_chol = np.linalg.cholesky(Sigma_mk + min_diag * eye_N)
            S1 = np.linalg.solve(L_chol.conj().T, np.linalg.solve(L_chol, eye_N))
        except np.linalg.LinAlgError:
            S1 = np.linalg.pinv(Sigma_mk + 1e-6 * eye_N)
        S2 = S1 @ R_x @ S1

        lo = min(float(item["lo_off"]), -cfg.refine_half_window_deg)
        hi = max(float(item["hi_off"]), cfg.refine_half_window_deg)
        n_fine = max(3, int(round((hi - lo) / cfg.refine_step_deg)) + 1)
        offsets = np.linspace(lo, hi, n_fine, dtype=np.float64)
        cand_deg = ((item["peak_deg"] + offsets + 90.0) % 180.0) - 90.0
        if cfg.include_end_90:
            cand_deg = np.clip(item["peak_deg"] + offsets, -90.0, 90.0)

        A_scan = _calibrated_steering_np(cand_deg, cfg, c_full_np)
        S1A = S1 @ A_scan
        S2A = S2 @ A_scan
        q = np.real(np.sum(A_scan.conj() * S1A, axis=0)).clip(min=1e-15)
        r = np.real(np.sum(A_scan.conj() * S2A, axis=0))
        score = r / q
        best_idx = int(np.argmax(score))
        refined.append(float(cand_deg[best_idx]))

    return np.sort(np.asarray(refined, dtype=np.float64))


def estimate_sbac_batch(
    X_batch: np.ndarray | torch.Tensor,
    cfg: SBACConfig,
    device: str | torch.device | None = None,
) -> dict:
    """End-to-end SBAC DOA + perturbation estimation on a batch of snapshot matrices."""
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    X_t = torch.as_tensor(X_batch, dtype=torch.complex128, device=dev)
    if X_t.ndim == 2:
        X_t = X_t.unsqueeze(0)
    R_x = sample_covariance(X_t)
    em_out = sbac_em_batched(R_x, cfg)

    R_np = R_x.detach().cpu().numpy()
    gamma_np = em_out["gamma"].detach().cpu().numpy()
    c_full_np = em_out["c_full"].detach().cpu().numpy()
    sigma2_np = em_out["sigma2"].detach().cpu().numpy()
    grid_deg_np = em_out["grid_deg"].detach().cpu().numpy()

    doa_list = [
        refine_doa_single(R_np[b], gamma_np[b], c_full_np[b], float(sigma2_np[b]), grid_deg_np, cfg)
        for b in range(R_np.shape[0])
    ]
    return {
        "doa_deg": doa_list,
        "c": em_out["c"].detach().cpu().numpy(),
        "c_full": c_full_np,
        "sigma2": sigma2_np,
        "iters": em_out["iters"].detach().cpu().numpy(),
        "converged": em_out["converged"].detach().cpu().numpy(),
        "gamma": gamma_np,
    }
