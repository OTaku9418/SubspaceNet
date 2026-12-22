"""Knowledge-Aided Sparse Bayesian Multi-Error Calibration (KASB-MEC).

Reference:
    Zhexian Liu, Shuai Shao, Hongwei Liu, and Tao Su, "Fast and Robust Sparse
    Bayesian Self-Calibration for Decoupling Gain-Phase and Mutual Coupling in
    Super-Resolution DOA Estimation," IEEE Transactions on Antennas and
    Propagation, vol. 74, no. 8, pp. 7683-7698, Aug. 2026.
    DOI: 10.1109/TAP.2026.3692355.

Implemented for narrowband multi-snapshot ULA self-calibration under gain-phase
errors (mutual coupling fixed to identity, ``C = I_N``, matching Section IV-A):
    1. Hybrid sparse prior switching from Generalized Beta Mixture (GBM, Eq. 40)
       in early iterations to Generalized Double Pareto (GDP, Eq. 39) for
       late-stage sparse refinement, with adaptive basis pruning (Table I, 2.8).
    2. Probabilistic soft-constraint array calibration:
       - Rician amplitude prior centered at nominal gain ``nu = 1`` (Eqs. 45-47).
       - Zero-mean von Mises phase prior with concentration ``kappa`` (Eqs. 48-50),
         acting as a circular statistical anchor against linear phase-DOA bias.
    3. Selective first-order off-grid Taylor refinement on active/peak atoms
       (Eqs. 42-44, 54), plus optional concentrated-ML continuous peak polish.
    4. Exact ``R_x`` sufficiency reformulation avoiding ``L x L`` matrices and
       snapshot loops, fully batched in ``complex128`` on CUDA or CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch


RefinementMode = Literal["taylor", "ml", "both"]


@dataclass
class KASBMECConfig:
    """Configuration for KASB-MEC gain-phase self-calibration & DOA estimation."""

    n_sensors: int = 8
    n_sources: int = 2
    d_lambda: float = 0.5
    sign: int = -1  # -1 matches src/system_model.py (-2j*pi); +1 matches paper (+2j*pi)
    grid_min_deg: float = -90.0
    grid_max_deg: float = 90.0
    grid_step_deg: float = 1.0
    include_end_max: bool = False  # False -> [-90, 90) (L=180, no +-90 dup at d=0.5)
    # Table I algorithmic parameters
    max_iter: int = 300
    eps_th0: float = 1e-4  # convergence threshold on ||gamma_new - gamma|| / ||gamma||
    eps_th1: float = 1e-2  # switch from GBM (Eq. 40) to GDP (Eq. 39)
    eps_gamma: float = 0.0  # adaptive pruning threshold (0.0 avoids premature peak death)
    gbm_a: float = 0.5
    gbm_b: float = 0.5
    gdp_h: float = 1e-3
    noise_c: float = 1e-6
    noise_d: float = 1e-6
    # Probabilistic soft-constraint prior parameters (Secs. II-C, II-E, III-B3)
    kappa: float = 10.0  # von Mises concentration (~1 / sigma_phi_rad^2)
    rician_nu: float = 1.0  # nominal amplitude center
    rician_tau: float = 0.15  # Rician scale (std of amplitude error)
    w_g: float = 2.0  # amplitude soft-constraint weight
    w_phi: float = 2.0  # phase soft-constraint weight
    calibrate_gain: bool = True
    calibrate_phase: bool = True
    # Scale invariance & numerical guards
    normalize_rx: bool = True
    sigma2_init_scale: float = 1.0  # Table I Step 1: beta^(0) = 1
    sigma2_min: float = 1e-8
    rho_min: float = 0.25
    rho_max: float = 2.5
    jitter: float = 1e-9
    # Off-grid & peak extraction
    use_offgrid: bool = True
    offgrid_top_k: int = 6  # selective off-grid refinement around top active peaks
    refinement: RefinementMode = "taylor"
    min_peak_sep_deg: float = 4.0
    refine_step_deg: float = 0.01
    refine_half_window_deg: float = 1.5
    cluster_max_half_bins: int = 4
    cluster_rel_thresh: float = 1e-3


def build_grid_deg(cfg: KASBMECConfig) -> np.ndarray:
    span = float(cfg.grid_max_deg - cfg.grid_min_deg)
    n_steps = int(round(span / float(cfg.grid_step_deg)))
    if cfg.include_end_max:
        return np.linspace(cfg.grid_min_deg, cfg.grid_max_deg, n_steps + 1, dtype=np.float64)
    return np.linspace(cfg.grid_min_deg, cfg.grid_max_deg, n_steps, endpoint=False, dtype=np.float64)


def _bessel_ratio_i1_i0(x: torch.Tensor) -> torch.Tensor:
    """Stable computation of modified Bessel ratio ``I_1(x) / I_0(x)`` for ``x >= 0``.

    Uses ``torch.special.i1e(x) / torch.special.i0e(x)`` (exponentially scaled)
    so arbitrarily large arguments (e.g. ``x > 700``) never overflow ``float64``.
    """
    x_safe = x.clamp(min=0.0, max=1e6)
    i0e = torch.special.i0e(x_safe).clamp_min(1e-300)
    i1e = torch.special.i1e(x_safe)
    return (i1e / i0e).clamp(min=0.0, max=1.0)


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
        diag_scale = (
            mat.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1, keepdim=True).clamp_min(1e-6)
        )
        scale = jitter
        for _ in range(6):
            bad = info != 0
            if not torch.any(bad):
                break
            reg = (diag_scale[bad].unsqueeze(-1) * scale) * eye
            chol_b, info_b = torch.linalg.cholesky_ex(mat[bad] + reg)
            chol = chol.clone()
            info = info.clone()
            chol[bad] = chol_b
            info[bad] = info_b
            scale *= 10.0
    if torch.any(info != 0):
        bad = info != 0
        out = torch.empty_like(rhs)
        good = ~bad
        if torch.any(good):
            out[good] = torch.cholesky_solve(rhs[good], chol[good], upper=False)
        out[bad] = torch.linalg.pinv(mat[bad]) @ rhs[bad]
        return out
    return torch.cholesky_solve(rhs, chol, upper=False)


def _build_nominal_dict_and_deriv(
    grid_deg: np.ndarray,
    cfg: KASBMECConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return nominal steering matrix ``A0`` and angle derivative ``B0 = dA0/dtheta_rad``."""
    theta_rad = torch.as_tensor(np.deg2rad(grid_deg), device=device, dtype=torch.float64)
    pos = torch.arange(cfg.n_sensors, device=device, dtype=torch.float64) * float(cfg.d_lambda)
    sin_t = torch.sin(theta_rad)
    cos_t = torch.cos(theta_rad)
    c_sign = float(cfg.sign) * 2.0 * math.pi
    phase = c_sign * pos.unsqueeze(-1) * sin_t.unsqueeze(0)  # (N, L)
    A0 = torch.exp(1j * phase.to(torch.complex128))
    # Derivative with respect to theta in radians: d(phase)/dtheta = c_sign * pos * cos(theta)
    dphase = c_sign * pos.unsqueeze(-1) * cos_t.unsqueeze(0)
    B0 = (1j * dphase.to(torch.complex128)) * A0
    return A0, B0


def kasb_mec_batched(
    R_x: torch.Tensor,
    n_snapshots: int,
    cfg: KASBMECConfig,
) -> dict[str, torch.Tensor]:
    """Run batched KASB-MEC inference given sample covariances ``R_x (B, N, N)``.

    Args:
        R_x: Sample covariance matrices ``(1/T) X X^H`` of shape ``(B, N, N)``.
        n_snapshots: Number of snapshots ``T``.
        cfg: ``KASBMECConfig``.

    Returns:
        Dictionary with ``gamma``, ``power_spectrum``, ``zeta_rad``, ``rho``,
        ``phi``, ``sigma2``, ``iters``, ``converged``, and ``grid_deg``.
    """
    if R_x.ndim == 2:
        R_x = R_x.unsqueeze(0)
    device = R_x.device
    B, N, _ = R_x.shape
    T = float(n_snapshots)
    if N != cfg.n_sensors:
        raise ValueError(f"Expected n_sensors={cfg.n_sensors}, got {N}")

    R_x = 0.5 * (R_x + R_x.conj().transpose(-1, -2)).to(torch.complex128)
    rx_scale = R_x.diagonal(dim1=-2, dim2=-1).real.mean(dim=-1).clamp_min(1e-12)  # (B,)
    if cfg.normalize_rx:
        R_work = R_x / rx_scale.view(B, 1, 1)
    else:
        R_work = R_x.clone()

    grid_deg_np = build_grid_deg(cfg)
    L = int(grid_deg_np.shape[0])
    A0, B0 = _build_nominal_dict_and_deriv(grid_deg_np, cfg, device)  # (N, L)
    delta_rad = math.radians(float(cfg.grid_step_deg))
    half_step_rad = 0.5 * delta_rad

    # Table I Step 1: Initialize gamma^(0) = 1^T, beta^(0) = 1
    gamma = torch.ones((B, L), device=device, dtype=torch.float64)
    init_sig2 = (
        torch.full((B,), float(cfg.sigma2_init_scale), device=device, dtype=torch.float64)
        if cfg.normalize_rx
        else (rx_scale * float(cfg.sigma2_init_scale)).clamp_min(cfg.sigma2_min)
    )
    beta = 1.0 / init_sig2  # noise precision (B,)
    zeta = torch.zeros((B, L), device=device, dtype=torch.float64)  # off-grid offset [rad]
    rho = torch.ones((B, N), device=device, dtype=torch.float64)  # amplitude gains
    phi = torch.zeros((B, N), device=device, dtype=torch.float64)  # phase errors [rad]
    in_gdp = torch.zeros((B,), device=device, dtype=torch.bool)  # one-way GBM -> GDP latch

    eye_N = torch.eye(N, device=device, dtype=torch.complex128).unsqueeze(0)
    active = torch.ones((B,), device=device, dtype=torch.bool)
    iters = torch.zeros((B,), device=device, dtype=torch.int64)
    converged = torch.zeros((B,), device=device, dtype=torch.bool)

    A0_b = A0.unsqueeze(0)  # (1, N, L)
    B0_b = B0.unsqueeze(0)  # (1, N, L)
    tau2 = max(float(cfg.rician_tau) ** 2, 1e-8)

    for _it in range(1, cfg.max_iter + 1):
        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            break

        Ba = idx.numel()
        R_a = R_work[idx]  # (Ba, N, N)
        gam_a = gamma[idx]  # (Ba, L)
        beta_a = beta[idx]  # (Ba,)
        zeta_a = zeta[idx]  # (Ba, L)
        rho_a = rho[idx]  # (Ba, N)
        phi_a = phi[idx]  # (Ba, N)
        in_gdp_a = in_gdp[idx]  # (Ba,)

        # Build calibrated dictionary Phi_e = diag(rho * exp(j*phi)) @ (A0 + B0 * zeta)
        Phi_base = A0_b + B0_b * zeta_a.unsqueeze(1).to(torch.complex128)  # (Ba, N, L)
        e_phi = torch.exp(1j * phi_a.to(torch.complex128))  # (Ba, N)
        e_full = rho_a.to(torch.complex128) * e_phi  # (Ba, N)
        Phi_e = e_full.unsqueeze(-1) * Phi_base  # (Ba, N, L)

        # --- Step 2.1: Signal posterior moments without forming L x L matrices (Eq. 55) ---
        Phi_G = Phi_e * gam_a.unsqueeze(1)  # (Ba, N, L)
        sig2_a = (1.0 / beta_a).clamp_min(cfg.sigma2_min)
        Sigma_X = sig2_a.view(Ba, 1, 1) * eye_N + torch.bmm(
            Phi_G, Phi_e.conj().transpose(-1, -2)
        )
        Sigma_X = 0.5 * (Sigma_X + Sigma_X.conj().transpose(-1, -2))

        # Z = Sigma_X^{-1} Phi_e : (Ba, N, L)  (Note H = Z^H)
        Z = _safe_cholesky_solve(Sigma_X, Phi_e, jitter=cfg.jitter)
        RZ = torch.bmm(R_a, Z)  # (Ba, N, L)

        # H_{n,:} Phi_{:,n} = Re(sum_m Phi_{m,n}^* Z_{m,n}) >= 0
        v_n = (Phi_e.conj() * Z).real.sum(dim=1).clamp_min(0.0)  # (Ba, L)
        # (1/T) M_{n,:} M_{n,:}^H = gamma_n^2 * (H R_x H^H)_{n,n}
        hRh = (Z.conj() * RZ).real.sum(dim=1).clamp_min(0.0)  # (Ba, L)
        m2_avg = (gam_a * gam_a) * hRh  # (Ba, L) = (1/T) ||M_{n,:}||_2^2
        # upsilon_n = -1 + Sigma_S(n,n) / gamma_n = -gamma_n * v_n in [-1, 0]
        ups_n = -(gam_a * v_n).clamp(min=0.0, max=1.0)  # (Ba, L)

        # --- Step 2.2: Noise precision update (Eq. 41, MacKay fixed-point) ---
        # Exact identity: (1/T) ||X - Phi_e M||_F^2 = sigma^4 * tr(Sigma_X^{-1} R_x Sigma_X^{-1})
        Sinv_I = _safe_cholesky_solve(Sigma_X, eye_N.expand(Ba, N, N), jitter=cfg.jitter)
        Sinv_R = torch.bmm(Sinv_I, R_a)
        tr_SinvRSinv = (Sinv_R * Sinv_I.transpose(-1, -2)).real.sum(dim=(-1, -2)).clamp_min(0.0)
        resid_fro2 = T * (sig2_a * sig2_a) * tr_SinvRSinv  # ||X - Phi_e M||_F^2
        # Effective degrees of freedom: N - sum_n (1 - Sigma_S(n,n)/gamma_n) = N + sum_n ups_n
        dof = (float(N) + ups_n.sum(dim=-1)).clamp_min(1e-3)
        beta_new = (T * dof + float(cfg.noise_c)) / (resid_fro2 + float(cfg.noise_d))
        sig2_new = (1.0 / beta_new).clamp(min=cfg.sigma2_min, max=1e4)
        beta_new = 1.0 / sig2_new

        # Shared covariance-domain quantities for calibration updates:
        # W^H = Sigma_X^{-1} Phi_e Gamma = Z * gamma : (Ba, N, L)
        ZG = Z * gam_a.unsqueeze(1)
        H_res = R_a - Sigma_X  # (Ba, N, N) Hermitian

        # --- Step 2.3: Selective off-grid update (Eqs. 42-44, top-K active atoms) ---
        zeta_new = zeta_a
        if cfg.use_offgrid and _it >= 5:
            K_off = min(int(cfg.offgrid_top_k), L)
            top_vals, top_idx = torch.topk(gam_a, k=K_off, dim=-1)  # (Ba, K_off)
            # Gather active columns for each sample
            idx_exp = top_idx.unsqueeze(1).expand(Ba, N, K_off)
            A_act = e_full.unsqueeze(-1) * torch.gather(A0_b.expand(Ba, N, L), 2, idx_exp)
            B_act = e_full.unsqueeze(-1) * torch.gather(B0_b.expand(Ba, N, L), 2, idx_exp)
            ZG_act = torch.gather(ZG, 2, idx_exp)  # (Ba, N, K_off) = W_act^H
            gam_act = top_vals  # (Ba, K_off)

            # Exact (1/T) D_act = W_act R_x W_act^H + Sigma_{S,act}
            # where Sigma_{S,act} = diag(gam_act) - W_act Sigma_X W_act^H
            # => (1/T) D_act = diag(gam_act) + W_act (R_x - Sigma_X) W_act^H
            WH_act = ZG_act.conj().transpose(-1, -2)  # (Ba, K_off, N) = W_act
            D_act = torch.diag_embed(gam_act.to(torch.complex128)) + torch.bmm(
                torch.bmm(WH_act, H_res), ZG_act
            )  # (Ba, K_off, K_off)
            D_act = 0.5 * (D_act + D_act.conj().transpose(-1, -2))

            BtB = torch.bmm(B_act.conj().transpose(-1, -2), B_act)  # (Ba, K_off, K_off)
            Q_mat = (BtB * D_act.conj()).real  # (Ba, K_off, K_off) symmetric PSD
            # Linear term u = Re{ diag(B_act^H (R_x W_act^H - A_act (1/T) D_act)) }
            # (Full-dictionary cross-contribution from non-active atoms via A_e @ D_{:,act}):
            # Exact: R_x W_act^H - A_e (W R_x W_act^H + Sigma_{S,:,act})
            # Note A_e (W R_x + Sigma_S) W_act^H? Even cleaner:
            # A_e M M_act^H / T + A_e Sigma_{S,:,act}
            # = A_e (Lambda_{:,act} + W H_res W_act^H)
            # = A_act * gam_act + (A_e W) H_res W_act^H
            Ae_full = e_full.unsqueeze(-1) * A0_b.expand(Ba, N, L)  # (Ba, N, L)
            AeW = torch.bmm(Ae_full, ZG.conj().transpose(-1, -2))  # (Ba, N, N)
            resid_act = (
                torch.bmm(R_a, ZG_act)
                - A_act * gam_act.unsqueeze(1)
                - torch.bmm(torch.bmm(AeW, H_res), ZG_act)
            )  # (Ba, N, K_off)
            u_vec = (B_act.conj() * resid_act).real.sum(dim=1)  # (Ba, K_off)

            # Regularized solve for tiny K_off x K_off system
            eye_K = torch.eye(K_off, device=device, dtype=torch.float64).unsqueeze(0)
            q_diag = Q_mat.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).clamp_min(1e-12)
            Q_reg = 0.5 * (Q_mat + Q_mat.transpose(-1, -2)) + (1e-6 * q_diag).unsqueeze(-1) * eye_K
            try:
                zeta_act = torch.linalg.solve(Q_reg, u_vec.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                zeta_act = torch.linalg.lstsq(Q_reg, u_vec.unsqueeze(-1)).solution.squeeze(-1)
            zeta_act = zeta_act.clamp(-half_step_rad, half_step_rad)
            # Only apply where atom carries non-trivial power
            keep_mask = gam_act > (1e-4 * gam_act[:, :1].clamp_min(1e-12))
            zeta_act = torch.where(keep_mask, zeta_act, torch.zeros_like(zeta_act))
            zeta_new = torch.zeros_like(zeta_a)
            zeta_new.scatter_(1, top_idx, zeta_act)

        Phi_base_new = A0_b + B0_b * zeta_new.unsqueeze(1).to(torch.complex128)  # (Ba, N, L)

        # --- Step 2.4: Amplitude Error Update with Rician soft prior (Eqs. 45-47) ---
        rho_new = rho_a
        if cfg.calibrate_gain:
            Phi_g = e_phi.unsqueeze(-1) * Phi_base_new  # (Ba, N, L)
            # P_g = Phi_g @ W = Phi_g @ ZG^H : (Ba, N, N)
            P_g = torch.bmm(Phi_g, ZG.conj().transpose(-1, -2))
            # (1/T) diag(Phi_g D Phi_g^H) = diag(Phi_g Lambda Phi_g^H) + diag(P_g H_res P_g^H)
            phig_abs2 = Phi_g.real * Phi_g.real + Phi_g.imag * Phi_g.imag
            diag_phig_G = (gam_a.unsqueeze(1) * phig_abs2).sum(dim=-1)  # (Ba, N)
            Pg_H_PgH = torch.bmm(torch.bmm(P_g, H_res), P_g.conj().transpose(-1, -2))
            diag_g1_data = (diag_phig_G + Pg_H_PgH.diagonal(dim1=-2, dim2=-1).real).clamp_min(1e-12)
            # (1/T) diag(X M^H Phi_g^H) = diag(R_x P_g^H)
            diag_g2_data = (R_a * P_g.conj()).sum(dim=-1)  # (Ba, N) complex

            # Soft-constraint Rician MAP terms (divided by T since data terms are 1/T):
            # Exact log-Rician derivative: d/drho [-rho^2/(2*tau^2) + log(rho) + log I_0(rho*nu/tau^2)]
            # = -rho/tau^2 + 1/rho + (nu/tau^2) * I_1(rho*nu/tau^2)/I_0(rho*nu/tau^2)
            # Multiply by (w_g * sigma^2) / (2 * T):
            #   g1_prior = (w_g * sig2) / (2 * T * tau^2)
            #   g2_prior = (w_g * sig2) / (2 * T) * [1/rho_old + (nu/tau^2) * I1/I0(rho_old*nu/tau^2)]
            coef_g = (float(cfg.w_g) * sig2_new / (2.0 * T)).unsqueeze(-1)  # (Ba, 1)
            bessel_arg = rho_a * float(cfg.rician_nu) / tau2
            bessel_r = _bessel_ratio_i1_i0(bessel_arg)
            g1 = diag_g1_data + coef_g / tau2
            g2 = diag_g2_data.real + coef_g * (
                1.0 / rho_a.clamp_min(1e-4) + (float(cfg.rician_nu) / tau2) * bessel_r
            )
            rho_new = (g2.abs() / g1.clamp_min(1e-12)).clamp(cfg.rho_min, cfg.rho_max)

        # --- Step 2.5: Phase Error Update with von Mises soft prior (Eqs. 48-50) ---
        phi_new = phi_a
        if cfg.calibrate_phase:
            Phi_p = rho_new.unsqueeze(-1).to(torch.complex128) * Phi_base_new  # (Ba, N, L)
            P_p = torch.bmm(Phi_p, ZG.conj().transpose(-1, -2))  # (Ba, N, N)
            # (1/T) diag(X M^H Phi_p^H) = diag(R_x P_p^H)
            diag_p2_data = (R_a * P_p.conj()).sum(dim=-1)  # (Ba, N) complex
            # von Mises soft anchor: + (w_phi * sig2 * kappa) / (2 * T) along real axis (0 rad)
            anchor = (float(cfg.w_phi) * sig2_new * float(cfg.kappa) / (2.0 * T)).unsqueeze(-1)
            p2 = diag_p2_data + anchor.to(torch.complex128)
            phi_new = torch.angle(p2)  # in (-pi, pi]

        # --- Step 2.7: Hybrid Sparse Prior fixed-point gamma update (Eqs. 39-40) ---
        # Model II (GBM, Eq. 40) when eps_rel > eps_th1
        a_g = float(cfg.gbm_a)
        b_g = float(cfg.gbm_b)
        omega = m2_avg + (2.0 * a_g - 1.0) + 2.0 * ups_n
        disc_gbm = (omega * omega + (8.0 * b_g - 8.0 * ups_n + 4.0) * m2_avg).clamp_min(0.0)
        denom_gbm = (2.0 * (b_g - ups_n) + 1.0).clamp_min(1e-12)
        gam_gbm = ((omega + torch.sqrt(disc_gbm)) / denom_gbm).clamp_min(0.0)

        # Model I (GDP, Eq. 39) when eps_rel <= eps_th1
        h_g = float(cfg.gdp_h)
        gam_safe = gam_a.clamp_min(1e-12)
        xi_n = (-h_g + torch.sqrt(h_g * h_g + 2.0 * gam_safe * (h_g + 2.0))) / gam_safe
        xi2 = (xi_n * xi_n).clamp_min(1e-12)
        term_1 = 1.0 + 2.0 * T * ups_n
        # Note M_{n,:} M_{n,:}^H = T * m2_avg
        disc_gdp = (term_1 * term_1 + 4.0 * T * m2_avg * xi2).clamp_min(0.0)
        gam_gdp = ((term_1 + torch.sqrt(disc_gdp)) / xi2).clamp_min(0.0)

        use_gbm = (~in_gdp_a).unsqueeze(-1)
        gam_new = torch.where(use_gbm, gam_gbm, gam_gdp)

        # --- Step 2.8: Adaptive basis pruning (zero out negligible atoms) ---
        gam_max = gam_new.max(dim=-1, keepdim=True).values.clamp_min(1e-12)
        gam_new = torch.where(gam_new < float(cfg.eps_gamma) * gam_max, torch.zeros_like(gam_new), gam_new)

        # --- Step 2.9: Convergence check & one-way GBM -> GDP transition ---
        diff_norm = torch.linalg.vector_norm(gam_new - gam_a, dim=-1)
        old_norm = torch.linalg.vector_norm(gam_a, dim=-1).clamp_min(1e-12)
        rel_change = diff_norm / old_norm

        # Latch into GDP refinement once GBM coarse phase stabilizes (or after 80 iters)
        switch_now = (~in_gdp_a) & ((rel_change <= float(cfg.eps_th1)) | (_it >= 80))
        next_in_gdp = in_gdp_a | switch_now

        gamma[idx] = gam_new
        beta[idx] = beta_new
        zeta[idx] = zeta_new
        rho[idx] = rho_new
        phi[idx] = phi_new
        in_gdp[idx] = next_in_gdp
        iters[idx] = _it

        # Only allow termination after entering GDP refinement phase
        done = in_gdp_a & (rel_change < float(cfg.eps_th0))
        if torch.any(done):
            done_idx = idx[done]
            active[done_idx] = False
            converged[done_idx] = True

    # --- Step 3: Reconstructed spatial power spectrum (Eq. 53) ---
    # P_s(n) = (1/T) ||mu_n||^2 + Re(Sigma_S(n,n))
    Phi_base_f = A0_b + B0_b * zeta.unsqueeze(1).to(torch.complex128)
    e_full_f = rho.to(torch.complex128) * torch.exp(1j * phi.to(torch.complex128))
    Phi_e_f = e_full_f.unsqueeze(-1) * Phi_base_f
    sig2_f = (1.0 / beta).clamp_min(cfg.sigma2_min)
    Sigma_X_f = sig2_f.view(B, 1, 1) * eye_N + torch.bmm(
        Phi_e_f * gamma.unsqueeze(1), Phi_e_f.conj().transpose(-1, -2)
    )
    Sigma_X_f = 0.5 * (Sigma_X_f + Sigma_X_f.conj().transpose(-1, -2))
    Z_f = _safe_cholesky_solve(Sigma_X_f, Phi_e_f, jitter=cfg.jitter)
    RZ_f = torch.bmm(R_work, Z_f)
    v_f = (Phi_e_f.conj() * Z_f).real.sum(dim=1).clamp_min(0.0)
    hRh_f = (Z_f.conj() * RZ_f).real.sum(dim=1).clamp_min(0.0)
    sigma_s_diag = (gamma - (gamma * gamma) * v_f).clamp_min(0.0)
    power_spectrum = (gamma * gamma) * hRh_f + sigma_s_diag

    if cfg.normalize_rx:
        sigma2_out = sig2_f * rx_scale
        gamma_out = gamma * rx_scale.unsqueeze(-1)
        ps_out = power_spectrum * rx_scale.unsqueeze(-1)
    else:
        sigma2_out = sig2_f
        gamma_out = gamma
        ps_out = power_spectrum

    return {
        "gamma": gamma_out,
        "power_spectrum": ps_out,
        "zeta_rad": zeta,
        "rho": rho,
        "phi": phi,
        "sigma2": sigma2_out,
        "iters": iters,
        "converged": converged,
        "grid_deg": torch.as_tensor(grid_deg_np, device=device, dtype=torch.float64),
    }


def _extract_peaks_and_doas_single(
    R_x_np: np.ndarray,
    ps_np: np.ndarray,
    gamma_np: np.ndarray,
    zeta_rad_np: np.ndarray,
    rho_np: np.ndarray,
    phi_np: np.ndarray,
    sigma2: float,
    grid_deg: np.ndarray,
    cfg: KASBMECConfig,
) -> np.ndarray:
    """Extract ``K`` peaks from ``P_s`` and return refined DOAs in degrees (Eq. 54 + optional ML)."""
    L = int(grid_deg.shape[0])
    step_deg = float(cfg.grid_step_deg)
    full_circle = abs((cfg.grid_max_deg - cfg.grid_min_deg) - 180.0) < 1e-6 and not cfg.include_end_max

    def _ang_dist(a: float, b: float) -> float:
        if full_circle:
            return abs(((a - b + 90.0) % 180.0) - 90.0)
        return abs(a - b)

    # Identify local maxima of P_s
    local_max = []
    for i in range(L):
        if full_circle:
            left = ps_np[(i - 1) % L]
            right = ps_np[(i + 1) % L]
            if ps_np[i] >= left and ps_np[i] >= right and ps_np[i] > 0.0:
                local_max.append(i)
        else:
            ok_l = (i == 0) or (ps_np[i] >= ps_np[i - 1])
            ok_r = (i == L - 1) or (ps_np[i] >= ps_np[i + 1])
            if ok_l and ok_r and ps_np[i] > 0.0:
                local_max.append(i)

    local_max.sort(key=lambda idx: float(ps_np[idx]), reverse=True)
    order_all = list(np.argsort(ps_np)[::-1])

    selected_idx: list[int] = []
    for cand in local_max + order_all:
        if len(selected_idx) >= cfg.n_sources:
            break
        if cand in selected_idx:
            continue
        deg_c = float(grid_deg[cand])
        if any(_ang_dist(deg_c, float(grid_deg[s])) < cfg.min_peak_sep_deg for s in selected_idx):
            continue
        selected_idx.append(int(cand))

    # Fallback if sources are closer than min_peak_sep_deg
    for cand in local_max + order_all:
        if len(selected_idx) >= cfg.n_sources:
            break
        if cand not in selected_idx:
            selected_idx.append(int(cand))

    if cfg.refinement == "taylor":
        doas = []
        for idx in selected_idx:
            d = float(grid_deg[idx]) + math.degrees(float(zeta_rad_np[idx]))
            if full_circle:
                d = ((d + 90.0) % 180.0) - 90.0
            else:
                d = float(np.clip(d, cfg.grid_min_deg, cfg.grid_max_deg))
            doas.append(d)
        return np.sort(np.asarray(doas, dtype=np.float64))

    # Concentrated-ML local peak polish using calibrated gain-phase vector
    N = cfg.n_sensors
    pos_nom = np.arange(N, dtype=np.float64) * float(cfg.d_lambda)
    g_cal = (rho_np * np.exp(1j * phi_np)).reshape(-1, 1)
    theta_grid_eff = np.deg2rad(grid_deg) + zeta_rad_np
    A_cal_grid = g_cal * np.exp(
        1j * (float(cfg.sign) * 2.0 * np.pi) * pos_nom[:, None] * np.sin(theta_grid_eff)[None, :]
    )
    eye_N = np.eye(N, dtype=np.complex128)
    R_x = 0.5 * (R_x_np + R_x_np.conj().T)

    # Build clusters around selected peaks
    clusters = []
    for p_idx in selected_idx:
        p_val = float(gamma_np[p_idx])
        clust = [p_idx]
        for direction in (-1, 1):
            for step in range(1, cfg.cluster_max_half_bins + 1):
                nxt = p_idx + direction * step
                if full_circle:
                    nxt %= L
                elif nxt < 0 or nxt >= L:
                    break
                if float(gamma_np[nxt]) >= cfg.cluster_rel_thresh * max(p_val, 1e-15):
                    clust.append(nxt)
                else:
                    break
        clusters.append(sorted(set(clust)))

    doas = []
    for k, p_idx in enumerate(selected_idx):
        keep = np.ones(L, dtype=bool)
        keep[np.asarray(clusters[k], dtype=int)] = False
        A_mk = A_cal_grid[:, keep]
        g_mk = gamma_np[keep]
        Sigma_mk = float(max(sigma2, cfg.sigma2_min)) * eye_N + (A_mk * g_mk[None, :]) @ A_mk.conj().T
        Sigma_mk = 0.5 * (Sigma_mk + Sigma_mk.conj().T)
        min_diag = max(float(np.mean(np.real(np.diag(Sigma_mk)))) * 1e-9, cfg.sigma2_min)
        try:
            L_chol = np.linalg.cholesky(Sigma_mk + min_diag * eye_N)
            S1 = np.linalg.solve(L_chol.conj().T, np.linalg.solve(L_chol, eye_N))
        except np.linalg.LinAlgError:
            S1 = np.linalg.pinv(Sigma_mk + 1e-6 * eye_N)
        S2 = S1 @ R_x @ S1

        center = float(grid_deg[p_idx]) + (
            math.degrees(float(zeta_rad_np[p_idx])) if cfg.refinement == "both" else 0.0
        )
        hw = max(float(cfg.refine_half_window_deg), 1.5 * step_deg)
        n_fine = max(3, int(round(2.0 * hw / float(cfg.refine_step_deg))) + 1)
        offsets = np.linspace(-hw, hw, n_fine, dtype=np.float64)
        if full_circle:
            cand_deg = ((center + offsets + 90.0) % 180.0) - 90.0
        else:
            cand_deg = np.clip(center + offsets, cfg.grid_min_deg, cfg.grid_max_deg)
        A_scan = g_cal * np.exp(
            1j
            * (float(cfg.sign) * 2.0 * np.pi)
            * pos_nom[:, None]
            * np.sin(np.deg2rad(cand_deg))[None, :]
        )
        q = np.real(np.sum(A_scan.conj() * (S1 @ A_scan), axis=0)).clip(min=1e-15)
        r = np.real(np.sum(A_scan.conj() * (S2 @ A_scan), axis=0))
        best_i = int(np.argmax(r / q))
        doas.append(float(cand_deg[best_i]))

    return np.sort(np.asarray(doas, dtype=np.float64))


def estimate_kasb_mec_batch(
    X_batch: np.ndarray | torch.Tensor,
    cfg: KASBMECConfig,
    device: str | torch.device | None = None,
) -> dict:
    """End-to-end KASB-MEC gain-phase self-calibration + DOA estimation."""
    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    X_t = torch.as_tensor(X_batch, dtype=torch.complex128, device=dev)
    if X_t.ndim == 2:
        X_t = X_t.unsqueeze(0)
    T = int(X_t.shape[-1])
    R_x = torch.matmul(X_t, X_t.conj().transpose(-1, -2)) / float(T)
    R_x = 0.5 * (R_x + R_x.conj().transpose(-1, -2))

    out = kasb_mec_batched(R_x, n_snapshots=T, cfg=cfg)

    R_np = R_x.detach().cpu().numpy()
    ps_np = out["power_spectrum"].detach().cpu().numpy()
    gam_np = out["gamma"].detach().cpu().numpy()
    zeta_np = out["zeta_rad"].detach().cpu().numpy()
    rho_np = out["rho"].detach().cpu().numpy()
    phi_np = out["phi"].detach().cpu().numpy()
    sig2_np = out["sigma2"].detach().cpu().numpy()
    grid_np = out["grid_deg"].detach().cpu().numpy()

    doa_list = [
        _extract_peaks_and_doas_single(
            R_np[b],
            ps_np[b],
            gam_np[b],
            zeta_np[b],
            rho_np[b],
            phi_np[b],
            float(sig2_np[b]),
            grid_np,
            cfg,
        )
        for b in range(R_np.shape[0])
    ]
    return {
        "doa_deg": doa_list,
        "rho": rho_np,
        "phi": phi_np,
        "zeta_rad": zeta_np,
        "sigma2": sig2_np,
        "iters": out["iters"].detach().cpu().numpy(),
        "converged": out["converged"].detach().cpu().numpy(),
        "gamma": gam_np,
        "power_spectrum": ps_np,
    }
