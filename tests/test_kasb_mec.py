"""Unit tests for src/kasb_mec.py (Liu et al., IEEE TAP Aug. 2026)."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from src.kasb_mec import (
    KASBMECConfig,
    _build_nominal_dict_and_deriv,
    build_grid_deg,
    estimate_kasb_mec_batch,
    kasb_mec_batched,
)


def _sim_gain_phase_snapshots(
    n_sensors: int,
    doas_deg: list[float],
    n_snapshots: int,
    snr_db: float,
    rho: np.ndarray,
    phi_rad: np.ndarray,
    sign: int = -1,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = np.arange(n_sensors, dtype=np.float64) * 0.5
    sin_t = np.sin(np.deg2rad(np.asarray(doas_deg, dtype=np.float64)))
    A0 = np.exp(1j * (float(sign) * 2.0 * np.pi) * pos[:, None] * sin_t[None, :])
    g = (rho * np.exp(1j * phi_rad)).reshape(-1, 1)
    A = g * A0
    K = len(doas_deg)
    S = (rng.standard_normal((K, n_snapshots)) + 1j * rng.standard_normal((K, n_snapshots))) / math.sqrt(2.0)
    noise_std = 10.0 ** (-snr_db / 20.0)
    N = noise_std * (
        rng.standard_normal((n_sensors, n_snapshots)) + 1j * rng.standard_normal((n_sensors, n_snapshots))
    ) / math.sqrt(2.0)
    return (A @ S + N).astype(np.complex128)


def test_rx_algebraic_identities_match_literal_snapshot_equations():
    """Verify covariance-domain identities match literal Eqs. (32)-(33), (41)-(50) to 1e-10."""
    rng = np.random.default_rng(123)
    N, L, T = 8, 36, 40
    Phi_e = rng.standard_normal((N, L)) + 1j * rng.standard_normal((N, L))
    X = rng.standard_normal((N, T)) + 1j * rng.standard_normal((N, T))
    R_x = (X @ X.conj().T) / float(T)
    gamma = rng.uniform(0.05, 1.5, size=L)
    sigma2 = 0.25
    beta = 1.0 / sigma2

    # Literal Eqs. (32)-(33) with full L x L Sigma_S
    Lam = np.diag(gamma)
    Sigma_X = sigma2 * np.eye(N) + Phi_e @ Lam @ Phi_e.conj().T
    Sigma_X_inv = np.linalg.inv(Sigma_X)
    Sigma_S = Lam - Lam @ Phi_e.conj().T @ Sigma_X_inv @ Phi_e @ Lam
    M_lit = beta * Sigma_S @ Phi_e.conj().T @ X  # (L, T)
    D_lit = M_lit @ M_lit.conj().T + float(T) * Sigma_S  # (L, L)

    # Covariance-domain fast identities
    Z = Sigma_X_inv @ Phi_e  # (N, L)
    W = np.diag(gamma) @ Z.conj().T  # (L, N)
    H_res = R_x - Sigma_X

    # 1. Posterior signal mean norm squared: (1/T) ||M_{n,:}||^2
    m2_lit = np.real(np.sum(M_lit * M_lit.conj(), axis=1)) / float(T)
    m2_fast = (gamma ** 2) * np.real(np.sum(Z.conj() * (R_x @ Z), axis=0))
    np.testing.assert_allclose(m2_fast, m2_lit, atol=1e-10, rtol=1e-10)

    # 2. Residual Frobenius norm: ||X - Phi_e M||_F^2 = T * sigma^4 * tr(Sigma_X^{-1} R_x Sigma_X^{-1})
    resid_lit = float(np.sum(np.abs(X - Phi_e @ M_lit) ** 2))
    resid_fast = float(T) * (sigma2 ** 2) * float(np.real(np.trace(Sigma_X_inv @ R_x @ Sigma_X_inv)))
    np.testing.assert_allclose(resid_fast, resid_lit, atol=1e-10, rtol=1e-10)

    # 3. Calibration quadratic & linear terms: (1/T) diag(Phi_g D Phi_g^H) & (1/T) diag(X M^H Phi_g^H)
    Phi_g = rng.standard_normal((N, L)) + 1j * rng.standard_normal((N, L))
    g1_lit = np.real(np.diag(Phi_g @ D_lit @ Phi_g.conj().T)) / float(T)
    P_g = Phi_g @ W
    g1_fast = np.sum(gamma[None, :] * (np.abs(Phi_g) ** 2), axis=1) + np.real(
        np.diag(P_g @ H_res @ P_g.conj().T)
    )
    np.testing.assert_allclose(g1_fast, g1_lit, atol=1e-10, rtol=1e-10)

    g2_lit = np.diag(X @ M_lit.conj().T @ Phi_g.conj().T) / float(T)
    g2_fast = np.sum(R_x * P_g.conj(), axis=1)
    np.testing.assert_allclose(g2_fast, g2_lit, atol=1e-10, rtol=1e-10)


def test_kasb_mec_scale_invariance():
    """Multiplying snapshots X by any positive constant yields identical DOA, rho, phi."""
    rho_true = np.array([1.0, 0.9, 1.12, 0.95, 1.08, 0.88, 1.05, 0.97])
    phi_true = np.deg2rad(np.array([0.0, 8.0, -10.0, 6.0, -7.0, 9.0, -5.0, -1.0]))
    X1 = _sim_gain_phase_snapshots(8, [-22.3, 18.7], 100, 20.0, rho_true, phi_true, sign=-1, seed=7)
    X2 = 37.5 * X1

    cfg = KASBMECConfig(n_sensors=8, n_sources=2, sign=-1, max_iter=150, normalize_rx=True)
    out1 = estimate_kasb_mec_batch(X1, cfg, device="cpu")
    out2 = estimate_kasb_mec_batch(X2, cfg, device="cpu")

    np.testing.assert_allclose(out1["doa_deg"][0], out2["doa_deg"][0], atol=1e-8)
    np.testing.assert_allclose(out1["rho"], out2["rho"], atol=1e-8)
    np.testing.assert_allclose(out1["phi"], out2["phi"], atol=1e-8)


def test_kasb_mec_gain_phase_recovery_and_ambiguity_mitigation():
    """KASB-MEC with von Mises & Rician priors recovers accurate DOAs under gain/phase mismatch."""
    rho_true = np.array([1.02, 0.86, 1.15, 0.91, 1.10, 0.88, 1.06, 0.96])
    phi_raw = np.deg2rad(np.array([-12.0, 14.0, -9.0, 11.0, -8.0, 13.0, -10.0, 1.0]))
    # Remove linear ramp so true error is zero-mean, zero-slope
    idx = np.arange(8, dtype=np.float64)
    c = idx - idx.mean()
    phi_true = phi_raw - phi_raw.mean() - (phi_raw @ c) / (c @ c) * c

    true_doas = [-25.4, 31.6]
    X = _sim_gain_phase_snapshots(8, true_doas, 100, 20.0, rho_true, phi_true, sign=-1, seed=42)
    cfg = KASBMECConfig(
        n_sensors=8,
        n_sources=2,
        sign=-1,
        kappa=10.0,
        rician_tau=0.15,
        w_g=2.0,
        w_phi=2.0,
        max_iter=250,
    )
    out = estimate_kasb_mec_batch(X, cfg, device="cpu")
    est = out["doa_deg"][0]
    err = np.max(np.abs(est - np.sort(true_doas)))
    assert err < 1.5, f"Expected max DOA error < 1.5 deg, got {err:.3f} deg (est={est})"
    assert np.all(np.isfinite(out["rho"])) and np.all(np.isfinite(out["phi"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_kasb_mec_cpu_cuda_parity():
    rho_true = np.ones(8)
    phi_true = np.zeros(8)
    Xs = np.stack(
        [
            _sim_gain_phase_snapshots(8, [-30.2, 14.7], 100, 15.0, rho_true, phi_true, sign=-1, seed=i)
            for i in range(4)
        ],
        axis=0,
    )
    cfg = KASBMECConfig(n_sensors=8, n_sources=2, sign=-1, max_iter=120)
    out_cpu = estimate_kasb_mec_batch(Xs, cfg, device="cpu")
    out_gpu = estimate_kasb_mec_batch(Xs, cfg, device="cuda")
    for b in range(4):
        np.testing.assert_allclose(out_cpu["doa_deg"][b], out_gpu["doa_deg"][b], atol=1e-4)
    np.testing.assert_allclose(out_cpu["rho"], out_gpu["rho"], atol=1e-5)
    np.testing.assert_allclose(out_cpu["phi"], out_gpu["phi"], atol=1e-5)
