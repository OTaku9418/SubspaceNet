"""Unit tests for Scheme-1 Hybrid SubspaceNet + Diff-MUSIC and joint (p, g) Diff-MUSIC."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.diff_music import (  # noqa: E402
    DiffMusicConfig,
    calibrate_diff_music_batched,
    predict_diff_music_batched,
)
from src.hybrid_subnet_diffmusic import (  # noqa: E402
    HybridConfig,
    physical_subspace_loss_per_array,
    run_frozen_hybrid_batched,
    train_hybrid_subnet_diffmusic_batched,
)
from src.models import SubspaceNet  # noqa: E402
from src.subnet_finetune import build_autocorrelation_batched  # noqa: E402


def _synth_mixed_grouped(K: int, S: int, N: int = 8, M: int = 2, T: int = 100, snr_db: float = 20.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    pos_nom = np.arange(N, dtype=np.float64) * 0.5
    dp = rng.uniform(-0.05, 0.05, size=(K, N))
    dp -= dp.mean(axis=-1, keepdims=True)
    pos_true = pos_nom[None, :] + dp

    amp = 1.0 + rng.normal(0.0, 0.10, size=(K, N))
    amp = np.clip(amp, 0.5, 1.8)
    ph = rng.normal(0.0, np.deg2rad(10.0), size=(K, N))
    idx = np.arange(N, dtype=np.float64)
    c = idx - idx.mean()
    ph = ph - ph.mean(axis=-1, keepdims=True) - ((ph @ c) / (c @ c))[:, None] * c[None, :]
    gain_true = amp * np.exp(1j * ph)

    amp_s = 10.0 ** (snr_db / 20.0)
    X = np.empty((K, S, N, T), dtype=np.complex64)
    Y = np.empty((K, S, M), dtype=np.float64)
    for k in range(K):
        for s in range(S):
            while True:
                ang = np.sort(rng.uniform(-75.0, 75.0, size=M))
                if np.min(np.diff(ang)) > 15.0:
                    break
            th = np.deg2rad(ang)
            Y[k, s] = th
            A = gain_true[k][:, None] * np.exp(-2j * np.pi * pos_true[k][:, None] * np.sin(th)[None, :])
            sig = amp_s * (rng.standard_normal((M, T)) + 1j * rng.standard_normal((M, T))) / np.sqrt(2.0)
            noi = (rng.standard_normal((N, T)) + 1j * rng.standard_normal((N, T))) / np.sqrt(2.0)
            X[k, s] = (A @ sig + noi).astype(np.complex64)
    return X, Y, pos_true, gain_true, pos_nom


def test_diff_music_joint_pos_and_gain_recovery():
    """Joint Diff-MUSIC (L_SL,P) must drastically beat nominal & pos-only on mixed mismatch."""
    X_cal, Y_cal, pos_true, gain_true, pos_nom = _synth_mixed_grouped(K=2, S=40, snr_db=20.0, seed=11)
    X_te, Y_te, _, _, _ = _synth_mixed_grouped(K=2, S=20, snr_db=20.0, seed=11)

    cfg_nom = DiffMusicConfig(n_sensors=8, n_sources=2, sign=-1)
    p_nom = predict_diff_music_batched(X_te, pos_nom, cfg_nom, device="cpu")
    err_nom = float(np.mean(np.abs(p_nom - np.rad2deg(Y_te))))

    cfg_joint = DiffMusicConfig(
        n_sensors=8,
        n_sources=2,
        sign=-1,
        loss_mode="sl_p",
        epochs=140,
        batch_size=40,
        lr=1.5e-2,
        lr_gain=3e-2,
        calibrate_pos=True,
        calibrate_gain=True,
    )
    cal = calibrate_diff_music_batched(X_cal, cfg_joint, y_cal_rad=Y_cal, device="cpu", seed=1)
    p_joint = predict_diff_music_batched(
        X_te, cal["pos_hat"], cfg_joint, device="cpu", gain_complex=cal["gain_hat"]
    )
    err_joint = float(np.mean(np.abs(p_joint - np.rad2deg(Y_te))))
    assert err_joint < 0.35 and err_joint < err_nom * 0.25


def test_physical_subspace_loss_zero_at_true_manifold():
    """Exact rank-M signal covariance must yield ~0 physical projection loss."""
    N, M, K, B = 8, 2, 2, 4
    pos = torch.arange(N, dtype=torch.float64).unsqueeze(0).repeat(K, 1) * 0.5
    pos[0, 3] += 0.04
    pos[1, 5] -= 0.03
    th = torch.tensor([[[ -0.4, 0.5 ]] * B, [[ -0.2, 0.7 ]] * B], dtype=torch.float64)
    phase = -2.0 * np.pi * pos.unsqueeze(1).unsqueeze(-1) * torch.sin(th).unsqueeze(-2)
    A = torch.exp(1j * phase.to(torch.complex128)) / np.sqrt(N)
    R = torch.matmul(A, A.conj().transpose(-1, -2)) + 1e-6 * torch.eye(N, dtype=torch.complex128)
    tot, proj = physical_subspace_loss_per_array(R, th, pos, sign=-1, slp_weight=0.0)
    assert float(proj.max()) < 1e-6
    assert float(tot.max()) < 1e-6


def test_hybrid_frozen_and_joint_smoke():
    X_cal, Y_cal, _, _, _ = _synth_mixed_grouped(K=2, S=20, snr_db=20.0, seed=21)
    X_te, Y_te, _, _, _ = _synth_mixed_grouped(K=2, S=10, snr_db=20.0, seed=21)
    X_cal_ac = build_autocorrelation_batched(X_cal, tau=8, device="cpu")
    X_te_ac = build_autocorrelation_batched(X_te, tau=8, device="cpu")
    base = SubspaceNet(tau=8, M=2, diff_method="root_music").state_dict()

    dm_cfg = DiffMusicConfig(
        n_sensors=8, n_sources=2, sign=-1, loss_mode="ul", epochs=5, batch_size=20, calibrate_pos=True
    )
    out_frz = run_frozen_hybrid_batched(X_cal_ac, X_te_ac, base, dm_cfg, tau=8, device="cpu", seed=1)
    assert out_frz["preds_deg"].shape == (2, 10, 2)
    assert np.isfinite(out_frz["preds_deg"]).all()

    hcfg = HybridConfig(
        tau=8, n_sensors=8, n_sources=2, calibrate_pos=True, calibrate_gain=True,
        init_epochs=10, epochs=4, batch_size=16,
    )
    out_hyb = train_hybrid_subnet_diffmusic_batched(
        X_cal, X_cal_ac, Y_cal, X_te, X_te_ac, base, hcfg, device="cpu", seed=2
    )
    assert out_hyb["preds_pure_deg"].shape == (2, 10, 2)
    assert out_hyb["preds_gated_deg"].shape == (2, 10, 2)
    assert np.isfinite(out_hyb["preds_gated_deg"]).all()
    assert 0.0 <= out_hyb["gate_w_mean"] <= 1.0
