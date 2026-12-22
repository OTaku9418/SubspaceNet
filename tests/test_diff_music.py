"""Unit tests for src/diff_music.py and grouped mismatch_state support."""

from __future__ import annotations

import math
import numpy as np
import pytest
import torch

from src.diff_music import (
    DiffMusicConfig,
    calibrate_diff_music_batched,
    predict_diff_music_batched,
)
from src.signal_creation import Samples
from src.system_model import SystemModelParams
from src.utils import set_unified_seed


def _generate_grouped_position_data(
    n_arrays: int,
    n_samples: int,
    eta: float,
    power_snr_db: float,
    seed: int = 123,
):
    """Generate (K, S, N, T) snapshots and (K, S, M) DOAs [rad] with fixed per-array positions."""
    params = (
        SystemModelParams()
        .set_parameter("N", 8)
        .set_parameter("M", 2)
        .set_parameter("T", 100)
        .set_parameter("snr", power_snr_db / 2.0)
        .set_parameter("signal_type", "NarrowBand")
        .set_parameter("signal_nature", "non-coherent")
        .set_parameter("eta", eta)
        .set_parameter("bias", 0.0)
        .set_parameter("sv_noise_var", 0.0)
        .set_parameter("shared_array_mismatch", True)
        .set_parameter("spacing_mode", "additive")
    )
    set_unified_seed(seed)
    sm = Samples(params)
    N, M, T = params.N, params.M, params.T
    X = np.empty((n_arrays, n_samples, N, T), dtype=np.complex128)
    Y = np.empty((n_arrays, n_samples, M), dtype=np.float64)
    pos_true = np.empty((n_arrays, N), dtype=np.float64)
    pos_nom = np.arange(N, dtype=np.float64) * 0.5

    for k in range(n_arrays):
        state = sm._draw_mismatch_state()
        pos_true[k] = pos_nom + state.dist_offset
        for s in range(n_samples):
            sm.set_doa(None)
            x_ks, _, _, _ = sm.samples_creation(mismatch_state=state)
            X[k, s] = x_ks
            Y[k, s] = np.sort(np.asarray(sm.doa, dtype=np.float64))
    return X, Y, pos_true


def _rmspe_deg(est_deg: np.ndarray, gt_deg: np.ndarray) -> float:
    e = np.sort(est_deg)
    g = np.sort(gt_deg)
    d = ((e - g + 90.0) % 180.0) - 90.0
    return float(np.sqrt(np.mean(d * d)))


def test_samples_creation_backward_compatible_and_fixed_state():
    """Passing mismatch_state=None preserves exact legacy RNG stream; passing state fixes array."""
    params = (
        SystemModelParams()
        .set_parameter("N", 8)
        .set_parameter("M", 2)
        .set_parameter("T", 50)
        .set_parameter("snr", 10.0)
        .set_parameter("eta", 0.08)
        .set_parameter("bias", 0.0)
        .set_parameter("shared_array_mismatch", True)
        .set_parameter("spacing_mode", "additive")
    )
    set_unified_seed(99)
    sm1 = Samples(params)
    sm1.set_doa([math.radians(-20.0), math.radians(30.0)])
    x1, _, a1, _ = sm1.samples_creation()

    set_unified_seed(99)
    sm2 = Samples(params)
    sm2.set_doa([math.radians(-20.0), math.radians(30.0)])
    x2, _, a2, _ = sm2.samples_creation(mismatch_state=None)
    np.testing.assert_allclose(x1, x2, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(a1, a2, atol=0.0, rtol=0.0)

    # Fixed mismatch_state must yield identical manifold for identical DOA across calls
    state = sm1._draw_mismatch_state()
    sm1.set_doa([math.radians(-15.0), math.radians(25.0)])
    _, _, a_fixed_1, _ = sm1.samples_creation(mismatch_state=state)
    sm1.set_doa([math.radians(-15.0), math.radians(25.0)])
    _, _, a_fixed_2, _ = sm1.samples_creation(mismatch_state=state)
    np.testing.assert_allclose(a_fixed_1, a_fixed_2, atol=1e-12)


def test_diff_music_physical_oracle_and_sl_p_calibration():
    """dM(phys.) achieves high precision and L_SL,P accurately learns true sensor positions."""
    X_all, Y_all, pos_true = _generate_grouped_position_data(
        n_arrays=3, n_samples=220, eta=0.10, power_snr_db=20.0, seed=7
    )
    X_cal, Y_cal = X_all[:, :180], Y_all[:, :180]
    X_test, Y_test = X_all[:, 180:], Y_all[:, 180:]
    pos_nom = np.arange(8, dtype=np.float64) * 0.5

    cfg = DiffMusicConfig(
        n_sensors=8,
        n_sources=2,
        sign=-1,
        loss_mode="sl_p",
        epochs=120,
        batch_size=64,
        lr=1e-2,
    )
    pred_nom = predict_diff_music_batched(X_test, pos_nom, cfg, device="cpu")
    pred_phys = predict_diff_music_batched(X_test, pos_true, cfg, device="cpu")

    cal = calibrate_diff_music_batched(X_cal, cfg, y_cal_rad=Y_cal, device="cpu", seed=1)
    pred_slp = predict_diff_music_batched(X_test, cal["pos_hat"], cfg, device="cpu")

    gt_deg = np.rad2deg(Y_test)
    err_nom = np.mean([_rmspe_deg(pred_nom[k, s], gt_deg[k, s]) for k in range(3) for s in range(40)])
    err_phys = np.mean([_rmspe_deg(pred_phys[k, s], gt_deg[k, s]) for k in range(3) for s in range(40)])
    err_slp = np.mean([_rmspe_deg(pred_slp[k, s], gt_deg[k, s]) for k in range(3) for s in range(40)])

    # Check learned relative positions match true centered positions closely
    dp_true_c = (pos_true - pos_nom[None, :]) - (pos_true - pos_nom[None, :]).mean(axis=-1, keepdims=True)
    pos_rmse = float(np.sqrt(np.mean((cal["delta_p_hat"] - dp_true_c) ** 2)))

    assert err_phys < 0.4, f"dM(phys.) error too high: {err_phys:.3f} deg"
    assert pos_rmse < 0.02, f"L_SL,P position RMSE too high: {pos_rmse:.4f} lambda"
    assert err_slp < 0.5 * err_nom, f"L_SL,P ({err_slp:.3f}) should clearly beat nominal ({err_nom:.3f})"


def test_diff_music_unsupervised_jains_index_and_sl_theta():
    """Unsupervised L_UL reduces Jain's index and improves DOA accuracy; L_SL,theta flows grads."""
    X_all, Y_all, _pos_true = _generate_grouped_position_data(
        n_arrays=2, n_samples=160, eta=0.10, power_snr_db=20.0, seed=19
    )
    X_cal, Y_cal = X_all[:, :120], Y_all[:, :120]
    X_test, Y_test = X_all[:, 120:], Y_all[:, 120:]
    pos_nom = np.arange(8, dtype=np.float64) * 0.5

    cfg_ul = DiffMusicConfig(
        n_sensors=8,
        n_sources=2,
        sign=-1,
        loss_mode="ul",
        epochs=80,
        batch_size=64,
        lr=8e-3,
    )
    cal_ul = calibrate_diff_music_batched(X_cal, cfg_ul, y_cal_rad=None, device="cpu", seed=2)
    assert cal_ul["loss_history"][-1] < cal_ul["loss_history"][0], "UL Jain's index loss did not decrease"

    pred_nom = predict_diff_music_batched(X_test, pos_nom, cfg_ul, device="cpu")
    pred_ul = predict_diff_music_batched(X_test, cal_ul["pos_hat"], cfg_ul, device="cpu")
    gt_deg = np.rad2deg(Y_test)
    err_nom = np.mean([_rmspe_deg(pred_nom[k, s], gt_deg[k, s]) for k in range(2) for s in range(40)])
    err_ul = np.mean([_rmspe_deg(pred_ul[k, s], gt_deg[k, s]) for k in range(2) for s in range(40)])
    assert err_ul < err_nom, f"UL ({err_ul:.3f}) should beat nominal ({err_nom:.3f})"

    # Quick smoke test that sl_theta produces finite gradients & updates delta_p
    cfg_st = DiffMusicConfig(
        n_sensors=8, n_sources=2, sign=-1, loss_mode="sl_theta", epochs=5, batch_size=64, lr=5e-3
    )
    cal_st = calibrate_diff_music_batched(X_cal[:, :64], cfg_st, y_cal_rad=Y_cal[:, :64], device="cpu", seed=3)
    assert np.all(np.isfinite(cal_st["delta_p_hat"]))
    assert float(np.linalg.norm(cal_st["delta_p_hat"])) > 1e-6
