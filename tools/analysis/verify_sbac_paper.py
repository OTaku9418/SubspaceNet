"""Sanity verification of src/sbac.py against Liu & Zhou (IEEE TSP 2013) Figs. 4 & 5.

Reproduces:
  - Sec. VI-C (Fig. 4): Gain/phase uncertainty, M=8, K=2, N=30 snapshots, I=300 trials
  - Sec. VI-D (Fig. 5): Sensor location error, M=8, K=2, N=30 snapshots, I=300 trials
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.sbac import SBACConfig, estimate_sbac_batch  # noqa: E402


def _rmse_doa_paper(preds_list: list[np.ndarray], trues: np.ndarray) -> tuple[float, float]:
    """Paper Eq. (41) RMSE [deg] and failure rate (n_preds < K)."""
    sq_sum = 0.0
    n_used = 0
    n_fail = 0
    K = trues.shape[1]
    for pred, gt in zip(preds_list, trues):
        gt_s = np.sort(gt)
        p = np.asarray(pred, dtype=np.float64).ravel()
        if p.size < K:
            n_fail += 1
            continue
        p_s = np.sort(p[:K])
        diff = ((p_s - gt_s + 90.0) % 180.0) - 90.0
        sq_sum += float(np.sum(diff ** 2))
        n_used += 1
    rmse = float(np.sqrt(sq_sum / max(1, K * n_used)))
    return rmse, n_fail / max(1, len(preds_list))


def run_sec_vic(snrs: list[float], n_trials: int, max_iter: int, device: str):
    """Sec. VI-C: Gain/Phase uncertainty (Fig. 4)."""
    print("\n=== Paper Sec. VI-C (Fig. 4): Gain/Phase Uncertainty (T=30, I=%d) ===" % n_trials)
    gain_err = np.array([0.0, 0.15, 0.3, 0.2, 0.25, -0.2, -0.2, -0.3])
    phase_err_deg = np.array([0.0, -20.0, -30.0, -40.0, 35.0, 25.0, 20.0, 40.0])
    g_true = (1.0 + gain_err) * np.exp(1j * np.deg2rad(phase_err_deg))
    c_true = g_true[1:] - 1.0
    pos = np.arange(8, dtype=np.float64) * 0.5
    T = 30

    cfg = SBACConfig(
        mode="gain_phase",
        n_sensors=8,
        n_sources=2,
        sign=+1,
        include_end_90=True,
        max_iter=max_iter,
        tol=1e-4,
        phase_gauge="none",
    )
    print(f"{'SNR(dB)':>8} | {'RMSE_doa(deg)':>13} | {'RMSE_c':>8} | {'fail%':>6} | {'avg_it':>7} | {'sec':>6}")
    for snr in snrs:
        rng = np.random.default_rng(1000 + int(snr + 100))
        sig_std = np.sqrt(10.0 ** (snr / 10.0))
        Xs = np.empty((n_trials, 8, T), dtype=np.complex128)
        trues = np.empty((n_trials, 2), dtype=np.float64)
        for i in range(n_trials):
            zeta = rng.uniform(-0.5, 0.5)
            doa = np.array([30.0 + zeta, 40.0 + zeta])
            trues[i] = doa
            A = g_true[:, None] * np.exp(
                1j * 2.0 * np.pi * pos[:, None] * np.sin(np.deg2rad(doa))[None, :]
            )
            S = sig_std * (rng.standard_normal((2, T)) + 1j * rng.standard_normal((2, T))) / np.sqrt(2.0)
            V = (rng.standard_normal((8, T)) + 1j * rng.standard_normal((8, T))) / np.sqrt(2.0)
            Xs[i] = A @ S + V

        t0 = time.perf_counter()
        out = estimate_sbac_batch(Xs, cfg, device=device)
        dt = time.perf_counter() - t0
        rmse_doa, fail = _rmse_doa_paper(out["doa_deg"], trues)
        rmse_c = float(np.sqrt(np.mean(np.sum(np.abs(out["c"] - c_true[None, :]) ** 2, axis=1))))
        print(
            f"{snr:8.1f} | {rmse_doa:13.3f} | {rmse_c:8.3f} | {100*fail:6.2f} | "
            f"{float(np.mean(out['iters'])):7.1f} | {dt:6.2f}"
        )


def run_sec_vid(snrs: list[float], n_trials: int, max_iter: int, device: str, linearize_mode: str):
    """Sec. VI-D: Sensor Location Error (Fig. 5)."""
    print(
        "\n=== Paper Sec. VI-D (Fig. 5): Sensor Location Error [mode=%s] (T=30, I=%d) ==="
        % (linearize_mode, n_trials)
    )
    # Paper: [0, 0.08, 0.12, 0.16, 0.04, -0.12, -0.08, -0.16] * (lambda / 2)
    d_err = np.array([0.0, 0.08, 0.12, 0.16, 0.04, -0.12, -0.08, -0.16]) * 0.5
    c_true = d_err[1:]
    pos = np.arange(8, dtype=np.float64) * 0.5
    T = 30

    cfg = SBACConfig(
        mode="location",
        n_sensors=8,
        n_sources=2,
        sign=+1,
        include_end_90=True,
        max_iter=max_iter,
        tol=1e-4,
        linearize_mode=linearize_mode,
    )
    print(f"{'SNR(dB)':>8} | {'RMSE_doa(deg)':>13} | {'RMSE_c(lam)':>11} | {'fail%':>6} | {'avg_it':>7} | {'sec':>6}")
    for snr in snrs:
        rng = np.random.default_rng(2000 + int(snr + 100))
        sig_std = np.sqrt(10.0 ** (snr / 10.0))
        Xs = np.empty((n_trials, 8, T), dtype=np.complex128)
        trues = np.empty((n_trials, 2), dtype=np.float64)
        for i in range(n_trials):
            zeta = rng.uniform(-0.5, 0.5)
            doa = np.array([30.0 + zeta, 40.0 + zeta])
            trues[i] = doa
            A = np.exp(
                1j * 2.0 * np.pi * (pos + d_err)[:, None] * np.sin(np.deg2rad(doa))[None, :]
            )
            S = sig_std * (rng.standard_normal((2, T)) + 1j * rng.standard_normal((2, T))) / np.sqrt(2.0)
            V = (rng.standard_normal((8, T)) + 1j * rng.standard_normal((8, T))) / np.sqrt(2.0)
            Xs[i] = A @ S + V

        t0 = time.perf_counter()
        out = estimate_sbac_batch(Xs, cfg, device=device)
        dt = time.perf_counter() - t0
        rmse_doa, fail = _rmse_doa_paper(out["doa_deg"], trues)
        rmse_c = float(np.sqrt(np.mean(np.sum((out["c"] - c_true[None, :]) ** 2, axis=1))))
        print(
            f"{snr:8.1f} | {rmse_doa:13.3f} | {rmse_c:11.4f} | {100*fail:6.2f} | "
            f"{float(np.mean(out['iters'])):7.1f} | {dt:6.2f}"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=300)
    p.add_argument("--max_iter", type=int, default=1500)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    snrs = [0.0, 5.0, 10.0, 20.0]
    run_sec_vic(snrs, args.trials, args.max_iter, args.device)
    run_sec_vid(snrs, args.trials, args.max_iter, args.device, linearize_mode="fixed")
    run_sec_vid(snrs, args.trials, args.max_iter, args.device, linearize_mode="iterative")


if __name__ == "__main__":
    main()
