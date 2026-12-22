"""Verify KASB-MEC against Liu et al. (IEEE TAP Aug. 2026) Sec. IV-A & probe repo gain_phase.

Reproduces:
  1. Paper Sec. IV-A (Fig. 8): N=16 half-wavelength ULA, two equal-power sources at
     [-2 deg, 3 deg], grid [-10, 10] step 0.05 deg, T=20 snapshots, SNR in [10, 20, 30] dB,
     Gaussian gain error (2 dB std -> ~0.23 linear or N(1, 0.2^2)) & phase error (10 deg std).
  2. Repo ``gain_phase`` 200-sample diagnostic probe at u in {0.0, 0.35, 0.75, 1.0}
     comparing soft-prior weights and Taylor vs ML peak refinement.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import reproduce_array_mismatch as ram  # noqa: E402
from src.data_handler import read_data  # noqa: E402
from src.kasb_mec import KASBMECConfig, estimate_kasb_mec_batch  # noqa: E402


def verify_paper_sec_iva(n_trials: int = 50, device: str = "cuda"):
    print(f"\n=== Paper Sec. IV-A Verification (N=16, [-2, 3] deg, T=20, {n_trials} MC) ===")
    N = 16
    T = 20
    doas_true = np.array([-2.0, 3.0], dtype=np.float64)
    pos = np.arange(N, dtype=np.float64) * 0.5
    A0 = np.exp(1j * 2.0 * np.pi * pos[:, None] * np.sin(np.deg2rad(doas_true))[None, :])

    # Section IV-A: 10 deg phase std (kappa ~ 1/rad(10)^2 ~ 32.8), 2 dB amp std (~0.23 linear)
    sigma_phi_rad = math.radians(10.0)
    sigma_amp_lin = 0.20

    for snr_db in (10.0, 20.0, 30.0):
        rng = np.random.default_rng(1000 + int(snr_db))
        Xs = np.empty((n_trials, N, T), dtype=np.complex128)
        rhos = np.empty((n_trials, N), dtype=np.float64)
        phis = np.empty((n_trials, N), dtype=np.float64)
        for i in range(n_trials):
            rho = np.clip(1.0 + rng.normal(0.0, sigma_amp_lin, size=N), 0.3, 2.0)
            phi = rng.normal(0.0, sigma_phi_rad, size=N)
            g = (rho * np.exp(1j * phi)).reshape(-1, 1)
            S = (rng.standard_normal((2, T)) + 1j * rng.standard_normal((2, T))) / math.sqrt(2.0)
            ns = 10.0 ** (-snr_db / 20.0)
            noise = ns * (rng.standard_normal((N, T)) + 1j * rng.standard_normal((N, T))) / math.sqrt(2.0)
            Xs[i] = g * (A0 @ S) + noise
            rhos[i] = rho
            phis[i] = phi

        cfg = KASBMECConfig(
            n_sensors=N,
            n_sources=2,
            sign=+1,
            grid_min_deg=-10.0,
            grid_max_deg=10.0,
            grid_step_deg=0.05,
            include_end_max=True,
            max_iter=300,
            kappa=1.0 / (sigma_phi_rad ** 2),
            rician_tau=sigma_amp_lin,
            w_g=4.0,
            w_phi=4.0,
            min_peak_sep_deg=2.0,
            refinement="taylor",
        )
        t0 = time.perf_counter()
        out = estimate_kasb_mec_batch(Xs, cfg, device=device)
        dt = time.perf_counter() - t0
        errs = [
            float(np.sqrt(np.mean((np.sort(d) - doas_true) ** 2)))
            for d in out["doa_deg"]
        ]
        # Phase RMSE (up to constant global offset)
        phi_errs = []
        for i in range(n_trials):
            diff = np.angle(np.exp(1j * (out["phi"][i] - phis[i])))
            diff -= np.mean(diff)
            phi_errs.append(math.degrees(float(np.sqrt(np.mean(diff ** 2)))))
        print(
            f"  SNR={snr_db:4.0f} dB | DOA RMSE={np.mean(errs):.4f} deg "
            f"(med={np.median(errs):.4f}) | Phase RMSE={np.mean(phi_errs):.2f} deg | "
            f"avg_iter={np.mean(out['iters']):.1f} | time={dt:.2f}s"
        )


def probe_repo_gain_phase(n_probe: int = 300, device: str = "cuda"):
    print(f"\n=== Repo gain_phase Probe (N=8, M=2, T=100, {n_probe} samples/pt) ===")
    ds_dir = ram.datasets_dir("gain_phase") / "test"
    for ref_mode in ("taylor", "both"):
        for w_val in (2.0, 5.0):
            print(f"\n--- refinement={ref_mode}, w_g=w_phi={w_val} (blind kappa=10, tau=0.15) ---")
            for u in (0.0, 0.35, 0.75, 1.0):
                u_tag = f"severity_u={u}".replace(".", "p")
                p = ds_dir / f"Generic_DataSet_gain_phase_{u_tag}_n5000.pt"
                ds = read_data(p)
                Xs = np.stack([ds[i][0].numpy() for i in range(n_probe)], axis=0)
                gts = np.stack([ds[i][1].numpy().ravel() * ram.R2D for i in range(n_probe)], axis=0)
                cfg = KASBMECConfig(
                    n_sensors=8,
                    n_sources=2,
                    sign=-1,
                    grid_min_deg=-90.0,
                    grid_max_deg=90.0,
                    grid_step_deg=1.0,
                    include_end_max=False,
                    max_iter=300,
                    kappa=10.0,
                    rician_tau=0.15,
                    w_g=w_val,
                    w_phi=w_val,
                    refinement=ref_mode,
                )
                t0 = time.perf_counter()
                out = estimate_kasb_mec_batch(Xs, cfg, device=device)
                dt = time.perf_counter() - t0
                errs = [ram.rmspe_degrees(d, gts[i]) for i, d in enumerate(out["doa_deg"])]
                print(
                    f"  u={u:4.2f} | mean={np.mean(errs):.4f} deg | med={np.median(errs):.4f} | "
                    f"p99={np.percentile(errs, 99):.2f} | >5={100*np.mean(np.array(errs)>5):.2f}% | "
                    f"iter={np.mean(out['iters']):.1f} | {1000*dt/n_probe:.2f} ms/s"
                )


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    verify_paper_sec_iva(n_trials=50, device=dev)
    probe_repo_gain_phase(n_probe=300, device=dev)
