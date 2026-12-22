"""Evaluate KASB-MEC (Liu et al., IEEE TAP Aug. 2026) on cached gain_phase test sets.

Reads the exact cached ``Generic_DataSet_gain_phase_severity_u={u}_n5000.pt``
files created by ``reproduce_array_mismatch.py`` and evaluates every sample with
the exact same ``rmspe_reference`` / ``rmspe_degrees`` / ``_error_stats`` helpers
as SubspaceNet and SBAC.

Supports two prior strategies:
  - ``blind``   : Fixed moderate hardware soft-prior (kappa, rician_tau) across
                  all 7 mismatch severities (no knowledge of true u).
  - ``matched`` : Per-severity variance-matched (kappa(u), rician_tau(u)) using
                  the actual (sigma_g(u), sigma_phi(u)) (capped safely at u=0).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import reproduce_array_mismatch as ram  # noqa: E402
from src.data_handler import read_data  # noqa: E402
from src.kasb_mec import KASBMECConfig, estimate_kasb_mec_batch  # noqa: E402


def _round4(x: float) -> float:
    return round(float(x), 4)


def _make_cfg_for_u(
    u: float,
    prior_mode: str,
    blind_kappa: float,
    blind_tau: float,
    w_g: float,
    w_phi: float,
    max_iter: int,
    refinement: str,
    eps_gamma: float = 0.0,
) -> KASBMECConfig:
    if prior_mode == "blind":
        kappa = float(blind_kappa)
        tau = float(blind_tau)
    elif prior_mode == "matched":
        # Repo gain_phase: sigma_g = 0.30 * u, sigma_phi_deg = 40.0 * u
        # After apply_phase_gauge (N=8), effective phase std is sqrt(6/8) * sigma_phi = 0.866 * sigma_phi
        sigma_g = max(0.30 * float(u), 0.02)
        sigma_phi_rad = math.radians(max(40.0 * float(u) * math.sqrt(6.0 / 8.0), 2.0))
        kappa = min(1.0 / (sigma_phi_rad ** 2), 200.0)
        tau = sigma_g
    else:
        raise ValueError(f"Unknown prior_mode={prior_mode!r}")

    return KASBMECConfig(
        n_sensors=ram.N_SENSORS,
        n_sources=ram.M_SOURCES,
        d_lambda=0.5,
        sign=-1,
        grid_min_deg=-90.0,
        grid_max_deg=90.0,
        grid_step_deg=1.0,
        include_end_max=False,
        max_iter=int(max_iter),
        kappa=float(kappa),
        rician_nu=1.0,
        rician_tau=float(tau),
        w_g=float(w_g),
        w_phi=float(w_phi),
        eps_gamma=float(eps_gamma),
        refinement=refinement,
    )


def _eval_one_level(
    generic_ds,
    cfg: KASBMECConfig,
    batch_size: int,
    limit: int,
    device: str,
    single_latency_samples: int = 20,
) -> dict:
    n_total = len(generic_ds)
    n_eval = min(n_total, limit) if limit > 0 else n_total

    Xs = np.empty((n_eval, cfg.n_sensors, ram.T_SNAPSHOTS), dtype=np.complex128)
    gts_deg = np.empty((n_eval, cfg.n_sources), dtype=np.float64)
    for i in range(n_eval):
        xi, di = generic_ds[i]
        Xs[i] = xi.detach().cpu().numpy() if torch.is_tensor(xi) else np.asarray(xi)
        d_np = di.detach().cpu().numpy() if torch.is_tensor(di) else np.asarray(di)
        gts_deg[i] = d_np.ravel() * ram.R2D

    single_ms = float("nan")
    if single_latency_samples > 0 and n_eval > 1:
        _ = estimate_kasb_mec_batch(Xs[0:1], cfg, device=device)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        k_probe = min(single_latency_samples, n_eval)
        t_s0 = time.perf_counter()
        for j in range(k_probe):
            _ = estimate_kasb_mec_batch(Xs[j : j + 1], cfg, device=device)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        single_ms = 1000.0 * (time.perf_counter() - t_s0) / float(k_probe)

    deg_errors: list[float] = []
    ref_sum = 0.0
    deg_sum = 0.0
    n_fail = 0
    iters_all: list[np.ndarray] = []
    conv_all: list[np.ndarray] = []

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        res = estimate_kasb_mec_batch(Xs[start:end], cfg, device=device)
        iters_all.append(res["iters"])
        conv_all.append(res["converged"])
        for j, pred_deg in enumerate(res["doa_deg"]):
            gt = gts_deg[start + j]
            p_arr = ram.as_pred_array(pred_deg)
            if p_arr.size < cfg.n_sources:
                n_fail += 1
            ref = ram.rmspe_reference(p_arr, gt)
            deg = ref * ram.R2D
            ref_sum += ref
            deg_sum += deg
            deg_errors.append(deg)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    st = ram._error_stats(deg_errors)
    iters_cat = np.concatenate(iters_all)
    conv_cat = np.concatenate(conv_all)
    return {
        "n_eval": n_eval,
        "kappa": round(float(cfg.kappa), 3),
        "rician_tau": round(float(cfg.rician_tau), 4),
        "KASB_rmspe_ref": _round4(ref_sum / n_eval),
        "KASB_rmspe_deg": _round4(deg_sum / n_eval),
        "KASB_med": _round4(st["med"]),
        "KASB_trim95": _round4(st["trim95"]),
        "KASB_p90": _round4(st["p90"]),
        "KASB_p99": _round4(st["p99"]),
        "KASB_tail5": _round4(st["tail5"]),
        "KASB_fail_rate": _round4(n_fail / n_eval),
        "KASB_avg_iters": round(float(iters_cat.mean()), 1),
        "KASB_conv_rate": _round4(float(conv_cat.mean())),
        "KASB_elapsed_sec": round(elapsed, 2),
        "KASB_ms_per_sample_batched": round(1000.0 * elapsed / n_eval, 3),
        "KASB_ms_per_sample_single": round(single_ms, 3) if np.isfinite(single_ms) else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate KASB-MEC on gain_phase test sets")
    parser.add_argument("--prior_mode", choices=["blind", "matched"], required=True)
    parser.add_argument("--blind_kappa", type=float, default=10.0)
    parser.add_argument("--blind_tau", type=float, default=0.15)
    parser.add_argument("--w_g", type=float, default=25.0)
    parser.add_argument("--w_phi", type=float, default=25.0)
    parser.add_argument("--max_iter", type=int, default=400)
    parser.add_argument("--eps_gamma", type=float, default=0.0)
    parser.add_argument("--refinement", choices=["taylor", "ml", "both"], default="both")
    parser.add_argument("--batch_size", type=int, default=500)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    spec = ram.SCENARIOS["gain_phase"]
    sweep = spec["sweep_param"]
    grid = list(spec["grid"])
    ds_dir = ram.datasets_dir("gain_phase") / "test"

    print(
        f"[kasb] gain_phase | prior_mode={args.prior_mode} | w_g={args.w_g}, w_phi={args.w_phi} "
        f"| ref={args.refinement} | dev={dev} | grid={grid}",
        flush=True,
    )

    rows = []
    for idx, val in enumerate(grid):
        val_tag = f"{sweep}={val}".replace(".", "p")
        g_path = ds_dir / f"Generic_DataSet_gain_phase_{val_tag}_n{ram.N_TEST}.pt"
        if not g_path.exists():
            raise FileNotFoundError(f"Missing cached test set: {g_path}")
        generic_ds = read_data(g_path)
        cfg = _make_cfg_for_u(
            u=float(val),
            prior_mode=args.prior_mode,
            blind_kappa=args.blind_kappa,
            blind_tau=args.blind_tau,
            w_g=args.w_g,
            w_phi=args.w_phi,
            max_iter=args.max_iter,
            refinement=args.refinement,
            eps_gamma=args.eps_gamma,
        )
        m = _eval_one_level(
            generic_ds,
            cfg=cfg,
            batch_size=args.batch_size,
            limit=args.limit,
            device=dev,
            single_latency_samples=20 if idx == 0 else 0,
        )
        row = {sweep: float(val), **m}
        rows.append(row)
        print(
            f"  u={val:<5g} | kappa={m['kappa']:6.2f} tau={m['rician_tau']:.3f} | "
            f"mean={m['KASB_rmspe_deg']:.4f} deg | med={m['KASB_med']:.4f} | "
            f"trim95={m['KASB_trim95']:.4f} | >5={m['KASB_tail5']:.2f}% | "
            f"p99={m['KASB_p99']:.2f} | iter={m['KASB_avg_iters']:.1f} | "
            f"t={m['KASB_elapsed_sec']:.1f}s ({m['KASB_ms_per_sample_batched']:.2f} ms/s)",
            flush=True,
        )

    summary = {
        "mean_rmspe_deg": _round4(float(np.mean([r["KASB_rmspe_deg"] for r in rows]))),
        "mean_med": _round4(float(np.mean([r["KASB_med"] for r in rows]))),
        "mean_trim95": _round4(float(np.mean([r["KASB_trim95"] for r in rows]))),
        "mean_tail5": _round4(float(np.mean([r["KASB_tail5"] for r in rows]))),
        "mean_p99": _round4(float(np.mean([r["KASB_p99"] for r in rows]))),
        "mean_fail_rate": _round4(float(np.mean([r["KASB_fail_rate"] for r in rows]))),
        "mean_ms_batched": round(float(np.mean([r["KASB_ms_per_sample_batched"] for r in rows])), 3),
    }
    print(
        f"[kasb] 7-pt Mean: rmspe={summary['mean_rmspe_deg']:.4f} deg, "
        f"med={summary['mean_med']:.4f}, trim95={summary['mean_trim95']:.4f}, "
        f">5={summary['mean_tail5']:.2f}%, p99={summary['mean_p99']:.2f}",
        flush=True,
    )

    payload = {
        "method": "KASB-MEC",
        "paper": "Liu, Shao, Liu & Su, IEEE TAP Vol. 74 No. 8, Aug. 2026 (10.1109/TAP.2026.3692355)",
        "scenario": "gain_phase",
        "prior_mode": args.prior_mode,
        "config": {
            "blind_kappa": args.blind_kappa,
            "blind_tau": args.blind_tau,
            "w_g": args.w_g,
            "w_phi": args.w_phi,
            "max_iter": args.max_iter,
            "refinement": args.refinement,
            "batch_size": args.batch_size,
            "limit": args.limit,
            "device": dev,
        },
        "summary": summary,
        "rows": rows,
    }
    out_dir = ram.DATA_ROOT / "simulations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else out_dir / f"kasb_mec_gain_phase_{args.prior_mode}_{ts}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[kasb] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
