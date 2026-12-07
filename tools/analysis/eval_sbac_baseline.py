"""Evaluate SBAC (Liu & Zhou, IEEE TSP 2013) on cached array-mismatch test sets.

Reads the exact cached ``Generic_DataSet_{scenario}_{sweep}={val}_n{N}.pt``
files created by ``reproduce_array_mismatch.py`` and scores every sample with
the exact same ``rmspe_reference`` / ``rmspe_degrees`` / ``_error_stats``
functions so all metrics are 100% sample-aligned with SubspaceNet and classical
subspace baselines.

Supported variants:
  - For ``gain_phase`` / ``gain`` / ``phase`` (Type II):
      * ``raw``  : faithful paper anchoring (sensor 0 = 1 + 0j, no ramp gauge)
      * ``ramp`` : zero-mean, zero-slope phase projection matching repo gauge
  - For ``spacing_pos_shared`` / ``spacing_pos`` (Type III):
      * ``fixed``           : faithful paper Eq. (6) first-order Taylor around nominal ULA
      * ``iterative``       : sequential Taylor re-linearization around current estimate
      * ``iterative_nodil`` : sequential Taylor + zero-mean/zero-slope no-dilation gauge
"""

from __future__ import annotations

import argparse
import json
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
from src.sbac import SBACConfig, estimate_sbac_batch  # noqa: E402


def _make_sbac_config(scenario: str, variant: str, max_iter: int, tol: float) -> SBACConfig:
    if scenario in ("gain_phase", "gain", "phase"):
        if variant == "raw":
            return SBACConfig(
                mode="gain_phase",
                n_sensors=ram.N_SENSORS,
                n_sources=ram.M_SOURCES,
                sign=-1,
                include_end_90=False,
                max_iter=max_iter,
                tol=tol,
                phase_gauge="none",
            )
        if variant == "ramp":
            return SBACConfig(
                mode="gain_phase",
                n_sensors=ram.N_SENSORS,
                n_sources=ram.M_SOURCES,
                sign=-1,
                include_end_90=False,
                max_iter=max_iter,
                tol=tol,
                phase_gauge="ramp",
            )
        raise ValueError(f"Unsupported gain/phase variant={variant!r}; use 'raw' or 'ramp'")

    if scenario in ("spacing_pos_shared", "spacing_pos", "spacing"):
        if variant == "fixed":
            return SBACConfig(
                mode="location",
                n_sensors=ram.N_SENSORS,
                n_sources=ram.M_SOURCES,
                sign=-1,
                include_end_90=False,
                max_iter=max_iter,
                tol=tol,
                linearize_mode="fixed",
                location_gauge="none",
            )
        if variant == "iterative":
            return SBACConfig(
                mode="location",
                n_sensors=ram.N_SENSORS,
                n_sources=ram.M_SOURCES,
                sign=-1,
                include_end_90=False,
                max_iter=max_iter,
                tol=tol,
                linearize_mode="iterative",
                location_gauge="none",
            )
        if variant == "iterative_nodil":
            return SBACConfig(
                mode="location",
                n_sensors=ram.N_SENSORS,
                n_sources=ram.M_SOURCES,
                sign=-1,
                include_end_90=False,
                max_iter=max_iter,
                tol=tol,
                linearize_mode="iterative",
                location_gauge="nodilation",
            )
        raise ValueError(
            f"Unsupported location variant={variant!r}; "
            "use 'fixed', 'iterative', or 'iterative_nodil'"
        )

    raise ValueError(f"SBAC evaluation not defined for scenario={scenario!r}")


def _round4(x: float) -> float:
    return round(float(x), 4)


def _eval_one_level(
    generic_ds,
    cfg: SBACConfig,
    batch_size: int,
    limit: int,
    device: str,
    single_latency_samples: int = 20,
) -> dict:
    n_total = len(generic_ds)
    n_eval = min(n_total, limit) if limit > 0 else n_total

    # Materialize X (n_eval, N, T) and gt_deg (n_eval, M)
    Xs = np.empty((n_eval, cfg.n_sensors, ram.T_SNAPSHOTS), dtype=np.complex128)
    gts_deg = np.empty((n_eval, cfg.n_sources), dtype=np.float64)
    for i in range(n_eval):
        xi, di = generic_ds[i]
        Xs[i] = xi.detach().cpu().numpy() if torch.is_tensor(xi) else np.asarray(xi)
        d_np = di.detach().cpu().numpy() if torch.is_tensor(di) else np.asarray(di)
        gts_deg[i] = d_np.ravel() * ram.R2D

    # Optional single-sample online latency probe (first N samples, warm-up 1 sample)
    single_ms = float("nan")
    if single_latency_samples > 0 and n_eval > 1:
        _ = estimate_sbac_batch(Xs[0:1], cfg, device=device)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        k_probe = min(single_latency_samples, n_eval)
        t_s0 = time.perf_counter()
        for j in range(k_probe):
            _ = estimate_sbac_batch(Xs[j : j + 1], cfg, device=device)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        single_ms = 1000.0 * (time.perf_counter() - t_s0) / float(k_probe)

    # Full batched evaluation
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
        out = estimate_sbac_batch(Xs[start:end], cfg, device=device)
        iters_all.append(out["iters"])
        conv_all.append(out["converged"])
        for b, pred in enumerate(out["doa_deg"]):
            gt = gts_deg[start + b]
            p = ram.as_pred_array(pred)
            if p.size < cfg.n_sources:
                n_fail += 1
            ref_val = ram.rmspe_reference(p, gt)
            deg_val = ref_val * ram.R2D
            ref_sum += ref_val
            deg_sum += deg_val
            deg_errors.append(deg_val)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    iters_cat = np.concatenate(iters_all)
    conv_cat = np.concatenate(conv_all)
    stats = ram._error_stats(deg_errors)
    return dict(
        rmspe_ref=_round4(ref_sum / n_eval),
        rmspe_deg=_round4(deg_sum / n_eval),
        fail_rate=_round4(n_fail / n_eval),
        med=_round4(stats["med"]),
        p90=_round4(stats["p90"]),
        p99=_round4(stats["p99"]),
        tail5=_round4(stats["tail5"]),
        trim95=_round4(stats["trim95"]),
        avg_iters=round(float(np.mean(iters_cat)), 1),
        conv_rate=_round4(float(np.mean(conv_cat))),
        elapsed_sec=round(float(elapsed_sec), 2),
        ms_per_sample_batched=round(1000.0 * elapsed_sec / n_eval, 3),
        ms_per_sample_single=round(single_ms, 3) if np.isfinite(single_ms) else None,
        n_eval=n_eval,
    )


def main():
    p = argparse.ArgumentParser(description="Evaluate SBAC baseline on cached array mismatch tests")
    p.add_argument("--scenario", choices=list(ram.SCENARIOS), required=True)
    p.add_argument("--variant", type=str, required=True,
                   help="gain_phase: raw|ramp; location: fixed|iterative|iterative_nodil")
    p.add_argument("--n_test", type=int, default=ram.N_TEST)
    p.add_argument("--limit", type=int, default=0, help="0 = all samples in cached dataset")
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--max_iter", type=int, default=1500)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--single_probe", type=int, default=20,
                   help="Number of single samples to time online latency (0=skip)")
    p.add_argument("--grid", type=str, default=None, help="Optional comma-separated sweep values")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg_scen = ram.SCENARIOS[args.scenario]
    sweep = cfg_scen["sweep_param"]
    grid = (
        [float(x) for x in args.grid.split(",")]
        if args.grid
        else list(cfg_scen["grid"])
    )
    sbac_cfg = _make_sbac_config(args.scenario, args.variant, args.max_iter, args.tol)
    test_dir = ram.datasets_dir(args.scenario) / "test"

    print(
        f"[SBAC] scenario={args.scenario} variant={args.variant} "
        f"(mode={sbac_cfg.mode}, lin={sbac_cfg.linearize_mode}, "
        f"pg={sbac_cfg.phase_gauge}, lg={sbac_cfg.location_gauge}) "
        f"device={args.device} batch={args.batch_size} max_iter={args.max_iter}"
    )

    rows = []
    t_all = time.perf_counter()
    for val in grid:
        tag = f"{sweep}={val}".replace(".", "p")
        generic_path = test_dir / f"Generic_DataSet_{args.scenario}_{tag}_n{args.n_test}.pt"
        if not generic_path.exists():
            raise FileNotFoundError(
                f"Cached test dataset not found: {generic_path}\n"
                f"Run reproduce_array_mismatch.py data --scenario {args.scenario} first."
            )
        generic_ds = read_data(generic_path)
        res = _eval_one_level(
            generic_ds,
            sbac_cfg,
            batch_size=args.batch_size,
            limit=args.limit,
            device=args.device,
            single_latency_samples=args.single_probe if len(rows) == 0 else 0,
        )
        row = {sweep: val}
        pair = ram.pair_for(args.scenario, val)
        if pair is not None:
            row["gain_err_std"] = round(pair[0], 6)
            row["phase_err_std_deg"] = round(pair[1], 6)
        row.update({f"SBAC_{k}": v for k, v in res.items()})
        rows.append(row)
        print(
            f"  {ram.level_label(args.scenario, val):36s} | "
            f"mean={res['rmspe_deg']:6.3f} deg | med={res['med']:5.3f} | "
            f"trim95={res['trim95']:5.3f} | >5d={res['tail5']:5.2f}% | "
            f"p99={res['p99']:5.2f} | fail={100*res['fail_rate']:4.2f}% | "
            f"it={res['avg_iters']:6.1f} (conv={100*res['conv_rate']:4.1f}%) | "
            f"{res['elapsed_sec']:5.1f}s ({res['ms_per_sample_batched']:.2f} ms/s)"
        )

    mean_deg = float(np.mean([r["SBAC_rmspe_deg"] for r in rows]))
    mean_med = float(np.mean([r["SBAC_med"] for r in rows]))
    mean_trim95 = float(np.mean([r["SBAC_trim95"] for r in rows]))
    mean_tail5 = float(np.mean([r["SBAC_tail5"] for r in rows]))
    mean_p99 = float(np.mean([r["SBAC_p99"] for r in rows]))
    print(
        f"\n[SBAC SUMMARY] {args.scenario} ({args.variant}) {len(rows)}-pt mean: "
        f"RMSPE={mean_deg:.4f} deg | Med={mean_med:.4f} | Trim95={mean_trim95:.4f} | "
        f">5deg={mean_tail5:.2f}% | p99={mean_p99:.2f} | total={time.perf_counter()-t_all:.1f}s"
    )

    out_dir = ram.DATA_ROOT / "simulations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"sbac_{args.scenario}_{args.variant}_{stamp}.json"
    payload = {
        "method": "SBAC",
        "paper": "Liu & Zhou, IEEE TSP 2013",
        "scenario": args.scenario,
        "variant": args.variant,
        "config": {
            "N": ram.N_SENSORS,
            "M": ram.M_SOURCES,
            "T": ram.T_SNAPSHOTS,
            "snr": ram.SNR_DB,
            "n_test": args.n_test,
            "limit": args.limit,
            "sweep_param": sweep,
            "shared_array_mismatch": bool(cfg_scen.get("shared_array_mismatch", False)),
            "spacing_mode": str(cfg_scen.get("spacing_mode", "scaled")),
            "phase_gauge_data": ram.PHASE_GAUGE,
            "sbac_mode": sbac_cfg.mode,
            "linearize_mode": sbac_cfg.linearize_mode,
            "phase_gauge_sbac": sbac_cfg.phase_gauge,
            "location_gauge_sbac": sbac_cfg.location_gauge,
            "gamma_update": sbac_cfg.gamma_update,
            "max_iter": args.max_iter,
            "tol": args.tol,
            "batch_size": args.batch_size,
            "device": args.device,
        },
        "summary": {
            "mean_rmspe_deg": _round4(mean_deg),
            "mean_med": _round4(mean_med),
            "mean_trim95": _round4(mean_trim95),
            "mean_tail5": _round4(mean_tail5),
            "mean_p99": _round4(mean_p99),
            "total_sec": round(float(time.perf_counter() - t_all), 2),
        },
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SBAC] saved -> {out_path}")


if __name__ == "__main__":
    main()
