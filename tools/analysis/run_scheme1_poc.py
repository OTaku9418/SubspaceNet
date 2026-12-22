"""Scheme-1 Minimal PoC: Physically Parameterized Hybrid SubspaceNet + Diff-MUSIC.

Evaluates 4 Hybrid variants on the EXACT SAME Mode-B arrays (K=50 x S_test=100)
from Slice 1 & Slice 2:
  1. Hybrid-Frozen (L_UL+nodil, unsup): frozen SubNet R_z -> Diff-MUSIC L_UL+nodil (0 labels, 0 CNN FT)
  2. Hybrid-Frozen (L_SL,P, sup):       frozen SubNet R_z -> Diff-MUSIC L_SL,P (8 phys params, 0 CNN FT)
  3. Hybrid-Pure   (Joint SubNet + p):  CNN R_z aligned to physical A(theta; p_hat) via physical SubspaceProj
  4. Hybrid-Gated  (Joint + val gate):  adaptive (1 - w_k) R_z + w_k R_x with internal-val gate w_k
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import reproduce_array_mismatch as ram  # noqa: E402
from src.diff_music import DiffMusicConfig  # noqa: E402
from src.hybrid_subnet_diffmusic import (  # noqa: E402
    HybridConfig,
    run_frozen_hybrid_batched,
    train_hybrid_subnet_diffmusic_batched,
)
from src.subnet_finetune import build_autocorrelation_batched  # noqa: E402
from tools.analysis.run_diff_music_benchmark import (  # noqa: E402
    _position_errors_lambda,
    _score_predictions,
    generate_grouped_point,
)
from tools.analysis.run_snr_sweep import _ckpt_path  # noqa: E402


PROJ_CKPT_ARGS = ("subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)


def _lookup_refs(s1: dict, s2: dict, eta: float, snr: float, s_cal: int, src_slice: str) -> dict:
    if src_slice == "slice1":
        r = next(x for x in s1["rows"] if abs(float(x["power_snr_db"]) - snr) < 1e-6)
        return {
            "dM_phys": r["dM_phys"],
            "diffmusic_ul": r["diffmusic_ul"],
            "diffmusic_slp": r["diffmusic_slp"],
            "subnet_proj_zs": r["subnet_proj_matched"],
            "subnet_proj_ft": r["subnet_proj_ft"],
        }
    if s_cal == 500:
        r = next(x for x in s2["eta_rows"] if abs(float(x["eta"]) - eta) < 1e-6)
    else:
        r = next(
            x for x in s2["scal_rows"]
            if abs(float(x["eta"]) - eta) < 1e-6 and int(x["s_cal"]) == int(s_cal)
        )
    return {
        "dM_phys": r["dM_phys"],
        "diffmusic_ul": r["diffmusic_ul"],
        "diffmusic_slp": r["diffmusic_slp"],
        "subnet_proj_zs": r["subnet_proj"],
        "subnet_proj_ft": r["subnet_proj_ft"],
    }


def main():
    p = argparse.ArgumentParser(description="Scheme-1 Minimal PoC Benchmark")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr_cnn", type=float, default=5e-4)
    p.add_argument("--l2_sp", type=float, default=5e-4)
    p.add_argument("--slp_weight", type=float, default=0.05)
    p.add_argument(
        "--out",
        default=str(ram.DATA_ROOT / "simulations" / "results" / "scheme1_hybrid_poc.json"),
    )
    args = p.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    s1 = json.loads(
        (ram.DATA_ROOT / "simulations" / "results" / "diff_music_slice1_snr_eta=0p05_with_ft.json").read_text(encoding="utf-8")
    )
    s2 = json.loads(
        (ram.DATA_ROOT / "simulations" / "results" / "diff_music_slice2_eta_scal_with_ft.json").read_text(encoding="utf-8")
    )

    # Exact Mode-B points matching Slice 1 & Slice 2 seeds
    cases = [
        {"label": "eta=0.05, -5 dB (S_cal=500)", "slice": "slice1", "eta": 0.05, "snr": -5.0, "s_cal": 500, "seed": 2026},
        {"label": "eta=0.05, 0 dB (S_cal=500)",  "slice": "slice1", "eta": 0.05, "snr": 0.0,  "s_cal": 500, "seed": 2026},
        {"label": "eta=0.05, 20 dB (S_cal=500)", "slice": "slice2", "eta": 0.05, "snr": 20.0, "s_cal": 500, "seed": 3004},
        {"label": "eta=0.05, 20 dB (S_cal=20)",  "slice": "slice2", "eta": 0.05, "snr": 20.0, "s_cal": 20,  "seed": 3004},
        {"label": "eta=0.10, 20 dB (S_cal=500)", "slice": "slice2", "eta": 0.10, "snr": 20.0, "s_cal": 500, "seed": 3006},
        {"label": "eta=0.10, 20 dB (S_cal=20)",  "slice": "slice2", "eta": 0.10, "snr": 20.0, "s_cal": 20,  "seed": 3006},
    ]

    data_cache: dict[tuple, dict] = {}
    rows = []

    print(f"[Scheme-1 PoC] K=50 arrays x S_test=100 | epochs={args.epochs}, lr_cnn={args.lr_cnn}, l2_sp={args.l2_sp} | dev={dev}", flush=True)

    for c_idx, c in enumerate(cases):
        t0 = time.perf_counter()
        eta, snr, sc, seed = c["eta"], c["snr"], c["s_cal"], c["seed"]
        dkey = (eta, snr, seed)
        if dkey not in data_cache:
            d = generate_grouped_point(eta=eta, power_snr_db=snr, k_arrays=50, s_cal=500, s_test=100, seed=seed)
            d["X_cal_ac"] = build_autocorrelation_batched(d["X_cal"], ram.TAU_LAGS, dev)
            d["X_test_ac"] = build_autocorrelation_batched(d["X_test"], ram.TAU_LAGS, dev)
            data_cache[dkey] = d
        d = data_cache[dkey]
        gts_deg = np.rad2deg(d["Y_test_rad"])
        refs = _lookup_refs(s1, s2, eta, snr, sc, c["slice"])

        ckpt = _ckpt_path(eta, snr, *PROJ_CKPT_ARGS)
        base_sd = torch.load(ckpt, map_location="cpu")

        # 1) Frozen SubNet -> Diff-MUSIC (L_UL+nodil, unsup)
        ep_scale = 1 if sc >= 100 else 3
        cfg_frz_ul = DiffMusicConfig(
            n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
            loss_mode="ul", epochs=min(160 * ep_scale, 400), batch_size=min(64, sc), lr=6e-3,
        )
        out_frz_ul = run_frozen_hybrid_batched(
            d["X_cal_ac"][:, :sc], d["X_test_ac"], base_sd, cfg_frz_ul,
            y_cal_rad=None, tau=ram.TAU_LAGS, device=dev, seed=101 + c_idx,
        )
        res_frz_ul = {
            **_score_predictions(out_frz_ul["preds_deg"], gts_deg, ram.M_SOURCES),
            "elapsed_sec": out_frz_ul["elapsed_sec"],
        }

        # 2) Frozen SubNet -> Diff-MUSIC (L_SL,P, sup)
        cfg_frz_slp = DiffMusicConfig(
            n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES, sign=-1,
            loss_mode="sl_p", epochs=min(160 * ep_scale, 400), batch_size=min(64, sc), lr=1e-2,
        )
        out_frz_slp = run_frozen_hybrid_batched(
            d["X_cal_ac"][:, :sc], d["X_test_ac"], base_sd, cfg_frz_slp,
            y_cal_rad=d["Y_cal_rad"][:, :sc], tau=ram.TAU_LAGS, device=dev, seed=202 + c_idx,
        )
        res_frz_slp = {
            **_score_predictions(out_frz_slp["preds_deg"], gts_deg, ram.M_SOURCES),
            "elapsed_sec": out_frz_slp["elapsed_sec"],
        }

        # 3 & 4) Joint Physical-Manifold Co-Adaptation (Hybrid-Pure & Hybrid-Gated)
        hcfg = HybridConfig(
            tau=ram.TAU_LAGS,
            n_sensors=ram.N_SENSORS,
            n_sources=ram.M_SOURCES,
            sign=-1,
            calibrate_pos=True,
            calibrate_gain=False,
            epochs=int(args.epochs),
            batch_size=min(128, max(8, int(round(sc * 0.85)))),
            lr_cnn=float(args.lr_cnn),
            lr_cnn_min=2e-5,
            l2_sp=float(args.l2_sp),
            proj_beta=0.25,
            val_frac=0.15,
        )
        out_hyb = train_hybrid_subnet_diffmusic_batched(
            d["X_cal"][:, :sc],
            d["X_cal_ac"][:, :sc],
            d["Y_cal_rad"][:, :sc],
            d["X_test"],
            d["X_test_ac"],
            base_sd,
            hcfg,
            device=dev,
            seed=3000 + c_idx,
        )
        pos_err = _position_errors_lambda(out_hyb["pos_hat"], d["pos_true"], d["pos_nom"])
        res_pure = {
            **_score_predictions(out_hyb["preds_pure_deg"], gts_deg, ram.M_SOURCES),
            **pos_err,
            "elapsed_sec": out_hyb["elapsed_sec"],
        }
        res_gated = {
            **_score_predictions(out_hyb["preds_gated_deg"], gts_deg, ram.M_SOURCES),
            **pos_err,
            "gate_w_mean": out_hyb["gate_w_mean"],
            "gate_w_med": out_hyb["gate_w_med"],
            "elapsed_sec": out_hyb["elapsed_sec"],
        }

        row = {
            **c,
            "refs": refs,
            "hybrid_frozen_ul": res_frz_ul,
            "hybrid_frozen_slp": res_frz_slp,
            "hybrid_pure": res_pure,
            "hybrid_gated": res_gated,
            "total_sec": round(time.perf_counter() - t0, 1),
        }
        rows.append(row)
        print(
            f"  {c['label']:28s} | Oracle={refs['dM_phys']['deg']:.3f} | "
            f"DM(UL)={refs['diffmusic_ul']['deg']:.3f} DM(SLP)={refs['diffmusic_slp']['deg']:.3f} | "
            f"SN_ZS={refs['subnet_proj_zs']['deg']:.3f} SN_FT={refs['subnet_proj_ft']['deg']:.3f} | "
            f"HybFrz(UL)={res_frz_ul['deg']:.3f} HybFrz(SLP)={res_frz_slp['deg']:.3f} | "
            f"HybPure={res_pure['deg']:.3f} HybGated={res_gated['deg']:.3f} (w={res_gated['gate_w_mean']:.2f}, p99={res_gated['p99']:.1f}) [{row['total_sec']}s]",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "scheme1_hybrid_subnet_diffmusic_poc",
        "config": vars(args),
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Scheme-1 PoC] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
