"""Mode-B SubspaceNet Per-Array Fine-Tuning Benchmark (Slice 1 & Slice 2).

Evaluates per-array supervised fine-tuning of SubspaceNet (``rmspe`` and
``proj+WSD``) on the EXACT SAME ``K=50`` random perturbed arrays, ``S_cal``
calibration samples, and ``S_test=100`` held-out test samples as the completed
Diff-MUSIC Mode-B benchmarks:

    - Slice 1: SNR sweep at fixed ``eta=0.05`` lambda across power SNRs
      ``[-5, 0, 5, 10, 15, 20] dB`` (``seed=2026``).
    - Slice 2: Full 8-pt ``eta`` sweep ``[0..0.15]`` lambda at ``20 dB``
      (``seed=3000 + e_idx``) + ``S_cal`` sensitivity ``{20, 100, 500}``
      at ``eta in {0.05, 0.10}`` lambda.

All existing baselines (Classic r-MUSIC, dM(phys.), Diff-MUSIC L_UL+nodil,
Diff-MUSIC L_SL,P, SBAC iter+nodil, SubNet Zero-shot) are carried over verbatim
from the reference JSONs, and an automatic zero-shot checksum verifies exact
array/sample identity before launching fine-tuning.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import reproduce_array_mismatch as ram  # noqa: E402
from src.subnet_finetune import (  # noqa: E402
    SubNetFinetuneConfig,
    build_autocorrelation_batched,
    finetune_subnet_batched,
)
from tools.analysis.run_diff_music_benchmark import (  # noqa: E402
    _eval_subnet_zeroshot,
    _round4,
    _score_predictions,
    generate_grouped_point,
)
from tools.analysis.run_snr_sweep import _ckpt_path  # noqa: E402


PROJ_CKPT_ARGS = ("subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)
RMSPE_CKPT_ARGS = ("rmspe", 0.0, 80, 1234, "step", 0, 1e-5)


def _run_ft_variant(
    X_cal_ac: torch.Tensor,
    Y_cal_t: torch.Tensor,
    X_test_ac: torch.Tensor,
    gts_deg: np.ndarray,
    ckpt: Path,
    loss_mode: str,
    beta: float,
    args,
    dev: str,
    s_cal: int,
    seed: int,
) -> dict:
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing SubspaceNet checkpoint: {ckpt}")
    base_sd = torch.load(ckpt, map_location="cpu")
    bs = min(int(args.batch_size), int(s_cal))
    cfg = SubNetFinetuneConfig(
        tau=ram.TAU_LAGS,
        n_sources=ram.M_SOURCES,
        loss_mode=loss_mode,
        beta=beta,
        epochs=int(args.epochs),
        batch_size=bs,
        lr=float(args.lr),
        lr_min=float(args.lr_min),
        weight_decay=1e-9,
        l2_sp=float(args.l2_sp),
        grad_clip=5.0,
        val_frac=float(args.val_frac),
        dropout_p=0.2,
    )
    out = finetune_subnet_batched(
        X_cal_ac[:, :s_cal],
        Y_cal_t[:, :s_cal],
        X_test_ac,
        base_sd,
        cfg,
        device=dev,
        seed=seed,
    )
    res = _score_predictions(out["preds_deg"], gts_deg, n_sources=ram.M_SOURCES)
    zm = ram._root_mag_stats(out["mags_all"])
    res.update({k: _round4(v) for k, v in zm.items()})
    res["ft_sec"] = out["ft_sec"]
    res["loss_init"] = out["loss_init"]
    res["loss_final"] = out["loss_final"]
    return res


def _verify_zeroshot_parity(
    X_test_ac: torch.Tensor,
    gts_deg: np.ndarray,
    eta: float,
    power_snr_db: float,
    ckpt: Path,
    expected_deg: float,
    dev: str,
) -> None:
    K, S_test = X_test_ac.shape[0], X_test_ac.shape[1]
    zs = _eval_subnet_zeroshot(
        X_test_ac.reshape(K * S_test, ram.TAU_LAGS, 2 * ram.N_SENSORS, ram.N_SENSORS).cpu(),
        gts_deg,
        eta,
        power_snr_db,
        ckpt,
        device=dev,
    )
    diff = abs(float(zs["deg"]) - float(expected_deg))
    if diff > 5e-3:
        raise RuntimeError(
            f"Zero-shot parity mismatch at eta={eta}, SNR={power_snr_db}: "
            f"recomputed={zs['deg']:.4f} vs ref={expected_deg:.4f} (diff={diff:.4f}). "
            "Check seed/data generation parameters!"
        )
    print(
        f"  [parity OK] zero-shot checksum matched ref JSON: "
        f"{zs['deg']:.4f} vs {expected_deg:.4f} deg (diff={diff:.4f})",
        flush=True,
    )


def run_slice1(args, dev: str):
    ref_path = Path(args.ref_json)
    pl = copy.deepcopy(json.loads(ref_path.read_text(encoding="utf-8")))
    cfg = pl["config"]
    eta = float(cfg["eta"])
    k_arrays = int(cfg["k_arrays"])
    s_cal = int(cfg["s_cal"])
    s_test = int(cfg["s_test"])

    pl["ft_config"] = {
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "lr_min": float(args.lr_min),
        "l2_sp": float(args.l2_sp),
        "val_frac": float(args.val_frac),
        "dropout_p": 0.2,
        "device": dev,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[slice1-FT] eta={eta:g} lambda | K={k_arrays}, S_cal={s_cal}, S_test={s_test} | "
        f"ep={args.epochs}, bs={args.batch_size}, lr={args.lr:g}, l2_sp={args.l2_sp:g} | dev={dev}",
        flush=True,
    )

    for idx, row in enumerate(pl["rows"]):
        t0 = time.perf_counter()
        snr_db = float(row["power_snr_db"])
        data = generate_grouped_point(
            eta=eta,
            power_snr_db=snr_db,
            k_arrays=k_arrays,
            s_cal=s_cal,
            s_test=s_test,
            seed=2026,
        )
        gts_deg = np.rad2deg(data["Y_test_rad"])
        X_cal_ac = build_autocorrelation_batched(data["X_cal"], ram.TAU_LAGS, dev)
        Y_cal_t = torch.from_numpy(data["Y_cal_rad"]).to(device=dev, dtype=torch.float64)
        X_test_ac = build_autocorrelation_batched(data["X_test"], ram.TAU_LAGS, dev)

        ckpt_pr = _ckpt_path(eta, snr_db, *PROJ_CKPT_ARGS)
        ckpt_rm = _ckpt_path(eta, snr_db, *RMSPE_CKPT_ARGS)

        if idx == 0:
            _verify_zeroshot_parity(
                X_test_ac,
                gts_deg,
                eta,
                snr_db,
                ckpt_pr,
                row["subnet_proj_matched"]["deg"],
                dev,
            )

        ft_pr = _run_ft_variant(
            X_cal_ac, Y_cal_t, X_test_ac, gts_deg, ckpt_pr,
            loss_mode="subspace_proj", beta=0.25, args=args, dev=dev, s_cal=s_cal, seed=4100 + idx,
        )
        ft_rm = _run_ft_variant(
            X_cal_ac, Y_cal_t, X_test_ac, gts_deg, ckpt_rm,
            loss_mode="rmspe", beta=0.0, args=args, dev=dev, s_cal=s_cal, seed=4200 + idx,
        )

        row["subnet_proj_ft"] = ft_pr
        row["subnet_rmspe_ft"] = ft_rm

        dt = time.perf_counter() - t0
        print(
            f"  SNR={snr_db:5.1f} dB | dM(phys)={row['dM_phys']['deg']:.3f} | "
            f"DiffM(UL)={row['diffmusic_ul']['deg']:.3f} | DiffM(SLP)={row['diffmusic_slp']['deg']:.3f} | "
            f"SN_rmspe ZS={row['subnet_rmspe_matched']['deg']:.3f} -> FT={ft_rm['deg']:.3f} | "
            f"SN_proj ZS={row['subnet_proj_matched']['deg']:.3f} -> FT={ft_pr['deg']:.3f} "
            f"(med={ft_pr['med']:.3f}, tail5={ft_pr['tail5']:.2f}%) [{dt:.1f}s]",
            flush=True,
        )
        # Incremental save after every SNR point
        out_path.write_text(json.dumps(pl, indent=2), encoding="utf-8")

    print(f"[slice1-FT] saved -> {out_path}", flush=True)


def run_slice2(args, dev: str):
    ref_path = Path(args.ref_json)
    pl = copy.deepcopy(json.loads(ref_path.read_text(encoding="utf-8")))
    cfg = pl["config"]
    power_snr_db = float(cfg["power_snr_db"])
    k_arrays = int(cfg["k_arrays"])
    s_cal = int(cfg["s_cal"])
    s_test = int(cfg["s_test"])
    s_cal_grid = [int(x) for x in cfg["s_cal_grid"]]
    sens_etas = [float(x) for x in cfg["sens_etas"]]
    max_s_cal = max(s_cal, max(s_cal_grid))

    pl["ft_config"] = {
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "lr_min": float(args.lr_min),
        "l2_sp": float(args.l2_sp),
        "val_frac": float(args.val_frac),
        "dropout_p": 0.2,
        "device": dev,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Index scal_rows by (eta, s_cal) for clean augmentation
    scal_lookup = {(float(r["eta"]), int(r["s_cal"])): r for r in pl.get("scal_rows", [])}

    print(
        f"[slice2-FT] SNR={power_snr_db:g} dB | K={k_arrays}, S_cal={s_cal}, S_test={s_test} | "
        f"ep={args.epochs}, bs={args.batch_size}, lr={args.lr:g}, l2_sp={args.l2_sp:g} | dev={dev}",
        flush=True,
    )

    for e_idx, row in enumerate(pl["eta_rows"]):
        t0 = time.perf_counter()
        eta = float(row["eta"])
        data = generate_grouped_point(
            eta=eta,
            power_snr_db=power_snr_db,
            k_arrays=k_arrays,
            s_cal=max_s_cal,
            s_test=s_test,
            seed=3000 + e_idx,
        )
        gts_deg = np.rad2deg(data["Y_test_rad"])
        X_cal_ac = build_autocorrelation_batched(data["X_cal"], ram.TAU_LAGS, dev)
        Y_cal_t = torch.from_numpy(data["Y_cal_rad"]).to(device=dev, dtype=torch.float64)
        X_test_ac = build_autocorrelation_batched(data["X_test"], ram.TAU_LAGS, dev)

        ckpt_pr = _ckpt_path(eta, power_snr_db, *PROJ_CKPT_ARGS)
        ckpt_rm = _ckpt_path(eta, power_snr_db, *RMSPE_CKPT_ARGS)

        if e_idx == 0:
            _verify_zeroshot_parity(
                X_test_ac,
                gts_deg,
                eta,
                power_snr_db,
                ckpt_pr,
                row["subnet_proj"]["deg"],
                dev,
            )

        ft_pr = _run_ft_variant(
            X_cal_ac, Y_cal_t, X_test_ac, gts_deg, ckpt_pr,
            loss_mode="subspace_proj", beta=0.25, args=args, dev=dev, s_cal=s_cal, seed=5100 + e_idx,
        )
        ft_rm = _run_ft_variant(
            X_cal_ac, Y_cal_t, X_test_ac, gts_deg, ckpt_rm,
            loss_mode="rmspe", beta=0.0, args=args, dev=dev, s_cal=s_cal, seed=5200 + e_idx,
        )

        row["subnet_proj_ft"] = ft_pr
        row["subnet_rmspe_ft"] = ft_rm

        dt = time.perf_counter() - t0
        print(
            f"  eta={eta:<6g} | dM(phys)={row['dM_phys']['deg']:.3f} | "
            f"DiffM(UL)={row['diffmusic_ul']['deg']:.3f} | DiffM(SLP)={row['diffmusic_slp']['deg']:.3f} | "
            f"SN_rmspe ZS={row['subnet_rmspe']['deg']:.3f} -> FT={ft_rm['deg']:.3f} | "
            f"SN_proj ZS={row['subnet_proj']['deg']:.3f} -> FT={ft_pr['deg']:.3f} "
            f"(med={ft_pr['med']:.3f}, tail5={ft_pr['tail5']:.2f}%) [{dt:.1f}s]",
            flush=True,
        )

        # S_cal sensitivity at designated eta levels
        if any(abs(eta - se) < 1e-9 for se in sens_etas):
            for sc in s_cal_grid:
                s_row = scal_lookup.get((eta, sc))
                if s_row is None:
                    continue
                if sc == s_cal:
                    s_row["subnet_proj_ft"] = ft_pr
                    s_row["subnet_rmspe_ft"] = ft_rm
                else:
                    s_pr = _run_ft_variant(
                        X_cal_ac, Y_cal_t, X_test_ac, gts_deg, ckpt_pr,
                        loss_mode="subspace_proj", beta=0.25, args=args, dev=dev,
                        s_cal=sc, seed=5300 + e_idx * 10 + sc,
                    )
                    s_rm = _run_ft_variant(
                        X_cal_ac, Y_cal_t, X_test_ac, gts_deg, ckpt_rm,
                        loss_mode="rmspe", beta=0.0, args=args, dev=dev,
                        s_cal=sc, seed=5400 + e_idx * 10 + sc,
                    )
                    s_row["subnet_proj_ft"] = s_pr
                    s_row["subnet_rmspe_ft"] = s_rm
                print(
                    f"    [S_cal sens] eta={eta:g}, S_cal={sc:3d} | "
                    f"SN_rmspe FT={s_row['subnet_rmspe_ft']['deg']:.3f} | "
                    f"SN_proj FT={s_row['subnet_proj_ft']['deg']:.3f} | "
                    f"DiffM(UL)={s_row['diffmusic_ul']['deg']:.3f} | "
                    f"DiffM(SLP)={s_row['diffmusic_slp']['deg']:.3f}",
                    flush=True,
                )

        # Incremental save after every eta point
        out_path.write_text(json.dumps(pl, indent=2), encoding="utf-8")

    print(f"[slice2-FT] saved -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Mode-B SubspaceNet per-array fine-tuning benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, def_ref, def_out in [
        (
            "slice1",
            str(ram.DATA_ROOT / "simulations" / "results" / "diff_music_slice1_snr_eta=0p05.json"),
            str(ram.DATA_ROOT / "simulations" / "results" / "diff_music_slice1_snr_eta=0p05_with_ft.json"),
        ),
        (
            "slice2",
            str(ram.DATA_ROOT / "simulations" / "results" / "diff_music_slice2_eta_scal.json"),
            str(ram.DATA_ROOT / "simulations" / "results" / "diff_music_slice2_eta_scal_with_ft.json"),
        ),
    ]:
        sp = sub.add_parser(name)
        sp.add_argument("--ref_json", default=def_ref)
        sp.add_argument("--out", default=def_out)
        sp.add_argument("--epochs", type=int, default=80)
        sp.add_argument("--batch_size", type=int, default=128)
        sp.add_argument("--lr", type=float, default=5e-4)
        sp.add_argument("--lr_min", type=float, default=2e-5)
        sp.add_argument("--l2_sp", type=float, default=5e-4)
        sp.add_argument("--val_frac", type=float, default=0.0)
        sp.add_argument("--device", default="cuda")

    args = p.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if args.cmd == "slice1":
        run_slice1(args, dev)
    else:
        run_slice2(args, dev)


if __name__ == "__main__":
    main()
