"""Universal Manifold-Preserving Denoiser Ablation (Zero Per-Array CNN Fine-Tuning).

Trains 3 progressive universal covariance denoisers ONCE on a domain-randomized
multi-SNR / multi-mismatch dataset (ideal + pos-only + GP-only + mixed across
[-8, +22] dB) and evaluates all 3 COMPLETELY FROZEN checkpoints on BOTH Mode-B
testbeds (exact matched arrays & seeds, K=50 x S_test=100 = 5000 MC/pt):

  Arm A (``orig_cnn``)       : Exact original SubspaceNet CNN (41.8K params, K^H K + I)
  Arm B (``res_chan_cnn``)   : Channelized [B, 2*tau+1, N, N] 3x3 Residual CNN (~79K)
  Arm C (``res_chan_shrink``): Arm B + Eigenvalue-Aware Adaptive Covariance Shrinkage (~82K)

Testbed 1 (Position-Only PoC, 6 pts matching ``scheme1_hybrid_poc.json``):
  eta=0.05: -5 dB, 0 dB, 20 dB (S_cal=500 & 20)
  eta=0.10: 20 dB (S_cal=500 & 20)

Testbed 2 (Mixed GP + Position, 5 pts matching ``mixed_mismatch_eta=0p05_sg=0p1_sphi=10.json``):
  eta=0.05, sigma_g=0.10, sigma_phi=10 deg: -5, 0, 10, 20 dB (S_cal=500) + 20 dB (S_cal=20)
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
from src.diff_music import DiffMusicConfig, calibrate_diff_music_batched  # noqa: E402
from src.manifold_denoiser import (  # noqa: E402
    DenoiserArch,
    DenoiserTrainConfig,
    apply_frozen_denoiser_batched,
    build_denoiser_model,
    count_trainable_params,
    eval_frozen_denoiser_with_diffmusic,
    generate_domain_randomized_dataset,
    train_manifold_denoiser,
)
from src.subnet_finetune import build_autocorrelation_batched  # noqa: E402
from tools.analysis.run_diff_music_benchmark import (  # noqa: E402
    _position_errors_lambda,
    _score_predictions,
    generate_grouped_point,
)
from tools.analysis.run_mixed_mismatch_benchmark import (  # noqa: E402
    generate_mixed_grouped_point,
)


ARMS: tuple[DenoiserArch, ...] = ("orig_cnn", "res_chan_cnn", "res_chan_shrink")


def _ckpt_dir() -> Path:
    d = ram.DATA_ROOT / "weights" / "manifold_denoiser"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ckpt_path(arch: str, n_train: int, epochs: int, seed: int) -> Path:
    return _ckpt_dir() / f"universal_denoiser_{arch}_n{n_train}_ep{epochs}_s{seed}.pt"


def _load_or_train_arms(
    arms: list[DenoiserArch],
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    seed: int,
    device: str,
    force_retrain: bool = False,
) -> tuple[dict[str, torch.nn.Module], dict[str, dict]]:
    models: dict[str, torch.nn.Module] = {}
    metas: dict[str, dict] = {}
    need_train = [
        a for a in arms if force_retrain or not _ckpt_path(a, n_train, epochs, seed).exists()
    ]

    train_data = None
    val_data = None
    if need_train:
        t0 = time.perf_counter()
        base_cfg = DenoiserTrainConfig(n_train=n_train, n_val=n_val, epochs=epochs, batch_size=batch_size, seed=seed)
        print(
            f"[Data] generating universal domain-randomized train={n_train}, val={n_val} "
            f"(SNR [{base_cfg.snr_min_db:g}, {base_cfg.snr_max_db:g}] dB, eta<={base_cfg.eta_max}, "
            f"sg<={base_cfg.sigma_g_max}, sphi<={base_cfg.sigma_phi_max_deg} deg)...",
            flush=True,
        )
        train_data = generate_domain_randomized_dataset(n_train, base_cfg, seed=base_cfg.data_seed, device=device)
        val_data = generate_domain_randomized_dataset(n_val, base_cfg, seed=base_cfg.val_seed, device=device)
        print(f"[Data] ready in {time.perf_counter() - t0:.1f}s", flush=True)

    for arch in arms:
        ckpt = _ckpt_path(arch, n_train, epochs, seed)
        cfg = DenoiserTrainConfig(
            arch=arch,
            n_train=n_train,
            n_val=n_val,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )
        if ckpt.exists() and not force_retrain:
            payload = torch.load(ckpt, map_location="cpu")
            model = build_denoiser_model(cfg)
            model.load_state_dict(payload["state_dict"])
            model.eval()
            models[arch] = model
            metas[arch] = payload["meta"]
            print(
                f"[Load] {arch:15s} ({count_trainable_params(model):,} params, "
                f"best_val={payload['meta']['best_val_loss']:.5f}) <- {ckpt.name}",
                flush=True,
            )
        else:
            print(f"\n[Train] arm={arch} ...", flush=True)
            model, meta = train_manifold_denoiser(
                cfg, train_data, val_data, device=device, save_path=str(ckpt), verbose=True
            )
            models[arch] = model
            metas[arch] = meta
            print(
                f"[Done ] {arch:15s} ({meta['n_params']:,} params, best_val={meta['best_val_loss']:.5f}, "
                f"{meta['elapsed_sec']:.1f}s) -> {ckpt.name}",
                flush=True,
            )

    return models, metas


def _eval_point_all_arms(
    models: dict[str, torch.nn.Module],
    X_cal_raw: np.ndarray,
    X_cal_ac: torch.Tensor,
    Y_cal_rad: np.ndarray,
    X_test_raw: np.ndarray,
    X_test_ac: torch.Tensor,
    gts_deg: np.ndarray,
    pos_true: np.ndarray,
    pos_nom: np.ndarray,
    s_cal: int,
    calibrate_gain: bool,
    device: str,
    run_ul: bool = True,
    seed_offset: int = 0,
) -> dict:
    """Evaluate all frozen denoisers on one grouped Mode-B operating point."""
    ep_scale = 1 if s_cal >= 100 else 3
    ep = min(160 * ep_scale, 400)
    bs = min(64, s_cal)

    cfg_slp = DiffMusicConfig(
        n_sensors=ram.N_SENSORS,
        n_sources=ram.M_SOURCES,
        sign=-1,
        loss_mode="sl_p",
        epochs=ep,
        batch_size=bs,
        lr=1e-2,
        lr_gain=2e-2,
        calibrate_pos=True,
        calibrate_gain=calibrate_gain,
    )
    cfg_ul = DiffMusicConfig(
        n_sensors=ram.N_SENSORS,
        n_sources=ram.M_SOURCES,
        sign=-1,
        loss_mode="ul",
        epochs=ep,
        batch_size=bs,
        lr=6e-3,
        lr_gain=1.2e-2,
        calibrate_pos=True,
        calibrate_gain=calibrate_gain,
    )

    # Shared Stage-1 raw calibration (for Raw-Cal + Frozen-Test mode)
    t_raw = time.perf_counter()
    raw_cal_slp = calibrate_diff_music_batched(
        X_cal_raw[:, :s_cal],
        cfg_slp,
        y_cal_rad=Y_cal_rad[:, :s_cal],
        device=device,
        seed=202 + seed_offset,
    )
    raw_cal_sec = round(time.perf_counter() - t_raw, 2)

    raw_cal_ul = None
    if run_ul:
        raw_cal_ul = calibrate_diff_music_batched(
            X_cal_raw[:, :s_cal],
            cfg_ul,
            y_cal_rad=None,
            device=device,
            seed=101 + seed_offset,
        )

    arm_results: dict[str, dict] = {}
    for arch, model in models.items():
        # Precompute frozen denoiser test U_N ONCE per arm (reused across all pairings)
        t_fwd = time.perf_counter()
        _, U_N_test, alpha_test = apply_frozen_denoiser_batched(
            model, X_test_raw, X_test_ac, n_sources=ram.M_SOURCES, device=device
        )
        fwd_sec = round(time.perf_counter() - t_fwd, 3)

        # 1) Raw-Cal (L_SL,P) + Frozen Denoiser Test Readout
        out_raw_slp = eval_frozen_denoiser_with_diffmusic(
            model,
            X_cal_raw[:, :s_cal],
            X_cal_ac[:, :s_cal],
            X_test_raw,
            X_test_ac,
            cfg_slp,
            y_cal_rad=Y_cal_rad[:, :s_cal],
            use_denoised_for_cal=False,
            precomputed_cal=raw_cal_slp,
            precomputed_test_un=U_N_test,
            device=device,
            seed=202 + seed_offset,
        )
        res_raw_slp = {
            **_score_predictions(out_raw_slp["preds_deg"], gts_deg, ram.M_SOURCES),
            "alpha_test": round(alpha_test, 4) if alpha_test is not None else None,
            "fwd_sec": fwd_sec,
            "raw_cal_sec": raw_cal_sec,
        }

        # 2) Full Frozen Denoiser -> Diff-MUSIC (L_SL,P) for BOTH Cal & Test
        out_den_slp = eval_frozen_denoiser_with_diffmusic(
            model,
            X_cal_raw[:, :s_cal],
            X_cal_ac[:, :s_cal],
            X_test_raw,
            X_test_ac,
            cfg_slp,
            y_cal_rad=Y_cal_rad[:, :s_cal],
            use_denoised_for_cal=True,
            precomputed_test_un=U_N_test,
            device=device,
            seed=202 + seed_offset,
        )
        pe_slp = _position_errors_lambda(out_den_slp["pos_hat"], pos_true, pos_nom)
        res_den_slp = {
            **_score_predictions(out_den_slp["preds_deg"], gts_deg, ram.M_SOURCES),
            **pe_slp,
            "alpha_cal": out_den_slp["alpha_cal"],
            "alpha_test": round(alpha_test, 4) if alpha_test is not None else None,
            "elapsed_sec": out_den_slp["elapsed_sec"],
        }

        arm_entry: dict[str, dict] = {
            "rawcal_slp": res_raw_slp,
            "full_slp": res_den_slp,
        }

        if run_ul:
            # 3) Raw-Cal (L_UL) + Frozen Denoiser Test Readout
            out_raw_ul = eval_frozen_denoiser_with_diffmusic(
                model,
                X_cal_raw[:, :s_cal],
                X_cal_ac[:, :s_cal],
                X_test_raw,
                X_test_ac,
                cfg_ul,
                y_cal_rad=None,
                use_denoised_for_cal=False,
                precomputed_cal=raw_cal_ul,
                precomputed_test_un=U_N_test,
                device=device,
                seed=101 + seed_offset,
            )
            arm_entry["rawcal_ul"] = {
                **_score_predictions(out_raw_ul["preds_deg"], gts_deg, ram.M_SOURCES),
                "alpha_test": round(alpha_test, 4) if alpha_test is not None else None,
            }

            # 4) Full Frozen Denoiser -> Unsupervised Diff-MUSIC (L_UL+nodil) for BOTH Cal & Test
            out_den_ul = eval_frozen_denoiser_with_diffmusic(
                model,
                X_cal_raw[:, :s_cal],
                X_cal_ac[:, :s_cal],
                X_test_raw,
                X_test_ac,
                cfg_ul,
                y_cal_rad=None,
                use_denoised_for_cal=True,
                precomputed_test_un=U_N_test,
                device=device,
                seed=101 + seed_offset,
            )
            pe_ul = _position_errors_lambda(out_den_ul["pos_hat"], pos_true, pos_nom)
            arm_entry["full_ul"] = {
                **_score_predictions(out_den_ul["preds_deg"], gts_deg, ram.M_SOURCES),
                **pe_ul,
                "alpha_cal": out_den_ul["alpha_cal"],
                "alpha_test": round(alpha_test, 4) if alpha_test is not None else None,
                "elapsed_sec": out_den_ul["elapsed_sec"],
            }

        arm_results[arch] = arm_entry

    return arm_results


def _print_row_summary(label: str, refs: dict, arms_res: dict) -> None:
    print(f"\n  [{label}]", flush=True)
    ref_line = "    Refs  :"
    for k, disp in [
        ("dM_phys", "Oracle"),
        ("diffmusic_ul", "DM-UL"),
        ("diffmusic_slp", "DM-SLP"),
        ("hybrid_frozen_slp", "OldFrz-SLP"),
        ("hybrid_gated", "FT-HybGate"),
    ]:
        if k in refs and refs[k] is not None:
            ref_line += f"  {disp}={refs[k]['deg']:.3f}"
    print(ref_line, flush=True)

    for arch, res in arms_res.items():
        a_str = f" (a={res['full_slp']['alpha_test']:.2f})" if res["full_slp"].get("alpha_test") is not None else ""
        ul_s = ""
        if "full_ul" in res:
            ul_s = f" | full-UL={res['full_ul']['deg']:.3f} (p99={res['full_ul']['p99']:.1f}), rawcal-UL={res['rawcal_ul']['deg']:.3f}"
        print(
            f"    {arch:15s}{a_str:10s}: "
            f"full-SLP={res['full_slp']['deg']:.3f} (p99={res['full_slp']['p99']:.1f}), "
            f"rawcal-SLP={res['rawcal_slp']['deg']:.3f} (p99={res['rawcal_slp']['p99']:.1f})"
            f"{ul_s}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description="Universal Manifold-Preserving Denoiser Ablation")
    p.add_argument("--mode", choices=["train", "eval", "all"], default="all")
    p.add_argument("--arms", default="orig_cnn,res_chan_cnn,res_chan_shrink")
    p.add_argument("--n_train", type=int, default=60000)
    p.add_argument("--n_val", type=int, default=4000)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--force_retrain", action="store_true")
    p.add_argument("--skip_ul", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--out",
        default=str(ram.DATA_ROOT / "simulations" / "results" / "manifold_denoiser_ablation.json"),
    )
    args = p.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    models, metas = _load_or_train_arms(
        arms=arms,
        n_train=args.n_train,
        n_val=args.n_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=dev,
        force_retrain=args.force_retrain,
    )

    if args.mode == "train":
        print("\n[Train-only complete]", flush=True)
        return

    # Load existing PoC & Mixed reference JSONs for side-by-side comparison
    poc_ref = json.loads(
        (ram.DATA_ROOT / "simulations" / "results" / "scheme1_hybrid_poc.json").read_text(encoding="utf-8")
    )
    mixed_ref = json.loads(
        (ram.DATA_ROOT / "simulations" / "results" / "mixed_mismatch_eta=0p05_sg=0p1_sphi=10.json").read_text(encoding="utf-8")
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_ul = not args.skip_ul

    existing_pos: dict[str, dict] = {}
    existing_mixed: dict[str, dict] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            existing_pos = {r["label"]: r for r in prev.get("pos_rows", [])}
            existing_mixed = {r["label"]: r for r in prev.get("mixed_rows", [])}
        except Exception:
            pass

    def _save_progress(pos_rows_cur: list[dict], mixed_rows_cur: list[dict]) -> None:
        payload = {
            "benchmark": "universal_manifold_denoiser_ablation",
            "train_config": {
                "n_train": args.n_train,
                "n_val": args.n_val,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "arms": arms,
            },
            "train_meta": {
                a: {k: v for k, v in metas[a].items() if k != "history"}
                for a in arms
            },
            "train_history_tail": {
                a: metas[a]["history"][-1] for a in arms
            },
            "pos_rows": pos_rows_cur,
            "mixed_rows": mixed_rows_cur,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Testbed 1: Position-Only PoC (exact 6 operating points & seeds)
    # ------------------------------------------------------------------
    print("\n================ TESTBED 1: POSITION-ONLY (K=50 x S_test=100) ================", flush=True)
    pos_cases = [
        {"label": "eta=0.05, -5 dB (S_cal=500)", "eta": 0.05, "snr": -5.0, "s_cal": 500, "seed": 2026},
        {"label": "eta=0.05, 0 dB (S_cal=500)",  "eta": 0.05, "snr": 0.0,  "s_cal": 500, "seed": 2026},
        {"label": "eta=0.05, 20 dB (S_cal=500)", "eta": 0.05, "snr": 20.0, "s_cal": 500, "seed": 3004},
        {"label": "eta=0.05, 20 dB (S_cal=20)",  "eta": 0.05, "snr": 20.0, "s_cal": 20,  "seed": 3004},
        {"label": "eta=0.10, 20 dB (S_cal=500)", "eta": 0.10, "snr": 20.0, "s_cal": 500, "seed": 3006},
        {"label": "eta=0.10, 20 dB (S_cal=20)",  "eta": 0.10, "snr": 20.0, "s_cal": 20,  "seed": 3006},
    ]
    pos_cache: dict[tuple, dict] = {}
    pos_rows = []
    for c_idx, c in enumerate(pos_cases):
        if c["label"] in existing_pos:
            row_prev = existing_pos[c["label"]]
            _print_row_summary(c["label"], row_prev["refs"], row_prev["arms"])
            pos_rows.append(row_prev)
            continue
        eta, snr, sc, seed = c["eta"], c["snr"], c["s_cal"], c["seed"]
        dkey = (eta, snr, seed)
        if dkey not in pos_cache:
            d = generate_grouped_point(eta=eta, power_snr_db=snr, k_arrays=50, s_cal=500, s_test=100, seed=seed)
            d["X_cal_ac"] = build_autocorrelation_batched(d["X_cal"], ram.TAU_LAGS, dev)
            d["X_test_ac"] = build_autocorrelation_batched(d["X_test"], ram.TAU_LAGS, dev)
            pos_cache[dkey] = d
        d = pos_cache[dkey]
        gts_deg = np.rad2deg(d["Y_test_rad"])

        arms_res = _eval_point_all_arms(
            models=models,
            X_cal_raw=d["X_cal"],
            X_cal_ac=d["X_cal_ac"],
            Y_cal_rad=d["Y_cal_rad"],
            X_test_raw=d["X_test"],
            X_test_ac=d["X_test_ac"],
            gts_deg=gts_deg,
            pos_true=d["pos_true"],
            pos_nom=d["pos_nom"],
            s_cal=sc,
            calibrate_gain=False,
            device=dev,
            run_ul=run_ul,
            seed_offset=c_idx,
        )

        ref_row = next(r for r in poc_ref["rows"] if r["label"] == c["label"])
        refs = {
            **ref_row["refs"],
            "hybrid_frozen_ul": ref_row["hybrid_frozen_ul"],
            "hybrid_frozen_slp": ref_row["hybrid_frozen_slp"],
            "hybrid_pure": ref_row["hybrid_pure"],
            "hybrid_gated": ref_row["hybrid_gated"],
        }
        _print_row_summary(c["label"], refs, arms_res)
        pos_rows.append({**c, "refs": refs, "arms": arms_res})
        _save_progress(pos_rows, list(existing_mixed.values()))

    # ------------------------------------------------------------------
    # Testbed 2: Mixed GP + Position (exact 4 SNRs + S_cal=20 at 20 dB)
    # ------------------------------------------------------------------
    print("\n================ TESTBED 2: MIXED GP+POS (K=50 x S_test=100) ================", flush=True)
    mixed_cases = [
        {"label": "Mixed, -5 dB (S_cal=500)", "snr": -5.0, "s_cal": 500, "seed": 7000},
        {"label": "Mixed, 0 dB (S_cal=500)",  "snr": 0.0,  "s_cal": 500, "seed": 7001},
        {"label": "Mixed, 10 dB (S_cal=500)", "snr": 10.0, "s_cal": 500, "seed": 7002},
        {"label": "Mixed, 20 dB (S_cal=500)", "snr": 20.0, "s_cal": 500, "seed": 7003},
        {"label": "Mixed, 20 dB (S_cal=20)",  "snr": 20.0, "s_cal": 20,  "seed": 7003},
    ]
    mixed_cache: dict[tuple, dict] = {}
    mixed_rows = []
    for c_idx, c in enumerate(mixed_cases):
        if c["label"] in existing_mixed:
            row_prev = existing_mixed[c["label"]]
            _print_row_summary(c["label"], row_prev["refs"], row_prev["arms"])
            mixed_rows.append(row_prev)
            continue
        snr, sc, seed = c["snr"], c["s_cal"], c["seed"]
        dkey = (snr, seed)
        if dkey not in mixed_cache:
            d = generate_mixed_grouped_point(
                eta=0.05, sigma_g=0.10, sigma_phi_deg=10.0, power_snr_db=snr,
                k_arrays=50, s_cal=500, s_test=100, seed=seed,
            )
            d["X_cal_ac"] = build_autocorrelation_batched(d["X_cal"], ram.TAU_LAGS, dev)
            d["X_test_ac"] = build_autocorrelation_batched(d["X_test"], ram.TAU_LAGS, dev)
            mixed_cache[dkey] = d
        d = mixed_cache[dkey]
        gts_deg = np.rad2deg(d["Y_test_rad"])

        arms_res = _eval_point_all_arms(
            models=models,
            X_cal_raw=d["X_cal"],
            X_cal_ac=d["X_cal_ac"],
            Y_cal_rad=d["Y_cal_rad"],
            X_test_raw=d["X_test"],
            X_test_ac=d["X_test_ac"],
            gts_deg=gts_deg,
            pos_true=d["pos_true"],
            pos_nom=d["pos_nom"],
            s_cal=sc,
            calibrate_gain=True,
            device=dev,
            run_ul=run_ul,
            seed_offset=0,
        )

        if sc == 500:
            mr = next(r for r in mixed_ref["rows"] if abs(float(r["power_snr_db"]) - snr) < 1e-6)
            refs = {
                "dM_phys": mr["dM_phys"],
                "kasb_mec": mr["kasb_mec"],
                "diffmusic_ul": mr["diffmusic_joint_ul"],
                "diffmusic_slp": mr["diffmusic_joint_slp"],
                "subnet_mixed_zs": mr["subnet_mixed_zs"],
                "subnet_mixed_ft": mr["subnet_mixed_ft"],
                "hybrid_pure": mr["hybrid_joint_pure"],
                "hybrid_gated": mr["hybrid_joint_gated"],
            }
        else:
            sr = next(r for r in mixed_ref["scal_rows"] if int(r["s_cal"]) == sc)
            refs = {
                "dM_phys": next(r for r in mixed_ref["rows"] if abs(float(r["power_snr_db"]) - 20.0) < 1e-6)["dM_phys"],
                "diffmusic_ul": sr["diffmusic_joint_ul"],
                "diffmusic_slp": sr["diffmusic_joint_slp"],
                "subnet_mixed_ft": sr["subnet_mixed_ft"],
                "hybrid_pure": sr["hybrid_joint_pure"],
                "hybrid_gated": sr["hybrid_joint_gated"],
            }
        _print_row_summary(c["label"], refs, arms_res)
        mixed_rows.append({**c, "refs": refs, "arms": arms_res})
        _save_progress(pos_rows, mixed_rows)

    _save_progress(pos_rows, mixed_rows)
    print(f"\n[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
