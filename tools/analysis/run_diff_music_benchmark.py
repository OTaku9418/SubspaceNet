"""Mode-B Grouped-Array Position-Mismatch Benchmark: Diff-MUSIC vs SubspaceNet vs SBAC.

Protocol (Mode B — per-array calibration + held-out testing averaged over K random arrays):
    For each test point, draw ``K`` independent physical perturbed ULAs
    (``spacing_mode='additive'``, ``shared_array_mismatch=True``, ``bias=0``).
    For each array ``k``, draw ``S_cal`` calibration samples and ``S_test`` held-out
    test samples (default ``K=50, S_cal=500, S_test=100 -> 5000`` test samples/pt).

All baselines are evaluated on the EXACT SAME ``K * S_test`` held-out test samples:
    - Classic Root-MUSIC (nominal) & Classic MUSIC (nominal)
    - dM (phys.): Diff-MUSIC with ground-truth physical coordinates (oracle)
    - Diff-MUSIC (L_UL): unsupervised Jain's Index (Eqs. 16-17, Chatelier et al. ICC 2025)
    - Diff-MUSIC (L_SL,P): supervised peak maximization (Eq. 15)
    - SBAC Type III (iter+nodil): reference sparse Bayesian blind baseline
    - SubNet rmspe (Zero-shot) & SubNet proj+WSD (Zero-shot): existing 80-ep checkpoints

Subcommands:
    - ``slice1``: SNR sweep at fixed ``eta=0.05`` lambda across power SNR [-5, 0, 5, 10, 15, 20] dB
    - ``slice2``: Full 8-pt ``eta`` sweep [0..0.15] lambda at 20 dB + ``S_cal`` sensitivity {20, 100, 500}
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
from src.data_handler import create_autocorrelation_tensor  # noqa: E402
from src.diff_music import (  # noqa: E402
    DiffMusicConfig,
    calibrate_diff_music_batched,
    predict_diff_music_batched,
)
from src.methods import MUSIC, RootMUSIC  # noqa: E402
from src.models import ModelGenerator, root_music_with_selected_roots  # noqa: E402
from src.sbac import SBACConfig, estimate_sbac_batch  # noqa: E402
from src.signal_creation import Samples  # noqa: E402
from src.system_model import SystemModel  # noqa: E402
from src.utils import R2D, set_unified_seed  # noqa: E402
from tools.analysis.run_snr_sweep import _ckpt_path, _params_for_snr  # noqa: E402


DEFAULT_POWER_SNRS = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
DEFAULT_ETAS = [0.0, 0.005, 0.0125, 0.025, 0.05, 0.075, 0.10, 0.15]


def _round4(x: float) -> float:
    return round(float(x), 4)


def _score_predictions(preds_deg: np.ndarray, gts_deg: np.ndarray, n_sources: int = 2) -> dict:
    """Compute exact repo RMSPE/robust stats + cross-array std for ``(K, S, M)`` arrays."""
    K, S, _ = gts_deg.shape
    errs_all: list[float] = []
    ref_sum = 0.0
    deg_sum = 0.0
    n_fail = 0
    per_array_means = np.empty(K, dtype=np.float64)

    for k in range(K):
        k_sum = 0.0
        for s in range(S):
            p = ram.as_pred_array(preds_deg[k, s])
            if p.size < n_sources:
                n_fail += 1
            ref = ram.rmspe_reference(p, gts_deg[k, s])
            deg = ref * R2D
            ref_sum += ref
            deg_sum += deg
            k_sum += deg
            errs_all.append(deg)
        per_array_means[k] = k_sum / float(S)

    n_total = K * S
    st = ram._error_stats(errs_all)
    return {
        "ref": _round4(ref_sum / n_total),
        "deg": _round4(deg_sum / n_total),
        "array_std": _round4(float(per_array_means.std(ddof=1)) if K > 1 else 0.0),
        "med": _round4(st["med"]),
        "trim95": _round4(st["trim95"]),
        "p90": _round4(st["p90"]),
        "p99": _round4(st["p99"]),
        "tail5": _round4(st["tail5"]),
        "fail": _round4(n_fail / n_total),
    }


def _position_errors_lambda(pos_hat: np.ndarray, pos_true: np.ndarray, pos_nom: np.ndarray) -> dict:
    """Compute centered and dilation-removed position RMSE in wavelengths."""
    dp_hat = pos_hat - pos_nom[None, :]
    dp_true = pos_true - pos_nom[None, :]
    dp_hat_c = dp_hat - dp_hat.mean(axis=-1, keepdims=True)
    dp_true_c = dp_true - dp_true.mean(axis=-1, keepdims=True)
    rmse_centered = float(np.sqrt(np.mean((dp_hat_c - dp_true_c) ** 2)))

    # Also remove linear dilation slope to separate local jitter accuracy from gauge stretch
    N = pos_nom.shape[0]
    idx = np.arange(N, dtype=np.float64)
    c = idx - idx.mean()
    denom = float(c @ c)
    dp_hat_nd = dp_hat_c - ((dp_hat_c @ c) / denom)[:, None] * c[None, :]
    dp_true_nd = dp_true_c - ((dp_true_c @ c) / denom)[:, None] * c[None, :]
    rmse_nodil = float(np.sqrt(np.mean((dp_hat_nd - dp_true_nd) ** 2)))
    return {
        "pos_rmse_centered": _round4(rmse_centered),
        "pos_rmse_nodil": _round4(rmse_nodil),
    }


def generate_grouped_point(
    eta: float,
    power_snr_db: float,
    k_arrays: int,
    s_cal: int,
    s_test: int,
    seed: int = 2026,
) -> dict:
    """Generate grouped (K, S_cal) calibration and (K, S_test) test sets."""
    params = _params_for_snr(eta, power_snr_db)
    set_unified_seed(seed)
    sm = Samples(params)
    N, M, T = params.N, params.M, params.T
    pos_nom = np.arange(N, dtype=np.float64) * 0.5

    X_cal = np.empty((k_arrays, s_cal, N, T), dtype=np.complex64)
    Y_cal_rad = np.empty((k_arrays, s_cal, M), dtype=np.float64)
    X_test = np.empty((k_arrays, s_test, N, T), dtype=np.complex64)
    Y_test_rad = np.empty((k_arrays, s_test, M), dtype=np.float64)
    pos_true = np.empty((k_arrays, N), dtype=np.float64)

    for k in range(k_arrays):
        state = sm._draw_mismatch_state()
        pos_true[k] = pos_nom + state.dist_offset
        for s in range(s_cal):
            sm.set_doa(None)
            x_ks, _, _, _ = sm.samples_creation(mismatch_state=state)
            X_cal[k, s] = x_ks.astype(np.complex64)
            Y_cal_rad[k, s] = np.sort(np.asarray(sm.doa, dtype=np.float64))
        for s in range(s_test):
            sm.set_doa(None)
            x_ks, _, _, _ = sm.samples_creation(mismatch_state=state)
            X_test[k, s] = x_ks.astype(np.complex64)
            Y_test_rad[k, s] = np.sort(np.asarray(sm.doa, dtype=np.float64))

    return {
        "params": params,
        "pos_nom": pos_nom,
        "pos_true": pos_true,
        "X_cal": X_cal,
        "Y_cal_rad": Y_cal_rad,
        "X_test": X_test,
        "Y_test_rad": Y_test_rad,
    }


def _build_subnet_inputs(X_test: np.ndarray) -> torch.Tensor:
    """Compute SubspaceNet autocorrelation tensors ``(K*S_test, 3, N, N)``."""
    K, S, N, T = X_test.shape
    flat = X_test.reshape(K * S, N, T)
    tensors = [
        create_autocorrelation_tensor(torch.from_numpy(flat[i]), ram.TAU_LAGS).to(torch.float32)
        for i in range(K * S)
    ]
    return torch.stack(tensors, dim=0)


def _eval_subnet_zeroshot(
    X_autocorr: torch.Tensor,
    gts_deg: np.ndarray,
    eta: float,
    power_snr_db: float,
    ckpt: Path,
    device: str,
    eval_batch: int = 256,
) -> dict:
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing SubspaceNet checkpoint: {ckpt}")
    params = _params_for_snr(eta, power_snr_db)
    model_cfg = (
        ModelGenerator()
        .set_model_type("SubspaceNet")
        .set_diff_method("root_music")
        .set_tau(ram.TAU_LAGS)
        .set_model(params)
    )
    model = model_cfg.model
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    dev = torch.device(device)
    model = model.to(dev).eval()

    K, S, M = gts_deg.shape
    n_total = K * S
    preds_flat = np.empty((n_total, M), dtype=np.float64)
    mags_all: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_total, eval_batch):
            end = min(start + eval_batch, n_total)
            Xb = X_autocorr[start:end].to(dev)
            Rz = model(Xb)[-1]
            doa, _all, _roots, sel_roots = root_music_with_selected_roots(Rz, M, Rz.shape[0])
            preds_flat[start:end] = np.sort(np.rad2deg(doa.detach().cpu().numpy()), axis=-1)
            mags_all.extend(list(torch.abs(sel_roots).detach().cpu().numpy()))

    res = _score_predictions(preds_flat.reshape(K, S, M), gts_deg, n_sources=M)
    zm = ram._root_mag_stats(mags_all)
    res.update({k: _round4(v) for k, v in zm.items()})
    return res


def _eval_classic_rmusic(X_test: np.ndarray, gts_deg: np.ndarray, params) -> dict:
    K, S, N, T = X_test.shape
    M = gts_deg.shape[-1]
    sm = SystemModel(params)
    rmusic = RootMUSIC(sm)
    preds = np.full((K, S, M), np.nan, dtype=np.float64)
    for k in range(K):
        for s in range(S):
            pred, _, _, _, _ = rmusic.narrowband(
                X=X_test[k, s].astype(np.complex128), known_num_of_sources=True, mode="sample"
            )
            arr = ram.as_pred_array(pred)
            if arr.size >= M:
                preds[k, s] = np.sort(arr[:M])
            elif arr.size > 0:
                preds[k, s, : arr.size] = arr
    return _score_predictions(preds, gts_deg, n_sources=M)


def _eval_sbac_ref(
    X_test: np.ndarray,
    gts_deg: np.ndarray,
    device: str,
    batch_size: int = 500,
) -> dict:
    K, S, N, T = X_test.shape
    M = gts_deg.shape[-1]
    flat = X_test.reshape(K * S, N, T)
    cfg = SBACConfig(
        mode="location",
        n_sensors=N,
        n_sources=M,
        sign=-1,
        include_end_90=False,
        max_iter=1500,
        tol=1e-4,
        linearize_mode="iterative",
        location_gauge="nodilation",
    )
    preds_flat = np.full((K * S, M), np.nan, dtype=np.float64)
    t0 = time.perf_counter()
    for start in range(0, K * S, batch_size):
        end = min(start + batch_size, K * S)
        out = estimate_sbac_batch(flat[start:end], cfg, device=device)
        for j, d in enumerate(out["doa_deg"]):
            arr = ram.as_pred_array(d)
            if arr.size >= M:
                preds_flat[start + j] = np.sort(arr[:M])
            elif arr.size > 0:
                preds_flat[start + j, : arr.size] = arr
    elapsed = time.perf_counter() - t0
    res = _score_predictions(preds_flat.reshape(K, S, M), gts_deg, n_sources=M)
    res["elapsed_sec"] = round(elapsed, 2)
    return res


def _run_diff_music_variants(
    data: dict,
    device: str,
    epochs_ul: int,
    epochs_slp: int,
    lr_ul: float,
    lr_slp: float,
    batch_size: int,
    include_nom_and_phys: bool = True,
) -> dict:
    X_cal = data["X_cal"]
    Y_cal_rad = data["Y_cal_rad"]
    X_test = data["X_test"]
    gts_deg = np.rad2deg(data["Y_test_rad"])
    pos_nom = data["pos_nom"]
    pos_true = data["pos_true"]

    out: dict = {}
    base_cfg = DiffMusicConfig(
        n_sensors=ram.N_SENSORS,
        n_sources=ram.M_SOURCES,
        sign=-1,
        grid_step_deg=0.5,
        eval_grid_step_deg=0.25,
        window_half_deg_ul=4.0,
        window_half_deg_eval=1.5,
        min_peak_sep_deg=4.0,
        batch_size=batch_size,
    )

    if include_nom_and_phys:
        pred_nom = predict_diff_music_batched(X_test, pos_nom, base_cfg, device=device)
        out["dM_nom"] = _score_predictions(pred_nom, gts_deg, n_sources=ram.M_SOURCES)

        pred_phys = predict_diff_music_batched(X_test, pos_true, base_cfg, device=device)
        out["dM_phys"] = _score_predictions(pred_phys, gts_deg, n_sources=ram.M_SOURCES)

    # Unsupervised Jain's Index (L_UL)
    cfg_ul = DiffMusicConfig(
        n_sensors=ram.N_SENSORS,
        n_sources=ram.M_SOURCES,
        sign=-1,
        grid_step_deg=0.5,
        eval_grid_step_deg=0.25,
        window_half_deg_ul=4.0,
        window_half_deg_eval=1.5,
        min_peak_sep_deg=4.0,
        loss_mode="ul",
        epochs=epochs_ul,
        batch_size=batch_size,
        lr=lr_ul,
    )
    t0 = time.perf_counter()
    cal_ul = calibrate_diff_music_batched(X_cal, cfg_ul, y_cal_rad=None, device=device, seed=101)
    t_ul = time.perf_counter() - t0
    pred_ul = predict_diff_music_batched(X_test, cal_ul["pos_hat"], cfg_ul, device=device)
    out["diffmusic_ul"] = {
        **_score_predictions(pred_ul, gts_deg, n_sources=ram.M_SOURCES),
        **_position_errors_lambda(cal_ul["pos_hat"], pos_true, pos_nom),
        "cal_sec": round(t_ul, 2),
        "loss_init": _round4(float(cal_ul["loss_history"][0])),
        "loss_final": _round4(float(cal_ul["loss_history"][-1])),
    }

    # Supervised Spectrum Maximization (L_SL,P)
    cfg_slp = DiffMusicConfig(
        n_sensors=ram.N_SENSORS,
        n_sources=ram.M_SOURCES,
        sign=-1,
        grid_step_deg=0.5,
        eval_grid_step_deg=0.25,
        window_half_deg_ul=4.0,
        window_half_deg_eval=1.5,
        min_peak_sep_deg=4.0,
        loss_mode="sl_p",
        epochs=epochs_slp,
        batch_size=batch_size,
        lr=lr_slp,
    )
    t0 = time.perf_counter()
    cal_slp = calibrate_diff_music_batched(
        X_cal, cfg_slp, y_cal_rad=Y_cal_rad, device=device, seed=202
    )
    t_slp = time.perf_counter() - t0
    pred_slp = predict_diff_music_batched(X_test, cal_slp["pos_hat"], cfg_slp, device=device)
    out["diffmusic_slp"] = {
        **_score_predictions(pred_slp, gts_deg, n_sources=ram.M_SOURCES),
        **_position_errors_lambda(cal_slp["pos_hat"], pos_true, pos_nom),
        "cal_sec": round(t_slp, 2),
        "loss_init": _round4(float(cal_slp["loss_history"][0])),
        "loss_final": _round4(float(cal_slp["loss_history"][-1])),
    }

    return out


def run_slice1(args, dev: str):
    """Slice 1: SNR sweep at fixed eta=0.05 lambda across power SNRs [-5..20] dB."""
    eta = float(args.eta)
    snrs = [float(x) for x in args.power_snrs.split(",")]
    rows = []
    print(
        f"[slice1] SNR sweep | eta={eta:g} lambda | K={args.k_arrays}, S_cal={args.s_cal}, "
        f"S_test={args.s_test} | SNRs={snrs} | dev={dev}",
        flush=True,
    )

    ckpt_rm_10 = _ckpt_path(eta, 10.0, "rmspe", 0.0, 80, 1234, "step", 0, 1e-5)
    ckpt_pr_10 = _ckpt_path(eta, 10.0, "subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)
    reuse_map = {}
    if args.reuse_ref and Path(args.reuse_ref).exists():
        old_pl = json.loads(Path(args.reuse_ref).read_text(encoding="utf-8"))
        reuse_map = {float(r["power_snr_db"]): r for r in old_pl.get("rows", [])}
        print(f"[slice1] reusing classic/subnet/sbac from {args.reuse_ref} ({len(reuse_map)} rows)", flush=True)

    for snr_db in snrs:
        t_pt = time.perf_counter()
        data = generate_grouped_point(
            eta=eta,
            power_snr_db=snr_db,
            k_arrays=args.k_arrays,
            s_cal=args.s_cal,
            s_test=args.s_test,
            seed=2026,
        )
        gts_deg = np.rad2deg(data["Y_test_rad"])
        dm_res = _run_diff_music_variants(
            data,
            device=dev,
            epochs_ul=args.epochs_ul,
            epochs_slp=args.epochs_slp,
            lr_ul=args.lr_ul,
            lr_slp=args.lr_slp,
            batch_size=args.batch_size,
        )

        old_r = reuse_map.get(float(snr_db))
        if old_r is not None:
            classic_rm = old_r["classic_rmusic"]
            sn_rm_m = old_r["subnet_rmspe_matched"]
            sn_pr_m = old_r["subnet_proj_matched"]
            sn_rm_10 = old_r["subnet_rmspe_at10"]
            sn_pr_10 = old_r["subnet_proj_at10"]
            sbac_nd = old_r["sbac_iter_nodil"]
            ul_raw = old_r.get("diffmusic_ul_raw", old_r.get("diffmusic_ul"))
        else:
            X_ac = _build_subnet_inputs(data["X_test"])
            classic_rm = _eval_classic_rmusic(data["X_test"], gts_deg, data["params"])
            ckpt_rm_m = _ckpt_path(eta, snr_db, "rmspe", 0.0, 80, 1234, "step", 0, 1e-5)
            ckpt_pr_m = _ckpt_path(eta, snr_db, "subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)
            sn_rm_m = _eval_subnet_zeroshot(X_ac, gts_deg, eta, snr_db, ckpt_rm_m, device=dev)
            sn_pr_m = _eval_subnet_zeroshot(X_ac, gts_deg, eta, snr_db, ckpt_pr_m, device=dev)
            sn_rm_10 = _eval_subnet_zeroshot(X_ac, gts_deg, eta, snr_db, ckpt_rm_10, device=dev)
            sn_pr_10 = _eval_subnet_zeroshot(X_ac, gts_deg, eta, snr_db, ckpt_pr_10, device=dev)
            sbac_nd = _eval_sbac_ref(data["X_test"], gts_deg, device=dev)
            ul_raw = None

        row = {
            "power_snr_db": snr_db,
            "param_snr": snr_db / 2.0,
            "classic_rmusic": classic_rm,
            **dm_res,
            **({"diffmusic_ul_raw": ul_raw} if ul_raw is not None else {}),
            "subnet_rmspe_matched": sn_rm_m,
            "subnet_proj_matched": sn_pr_m,
            "subnet_rmspe_at10": sn_rm_10,
            "subnet_proj_at10": sn_pr_10,
            "sbac_iter_nodil": sbac_nd,
            "elapsed_sec": round(time.perf_counter() - t_pt, 1),
        }
        rows.append(row)
        print(
            f"  SNR={snr_db:5.1f} dB | rMUSIC={classic_rm['deg']:.3f} | "
            f"dM(phys)={dm_res['dM_phys']['deg']:.3f} | "
            f"DiffM(UL)={dm_res['diffmusic_ul']['deg']:.3f} | "
            f"DiffM(SLP)={dm_res['diffmusic_slp']['deg']:.3f} | "
            f"SBAC={sbac_nd['deg']:.3f} | "
            f"SubNet(rmspe)={sn_rm_m['deg']:.3f} | "
            f"SubNet(proj)={sn_pr_m['deg']:.3f} | "
            f"SubNet(proj@10)={sn_pr_10['deg']:.3f} ({row['elapsed_sec']}s)",
            flush=True,
        )

    payload = {
        "benchmark": "diff_music_slice1_snr_sweep",
        "paper": "Chatelier et al., IEEE ICC 2025 (arXiv:2411.15144v3)",
        "config": {
            "eta": eta,
            "power_snrs": snrs,
            "k_arrays": args.k_arrays,
            "s_cal": args.s_cal,
            "s_test": args.s_test,
            "epochs_ul": args.epochs_ul,
            "epochs_slp": args.epochs_slp,
            "lr_ul": args.lr_ul,
            "lr_slp": args.lr_slp,
            "batch_size": args.batch_size,
            "device": dev,
        },
        "rows": rows,
    }
    out_dir = ram.DATA_ROOT / "simulations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else out_dir / f"diff_music_slice1_snr_eta=0p05_{ts}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[slice1] saved -> {out_path}", flush=True)


def run_slice2(args, dev: str):
    """Slice 2: Full 8-pt eta sweep at 20 dB + S_cal sensitivity {20, 100, 500}."""
    etas = [float(x) for x in args.etas.split(",")]
    s_cal_grid = [int(x) for x in args.s_cal_grid.split(",")]
    sens_etas = [float(x) for x in args.sens_etas.split(",")]
    power_snr_db = float(args.power_snr_db)

    print(
        f"[slice2] 8-pt eta sweep + S_cal sensitivity | SNR={power_snr_db:g} dB | "
        f"K={args.k_arrays}, S_cal={args.s_cal}, S_test={args.s_test} | etas={etas} | dev={dev}",
        flush=True,
    )

    eta_rows = []
    sens_rows = []
    reuse_eta = {}
    if args.reuse_ref and Path(args.reuse_ref).exists():
        old_pl = json.loads(Path(args.reuse_ref).read_text(encoding="utf-8"))
        reuse_eta = {float(r["eta"]): r for r in old_pl.get("eta_rows", [])}
        print(f"[slice2] reusing classic/subnet/sbac from {args.reuse_ref} ({len(reuse_eta)} rows)", flush=True)

    for e_idx, eta in enumerate(etas):
        t_pt = time.perf_counter()
        max_s_cal = max(args.s_cal, max(s_cal_grid))
        data = generate_grouped_point(
            eta=eta,
            power_snr_db=power_snr_db,
            k_arrays=args.k_arrays,
            s_cal=max_s_cal,
            s_test=args.s_test,
            seed=3000 + e_idx,
        )
        gts_deg = np.rad2deg(data["Y_test_rad"])
        data_main = {**data, "X_cal": data["X_cal"][:, : args.s_cal], "Y_cal_rad": data["Y_cal_rad"][:, : args.s_cal]}
        dm_res = _run_diff_music_variants(
            data_main,
            device=dev,
            epochs_ul=args.epochs_ul,
            epochs_slp=args.epochs_slp,
            lr_ul=args.lr_ul,
            lr_slp=args.lr_slp,
            batch_size=args.batch_size,
        )

        old_r = reuse_eta.get(float(eta))
        if old_r is not None:
            classic_rm = old_r["classic_rmusic"]
            sn_rm = old_r["subnet_rmspe"]
            sn_pr = old_r["subnet_proj"]
            sbac_nd = old_r["sbac_iter_nodil"]
            ul_raw = old_r.get("diffmusic_ul_raw", old_r.get("diffmusic_ul"))
        else:
            X_ac = _build_subnet_inputs(data["X_test"])
            classic_rm = _eval_classic_rmusic(data["X_test"], gts_deg, data["params"])
            ckpt_rm = _ckpt_path(eta, power_snr_db, "rmspe", 0.0, 80, 1234, "step", 0, 1e-5)
            ckpt_pr = _ckpt_path(eta, power_snr_db, "subspace_proj", 0.25, 80, 1234, "cosine", 50, 1e-5)
            sn_rm = _eval_subnet_zeroshot(X_ac, gts_deg, eta, power_snr_db, ckpt_rm, device=dev)
            sn_pr = _eval_subnet_zeroshot(X_ac, gts_deg, eta, power_snr_db, ckpt_pr, device=dev)
            sbac_nd = _eval_sbac_ref(data["X_test"], gts_deg, device=dev)
            ul_raw = None

        row = {
            "eta": eta,
            "classic_rmusic": classic_rm,
            **dm_res,
            **({"diffmusic_ul_raw": ul_raw} if ul_raw is not None else {}),
            "subnet_rmspe": sn_rm,
            "subnet_proj": sn_pr,
            "sbac_iter_nodil": sbac_nd,
            "elapsed_sec": round(time.perf_counter() - t_pt, 1),
        }
        eta_rows.append(row)
        print(
            f"  eta={eta:<6g} | rMUSIC={classic_rm['deg']:.3f} | "
            f"dM(phys)={dm_res['dM_phys']['deg']:.3f} | "
            f"DiffM(UL)={dm_res['diffmusic_ul']['deg']:.3f} | "
            f"DiffM(SLP)={dm_res['diffmusic_slp']['deg']:.3f} | "
            f"SBAC={sbac_nd['deg']:.3f} | "
            f"SubNet(rmspe)={sn_rm['deg']:.3f} | "
            f"SubNet(proj)={sn_pr['deg']:.3f} ({row['elapsed_sec']}s)",
            flush=True,
        )

        # S_cal sensitivity at designated eta levels
        if any(abs(eta - se) < 1e-9 for se in sens_etas):
            for sc in s_cal_grid:
                if sc == args.s_cal:
                    dm_sc = {
                        "diffmusic_ul": dm_res["diffmusic_ul"],
                        "diffmusic_slp": dm_res["diffmusic_slp"],
                    }
                else:
                    data_sc = {**data, "X_cal": data["X_cal"][:, :sc], "Y_cal_rad": data["Y_cal_rad"][:, :sc]}
                    # Scale epochs slightly up for small S_cal so total gradient steps stay adequate
                    ep_scale = max(1, int(round(min(4.0, float(args.s_cal) / max(sc, 1)))))
                    dm_sc = _run_diff_music_variants(
                        data_sc,
                        device=dev,
                        epochs_ul=min(args.epochs_ul * ep_scale, 400),
                        epochs_slp=min(args.epochs_slp * ep_scale, 400),
                        lr_ul=args.lr_ul,
                        lr_slp=args.lr_slp,
                        batch_size=min(args.batch_size, sc),
                        include_nom_and_phys=False,
                    )
                s_row = {
                    "eta": eta,
                    "s_cal": sc,
                    "dM_nom": dm_res["dM_nom"],
                    "dM_phys": dm_res["dM_phys"],
                    "classic_rmusic": classic_rm,
                    "subnet_rmspe": sn_rm,
                    "subnet_proj": sn_pr,
                    "sbac_iter_nodil": sbac_nd,
                    **dm_sc,
                }
                sens_rows.append(s_row)
                print(
                    f"    [S_cal sens] eta={eta:g}, S_cal={sc:3d} | "
                    f"DiffM(UL)={dm_sc['diffmusic_ul']['deg']:.3f} (pos_nd={dm_sc['diffmusic_ul']['pos_rmse_nodil']:.4f}) | "
                    f"DiffM(SLP)={dm_sc['diffmusic_slp']['deg']:.3f} (pos_c={dm_sc['diffmusic_slp']['pos_rmse_centered']:.4f})",
                    flush=True,
                )

    payload = {
        "benchmark": "diff_music_slice2_eta_and_scal",
        "paper": "Chatelier et al., IEEE ICC 2025 (arXiv:2411.15144v3)",
        "config": {
            "power_snr_db": power_snr_db,
            "etas": etas,
            "s_cal_grid": s_cal_grid,
            "sens_etas": sens_etas,
            "k_arrays": args.k_arrays,
            "s_cal": args.s_cal,
            "s_test": args.s_test,
            "epochs_ul": args.epochs_ul,
            "epochs_slp": args.epochs_slp,
            "lr_ul": args.lr_ul,
            "lr_slp": args.lr_slp,
            "batch_size": args.batch_size,
            "device": dev,
        },
        "eta_rows": eta_rows,
        "scal_rows": sens_rows,
    }
    out_dir = ram.DATA_ROOT / "simulations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else out_dir / f"diff_music_slice2_eta_scal_{ts}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[slice2] saved -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Mode-B Diff-MUSIC position mismatch benchmarks")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("slice1", "slice2"):
        sp = sub.add_parser(name)
        sp.add_argument("--k_arrays", type=int, default=50)
        sp.add_argument("--s_cal", type=int, default=500)
        sp.add_argument("--s_test", type=int, default=100)
        sp.add_argument("--epochs_ul", type=int, default=160)
        sp.add_argument("--epochs_slp", type=int, default=160)
        sp.add_argument("--lr_ul", type=float, default=6e-3)
        sp.add_argument("--lr_slp", type=float, default=1e-2)
        sp.add_argument("--batch_size", type=int, default=64)
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--out", default=None)
        sp.add_argument("--reuse_ref", default=None, help="Reuse classic/subnet/sbac from prior JSON on same seeds")
        if name == "slice1":
            sp.add_argument("--eta", type=float, default=0.05)
            sp.add_argument("--power_snrs", default="-5,0,5,10,15,20")
        else:
            sp.add_argument("--power_snr_db", type=float, default=20.0)
            sp.add_argument("--etas", default="0,0.005,0.0125,0.025,0.05,0.075,0.10,0.15")
            sp.add_argument("--s_cal_grid", default="20,100,500")
            sp.add_argument("--sens_etas", default="0.05,0.10")

    args = p.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    if args.cmd == "slice1":
        run_slice1(args, dev)
    else:
        run_slice2(args, dev)


if __name__ == "__main__":
    main()
