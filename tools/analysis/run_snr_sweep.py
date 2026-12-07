"""SNR sweep benchmark on spacing_pos_shared (shared_array_mismatch=True, additive).

Runs at fixed element position mismatch ``eta`` (default ``0.05`` lambda) across
actual power SNRs ``[-5, 0, 5, 10, 15, 20] dB`` (corresponding to repo
``SystemModelParams.snr = power_snr_db / 2`` because ``src/signal_creation.py``
scales signal amplitude by ``10**(params.snr / 10)``).

Supports two subcommands:
  - ``subnet``: creates/loads paired datasets (reusing existing 20 dB cache and
    checkpoints), trains matched-SNR models for ``rmspe`` (80ep const) and
    ``subspace_proj`` (b=0.25, 80ep hold50_cos WSD), evaluates matched-SNR +
    classic baselines + single-model cross-SNR generalization from mid-SNR
    checkpoints (default power SNR 5 dB and 10 dB).
  - ``sbac``: evaluates SBAC Type III variants (``fixed``, ``iterative_nodil``)
    on the exact same cached 5000-sample ``Generic_DataSet`` files per SNR.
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
from src.data_handler import create_dataset, read_data  # noqa: E402
from src.methods import Esprit, MUSIC, RootMUSIC  # noqa: E402
from src.models import (  # noqa: E402
    ModelGenerator,
    esprit as esprit_batched,
    root_music_with_selected_roots,
)
from src.sbac import SBACConfig, estimate_sbac_batch  # noqa: E402
from src.system_model import SystemModel, _num_tag  # noqa: E402
from src.training import TrainingParams, train_model  # noqa: E402
from src.utils import R2D, set_unified_seed  # noqa: E402


DEFAULT_POWER_SNRS = [-5.0, 0.0, 5.0, 10.0, 15.0, 20.0]


def _snr_tag(val: float) -> str:
    txt = f"{float(val):g}"
    if "." not in txt:
        txt += ".0"
    return txt.replace("-", "m").replace(".", "p")


def _params_for_snr(eta: float, power_snr_db: float):
    param_snr = float(power_snr_db) / 2.0
    p = ram.make_params(
        eta=float(eta),
        shared_array_mismatch=True,
        spacing_mode="additive",
    )
    p.set_parameter("snr", param_snr)
    return p


def _dataset_paths(eta: float, power_snr_db: float, n_train: int, n_test: int) -> dict[str, Path]:
    """Return train/test paths; reuses existing spacing_pos_shared cache at power SNR=20 dB."""
    eta_tag = f"eta={eta}".replace(".", "p")
    if abs(float(power_snr_db) - 20.0) < 1e-9:
        base = ram.datasets_dir("spacing_pos_shared")
        return {
            "train": base / "train" / f"SubspaceNet_DataSet_spacing_pos_shared_{eta_tag}_n{n_train}.pt",
            "test_model": base / "test" / f"SubspaceNet_DataSet_spacing_pos_shared_{eta_tag}_n{n_test}.pt",
            "test_generic": base / "test" / f"Generic_DataSet_spacing_pos_shared_{eta_tag}_n{n_test}.pt",
            "samples_model": base / "test" / "samples_model.pt",
        }
    base = ram.DATA_ROOT / "datasets" / "array_mismatch_spacing_pos_shared_snr" / eta_tag
    ptag = _snr_tag(power_snr_db)
    return {
        "train": base / "train" / f"SubspaceNet_DataSet_psnr={ptag}_n{n_train}.pt",
        "test_model": base / "test" / f"SubspaceNet_DataSet_psnr={ptag}_n{n_test}.pt",
        "test_generic": base / "test" / f"Generic_DataSet_psnr={ptag}_n{n_test}.pt",
        "samples_model": base / "test" / f"samples_model_psnr={ptag}.pt",
    }


def _ckpt_path(
    eta: float,
    power_snr_db: float,
    loss: str,
    beta: float,
    epochs: int,
    seed: int,
    scheduler: str,
    hold_epochs: int,
    min_lr: float,
) -> Path:
    """Return checkpoint path; reuses existing spacing_pos_shared checkpoint at power SNR=20 dB."""
    if abs(float(power_snr_db) - 20.0) < 1e-9:
        tag = ram.checkpoint_tag(
            "spacing_pos_shared",
            eta,
            arch="base",
            seed=seed,
            loss=loss,
            beta=beta,
            epochs=epochs,
            scheduler=scheduler,
            hold_epochs=hold_epochs,
            min_lr=min_lr,
        )
        return ram.DATA_ROOT / "weights" / "array_mismatch" / f"{tag}.pt"
    eta_tag = f"eta={eta}".replace(".", "p")
    ptag = _snr_tag(power_snr_db)
    sched_suffix = ram._scheduler_tag(
        scheduler=scheduler,
        sched_step=ram.SCHED_STEP,
        sched_gamma=ram.SCHED_GAMMA,
        min_lr=min_lr,
        hold_epochs=hold_epochs,
    )
    tag = f"spacing_pos_shared_{eta_tag}_psnr={ptag}_base_s{seed}"
    if loss != "rmspe":
        tag = f"{tag}_{loss}_b{_num_tag(beta)}_ep{int(epochs)}{sched_suffix}"
    elif sched_suffix:
        tag = f"{tag}_ep{int(epochs)}{sched_suffix}"
    return ram.DATA_ROOT / "weights" / "array_mismatch" / "snr_sweep" / f"{tag}.pt"


def _load_or_create_datasets(eta: float, power_snr_db: float, n_train: int, n_test: int):
    paths = _dataset_paths(eta, power_snr_db, n_train, n_test)
    params = _params_for_snr(eta, power_snr_db)

    if paths["train"].exists():
        print(f"[data ] reuse train psnr={power_snr_db:g} dB -> {paths['train'].name}")
        train_ds = read_data(paths["train"])
    else:
        paths["train"].parent.mkdir(parents=True, exist_ok=True)
        print(f"[data ] create train eta={eta:g}, psnr={power_snr_db:g} dB (params.snr={params.snr:g}), n={n_train}")
        set_unified_seed(42)
        train_ds, _, _ = create_dataset(
            system_model_params=params,
            samples_size=n_train,
            model_type="SubspaceNet",
            tau=ram.TAU_LAGS,
            save_datasets=False,
        )
        torch.save(train_ds, paths["train"])

    if paths["test_model"].exists() and paths["test_generic"].exists():
        print(f"[data ] reuse test  psnr={power_snr_db:g} dB -> {paths['test_model'].name}")
        test_model_ds = read_data(paths["test_model"])
        test_generic_ds = read_data(paths["test_generic"])
        samples_model = SystemModel(params)
    else:
        paths["test_model"].parent.mkdir(parents=True, exist_ok=True)
        print(f"[data ] create test  eta={eta:g}, psnr={power_snr_db:g} dB (params.snr={params.snr:g}), n={n_test}")
        set_unified_seed(1234)  # identical DoAs, unit noise, signal phase & array mismatch across all SNRs
        test_model_ds, test_generic_ds, samples_model = create_dataset(
            system_model_params=params,
            samples_size=n_test,
            model_type="SubspaceNet",
            tau=ram.TAU_LAGS,
            save_datasets=False,
        )
        torch.save(test_model_ds, paths["test_model"])
        torch.save(test_generic_ds, paths["test_generic"])
        torch.save(samples_model, paths["samples_model"])

    return train_ds, test_model_ds, test_generic_ds, samples_model


def _train_or_load_ckpt(
    eta: float,
    power_snr_db: float,
    train_ds,
    loss: str,
    beta: float,
    epochs: int,
    seed: int,
    scheduler: str,
    hold_epochs: int,
    min_lr: float,
    force_train: bool = False,
) -> Path:
    ckpt = _ckpt_path(eta, power_snr_db, loss, beta, epochs, seed, scheduler, hold_epochs, min_lr)
    if ckpt.exists() and not force_train:
        print(f"[model] reuse ckpt -> {ckpt.name}")
        return ckpt

    params = _params_for_snr(eta, power_snr_db)
    set_unified_seed(seed)
    model_config = (
        ModelGenerator()
        .set_model_type("SubspaceNet")
        .set_diff_method("root_music")
        .set_tau(ram.TAU_LAGS)
        .set_model(params)
    )
    n_total = len(train_ds)
    valid_count = max(1, min(ram.N_VALID, n_total // 10))
    rng = np.random.default_rng(0)
    idx = rng.permutation(n_total)
    valid_ds = [train_ds[i] for i in idx[:valid_count]]
    train_only = [train_ds[i] for i in idx[valid_count:]]

    tparams = (
        TrainingParams()
        .set_batch_size(ram.BATCH_SIZE)
        .set_epochs(epochs)
        .set_model(model=model_config)
        .set_optimizer(optimizer="Adam", learning_rate=ram.LR, weight_decay=ram.WEIGHT_DECAY)
        .set_training_dataset(train_only)
        .set_schedular(
            step_size=ram.SCHED_STEP,
            gamma=ram.SCHED_GAMMA,
            scheduler_type=scheduler,
            eta_min=min_lr,
            hold_epochs=hold_epochs,
        )
        .set_criterion(loss_name=loss, beta=beta, val_metric="total")
    )
    tparams.valid_dataset = torch.utils.data.DataLoader(
        valid_ds, batch_size=ram.BATCH_SIZE, shuffle=False, drop_last=False
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model, tr_loss, va_loss = train_model(
        tparams, model_name=ckpt.stem, checkpoint_path=ckpt.parent
    )
    torch.save(model.state_dict(), ckpt)
    print(
        f"[model] {ckpt.name}: done in {(time.time() - t0) / 60:.1f} min, "
        f"final train={tr_loss[-1]:.4f}, valid={va_loss[-1]:.4f}"
    )
    return ckpt


def _round4(x: float) -> float:
    return round(float(x), 4)


def _eval_subnet_only(
    eta: float,
    power_snr_db: float,
    model_test_ds,
    samples_model,
    ckpt: Path,
    eval_batch: int = 256,
    algorithms: tuple[str, ...] = ("r-music", "esprit", "music"),
) -> dict:
    params = _params_for_snr(eta, power_snr_db)
    model_config = (
        ModelGenerator()
        .set_model_type("SubspaceNet")
        .set_diff_method("root_music")
        .set_tau(ram.TAU_LAGS)
        .set_model(params)
    )
    model = model_config.model
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model = model.to(ram.device).eval()

    n_eval = len(model_test_ds)
    sub_agg = {a: {"ref": 0.0, "deg": 0.0} for a in algorithms}
    sub_deg_errors: dict[str, list[float]] = {a: [] for a in algorithms}
    sub_rmus_mags: list[np.ndarray] = []
    sub_fail = {a: 0 for a in algorithms}
    music_obj = MUSIC(samples_model)

    def _score(algo: str, preds, gt):
        p = ram.as_pred_array(preds)
        if p.size < ram.M_SOURCES:
            sub_fail[algo] += 1
        ref = ram.rmspe_reference(p, gt)
        deg = ref * R2D
        sub_agg[algo]["ref"] += ref
        sub_agg[algo]["deg"] += deg
        sub_deg_errors[algo].append(deg)

    with torch.no_grad():
        n_done = 0
        while n_done < n_eval:
            want = min(eval_batch, n_eval - n_done)
            Xs, DOAs = [], []
            for i in range(n_done, n_done + want):
                xi, di = model_test_ds[i]
                Xs.append(xi)
                DOAs.append(di)
            Xb = torch.stack(Xs).to(ram.device)
            gt_b = [d.detach().cpu().numpy().ravel() * R2D for d in DOAs]
            Rz = model(Xb)[-1]
            if "r-music" in algorithms:
                doa, _all, _roots, selected_roots = root_music_with_selected_roots(
                    Rz, ram.M_SOURCES, Rz.shape[0]
                )
                rows = np.rad2deg(doa.detach().cpu().numpy())
                sel_mags = torch.abs(selected_roots).detach().cpu().numpy()
                for b in range(rows.shape[0]):
                    _score("r-music", rows[b], gt_b[b])
                    sub_rmus_mags.append(sel_mags[b])
            if "esprit" in algorithms:
                doa = esprit_batched(Rz, ram.M_SOURCES, Rz.shape[0])
                rows = np.rad2deg(doa.detach().cpu().numpy())
                for b in range(rows.shape[0]):
                    _score("esprit", rows[b], gt_b[b])
            if "music" in algorithms:
                evals, evecs = np.linalg.eig(Rz.detach().cpu().numpy())
                order = np.argsort(evals, axis=1)[:, ::-1]
                evecs = np.take_along_axis(evecs, order[:, None, :], axis=2)
                for b in range(Rz.shape[0]):
                    Un = evecs[b][:, ram.M_SOURCES:]
                    spectrum, _core = music_obj.spectrum_calculation(Un, f=1)
                    preds = ram._music_preds_from_spectrum(spectrum, music_obj._angels, ram.M_SOURCES)
                    _score("music", preds, gt_b[b])
            n_done += want

    out = {}
    for algo in algorithms:
        st = ram._error_stats(sub_deg_errors[algo])
        entry = {
            "ref": _round4(sub_agg[algo]["ref"] / n_eval),
            "deg": _round4(sub_agg[algo]["deg"] / n_eval),
            "fail": _round4(sub_fail[algo] / n_eval),
            "med": _round4(st["med"]),
            "p90": _round4(st["p90"]),
            "p99": _round4(st["p99"]),
            "tail5": _round4(st["tail5"]),
            "trim95": _round4(st["trim95"]),
        }
        if algo == "r-music":
            zm = ram._root_mag_stats(sub_rmus_mags)
            entry.update({k: _round4(v) for k, v in zm.items()})
        out[algo] = entry
    return out


def _eval_classics(generic_test_ds, samples_model, algorithms=("r-music", "esprit", "music")) -> dict:
    music_c = MUSIC(samples_model)
    rmus_c = RootMUSIC(samples_model)
    esprit_c = Esprit(samples_model)
    n_eval = len(generic_test_ds)
    out = {}
    for algo in algorithms:
        ref_sum = 0.0
        deg_sum = 0.0
        deg_errs: list[float] = []
        n_fail = 0
        for i in range(n_eval):
            X_t, DOA_t = generic_test_ds[i]
            X = X_t.detach().cpu().numpy() if torch.is_tensor(X_t) else np.asarray(X_t)
            gt = (DOA_t.detach().cpu().numpy() if torch.is_tensor(DOA_t) else np.asarray(DOA_t)).ravel() * R2D
            if algo == "esprit":
                preds, M = esprit_c.narrowband(X=X, mode="sample")
            elif algo == "music":
                preds, _, M = music_c.narrowband(X=X, mode="sample")
            else:
                preds, _, _, _, M = rmus_c.narrowband(X=X, mode="sample")
            p = ram.as_pred_array(preds)
            if p.size < M:
                n_fail += 1
            ref = ram.rmspe_reference(p, gt)
            deg = ref * R2D
            ref_sum += ref
            deg_sum += deg
            deg_errs.append(deg)
        st = ram._error_stats(deg_errs)
        out[algo] = {
            "ref": _round4(ref_sum / n_eval),
            "deg": _round4(deg_sum / n_eval),
            "fail": _round4(n_fail / n_eval),
            "med": _round4(st["med"]),
            "p90": _round4(st["p90"]),
            "p99": _round4(st["p99"]),
            "tail5": _round4(st["tail5"]),
            "trim95": _round4(st["trim95"]),
        }
    return out


def run_subnet(args):
    snrs = [float(x) for x in args.power_snrs.split(",")]
    cross_snrs = [float(x) for x in args.cross_train_snrs.split(",")]
    eta = float(args.eta)
    print(
        f"[SNR-SubNet] scenario=spacing_pos_shared eta={eta:g} "
        f"power_snrs={snrs} cross_train_snrs={cross_snrs} epochs={args.epochs} seed={args.seed}"
    )

    test_cache = {}
    ckpts_rmspe: dict[float, Path] = {}
    ckpts_proj: dict[float, Path] = {}
    matched_rows = []

    for psnr in snrs:
        train_ds, test_model_ds, test_generic_ds, samples_model = _load_or_create_datasets(
            eta, psnr, args.n_train, args.n_test
        )
        test_cache[psnr] = (test_model_ds, samples_model)

        ck_r = _train_or_load_ckpt(
            eta, psnr, train_ds, loss="rmspe", beta=0.0, epochs=args.epochs,
            seed=args.seed, scheduler="step", hold_epochs=0, min_lr=ram.DEFAULT_MIN_LR,
            force_train=args.force_train,
        )
        ck_p = _train_or_load_ckpt(
            eta, psnr, train_ds, loss="subspace_proj", beta=0.25, epochs=args.epochs,
            seed=args.seed, scheduler="cosine", hold_epochs=50, min_lr=1e-5,
            force_train=args.force_train,
        )
        ckpts_rmspe[psnr] = ck_r
        ckpts_proj[psnr] = ck_p

        # Free train_ds memory promptly before eval
        del train_ds

        res_cls = _eval_classics(test_generic_ds, samples_model)
        res_r = _eval_subnet_only(eta, psnr, test_model_ds, samples_model, ck_r, eval_batch=args.eval_batch)
        res_p = _eval_subnet_only(eta, psnr, test_model_ds, samples_model, ck_p, eval_batch=args.eval_batch)
        del test_generic_ds

        row = {
            "power_snr_db": psnr,
            "param_snr_db": psnr / 2.0,
            "classic": res_cls,
            "rmspe_matched": res_r,
            "proj_matched": res_p,
        }
        matched_rows.append(row)
        print(
            f"  [matched psnr={psnr:5.1f} dB] "
            f"cls_rmus={res_cls['r-music']['deg']:6.3f} | "
            f"rmspe={res_r['r-music']['deg']:6.3f} (|z|={res_r['r-music']['zmag_med']:.4f}, esp={res_r['esprit']['deg']:.3f}, mus={res_r['music']['deg']:.3f}) | "
            f"proj+WSD={res_p['r-music']['deg']:6.3f} (|z|={res_p['r-music']['zmag_med']:.4f}, esp={res_p['esprit']['deg']:.3f}, mus={res_p['music']['deg']:.3f})"
        )

    # Cross-SNR evaluation from chosen mid-SNR checkpoints
    cross_results = {}
    for train_psnr in cross_snrs:
        if train_psnr not in ckpts_rmspe:
            raise ValueError(f"cross_train_snr={train_psnr} must be included in --power_snrs {snrs}")
        rows_c = []
        print(f"\n[cross-SNR] evaluating models trained at power_snr={train_psnr:g} dB across {snrs}")
        for psnr in snrs:
            test_model_ds, samples_model = test_cache[psnr]
            res_r = _eval_subnet_only(
                eta, psnr, test_model_ds, samples_model, ckpts_rmspe[train_psnr], eval_batch=args.eval_batch
            )
            res_p = _eval_subnet_only(
                eta, psnr, test_model_ds, samples_model, ckpts_proj[train_psnr], eval_batch=args.eval_batch
            )
            rows_c.append(
                {
                    "power_snr_db": psnr,
                    "param_snr_db": psnr / 2.0,
                    "rmspe_cross": res_r,
                    "proj_cross": res_p,
                }
            )
            print(
                f"  [train@{train_psnr:g} -> test@{psnr:5.1f} dB] "
                f"rmspe={res_r['r-music']['deg']:6.3f} (med={res_r['r-music']['med']:.3f}, p99={res_r['r-music']['p99']:.2f}) | "
                f"proj+WSD={res_p['r-music']['deg']:6.3f} (med={res_p['r-music']['med']:.3f}, p99={res_p['r-music']['p99']:.2f})"
            )
        cross_results[f"train_{train_psnr:g}dB"] = rows_c

    out_dir = ram.DATA_ROOT / "simulations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eta_tag = f"eta={eta}".replace(".", "p")
    out_path = out_dir / f"snr_sweep_subnet_spacing_pos_shared_{eta_tag}_{stamp}.json"
    payload = {
        "scenario": "spacing_pos_shared",
        "experiment": "snr_sweep",
        "config": {
            "N": ram.N_SENSORS,
            "M": ram.M_SOURCES,
            "T": ram.T_SNAPSHOTS,
            "eta": eta,
            "spacing_mode": "additive",
            "shared_array_mismatch": True,
            "power_snrs_db": snrs,
            "cross_train_snrs_db": cross_snrs,
            "epochs": args.epochs,
            "init_seed": args.seed,
            "n_train": args.n_train,
            "n_test": args.n_test,
            "rmspe_cfg": {"loss": "rmspe", "scheduler": "step"},
            "proj_cfg": {"loss": "subspace_proj", "beta": 0.25, "scheduler": "cosine", "hold_epochs": 50, "min_lr": 1e-5},
        },
        "matched": matched_rows,
        "cross": cross_results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SNR-SubNet] saved -> {out_path}")


def run_sbac(args):
    snrs = [float(x) for x in args.power_snrs.split(",")]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    eta = float(args.eta)
    device = args.device
    out_dir = ram.DATA_ROOT / "simulations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        if variant == "fixed":
            cfg = SBACConfig(
                mode="location", n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES,
                sign=-1, include_end_90=False, max_iter=args.max_iter, tol=args.tol,
                linearize_mode="fixed", location_gauge="none",
            )
        elif variant == "iterative_nodil":
            cfg = SBACConfig(
                mode="location", n_sensors=ram.N_SENSORS, n_sources=ram.M_SOURCES,
                sign=-1, include_end_90=False, max_iter=args.max_iter, tol=args.tol,
                linearize_mode="iterative", location_gauge="nodilation",
            )
        else:
            raise ValueError(f"Unsupported SBAC variant={variant!r}")

        print(f"\n[SNR-SBAC] scenario=spacing_pos_shared eta={eta:g} variant={variant} power_snrs={snrs}")
        rows = []
        t_all = time.perf_counter()
        for psnr in snrs:
            paths = _dataset_paths(eta, psnr, args.n_train, args.n_test)
            if not paths["test_generic"].exists():
                raise FileNotFoundError(f"Missing cached test set: {paths['test_generic']}; run 'subnet' first.")
            generic_ds = read_data(paths["test_generic"])
            n_eval = len(generic_ds)
            Xs = np.empty((n_eval, ram.N_SENSORS, ram.T_SNAPSHOTS), dtype=np.complex128)
            gts_deg = np.empty((n_eval, ram.M_SOURCES), dtype=np.float64)
            for i in range(n_eval):
                xi, di = generic_ds[i]
                Xs[i] = xi.detach().cpu().numpy() if torch.is_tensor(xi) else np.asarray(xi)
                d_np = di.detach().cpu().numpy() if torch.is_tensor(di) else np.asarray(di)
                gts_deg[i] = d_np.ravel() * R2D

            deg_errs: list[float] = []
            ref_sum = 0.0
            deg_sum = 0.0
            n_fail = 0
            iters_all = []
            conv_all = []
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for start in range(0, n_eval, args.batch_size):
                end = min(start + args.batch_size, n_eval)
                out = estimate_sbac_batch(Xs[start:end], cfg, device=device)
                iters_all.append(out["iters"])
                conv_all.append(out["converged"])
                for b, pred in enumerate(out["doa_deg"]):
                    gt = gts_deg[start + b]
                    p = ram.as_pred_array(pred)
                    if p.size < ram.M_SOURCES:
                        n_fail += 1
                    ref = ram.rmspe_reference(p, gt)
                    deg = ref * R2D
                    ref_sum += ref
                    deg_sum += deg
                    deg_errs.append(deg)
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            st = ram._error_stats(deg_errs)
            iters_cat = np.concatenate(iters_all)
            conv_cat = np.concatenate(conv_all)
            row = {
                "power_snr_db": psnr,
                "param_snr_db": psnr / 2.0,
                "SBAC_rmspe_ref": _round4(ref_sum / n_eval),
                "SBAC_rmspe_deg": _round4(deg_sum / n_eval),
                "SBAC_fail_rate": _round4(n_fail / n_eval),
                "SBAC_med": _round4(st["med"]),
                "SBAC_p90": _round4(st["p90"]),
                "SBAC_p99": _round4(st["p99"]),
                "SBAC_tail5": _round4(st["tail5"]),
                "SBAC_trim95": _round4(st["trim95"]),
                "SBAC_avg_iters": round(float(np.mean(iters_cat)), 1),
                "SBAC_conv_rate": _round4(float(np.mean(conv_cat))),
                "SBAC_elapsed_sec": round(dt, 2),
                "SBAC_ms_per_sample_batched": round(1000.0 * dt / n_eval, 3),
            }
            rows.append(row)
            print(
                f"  [SBAC {variant:15s} psnr={psnr:5.1f} dB] "
                f"mean={row['SBAC_rmspe_deg']:6.3f} deg | med={row['SBAC_med']:5.3f} | "
                f"trim95={row['SBAC_trim95']:5.3f} | >5d={row['SBAC_tail5']:5.2f}% | "
                f"p99={row['SBAC_p99']:5.2f} | fail={100*row['SBAC_fail_rate']:4.2f}% | "
                f"it={row['SBAC_avg_iters']:6.1f} ({100*row['SBAC_conv_rate']:4.1f}%) | {dt:5.1f}s"
            )

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        eta_tag = f"eta={eta}".replace(".", "p")
        out_path = out_dir / f"snr_sweep_sbac_{variant}_spacing_pos_shared_{eta_tag}_{stamp}.json"
        payload = {
            "method": "SBAC",
            "scenario": "spacing_pos_shared",
            "experiment": "snr_sweep",
            "variant": variant,
            "config": {
                "N": ram.N_SENSORS, "M": ram.M_SOURCES, "T": ram.T_SNAPSHOTS,
                "eta": eta, "spacing_mode": "additive", "shared_array_mismatch": True,
                "power_snrs_db": snrs, "max_iter": args.max_iter, "tol": args.tol,
                "batch_size": args.batch_size, "device": device,
                "total_sec": round(time.perf_counter() - t_all, 2),
            },
            "rows": rows,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SNR-SBAC] saved -> {out_path}")


def main():
    p = argparse.ArgumentParser(description="SNR sweep on spacing_pos_shared (SubNet + SBAC)")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("subnet", "sbac"):
        sp = sub.add_parser(name)
        sp.add_argument("--eta", type=float, default=0.05)
        sp.add_argument("--power_snrs", type=str, default="-5,0,5,10,15,20")
        sp.add_argument("--n_train", type=int, default=ram.N_TRAIN)
        sp.add_argument("--n_test", type=int, default=ram.N_TEST)
        if name == "subnet":
            sp.add_argument("--cross_train_snrs", type=str, default="5,10")
            sp.add_argument("--epochs", type=int, default=ram.EPOCHS)
            sp.add_argument("--seed", type=int, default=ram.INIT_SEED)
            sp.add_argument("--eval_batch", type=int, default=256)
            sp.add_argument("--force_train", action="store_true")
        else:
            sp.add_argument("--variants", type=str, default="fixed,iterative_nodil")
            sp.add_argument("--batch_size", type=int, default=500)
            sp.add_argument("--max_iter", type=int, default=1500)
            sp.add_argument("--tol", type=float, default=1e-4)
            sp.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    args = p.parse_args()
    if args.cmd == "subnet":
        run_subnet(args)
    else:
        run_sbac(args)


if __name__ == "__main__":
    main()
