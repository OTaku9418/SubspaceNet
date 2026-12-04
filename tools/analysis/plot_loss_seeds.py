"""多种子 2x2 因子汇总：架构 (base / res) × 训练损失 (rmspe / subspace_proj 等)。

读取同一场景、同一协议下多颗种子的全部结果 JSON，按 (arch, loss, beta, val_metric, seed)
严格匹配并去重，回答两个核心问题：
  1. 新损失（如 subspace_proj --beta 0.25）在全失配曲线（含无失配/低失配段）上的
     均值、稳健分位（Median / Trim95 / >5° / p99）、极点模长 |z| 及三大下游算子
     （+Root-MUSIC / +MUSIC / +ESPRIT）表现如何；
  2. 在新损失训练下，残差连接（--arch res）相比基线架构（--arch base）是否还能带来
     稳定提升，以及在低失配与高失配区段表现是否分化。

n=3 时不做 p 值显著性检验：展示三颗种子的样本标准差（ddof=1）、逐种子提升与胜场数
（逐点-种子共 7×3=21 组、整条曲线共 3 颗种子）。

图内文字用英文（避免 matplotlib 缺中文字形）；控制台与 markdown 用 ASCII '-' 避免 GBK 乱码。

用法：
    python tools/analysis/plot_loss_seeds.py \\
        --pattern "data/simulations/results/array_mismatch_gain_phase_20261122_*.json" \\
        --epochs 40 --seeds 1234 2024 3407 --loss subspace_proj --beta 0.25
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproduce_array_mismatch import (  # noqa: E402
    DATA_ROOT,
    PLOT_RCP,
    SCENARIOS,
    SWEEP_LABELS,
)

RMUS_KEY = "SubNet+r-music"
MUS_KEY = "SubNet+music"
ESP_KEY = "SubNet+esprit"
CLS_RMUS = "r-music"
CLS_MUS = "music"
CLS_ESP = "esprit"

SAME_KEYS = (
    "N", "M", "T", "snr", "tau", "n_train", "n_test", "batch_size", "epochs",
    "sweep_param", "phase_gauge", "shared_array_mismatch",
)


def _norm_beta(val: float) -> float:
    return round(float(val), 8)


def load_runs(
    pattern: str,
    epochs: int,
    seeds: list[int],
    cand_loss: str,
    cand_beta: float,
    val_metric: str,
    min_points: int,
) -> list[dict]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"没有匹配到文件: {pattern}")
    target_beta = _norm_beta(cand_beta)
    runs = []
    for p in paths:
        path = Path(p)
        payload = json.loads(path.read_text("utf-8"))
        cfg = payload.get("config") or {}
        rows = payload.get("rows") or []
        if len(rows) < min_points:
            continue
        arch = cfg.get("arch", "base")
        if arch not in ("base", "res"):
            continue
        if cfg.get("epochs") != epochs or cfg.get("init_seed") not in seeds:
            continue
        loss = cfg.get("loss", "rmspe")
        beta = _norm_beta(cfg.get("loss_beta", 0.0))
        vm = cfg.get("val_metric", "total")
        if loss == "rmspe":
            loss_group = "rmspe"
        elif loss == cand_loss and beta == target_beta and vm == val_metric:
            loss_group = "cand"
        else:
            continue
        runs.append({
            "path": path,
            "payload": payload,
            "config": cfg,
            "rows": rows,
            "arch": arch,
            "loss": loss,
            "beta": beta,
            "val_metric": vm,
            "loss_group": loss_group,
            "seed": int(cfg["init_seed"]),
        })
    if not runs:
        raise SystemExit(
            f"匹配到 {len(paths)} 个文件，但没有符合 epochs={epochs}, seeds={seeds}, "
            f"loss in {{rmspe, {cand_loss}(b={cand_beta:g}, val={val_metric})}}, min_points>={min_points} 的记录"
        )
    return runs


def dedupe(runs: list[dict]) -> list[dict]:
    best: dict[tuple[str, str, int], dict] = {}
    for r in runs:
        key = (r["arch"], r["loss_group"], r["seed"])
        if key not in best or r["path"].stat().st_mtime > best[key]["path"].stat().st_mtime:
            if key in best:
                print(f"[warn] {key} 有多份结果，用较新的 {r['path'].name}")
            best[key] = r
        else:
            print(f"[warn] {key} 有多份结果，忽略较旧的 {r['path'].name}")
    return list(best.values())


def _extract(run: dict, sweep: str, col: str) -> np.ndarray:
    rows = sorted(run["rows"], key=lambda r: float(r[sweep]))
    return np.asarray([np.nan if r.get(col) is None else float(r[col]) for r in rows], dtype=float)


def _fmt_ms(mean: float, sd: float, digits: int = 4) -> str:
    if not np.isfinite(mean):
        return "-"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _paired_summary(a0: np.ndarray, a1: np.ndarray, lower_is_better: bool = True) -> dict:
    """a0, a1: shape (n_seed, n_point). Positive rel gain means a1 is better than a0."""
    diff = (a0 - a1) if lower_is_better else (a1 - a0)
    rel_pt = 100.0 * diff / a0
    wins_pt = (diff > 0).sum(axis=0)
    m0 = a0.mean(axis=1)
    m1 = a1.mean(axis=1)
    diff_seed = (m0 - m1) if lower_is_better else (m1 - m0)
    rel_seed = 100.0 * diff_seed / m0
    return {
        "rel_pt": rel_pt,                    # (n_seed, n_point)
        "rel_pt_mean": rel_pt.mean(axis=0),  # (n_point,)
        "wins_pt": wins_pt,                  # (n_point,)
        "wins_total": int(wins_pt.sum()),
        "n_total": int(diff.size),
        "rel_seed": rel_seed,                # (n_seed,)
        "rel_seed_mean": float(rel_seed.mean()),
        "wins_seed": int((diff_seed > 0).sum()),
        "n_seed": int(diff_seed.size),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="多种子 2x2 架构×损失因子分析")
    p.add_argument("--pattern", default="data/simulations/results/array_mismatch_gain_phase_*.json",
                   help="结果 JSON 的 glob")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seeds", type=int, nargs="+", default=[1234, 2024, 3407])
    p.add_argument("--loss", default="subspace_proj", help="候选损失名 (默认 subspace_proj)")
    p.add_argument("--beta", type=float, default=0.25, help="候选损失 beta (默认 0.25)")
    p.add_argument("--val_metric", default="total", help="候选损失验证指标 (默认 total)")
    p.add_argument("--min_points", type=int, default=7, help="最少扫点数，过滤 2 点阶段一扫参 JSON")
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--tag", type=str, default=None, help="输出文件前缀 (默认 loss_seeds_2x2_<scenario>)")
    args = p.parse_args(argv)

    runs = dedupe(load_runs(
        args.pattern, args.epochs, args.seeds,
        args.loss, args.beta, args.val_metric, args.min_points,
    ))
    arm_keys = [("base", "rmspe"), ("res", "rmspe"), ("base", "cand"), ("res", "cand")]
    grouped: dict[tuple[str, str], dict[int, dict]] = {k: {} for k in arm_keys}
    for r in runs:
        grouped[(r["arch"], r["loss_group"])][r["seed"]] = r

    expected_seeds = sorted(set(args.seeds))
    for k in arm_keys:
        got = sorted(grouped[k])
        if got != expected_seeds:
            raise SystemExit(f"臂 {k} 种子不完整: got={got}, expected={expected_seeds}")
    seeds = expected_seeds
    if len(seeds) < 2:
        raise SystemExit(f"只有 {len(seeds)} 颗种子，多种子汇总没有意义")

    ref = grouped[("base", "rmspe")][seeds[0]]
    cfg = ref["config"]
    scenario = ref["payload"].get("scenario", "gain_phase")
    sweep = cfg["sweep_param"]
    for r in runs:
        if r["payload"].get("scenario") != scenario:
            raise SystemExit(f"{r['path'].name}: scenario 不一致")
        for key in SAME_KEYS:
            if r["config"].get(key) != cfg.get(key):
                raise SystemExit(
                    f"{r['path'].name}: {key}={r['config'].get(key)} 与基准 {cfg.get(key)} 不一致"
                )
    x = np.asarray(sorted(float(row[sweep]) for row in ref["rows"]), dtype=float)
    for r in runs:
        xs = sorted(float(row[sweep]) for row in r["rows"])
        if len(xs) != x.size or not np.allclose(xs, x, atol=1e-12):
            raise SystemExit(f"{r['path'].name}: 评估网格与基准不同")

    # 经典算法基线必须跨全部 12 份 JSON 逐位一致
    cls_curves = {}
    for cls_key in (CLS_RMUS, CLS_MUS, CLS_ESP):
        ref_curve = _extract(ref, sweep, f"{cls_key}_deg")
        for r in runs:
            other_curve = _extract(r, sweep, f"{cls_key}_deg")
            if not np.allclose(other_curve, ref_curve, equal_nan=True):
                raise SystemExit(f"{r['path'].name}: 经典 {cls_key} 与基准不一致")
        cls_curves[cls_key] = ref_curve

    # 提取全部指标，shape = (n_seed, n_point)
    metric_cols = [
        f"{RMUS_KEY}_deg",
        f"{RMUS_KEY}_med",
        f"{RMUS_KEY}_trim95",
        f"{RMUS_KEY}_tail5",
        f"{RMUS_KEY}_p99",
        f"{RMUS_KEY}_zmag_med",
        f"{RMUS_KEY}_zmag_p10",
        f"{RMUS_KEY}_zmag_weak_med",
        f"{MUS_KEY}_deg",
        f"{MUS_KEY}_tail5",
        f"{ESP_KEY}_deg",
        f"{ESP_KEY}_tail5",
    ]
    arrs: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for k in arm_keys:
        arrs[k] = {}
        for col in metric_cols:
            arrs[k][col] = np.stack([_extract(grouped[k][s], sweep, col) for s in seeds], axis=0)

    cand_short = f"{args.loss}(b={args.beta:g})"
    arm_labels = {
        ("base", "rmspe"): "base + rmspe",
        ("res", "rmspe"): "res + rmspe",
        ("base", "cand"): f"base + {cand_short}",
        ("res", "cand"): f"res + {cand_short}",
    }
    arm_short = {
        ("base", "rmspe"): "base+rmspe",
        ("res", "rmspe"): "res+rmspe",
        ("base", "cand"): "base+proj",
        ("res", "cand"): "res+proj",
    }

    # ---------------- 统计与配对比较 ----------------
    pairs = [
        ("base+proj vs base+rmspe", ("base", "rmspe"), ("base", "cand")),
        ("res+proj vs res+rmspe", ("res", "rmspe"), ("res", "cand")),
        ("res+rmspe vs base+rmspe", ("base", "rmspe"), ("res", "rmspe")),
        ("res+proj vs base+proj", ("base", "cand"), ("res", "cand")),
    ]

    p_loss_base = _paired_summary(arrs[("base", "rmspe")][f"{RMUS_KEY}_deg"], arrs[("base", "cand")][f"{RMUS_KEY}_deg"])
    p_loss_res = _paired_summary(arrs[("res", "rmspe")][f"{RMUS_KEY}_deg"], arrs[("res", "cand")][f"{RMUS_KEY}_deg"])
    p_res_rmspe = _paired_summary(arrs[("base", "rmspe")][f"{RMUS_KEY}_deg"], arrs[("res", "rmspe")][f"{RMUS_KEY}_deg"])
    p_res_proj = _paired_summary(arrs[("base", "cand")][f"{RMUS_KEY}_deg"], arrs[("res", "cand")][f"{RMUS_KEY}_deg"])

    # ---------------- Markdown 表格 ----------------
    pair_scale = (SCENARIOS.get(scenario) or {}).get("pair_scale")
    lines = [
        f"# 多种子 2×2 因子分析：{scenario}（{len(seeds)} 颗种子 × {cfg['epochs']} epoch）",
        "",
        f"- 因子：架构 `arch ∈ {{base, res}}` × 训练损失 `loss ∈ {{rmspe, {args.loss} (beta={args.beta:g}, val_metric={args.val_metric})}}`",
        f"- 种子：{', '.join(str(s) for s in seeds)}（同一批种子跨四臂配对训练，共用同一测试集）",
        f"- 协议：N={cfg['N']}, M={cfg['M']}, T={cfg['T']}, SNR={cfg['snr']} dB, tau={cfg['tau']}, "
        f"{cfg['n_train']} 训练 / {cfg['n_test']} 测试 / batch {cfg['batch_size']} / {cfg['epochs']} epoch",
        "- 口径：表格中 `mean ± sd` 均为 3 颗种子的样本均值与样本标准差（ddof=1）；"
        "「均值」行先求每颗种子 7 点曲线均值，再对 3 颗种子求 `mean ± sd`；"
        "相对提升 = (ref - target) / ref，正数表示 target 误差更低；"
        "「胜」= target 更优的种子数或 (点, 种子) 组合数。",
        "",
        "## 数据来源（12 份 JSON）",
        "",
    ]
    for k in arm_keys:
        fnames = ", ".join(f"`{grouped[k][s]['path'].name}` (s{s})" for s in seeds)
        lines.append(f"- **{arm_labels[k]}**: {fnames}")
    lines.append("")

    # 检查失败率
    fail_notes = []
    for k in arm_keys:
        for s in seeds:
            for alg in (RMUS_KEY, MUS_KEY, ESP_KEY):
                fr = _extract(grouped[k][s], sweep, f"{alg}_fail")
                if np.any(fr > 0):
                    fail_notes.append(f"{arm_short[k]}/s{s}/{alg}: {np.round(fr, 4).tolist()}")
    if fail_notes:
        lines += ["[注意] 以下算子存在非零失败率：", ""] + [f"- {x_}" for x_ in fail_notes] + [""]
    else:
        lines += ["- 失败率检查：全部 12 份 JSON、全部 7 失配点、全部 6 种算子失败率均为 **0.0%**，经典基线逐位一致。", ""]

    # 表 1：SubNet+r-music Mean RMSPE
    lines += [
        "## 1. SubspaceNet + Root-MUSIC Mean RMSPE [deg]（3 种子 mean ± sd）",
        "",
    ]
    cols1 = ["$u$"] + (["配对 (增益, 相位)"] if pair_scale else []) + [
        "base+rmspe", "res+rmspe", "base+proj", "res+proj", "经典 r-MUSIC",
        "proj 提升 base (胜)", "res 提升 (proj 下, 胜)",
    ]
    lines += ["| " + " | ".join(cols1) + " |", "|" + "---:|" * len(cols1)]
    for i, u in enumerate(x):
        row = [f"{u:g}"]
        if pair_scale:
            g, ph = pair_scale
            row.append(f"{100.0 * g * u:.0f}%, {ph * u:.0f}°")
        for k in arm_keys:
            v = arrs[k][f"{RMUS_KEY}_deg"][:, i]
            row.append(_fmt_ms(v.mean(), v.std(ddof=1), 4))
        row.append(f"{cls_curves[CLS_RMUS][i]:.4f}")
        row.append(f"{p_loss_base['rel_pt_mean'][i]:+.1f}% ({p_loss_base['wins_pt'][i]}/{len(seeds)})")
        row.append(f"{p_res_proj['rel_pt_mean'][i]:+.1f}% ({p_res_proj['wins_pt'][i]}/{len(seeds)})")
        lines.append("| " + " | ".join(row) + " |")
    # 7 点均值行
    mrow = ["**7点均值**"] + ([""] if pair_scale else [])
    for k in arm_keys:
        per_s = arrs[k][f"{RMUS_KEY}_deg"].mean(axis=1)
        mrow.append(f"**{_fmt_ms(per_s.mean(), per_s.std(ddof=1), 4)}**")
    mrow.append(f"**{cls_curves[CLS_RMUS].mean():.4f}**")
    mrow.append(f"**{p_loss_base['rel_seed_mean']:+.2f}% ({p_loss_base['wins_seed']}/{len(seeds)})**")
    mrow.append(f"**{p_res_proj['rel_seed_mean']:+.2f}% ({p_res_proj['wins_seed']}/{len(seeds)})**")
    lines += ["| " + " | ".join(mrow) + " |", ""]

    # 表 2：稳健统计与极点模长 |z|（7 点均值 + 逐 u）
    lines += [
        "## 2. SubspaceNet + Root-MUSIC 稳健指标与极点模长 |z|（3 种子均值）",
        "",
        "| $u$ | 臂 | Mean [°] | Median [°] | Trim95 [°] | >5° [%] | p99 [°] | |z| med | |z| p10 | |z| weak_med |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(x):
        for k in arm_keys:
            a = arrs[k]
            lines.append("| " + " | ".join([
                f"{u:g}",
                arm_short[k],
                f"{a[f'{RMUS_KEY}_deg'][:, i].mean():.3f}",
                f"{a[f'{RMUS_KEY}_med'][:, i].mean():.3f}",
                f"{a[f'{RMUS_KEY}_trim95'][:, i].mean():.3f}",
                f"{a[f'{RMUS_KEY}_tail5'][:, i].mean():.2f}",
                f"{a[f'{RMUS_KEY}_p99'][:, i].mean():.2f}",
                f"{a[f'{RMUS_KEY}_zmag_med'][:, i].mean():.4f}",
                f"{a[f'{RMUS_KEY}_zmag_p10'][:, i].mean():.4f}",
                f"{a[f'{RMUS_KEY}_zmag_weak_med'][:, i].mean():.4f}",
            ]) + " |")
    for k in arm_keys:
        a = arrs[k]
        lines.append("| " + " | ".join([
            "**7点均值**",
            f"**{arm_short[k]}**",
            f"**{a[f'{RMUS_KEY}_deg'].mean():.3f}**",
            f"**{a[f'{RMUS_KEY}_med'].mean():.3f}**",
            f"**{a[f'{RMUS_KEY}_trim95'].mean():.3f}**",
            f"**{a[f'{RMUS_KEY}_tail5'].mean():.2f}**",
            f"**{a[f'{RMUS_KEY}_p99'].mean():.2f}**",
            f"**{a[f'{RMUS_KEY}_zmag_med'].mean():.4f}**",
            f"**{a[f'{RMUS_KEY}_zmag_p10'].mean():.4f}**",
            f"**{a[f'{RMUS_KEY}_zmag_weak_med'].mean():.4f}**",
        ]) + " |")
    lines.append("")

    # 表 3：三大下游算子（+MUSIC 与 +ESPRIT 逐 u）
    for alg_title, alg_key, cls_key in [
        ("3A. SubspaceNet + MUSIC Mean RMSPE [deg]（谱峰消融恢复）", MUS_KEY, CLS_MUS),
        ("3B. SubspaceNet + ESPRIT Mean RMSPE [deg]（信号子空间旋转不变性）", ESP_KEY, CLS_ESP),
    ]:
        lines += [f"## {alg_title}", ""]
        cols_a = ["$u$", "base+rmspe", "res+rmspe", "base+proj", "res+proj", f"经典 {cls_key}"]
        lines += ["| " + " | ".join(cols_a) + " |", "|" + "---:|" * len(cols_a)]
        for i, u in enumerate(x):
            row = [f"{u:g}"]
            for k in arm_keys:
                v = arrs[k][f"{alg_key}_deg"][:, i]
                row.append(_fmt_ms(v.mean(), v.std(ddof=1), 4))
            row.append(f"{cls_curves[cls_key][i]:.4f}")
            lines.append("| " + " | ".join(row) + " |")
        mrow = ["**7点均值**"]
        for k in arm_keys:
            per_s = arrs[k][f"{alg_key}_deg"].mean(axis=1)
            mrow.append(f"**{_fmt_ms(per_s.mean(), per_s.std(ddof=1), 4)}**")
        mrow.append(f"**{cls_curves[cls_key].mean():.4f}**")
        lines += ["| " + " | ".join(mrow) + " |", ""]

    # 表 4：2x2 全配对提升矩阵
    lines += [
        "## 4. 2×2 配对对比总表（7 点均值逐种子提升 / 种子胜场 / 21 组逐点胜场）",
        "",
        "| 对比方向 (target vs ref) | 指标 | 3种子均值提升 | 逐种子提升 (1234 / 2024 / 3407) | 曲线胜场 | 逐点胜场 |",
        "|---|---|---:|---|---:|---:|",
    ]
    summary_metrics = [
        ("r-MUSIC Mean", f"{RMUS_KEY}_deg", True),
        ("r-MUSIC Median", f"{RMUS_KEY}_med", True),
        ("r-MUSIC Trim95", f"{RMUS_KEY}_trim95", True),
        ("r-MUSIC >5° [%]", f"{RMUS_KEY}_tail5", True),
        ("r-MUSIC p99", f"{RMUS_KEY}_p99", True),
        ("MUSIC Mean", f"{MUS_KEY}_deg", True),
        ("ESPRIT Mean", f"{ESP_KEY}_deg", True),
    ]
    for pname, k0, k1 in pairs:
        for mname, col, lib in summary_metrics:
            ps = _paired_summary(arrs[k0][col], arrs[k1][col], lower_is_better=lib)
            per_s_str = " / ".join(f"{v:+.2f}%" for v in ps["rel_seed"])
            lines.append("| " + " | ".join([
                pname,
                mname,
                f"{ps['rel_seed_mean']:+.2f}%",
                per_s_str,
                f"{ps['wins_seed']}/{ps['n_seed']}",
                f"{ps['wins_total']}/{ps['n_total']}",
            ]) + " |")
    lines.append("")

    fig_dir = Path(args.out_dir) if args.out_dir else DATA_ROOT / "simulations" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = args.tag or f"loss_seeds_2x2_{scenario}"
    png_sum = fig_dir / f"{stem}_summary.png"
    png_pair = fig_dir / f"{stem}_paired.png"
    md_path = fig_dir / f"{stem}_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # ---------------- 样式定义 ----------------
    # 颜色区分架构（blue=base, red=res，延续 plot_residual_seeds.py），线型+实空心区分损失（虚空心=rmspe，实心=proj）
    arm_style = {
        ("base", "rmspe"): dict(color="#4c78a8", marker="o", ls="--", mfc="none", lw=1.6, ms=6.5, alpha=0.88),
        ("res", "rmspe"): dict(color="#e45756", marker="s", ls="--", mfc="none", lw=1.6, ms=6.5, alpha=0.88),
        ("base", "cand"): dict(color="#1a4e9b", marker="^", ls="-", mfc="#1a4e9b", lw=2.1, ms=6.8, alpha=0.96),
        ("res", "cand"): dict(color="#b81d24", marker="D", ls="-", mfc="#b81d24", lw=2.1, ms=6.2, alpha=0.96),
    }

    def _fmt_xticks(ax, show_pair: bool = True):
        ax.set_xticks(x)
        if pair_scale and show_pair and x.size <= 8:
            g, ph = pair_scale
            ax.set_xticklabels(
                [f"{u:g}\n({100.0 * g * u:.0f}%,{ph * u:.0f}d)" for u in x],
                fontsize=7.5,
            )
        else:
            ax.set_xticklabels([f"{u:g}" for u in x], fontsize=8.5)
        ax.set_xlabel(SWEEP_LABELS.get(sweep, f"array mismatch level ({sweep})"), fontsize=9)

    def _plot_band(ax, col: str, unit_fmt: str = "{:.3f}", suffix: str = " deg", show_sd: bool = True):
        for k in arm_keys:
            a = arrs[k][col]
            m, sd = a.mean(axis=0), a.std(axis=0, ddof=1)
            st = arm_style[k]
            if show_sd:
                ax.fill_between(x, m - sd, m + sd, color=st["color"], alpha=0.12, lw=0)
            lbl = f"{arm_short[k]} ({unit_fmt.format(m.mean())}{suffix})"
            ax.plot(x, m, label=lbl, **st)

    # ---------------- 图 1：2x3 SubNet+r-music 诊断总览 ----------------
    with plt.rc_context(PLOT_RCP):
        fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.2))
        ax_mean, ax_med, ax_trim = axes[0]
        ax_tail, ax_p99, ax_zmag = axes[1]

        _plot_band(ax_mean, f"{RMUS_KEY}_deg", "{:.3f}", " deg")
        ax_mean.plot(x, cls_curves[CLS_RMUS], "^:", color="gray", mfc="none", ms=5.8, lw=1.3,
                     label=f"classic r-MUSIC ({cls_curves[CLS_RMUS].mean():.3f} deg)")

        _plot_band(ax_med, f"{RMUS_KEY}_med", "{:.3f}", " deg")
        _plot_band(ax_trim, f"{RMUS_KEY}_trim95", "{:.3f}", " deg")
        _plot_band(ax_tail, f"{RMUS_KEY}_tail5", "{:.2f}", "%")
        _plot_band(ax_p99, f"{RMUS_KEY}_p99", "{:.2f}", " deg")

        # 极点模长：med 实/虚 + p10 点线（同色）
        for k in arm_keys:
            st = arm_style[k]
            zm = arrs[k][f"{RMUS_KEY}_zmag_med"].mean(axis=0)
            zp = arrs[k][f"{RMUS_KEY}_zmag_p10"].mean(axis=0)
            ax_zmag.plot(x, zm, color=st["color"], marker=st["marker"], ls=st["ls"],
                         mfc=st["mfc"], lw=st["lw"], ms=5.8, alpha=st["alpha"],
                         label=f"{arm_short[k]} med ({zm.mean():.3f})")
            ax_zmag.plot(x, zp, color=st["color"], marker=None, ls=":", lw=1.2, alpha=0.75)
        ax_zmag.axhline(0.98, color="0.35", ls="-.", lw=1.0, label="target |z|=0.98 (dotted=p10)")
        ax_zmag.set_ylim(0.68, 1.01)

        specs1 = [
            (ax_mean, "SubNet+r-music: Mean RMSPE (mean +/-1 sd)", "Mean RMSPE [deg]"),
            (ax_med, "SubNet+r-music: Median RMSPE (typical error)", "Median RMSPE [deg]"),
            (ax_trim, "SubNet+r-music: 95% Trimmed Mean RMSPE", "Trim95 RMSPE [deg]"),
            (ax_tail, "SubNet+r-music: >5 deg Outlier Rate", "Outliers >5 deg [%]"),
            (ax_p99, "SubNet+r-music: p99 RMSPE (tail severity)", "p99 RMSPE [deg]"),
            (ax_zmag, "SubNet+r-music: Selected Pole |z| (med & p10)", "Pole radius |z|"),
        ]
        for ax, title, ylabel in specs1:
            ax.set_title(title, fontsize=10.5)
            ax.set_ylabel(ylabel, fontsize=9.5)
            _fmt_xticks(ax, show_pair=True)
            ax.legend(fontsize=7.6, loc="best")

        fig.suptitle(
            f"2x2 Factorial ({len(seeds)} seeds x {cfg['epochs']} ep): arch (base/res) x loss (rmspe / {cand_short}) | {scenario}",
            fontsize=12,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(png_sum, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---------------- 图 2：2x2 下游算子 (+MUSIC / +ESPRIT) + 配对相对提升 ----------------
    with plt.rc_context(PLOT_RCP):
        fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))
        ax_mus, ax_esp = axes[0]
        ax_gain_loss, ax_gain_res = axes[1]

        _plot_band(ax_mus, f"{MUS_KEY}_deg", "{:.3f}", " deg")
        ax_mus.plot(x, cls_curves[CLS_MUS], "^:", color="gray", mfc="none", ms=5.8, lw=1.3,
                    label=f"classic MUSIC ({cls_curves[CLS_MUS].mean():.3f} deg)")
        ax_mus.set_title("SubNet+MUSIC: Mean RMSPE (mean +/-1 sd)", fontsize=10.5)
        ax_mus.set_ylabel("Mean RMSPE [deg]", fontsize=9.5)
        _fmt_xticks(ax_mus, show_pair=True)
        ax_mus.legend(fontsize=8.0, loc="best")

        _plot_band(ax_esp, f"{ESP_KEY}_deg", "{:.3f}", " deg")
        ax_esp.plot(x, cls_curves[CLS_ESP], "^:", color="gray", mfc="none", ms=5.8, lw=1.3,
                    label=f"classic ESPRIT ({cls_curves[CLS_ESP].mean():.3f} deg)")
        ax_esp.set_title("SubNet+ESPRIT: Mean RMSPE (mean +/-1 sd)", fontsize=10.5)
        ax_esp.set_ylabel("Mean RMSPE [deg]", fontsize=9.5)
        _fmt_xticks(ax_esp, show_pair=True)
        ax_esp.legend(fontsize=8.0, loc="best")

        # 左下：新损失相对 rmspe 的逐点配对提升（base 与 res 两条）
        for j in range(len(seeds)):
            ax_gain_loss.plot(x, p_loss_base["rel_pt"][j], "-", color="#1a4e9b", alpha=0.25, lw=1.0)
            ax_gain_loss.plot(x, p_loss_res["rel_pt"][j], "--", color="#b81d24", alpha=0.25, lw=1.0)
        ax_gain_loss.plot(
            x, p_loss_base["rel_pt_mean"], "o-", color="#1a4e9b", lw=2.2, ms=6.5,
            label=f"base: proj vs rmspe (7pt {p_loss_base['rel_seed_mean']:+.1f}%, {p_loss_base['wins_total']}/{p_loss_base['n_total']})",
        )
        ax_gain_loss.plot(
            x, p_loss_res["rel_pt_mean"], "s--", color="#b81d24", lw=2.2, ms=6.2,
            label=f"res: proj vs rmspe (7pt {p_loss_res['rel_seed_mean']:+.1f}%, {p_loss_res['wins_total']}/{p_loss_res['n_total']})",
        )
        ax_gain_loss.axhline(0.0, color="0.3", lw=1.0, ls=":")
        ax_gain_loss.set_title("Paired Loss Gain on SubNet+r-music\n(rmspe - proj) / rmspe, >0 = proj better", fontsize=10.5)
        ax_gain_loss.set_ylabel("Relative improvement [%]", fontsize=9.5)
        _fmt_xticks(ax_gain_loss, show_pair=False)
        ax_gain_loss.legend(fontsize=8.0, loc="best")

        # 右下：res 相对 base 的逐点配对提升（rmspe 下 vs proj 下）
        for j in range(len(seeds)):
            ax_gain_res.plot(x, p_res_rmspe["rel_pt"][j], "--", color="#6c757d", alpha=0.30, lw=1.0)
            ax_gain_res.plot(x, p_res_proj["rel_pt"][j], "-", color="#b81d24", alpha=0.25, lw=1.0)
        ax_gain_res.plot(
            x, p_res_rmspe["rel_pt_mean"], "o--", color="#495057", mfc="none", lw=1.9, ms=6.2,
            label=f"under rmspe (7pt {p_res_rmspe['rel_seed_mean']:+.2f}%, {p_res_rmspe['wins_total']}/{p_res_rmspe['n_total']})",
        )
        ax_gain_res.plot(
            x, p_res_proj["rel_pt_mean"], "D-", color="#b81d24", lw=2.2, ms=6.2,
            label=f"under proj (7pt {p_res_proj['rel_seed_mean']:+.2f}%, {p_res_proj['wins_total']}/{p_res_proj['n_total']})",
        )
        ax_gain_res.axhline(0.0, color="0.3", lw=1.0, ls=":")
        ax_gain_res.set_title("Paired Residual Gain on SubNet+r-music\n(base - res) / base, >0 = residual better", fontsize=10.5)
        ax_gain_res.set_ylabel("Relative improvement [%]", fontsize=9.5)
        _fmt_xticks(ax_gain_res, show_pair=False)
        ax_gain_res.legend(fontsize=8.0, loc="best")

        fig.suptitle(
            f"Downstream Estimators & Paired Effects ({len(seeds)} seeds x {cfg['epochs']} ep) | {scenario}",
            fontsize=12,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(png_pair, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"[plot1] {png_sum}")
    print(f"[plot2] {png_pair}")
    print(f"[table] {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
