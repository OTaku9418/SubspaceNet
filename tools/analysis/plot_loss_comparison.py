"""训练损失臂多路对比图与 markdown 表（RMSPE 基线 vs 子空间正交约束损失）。

读同一场景、同一架构、同一种子、同一协议下的一份基线 JSON（如 ``--loss rmspe``）
与一份或多份候选损失 JSON（``--loss subspace_orth`` / ``subspace_proj``、不同
``--beta`` 或 ``--val_metric``），画 2x3 诊断总览图并生成中文对比表。

相比只画均值的 ``plot_residual_comparison.py``，本脚本直击子空间约束损失的核心验证靶点：
  1. SubNet+r-music Mean RMSPE [deg]（含经典 Root-MUSIC 参考）
  2. SubNet+r-music Median RMSPE [deg]
  3. SubNet+r-music >5 deg 离群死样本占比 [%]
  4. SubNet+r-music p99 RMSPE [deg]
  5. SubNet+r-music 被选极点模长 |z|（中位实线 + p10 虚线，附 0.98 参考线）
  6. SubNet+music Mean RMSPE [deg]（观测极点回单位圆后的 MUSIC 谱峰消融恢复）

兼容缺少 ``config.loss`` 或稳健/极点字段的历史 JSON（缺失项标 N/A 或跳过对应曲线）。
图内文字用英文（避免 matplotlib 缺中文字形），表格与控制台用 ASCII '-' 避免 GBK 乱码。

用法：
    python tools/analysis/plot_loss_comparison.py \\
        --baseline data/simulations/results/array_mismatch_gain_phase_base_rmspe.json \\
        --arms data/simulations/results/array_mismatch_gain_phase_orth_b0p1.json \\
               data/simulations/results/array_mismatch_gain_phase_orth_b0p5.json
"""
from __future__ import annotations

import argparse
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

PALETTE = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange", "tab:brown", "tab:pink"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-."]


def _load_json(path: Path) -> dict:
    p = Path(path)
    payload = json.loads(p.read_text("utf-8"))
    rows = payload.get("rows") or []
    if not rows:
        raise SystemExit(f"{p}: 没有 results 行")
    cfg = payload.get("config") or {}
    return {
        "path": p,
        "payload": payload,
        "config": cfg,
        "rows": rows,
        "loss": cfg.get("loss", "rmspe"),
        "beta": float(cfg.get("loss_beta", 0.0)),
        "val_metric": cfg.get("val_metric", "total"),
        "arch": cfg.get("arch", "base"),
        "epochs": cfg.get("epochs"),
        "scheduler": cfg.get("scheduler", "step"),
        "sched_step": int(cfg.get("sched_step", 80)),
        "sched_gamma": float(cfg.get("sched_gamma", 0.2)),
        "min_lr": float(cfg.get("min_lr", 1e-5)),
        "hold_epochs": int(cfg.get("hold_epochs", 0)),
    }


def _sched_short(arm: dict) -> str:
    sched = arm.get("scheduler", "step")
    if sched == "cosine":
        hold = int(arm.get("hold_epochs", 0))
        if hold > 0:
            return f"cos(h{hold},{arm['min_lr']:g})"
        return f"cos({arm['min_lr']:g})"
    if arm["sched_step"] == 80 and abs(arm["sched_gamma"] - 0.2) < 1e-12:
        return "const"
    return f"step({arm['sched_step']}x{arm['sched_gamma']:g})"


def _make_label(
    arm: dict,
    is_base: bool,
    mixed_arch: bool,
    mixed_epochs: bool,
    mixed_sched: bool = False,
) -> str:
    loss = arm["loss"]
    if loss == "rmspe":
        name = "rmspe (base)" if is_base else "rmspe"
    else:
        name = f"{loss} (b={arm['beta']:g})"
        if arm["val_metric"] != "total":
            name += f" [val={arm['val_metric']}]"
    extras = []
    if mixed_arch:
        extras.append(f"arch={arm['arch']}")
    if mixed_epochs and arm["epochs"] is not None:
        extras.append(f"ep={arm['epochs']}")
    if mixed_sched:
        extras.append(_sched_short(arm))
    if extras:
        name += " (" + ", ".join(extras) + ")"
    return name


def _dedupe_labels(arms: list[dict]) -> None:
    seen: dict[str, int] = {}
    for arm in arms:
        lbl = arm["label"]
        seen[lbl] = seen.get(lbl, 0) + 1
    counts: dict[str, int] = {}
    for arm in arms:
        lbl = arm["label"]
        if seen[lbl] > 1:
            counts[lbl] = counts.get(lbl, 0) + 1
            arm["label"] = f"{lbl} #{counts[lbl]}"


def _extract_curve(arm: dict, sweep: str, key: str, order: np.ndarray) -> np.ndarray:
    rows_sorted = sorted(arm["rows"], key=lambda r: float(r[sweep]))
    vals = []
    for idx in range(len(order)):
        v = rows_sorted[idx].get(key)
        vals.append(np.nan if v is None else float(v))
    return np.asarray(vals, dtype=float)


def _fmt(val: float, digits: int = 4, suffix: str = "") -> str:
    if not np.isfinite(val):
        return "-"
    return f"{val:.{digits}f}{suffix}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="训练损失多臂对比图与 markdown 表")
    p.add_argument("--baseline", required=True, help="基线结果 JSON (通常为 --loss rmspe)")
    p.add_argument("--arms", nargs="+", required=True, help="一个或多个待对比的候选损失 JSON")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="产物目录 (默认 <DATA_ROOT>/simulations/figures)")
    p.add_argument("--tag", type=str, default=None,
                   help="输出文件主干名 (默认 loss_ab_<scenario>_summary)")
    p.add_argument("--allow_mixed_epochs", action="store_true",
                   help="允许对比不同 epochs 的 JSON (默认严格拦截)")
    p.add_argument("--allow_mixed_arch", action="store_true",
                   help="允许对比不同 arch 的 JSON (默认严格拦截)")
    args = p.parse_args(argv)

    base = _load_json(args.baseline)
    cands = [_load_json(a) for a in args.arms]
    all_arms = [base] + cands

    cfg0 = base["config"]
    scenario = base["payload"].get("scenario", "gain_phase")
    sweep = cfg0.get("sweep_param")
    if not sweep:
        raise SystemExit(f"{base['path']}: config.sweep_param 缺失")

    check_keys = ["N", "M", "T", "snr", "tau", "n_train", "n_test", "batch_size", "init_seed", "sweep_param"]
    if not args.allow_mixed_epochs:
        check_keys.append("epochs")
    if not args.allow_mixed_arch:
        check_keys.append("arch")

    x0 = np.asarray(sorted(float(r[sweep]) for r in base["rows"]), dtype=float)
    for arm in cands:
        if arm["payload"].get("scenario") != scenario:
            raise SystemExit(f"{arm['path']}: scenario 不一致 ({arm['payload'].get('scenario')} vs {scenario})")
        for key in check_keys:
            if arm["config"].get(key) != cfg0.get(key):
                raise SystemExit(
                    f"{arm['path'].name}: {key}={arm['config'].get(key)} 与基线 {cfg0.get(key)} 不一致"
                )
        xs = np.asarray(sorted(float(r[sweep]) for r in arm["rows"]), dtype=float)
        if xs.size != x0.size or not np.allclose(xs, x0, atol=1e-12):
            raise SystemExit(f"{arm['path'].name}: 评估网格与基线不同 ({xs.tolist()} vs {x0.tolist()})")

    mixed_arch = len({a["arch"] for a in all_arms}) > 1
    mixed_epochs = len({a["epochs"] for a in all_arms}) > 1
    mixed_sched = len({_sched_short(a) for a in all_arms}) > 1
    for i, arm in enumerate(all_arms):
        arm["label"] = _make_label(
            arm,
            is_base=(i == 0),
            mixed_arch=mixed_arch,
            mixed_epochs=mixed_epochs,
            mixed_sched=mixed_sched,
        )
    _dedupe_labels(all_arms)

    order = np.arange(x0.size)
    cls_rmus = _extract_curve(base, sweep, f"{CLS_RMUS}_deg", order)
    cls_mus = _extract_curve(base, sweep, f"{CLS_MUS}_deg", order)
    for arm in cands:
        other_cls = _extract_curve(arm, sweep, f"{CLS_RMUS}_deg", order)
        if not np.allclose(cls_rmus, other_cls, equal_nan=True):
            print(f"[warn] {arm['path'].name} 的经典 Root-MUSIC 基线与基准不同 (可能不是同一测试集)")

    # 抽取各臂核心指标曲线
    metrics = {}
    for arm in all_arms:
        lbl = arm["label"]
        metrics[lbl] = {
            "rmus_deg": _extract_curve(arm, sweep, f"{RMUS_KEY}_deg", order),
            "rmus_med": _extract_curve(arm, sweep, f"{RMUS_KEY}_med", order),
            "rmus_trim95": _extract_curve(arm, sweep, f"{RMUS_KEY}_trim95", order),
            "rmus_tail5": _extract_curve(arm, sweep, f"{RMUS_KEY}_tail5", order),
            "rmus_p99": _extract_curve(arm, sweep, f"{RMUS_KEY}_p99", order),
            "rmus_zmed": _extract_curve(arm, sweep, f"{RMUS_KEY}_zmag_med", order),
            "rmus_zp10": _extract_curve(arm, sweep, f"{RMUS_KEY}_zmag_p10", order),
            "rmus_zweak": _extract_curve(arm, sweep, f"{RMUS_KEY}_zmag_weak_med", order),
            "mus_deg": _extract_curve(arm, sweep, f"{MUS_KEY}_deg", order),
            "mus_tail5": _extract_curve(arm, sweep, f"{MUS_KEY}_tail5", order),
            "esp_deg": _extract_curve(arm, sweep, f"{ESP_KEY}_deg", order),
        }

    # ---------------- Markdown 表格 ----------------
    pair_scale = (SCENARIOS.get(scenario) or {}).get("pair_scale")
    base_lbl = base["label"]
    base_rmus = metrics[base_lbl]["rmus_deg"]

    ep_desc = "/".join(str(e) for e in sorted({a["epochs"] for a in all_arms if a["epochs"] is not None}))
    lines = [
        f"# 训练损失对比：{scenario}（{cfg0.get('arch', 'base')}, seed={cfg0.get('init_seed')}, "
        f"{cfg0.get('n_train')} 训练 / {cfg0.get('n_test')} 测试 / {ep_desc} epoch）",
        "",
        "对比臂文件：",
        "",
    ]
    for arm in all_arms:
        lines.append(
            f"- **{arm['label']}**: `{arm['path'].name}` "
            f"(loss={arm['loss']}, beta={arm['beta']:g}, val_metric={arm['val_metric']}, "
            f"arch={arm['arch']}, ep={arm['epochs']}, sched={_sched_short(arm)})"
        )
    lines += [
        "",
        "说明：提升 = (baseline - arm) / baseline，正数表示相对基线更好；"
        "`>5°` 为单样本误差 >5° 的离群占比（%）；`|z|` 为被选 M 个圆内根的模长。",
        "",
        "## 1. SubspaceNet + Root-MUSIC 均值 RMSPE [deg]",
        "",
    ]

    cols = ["$u$"] + (["配对 (增益, 相位)"] if pair_scale else [])
    cols.append(base_lbl)
    for arm in cands:
        cols.append(f"{arm['label']} (提升)")
    cols.append("经典 Root-MUSIC")
    lines += ["| " + " | ".join(cols) + " |", "|" + "---:|" * len(cols)]

    for i, u in enumerate(x0):
        row = [f"{u:g}"]
        if pair_scale:
            g, ph = pair_scale
            row.append(f"{100.0 * g * u:.0f}%, {ph * u:.0f}°")
        bval = base_rmus[i]
        row.append(_fmt(bval, 4))
        for arm in cands:
            aval = metrics[arm["label"]]["rmus_deg"][i]
            imp = 100.0 * (bval - aval) / bval if np.isfinite(bval) and bval > 0 and np.isfinite(aval) else np.nan
            imp_s = f"{imp:+.1f}%" if np.isfinite(imp) else "-"
            row.append(f"{_fmt(aval, 4)} ({imp_s})")
        row.append(_fmt(cls_rmus[i], 4))
        lines.append("| " + " | ".join(row) + " |")

    bmean = float(np.nanmean(base_rmus))
    mean_row = ["**均值**"] + ([""] if pair_scale else []) + [f"**{_fmt(bmean, 4)}**"]
    for arm in cands:
        amean = float(np.nanmean(metrics[arm["label"]]["rmus_deg"]))
        imp = 100.0 * (bmean - amean) / bmean if np.isfinite(bmean) and bmean > 0 and np.isfinite(amean) else np.nan
        imp_s = f"{imp:+.1f}%" if np.isfinite(imp) else "-"
        mean_row.append(f"**{_fmt(amean, 4)} ({imp_s})**")
    mean_row.append(f"**{_fmt(float(np.nanmean(cls_rmus)), 4)}**")
    lines += ["| " + " | ".join(mean_row) + " |", ""]

    # 表 2：稳健统计与极点模长（逐 u × 臂）
    lines += [
        "## 2. SubspaceNet + Root-MUSIC 稳健指标与极点模长 |z|",
        "",
        "| $u$ | 臂 | Mean [°] | Median [°] | Trim95 [°] | >5° [%] | p99 [°] | |z| med | |z| p10 | |z| weak_med |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(x0):
        for arm in all_arms:
            m = metrics[arm["label"]]
            lines.append(
                "| "
                + " | ".join([
                    f"{u:g}",
                    arm["label"],
                    _fmt(m["rmus_deg"][i], 3),
                    _fmt(m["rmus_med"][i], 3),
                    _fmt(m["rmus_trim95"][i], 3),
                    _fmt(m["rmus_tail5"][i], 2),
                    _fmt(m["rmus_p99"][i], 2),
                    _fmt(m["rmus_zmed"][i], 4),
                    _fmt(m["rmus_zp10"][i], 4),
                    _fmt(m["rmus_zweak"][i], 4),
                ])
                + " |"
            )
    lines.append("")

    # 表 3：三大下游算子全网格均值汇总
    lines += [
        "## 3. 下游算子全网格均值汇总（Root-MUSIC / MUSIC / ESPRIT）",
        "",
        "| 臂 | +Root-MUSIC Mean [°] | +Root-MUSIC >5° [%] | +Root-MUSIC |z| p10 | +MUSIC Mean [°] | +MUSIC >5° [%] | +ESPRIT Mean [°] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in all_arms:
        m = metrics[arm["label"]]
        lines.append(
            "| "
            + " | ".join([
                arm["label"],
                _fmt(float(np.nanmean(m["rmus_deg"])), 4),
                _fmt(float(np.nanmean(m["rmus_tail5"])), 2),
                _fmt(float(np.nanmean(m["rmus_zp10"])), 4),
                _fmt(float(np.nanmean(m["mus_deg"])), 4),
                _fmt(float(np.nanmean(m["mus_tail5"])), 2),
                _fmt(float(np.nanmean(m["esp_deg"])), 4),
            ])
            + " |"
        )
    lines.append("")

    # ---------------- 2x3 诊断总览图 ----------------
    fig_dir = Path(args.out_dir) if args.out_dir else DATA_ROOT / "simulations" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = args.tag or f"loss_ab_{scenario}_summary"
    png, md = fig_dir / f"{stem}.png", fig_dir / f"{stem}.md"
    md.write_text("\n".join(lines), encoding="utf-8")

    def _format_xticks(ax):
        ax.set_xticks(x0)
        if pair_scale and x0.size <= 8:
            g, ph = pair_scale
            ax.set_xticklabels(
                [f"{u:g}\n({100.0 * g * u:.0f}%,{ph * u:.0f}d)" for u in x0],
                fontsize=7.5,
            )
        ax.set_xlabel(SWEEP_LABELS.get(sweep, f"array mismatch level ({sweep})"), fontsize=9)

    with plt.rc_context(PLOT_RCP):
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
        ax_mean, ax_med, ax_tail = axes[0]
        ax_p99, ax_zmag, ax_mus = axes[1]

        for idx, arm in enumerate(all_arms):
            lbl = arm["label"]
            m = metrics[lbl]
            col = PALETTE[idx % len(PALETTE)]
            mk = MARKERS[idx % len(MARKERS)]
            ls = LINESTYLES[idx % len(LINESTYLES)]
            mfc = "none" if idx == 0 else col

            ax_mean.plot(x0, m["rmus_deg"], color=col, marker=mk, ls=ls, mfc=mfc, ms=7, lw=1.8,
                         label=f"{lbl} ({np.nanmean(m['rmus_deg']):.3f} deg)")
            if np.any(np.isfinite(m["rmus_med"])):
                ax_med.plot(x0, m["rmus_med"], color=col, marker=mk, ls=ls, mfc=mfc, ms=6.5, lw=1.8,
                            label=f"{lbl} ({np.nanmean(m['rmus_med']):.3f} deg)")
            if np.any(np.isfinite(m["rmus_tail5"])):
                ax_tail.plot(x0, m["rmus_tail5"], color=col, marker=mk, ls=ls, mfc=mfc, ms=6.5, lw=1.8,
                             label=f"{lbl} ({np.nanmean(m['rmus_tail5']):.2f}%)")
            if np.any(np.isfinite(m["rmus_p99"])):
                ax_p99.plot(x0, m["rmus_p99"], color=col, marker=mk, ls=ls, mfc=mfc, ms=6.5, lw=1.8,
                            label=f"{lbl} (max {np.nanmax(m['rmus_p99']):.1f} deg)")
            if np.any(np.isfinite(m["rmus_zmed"])):
                ax_zmag.plot(x0, m["rmus_zmed"], color=col, marker=mk, ls="-", mfc=mfc, ms=6, lw=1.8,
                             label=f"{lbl} med")
            if np.any(np.isfinite(m["rmus_zp10"])):
                ax_zmag.plot(x0, m["rmus_zp10"], color=col, marker=mk, ls="--", mfc="none", ms=5, lw=1.2,
                             alpha=0.85, label=f"{lbl} p10")
            if np.any(np.isfinite(m["mus_deg"])):
                ax_mus.plot(x0, m["mus_deg"], color=col, marker=mk, ls=ls, mfc=mfc, ms=6.5, lw=1.8,
                            label=f"{lbl} ({np.nanmean(m['mus_deg']):.3f} deg)")

        if np.any(np.isfinite(cls_rmus)):
            ax_mean.plot(x0, cls_rmus, "^:", color="gray", mfc="none", ms=6, lw=1.3,
                         label=f"classic r-MUSIC ({np.nanmean(cls_rmus):.3f} deg)")
        if np.any(np.isfinite(cls_mus)):
            ax_mus.plot(x0, cls_mus, "^:", color="gray", mfc="none", ms=6, lw=1.3,
                        label=f"classic MUSIC ({np.nanmean(cls_mus):.3f} deg)")

        ax_zmag.axhline(0.98, color="0.35", ls=":", lw=1.1, label="target |z|=0.98")
        ax_zmag.set_ylim(0.5, 1.02)

        specs = [
            (ax_mean, "SubNet+r-music: Mean RMSPE", "Mean RMSPE [deg]"),
            (ax_med, "SubNet+r-music: Median RMSPE", "Median RMSPE [deg]"),
            (ax_tail, "SubNet+r-music: >5 deg Outlier Rate", "Outliers >5 deg [%]"),
            (ax_p99, "SubNet+r-music: p99 RMSPE", "p99 RMSPE [deg]"),
            (ax_zmag, "SubNet+r-music: Selected Pole |z| (med / p10)", "Pole radius |z|"),
            (ax_mus, "SubNet+MUSIC: Mean RMSPE (Peak Merging)", "Mean RMSPE [deg]"),
        ]
        for ax, title, ylabel in specs:
            ax.set_title(title, fontsize=10.5)
            ax.set_ylabel(ylabel, fontsize=9.5)
            _format_xticks(ax)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=7.5, loc="best")
            else:
                ax.text(0.5, 0.5, "N/A (legacy JSON)", transform=ax.transAxes,
                        ha="center", va="center", color="gray", fontsize=10)

        fig.suptitle(
            f"Loss comparison under {scenario} mismatch | arch={cfg0.get('arch', 'base')} | "
            f"seed={cfg0.get('init_seed')} | {cfg0.get('n_train')} train / {ep_desc} ep",
            fontsize=12,
        )
        fig.savefig(png, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print("\n".join(lines))
    print(f"[plot] {png}")
    print(f"[table] {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
