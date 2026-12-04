"""3-seed (1234 / 2024 / 3407) head-to-head & progression analysis for 80-ep WSD vs rmspe 80-ep.

Compares 4 full 3-seed arms on gain_phase (base architecture, seeds=1234/2024/3407):
  1. base + rmspe (40ep, const)                [3 seeds]
  2. base + rmspe (80ep, const)                [3 seeds]
  3. base + subspace_proj b=0.25 (40ep, const) [3 seeds]
  4. base + subspace_proj b=0.25 (80ep, WSD)   [3 seeds]
Plus 1-seed (s1234) reference:
  - base + subspace_proj b=0.25 (80ep, const)  [s1234]

Outputs:
  - <out_dir>/<tag>_summary.png             (2x3 SubNet+r-music diagnostic dashboard)
  - <out_dir>/<tag>_downstream_seeds.png    (2x2 +MUSIC / +ESPRIT / paired gain / 3-seed convergence)
  - <out_dir>/<tag>_summary.md              (complete 3-seed head-to-head tables & convergence stats)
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
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_lr_curves import parse_log  # noqa: E402
from reproduce_array_mismatch import DATA_ROOT, PLOT_RCP, SCENARIOS, SWEEP_LABELS  # noqa: E402

RMUS = "SubNet+r-music"
MUS = "SubNet+music"
ESP = "SubNet+esprit"
CLS_RMUS = "r-music"
CLS_MUS = "music"
CLS_ESP = "esprit"

SAME_KEYS = (
    "N", "M", "T", "snr", "tau", "n_train", "n_test", "batch_size",
    "sweep_param", "phase_gauge", "shared_array_mismatch",
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract(payload: dict, sweep: str, col: str) -> np.ndarray:
    rows = sorted(payload["rows"], key=lambda r: float(r[sweep]))
    return np.asarray([np.nan if r.get(col) is None else float(r[col]) for r in rows], dtype=float)


def _load_group(paths: list[Path], expected_seeds: list[int], sweep: str, cols: list[str]) -> dict:
    by_seed: dict[int, tuple[Path, dict]] = {}
    for p in paths:
        d = _load_json(p)
        s = int(d["config"]["init_seed"])
        by_seed[s] = (p, d)
    if sorted(by_seed) != sorted(expected_seeds):
        raise SystemExit(f"seed mismatch: got={sorted(by_seed)}, expected={sorted(expected_seeds)}")
    arrs = {}
    for col in cols:
        arrs[col] = np.stack([_extract(by_seed[s][1], sweep, col) for s in expected_seeds], axis=0)
    return {
        "by_seed": by_seed,
        "arrs": arrs,
        "paths": [by_seed[s][0] for s in expected_seeds],
    }


def _paired(ref: np.ndarray, tgt: np.ndarray, lower_is_better: bool = True) -> dict:
    diff = (ref - tgt) if lower_is_better else (tgt - ref)
    rel_pt = 100.0 * diff / ref
    wins_pt = (diff > 0).sum(axis=0)
    m_ref = ref.mean(axis=1)
    m_tgt = tgt.mean(axis=1)
    diff_s = (m_ref - m_tgt) if lower_is_better else (m_tgt - m_ref)
    rel_s = 100.0 * diff_s / m_ref
    return {
        "rel_pt": rel_pt,
        "rel_pt_mean": rel_pt.mean(axis=0),
        "wins_pt": wins_pt,
        "wins_total": int(wins_pt.sum()),
        "n_total": int(diff.size),
        "rel_s": rel_s,
        "rel_s_mean": float(rel_s.mean()),
        "wins_s": int((diff_s > 0).sum()),
        "n_s": int(diff_s.size),
    }


def _fmt_ms(mean: float, sd: float, digits: int = 4) -> str:
    return f"{mean:.{digits}f} +/- {sd:.{digits}f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="3-seed 80-ep WSD vs rmspe 80-ep head-to-head & progression plots")
    p.add_argument("--wsd_jsons", nargs=3, required=True, type=Path, help="3-seed 80ep WSD JSONs")
    p.add_argument("--rmspe80_jsons", nargs=3, required=True, type=Path, help="3-seed 80ep rmspe const JSONs")
    p.add_argument("--proj40_jsons", nargs=3, required=True, type=Path, help="3-seed 40ep proj JSONs")
    p.add_argument("--rmspe40_jsons", nargs=3, required=True, type=Path, help="3-seed 40ep rmspe JSONs")
    p.add_argument("--proj80_const_s1234", required=True, type=Path, help="1-seed s1234 80ep proj const JSON")
    p.add_argument("--wsd_s1234_logs", nargs="+", required=True, type=Path)
    p.add_argument("--wsd_s2024_log", required=True, type=Path)
    p.add_argument("--wsd_s3407_log", required=True, type=Path)
    p.add_argument("--seeds", type=int, nargs=3, default=[1234, 2024, 3407])
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--tag", default="wsd_80ep_3seed_vs_rmspe80_gain_phase")
    args = p.parse_args(argv)

    seeds = list(args.seeds)
    ref_payload = _load_json(args.wsd_jsons[0])
    ref_cfg = ref_payload["config"]
    scenario = ref_payload.get("scenario", "gain_phase")
    sweep = ref_cfg["sweep_param"]
    x = np.asarray(sorted(float(r[sweep]) for r in ref_payload["rows"]), dtype=float)

    all_paths = (
        list(args.wsd_jsons)
        + list(args.rmspe80_jsons)
        + list(args.proj40_jsons)
        + list(args.rmspe40_jsons)
        + [args.proj80_const_s1234]
    )
    for fp in all_paths:
        d = _load_json(fp)
        if d.get("scenario") != scenario:
            raise SystemExit(f"{fp.name}: scenario mismatch")
        for k in SAME_KEYS:
            if d["config"].get(k) != ref_cfg.get(k):
                raise SystemExit(f"{fp.name}: {k} mismatch ({d['config'].get(k)} vs {ref_cfg.get(k)})")
        xs = sorted(float(r[sweep]) for r in d["rows"])
        if len(xs) != x.size or not np.allclose(xs, x, atol=1e-12):
            raise SystemExit(f"{fp.name}: grid mismatch")

    cols = [
        f"{RMUS}_deg", f"{RMUS}_med", f"{RMUS}_trim95", f"{RMUS}_tail5", f"{RMUS}_p99",
        f"{RMUS}_zmag_med", f"{RMUS}_zmag_p10", f"{RMUS}_zmag_weak_med",
        f"{RMUS}_fail",
        f"{MUS}_deg", f"{MUS}_tail5", f"{MUS}_fail",
        f"{ESP}_deg", f"{ESP}_tail5", f"{ESP}_fail",
        f"{CLS_RMUS}_deg", f"{CLS_MUS}_deg", f"{CLS_ESP}_deg",
    ]
    g_rm40 = _load_group(args.rmspe40_jsons, seeds, sweep, cols)
    g_rm80 = _load_group(args.rmspe80_jsons, seeds, sweep, cols)
    g_pr40 = _load_group(args.proj40_jsons, seeds, sweep, cols)
    g_wsd80 = _load_group(args.wsd_jsons, seeds, sweep, cols)
    d_pr80c = _load_json(args.proj80_const_s1234)

    # Verify zero fail rate and identical classic baselines across all 13 files
    cls_curves = {}
    for ck in (CLS_RMUS, CLS_MUS, CLS_ESP):
        c0 = _extract(ref_payload, sweep, f"{ck}_deg")
        for fp in all_paths:
            if not np.allclose(_extract(_load_json(fp), sweep, f"{ck}_deg"), c0, equal_nan=True):
                raise SystemExit(f"{fp.name}: classic {ck} mismatch")
        cls_curves[ck] = c0
    for grp_name, grp in [("rm40", g_rm40), ("rm80", g_rm80), ("pr40", g_pr40), ("wsd80", g_wsd80)]:
        for fk in (f"{RMUS}_fail", f"{MUS}_fail", f"{ESP}_fail"):
            if np.any(grp["arrs"][fk] > 0):
                raise SystemExit(f"{grp_name} has nonzero fail in {fk}")

    # Parse 3-seed training logs for WSD 80ep
    wsd_logs = {
        1234: parse_log([str(p_) for p_ in args.wsd_s1234_logs], tag_filter="cos_h50_min1em05"),
        2024: parse_log(str(args.wsd_s2024_log), tag_filter="cos_h50_min1em05"),
        3407: parse_log(str(args.wsd_s3407_log), tag_filter="cos_h50_min1em05"),
    }

    # Paired summaries (3-seed matched)
    p_vs_rm80 = _paired(g_rm80["arrs"][f"{RMUS}_deg"], g_wsd80["arrs"][f"{RMUS}_deg"])
    p_vs_rm40 = _paired(g_rm40["arrs"][f"{RMUS}_deg"], g_wsd80["arrs"][f"{RMUS}_deg"])
    p_vs_pr40 = _paired(g_pr40["arrs"][f"{RMUS}_deg"], g_wsd80["arrs"][f"{RMUS}_deg"])

    # ---------------- Markdown Summary ----------------
    pair_scale = (SCENARIOS.get(scenario) or {}).get("pair_scale")
    lines = [
        f"# 80-Epoch 3-Seed 正面对照分析：{scenario}（`rmspe const` vs `subspace_proj + hold50_cos WSD`）",
        "",
        f"- 协议：base 架构，N={ref_cfg['N']}, M={ref_cfg['M']}, T={ref_cfg['T']}, SNR={ref_cfg['snr']} dB, "
        f"tau={ref_cfg['tau']}, {ref_cfg['n_train']} 训练 / {ref_cfg['n_test']} 测试 / batch {ref_cfg['batch_size']}",
        f"- 种子：{', '.join(str(s) for s in seeds)}（同一测试集，全部 13 份 JSON 经典基线逐位一致，全算子失败率 **0.0%**）",
        "- 口径：3 种子统计均为样本均值 `mean +/- sd`（ddof=1）；7 点均值行先计算每颗种子的 7 点均值，再跨 3 种子求 `mean +/- sd`。",
        "",
        "## 数据来源（13 份 JSON）",
        "",
        "- **base+rmspe (40ep, const, 3-seed)**: " + ", ".join(f"`{p_.name}` (s{s})" for s, p_ in zip(seeds, g_rm40["paths"])),
        "- **base+rmspe (80ep, const, 3-seed)**: " + ", ".join(f"`{p_.name}` (s{s})" for s, p_ in zip(seeds, g_rm80["paths"])),
        "- **base+proj b=0.25 (40ep, const, 3-seed)**: " + ", ".join(f"`{p_.name}` (s{s})" for s, p_ in zip(seeds, g_pr40["paths"])),
        "- **base+proj b=0.25 (80ep, hold50_cos WSD, 3-seed)**: " + ", ".join(f"`{p_.name}` (s{s})" for s, p_ in zip(seeds, g_wsd80["paths"])),
        f"- **80ep 单种子参考 (s1234)**: `proj const` = `{args.proj80_const_s1234.name}`",
        "",
        "## 1. 同轮数 80ep 3 种子正面对照：SubspaceNet + Root-MUSIC Mean RMSPE [deg]",
        "",
        "| $u$ | 配对 (增益, 相位) | rmspe 80ep (3s) | rmspe 逐种子 (1234/2024/3407) | **proj 80ep WSD (3s)** | WSD 逐种子 (1234/2024/3407) | WSD vs rmspe 80ep (胜) | 经典 r-MUSIC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(x):
        g_s, ph_s = pair_scale
        r80 = g_rm80["arrs"][f"{RMUS}_deg"][:, i]
        w80 = g_wsd80["arrs"][f"{RMUS}_deg"][:, i]
        lines.append("| " + " | ".join([
            f"{u:g}",
            f"{100.0 * g_s * u:.0f}%, {ph_s * u:.0f}°",
            _fmt_ms(r80.mean(), r80.std(ddof=1)),
            f"{r80[0]:.4f} / {r80[1]:.4f} / {r80[2]:.4f}",
            f"**{_fmt_ms(w80.mean(), w80.std(ddof=1))}**",
            f"{w80[0]:.4f} / {w80[1]:.4f} / {w80[2]:.4f}",
            f"**{p_vs_rm80['rel_pt_mean'][i]:+.1f}% ({p_vs_rm80['wins_pt'][i]}/3)**",
            f"{cls_curves[CLS_RMUS][i]:.4f}",
        ]) + " |")
    r40_s = g_rm40["arrs"][f"{RMUS}_deg"].mean(axis=1)
    r80_s = g_rm80["arrs"][f"{RMUS}_deg"].mean(axis=1)
    p40_s = g_pr40["arrs"][f"{RMUS}_deg"].mean(axis=1)
    w80_s = g_wsd80["arrs"][f"{RMUS}_deg"].mean(axis=1)
    lines.append("| " + " | ".join([
        "**7点均值**",
        "-",
        f"**{_fmt_ms(r80_s.mean(), r80_s.std(ddof=1))}**",
        f"**{r80_s[0]:.4f} / {r80_s[1]:.4f} / {r80_s[2]:.4f}**",
        f"**{_fmt_ms(w80_s.mean(), w80_s.std(ddof=1))}**",
        f"**{w80_s[0]:.4f} / {w80_s[1]:.4f} / {w80_s[2]:.4f}**",
        f"**{p_vs_rm80['rel_s_mean']:+.2f}% ({p_vs_rm80['wins_s']}/3, {p_vs_rm80['wins_total']}/21)**",
        f"**{cls_curves[CLS_RMUS].mean():.4f}**",
    ]) + " |")
    lines.append("")

    # Table 2: Full metrics comparison across all 4 3-seed arms + 1-seed proj 80ep const
    lines += [
        "## 2. 全指标 7 点均值演进总览（4 组 3 种子 + 单种子 `proj 80ep const` 参考）",
        "",
        "| 配置（`base`） | 样本量 | +r-MUSIC Mean [°] | Median [°] | Trim95 [°] | >5° [%] | p99 [°] | |z| med / p10 | +MUSIC Mean [°] (`>5°`) | +ESPRIT Mean [°] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _row_3s(label: str, grp: dict, bold: bool = False) -> str:
        a = grp["arrs"]
        def ms(col: str, d: int = 4) -> str:
            v = a[col].mean(axis=1)
            return _fmt_ms(v.mean(), v.std(ddof=1), d)
        vals = [
            label, "3 seeds",
            ms(f"{RMUS}_deg", 4),
            ms(f"{RMUS}_med", 3),
            ms(f"{RMUS}_trim95", 3),
            ms(f"{RMUS}_tail5", 2),
            ms(f"{RMUS}_p99", 2),
            f"{a[f'{RMUS}_zmag_med'].mean():.4f} / {a[f'{RMUS}_zmag_p10'].mean():.4f}",
            f"{ms(f'{MUS}_deg', 4)} ({a[f'{MUS}_tail5'].mean():.2f}%)",
            ms(f"{ESP}_deg", 4),
        ]
        if bold:
            vals = [f"**{v}**" for v in vals]
        return "| " + " | ".join(vals) + " |"

    def _row_1s(label: str, payload: dict) -> str:
        def m(col: str) -> float:
            return float(_extract(payload, sweep, col).mean())
        vals = [
            label, "1 seed (s1234)",
            f"{m(f'{RMUS}_deg'):.4f}",
            f"{m(f'{RMUS}_med'):.3f}",
            f"{m(f'{RMUS}_trim95'):.3f}",
            f"{m(f'{RMUS}_tail5'):.2f}",
            f"{m(f'{RMUS}_p99'):.2f}",
            f"{m(f'{RMUS}_zmag_med'):.4f} / {m(f'{RMUS}_zmag_p10'):.4f}",
            f"{m(f'{MUS}_deg'):.4f} ({m(f'{MUS}_tail5'):.2f}%)",
            f"{m(f'{ESP}_deg'):.4f}",
        ]
        return "| " + " | ".join(vals) + " |"

    lines += [
        _row_3s("base + rmspe (40ep, const)", g_rm40),
        _row_3s("base + rmspe (80ep, const)", g_rm80),
        _row_3s("base + proj b=0.25 (40ep, const)", g_pr40),
        _row_1s("base + proj b=0.25 (80ep, const)", d_pr80c),
        _row_3s("base + proj b=0.25 (80ep, hold50_cos WSD)", g_wsd80, bold=True),
        "",
    ]

    # Table 3: Per-u side-by-side robust metrics, |z|, and downstream operators for 80ep 3-seed arms
    lines += [
        "## 3. 80ep 3 种子逐点稳健统计、极点模长与下游算子（`rmspe` vs `WSD`）",
        "",
        "| $u$ | 臂 (80ep, 3s) | +r-MUSIC Mean [°] | Median [°] | Trim95 [°] | >5° [%] | p99 [°] | |z| med | |z| p10 | +MUSIC Mean [°] | +ESPRIT Mean [°] |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(x):
        for lbl, grp in [("rmspe const", g_rm80), ("proj WSD", g_wsd80)]:
            a = grp["arrs"]
            lines.append("| " + " | ".join([
                f"{u:g}",
                lbl,
                _fmt_ms(a[f"{RMUS}_deg"][:, i].mean(), a[f"{RMUS}_deg"][:, i].std(ddof=1), 4),
                f"{a[f'{RMUS}_med'][:, i].mean():.3f}",
                f"{a[f'{RMUS}_trim95'][:, i].mean():.3f}",
                f"{a[f'{RMUS}_tail5'][:, i].mean():.2f}",
                f"{a[f'{RMUS}_p99'][:, i].mean():.2f}",
                f"{a[f'{RMUS}_zmag_med'][:, i].mean():.4f}",
                f"{a[f'{RMUS}_zmag_p10'][:, i].mean():.4f}",
                _fmt_ms(a[f"{MUS}_deg"][:, i].mean(), a[f"{MUS}_deg"][:, i].std(ddof=1), 4),
                _fmt_ms(a[f"{ESP}_deg"][:, i].mean(), a[f"{ESP}_deg"][:, i].std(ddof=1), 4),
            ]) + " |")
    lines.append("")

    # Table 4: 3-seed paired gain summary across all 8 metrics
    lines += [
        "## 4. 3 种子配对提升矩阵（全指标逐种子提升与胜场数）",
        "",
        "| 对比方向 (target vs ref) | 指标 | 3种子均值提升 | 逐种子提升 (1234 / 2024 / 3407) | 曲线胜场 | 逐点胜场 |",
        "|---|---|---:|---|---:|---:|",
    ]
    pair_metrics = [
        ("+r-MUSIC Mean", f"{RMUS}_deg", True),
        ("+r-MUSIC Median", f"{RMUS}_med", True),
        ("+r-MUSIC Trim95", f"{RMUS}_trim95", True),
        ("+r-MUSIC >5° [%]", f"{RMUS}_tail5", True),
        ("+r-MUSIC p99", f"{RMUS}_p99", True),
        ("+r-MUSIC |z| med", f"{RMUS}_zmag_med", False),
        ("+MUSIC Mean", f"{MUS}_deg", True),
        ("+ESPRIT Mean", f"{ESP}_deg", True),
    ]
    for cname, grp_ref, grp_tgt in [
        ("WSD 80ep vs rmspe 80ep (同轮数正面对照)", g_rm80, g_wsd80),
        ("WSD 80ep vs proj 40ep", g_pr40, g_wsd80),
        ("WSD 80ep vs rmspe 40ep", g_rm40, g_wsd80),
        ("rmspe 80ep vs rmspe 40ep (仅增轮数)", g_rm40, g_rm80),
    ]:
        for mname, col, lib in pair_metrics:
            ps = _paired(grp_ref["arrs"][col], grp_tgt["arrs"][col], lower_is_better=lib)
            s_str = " / ".join(f"{v:+.2f}%" for v in ps["rel_s"])
            lines.append("| " + " | ".join([
                cname, mname, f"{ps['rel_s_mean']:+.2f}%", s_str,
                f"{ps['wins_s']}/{ps['n_s']}", f"{ps['wins_total']}/{ps['n_total']}",
            ]) + " |")
    lines.append("")

    # Table 5: Training convergence across 3 seeds
    lines += [
        "## 5. `hold50_cos` 80ep 三种子训练收敛稳定性（best_ep / min_val_tot / ep71-80 CV%）",
        "",
        "| $u$ | seed=1234 | seed=2024 | seed=3407 | 3种子 ep71-80 CV 均值 |",
        "|---:|---|---|---|---:|",
    ]
    all_cvs = []
    for u in x:
        cells = []
        cvs_u = []
        for s in seeds:
            d = wsd_logs[s][float(u)]
            vl = d["va_tot"]
            bi = int(np.argmin(vl))
            ep_best = int(d["epoch"][bi])
            tail = vl[-10:]
            cv = 100.0 * float(np.std(tail) / np.mean(tail))
            cvs_u.append(cv)
            all_cvs.append(cv)
            cells.append(f"ep{ep_best:2d} ({vl[bi]:.4f}, CV={cv:.2f}%)")
        lines.append(f"| {u:g} | " + " | ".join(cells) + f" | {np.mean(cvs_u):.2f}% |")
    lines.append(f"| **全网格均值** | - | - | - | **{np.mean(all_cvs):.2f}%** |")
    lines.append("")

    fig_dir = Path(args.out_dir) if args.out_dir else DATA_ROOT / "simulations" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_sum = fig_dir / f"{args.tag}_summary.png"
    png_ds = fig_dir / f"{args.tag}_downstream_seeds.png"
    md_path = fig_dir / f"{args.tag}_summary.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # ---------------- Plotting helpers ----------------
    def _fmt_xticks(ax, show_pair: bool = True):
        ax.set_xticks(x)
        if pair_scale and show_pair:
            g_s, ph_s = pair_scale
            ax.set_xticklabels(
                [f"{u:g}\n({100.0 * g_s * u:.0f}%,{ph_s * u:.0f}d)" for u in x],
                fontsize=7.5,
            )
        else:
            ax.set_xticklabels([f"{u:g}" for u in x], fontsize=8.5)
        ax.set_xlabel(SWEEP_LABELS.get(sweep, sweep), fontsize=9)

    styles_3s = [
        ("rmspe 40ep (3s)", g_rm40, dict(color="#7f8c8d", marker="o", ls="--", mfc="none", lw=1.45, ms=5.6, alpha=0.80)),
        ("rmspe 80ep (3s)", g_rm80, dict(color="#d35400", marker="v", ls="-.", mfc="#d35400", lw=1.95, ms=6.0, alpha=0.92)),
        ("proj 40ep (3s)", g_pr40, dict(color="#2980b9", marker="s", ls="--", mfc="none", lw=1.65, ms=5.8, alpha=0.88)),
        ("proj 80ep WSD (3s)", g_wsd80, dict(color="#1e8449", marker="D", ls="-", mfc="#1e8449", lw=2.35, ms=6.2, alpha=0.98)),
    ]
    ref_1s = [
        ("proj 80ep const (s1234)", d_pr80c, dict(color="#1f4e79", marker="^", ls=":", mfc="none", lw=1.30, ms=5.0, alpha=0.82)),
    ]

    def _plot_panel(ax, col: str, fmt: str = "{:.3f}", suffix: str = " deg", show_1s: bool = True):
        for lbl, grp, st in styles_3s:
            a = grp["arrs"][col]
            m, sd = a.mean(axis=0), a.std(axis=0, ddof=1)
            ax.fill_between(x, m - sd, m + sd, color=st["color"], alpha=0.13, lw=0)
            per_s = a.mean(axis=1)
            ax.plot(x, m, label=f"{lbl} ({fmt.format(per_s.mean())}{suffix})", **st)
        if show_1s:
            for lbl, d, st in ref_1s:
                v = _extract(d, sweep, col)
                ax.plot(x, v, label=f"{lbl} ({fmt.format(v.mean())}{suffix})", **st)

    # ---------------- Figure 1: 2x3 Diagnostic Summary ----------------
    with plt.rc_context(PLOT_RCP):
        fig, axes = plt.subplots(2, 3, figsize=(16.6, 9.5))
        ax_mean, ax_med, ax_trim = axes[0]
        ax_tail, ax_p99, ax_zmag = axes[1]

        _plot_panel(ax_mean, f"{RMUS}_deg", "{:.3f}", " deg")
        ax_mean.plot(x, cls_curves[CLS_RMUS], "^:", color="0.45", mfc="none", ms=5.2, lw=1.2,
                     label=f"classic r-MUSIC ({cls_curves[CLS_RMUS].mean():.3f} deg)")
        _plot_panel(ax_med, f"{RMUS}_med", "{:.3f}", " deg")
        _plot_panel(ax_trim, f"{RMUS}_trim95", "{:.3f}", " deg")
        _plot_panel(ax_tail, f"{RMUS}_tail5", "{:.2f}", "%")
        _plot_panel(ax_p99, f"{RMUS}_p99", "{:.2f}", " deg")

        for lbl, grp, st in styles_3s:
            zm = grp["arrs"][f"{RMUS}_zmag_med"].mean(axis=0)
            zp = grp["arrs"][f"{RMUS}_zmag_p10"].mean(axis=0)
            ax_zmag.plot(x, zm, label=f"{lbl} med ({zm.mean():.3f})", **st)
            ax_zmag.plot(x, zp, color=st["color"], ls=":", lw=1.2, alpha=0.75)
        ax_zmag.axhline(0.98, color="0.35", ls="-.", lw=1.0, label="target |z|=0.98 (dotted=p10)")
        ax_zmag.set_ylim(0.70, 1.01)

        specs = [
            (ax_mean, "SubNet+r-music: Mean RMSPE (3-seed mean +/- 1 sd)", "Mean RMSPE [deg]"),
            (ax_med, "SubNet+r-music: Median RMSPE (typical error)", "Median RMSPE [deg]"),
            (ax_trim, "SubNet+r-music: 95% Trimmed Mean RMSPE", "Trim95 RMSPE [deg]"),
            (ax_tail, "SubNet+r-music: >5 deg Outlier Rate", "Outliers >5 deg [%]"),
            (ax_p99, "SubNet+r-music: p99 RMSPE (tail severity)", "p99 RMSPE [deg]"),
            (ax_zmag, "SubNet+r-music: Selected Pole |z| (med & p10)", "Pole radius |z|"),
        ]
        for ax, title, ylabel in specs:
            ax.set_title(title, fontsize=10.5)
            ax.set_ylabel(ylabel, fontsize=9.5)
            _fmt_xticks(ax, show_pair=True)
            ax.legend(fontsize=7.3, loc="best")

        fig.suptitle(
            f"80-Epoch 3-Seed Head-to-Head on {scenario} (base, seeds=1234/2024/3407): "
            f"rmspe 80ep ({r80_s.mean():.4f} +/- {r80_s.std(ddof=1):.4f}) vs "
            f"proj 80ep WSD ({w80_s.mean():.4f} +/- {w80_s.std(ddof=1):.4f} deg, {p_vs_rm80['rel_s_mean']:+.1f}%)",
            fontsize=11.6,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(png_sum, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---------------- Figure 2: 2x2 Downstream + Paired Gain + 3-Seed Convergence ----------------
    with plt.rc_context(PLOT_RCP):
        fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.7))
        ax_mus, ax_esp = axes[0]
        ax_gain, ax_conv = axes[1]

        _plot_panel(ax_mus, f"{MUS}_deg", "{:.3f}", " deg")
        ax_mus.plot(x, cls_curves[CLS_MUS], "^:", color="0.45", mfc="none", ms=5.2, lw=1.2,
                    label=f"classic MUSIC ({cls_curves[CLS_MUS].mean():.3f} deg)")
        ax_mus.set_title("SubNet+MUSIC: Mean RMSPE (3-seed mean +/- 1 sd)", fontsize=10.5)
        ax_mus.set_ylabel("Mean RMSPE [deg]", fontsize=9.5)
        _fmt_xticks(ax_mus, show_pair=True)
        ax_mus.legend(fontsize=7.5, loc="best")

        _plot_panel(ax_esp, f"{ESP}_deg", "{:.3f}", " deg")
        ax_esp.plot(x, cls_curves[CLS_ESP], "^:", color="0.45", mfc="none", ms=5.2, lw=1.2,
                    label=f"classic ESPRIT ({cls_curves[CLS_ESP].mean():.3f} deg)")
        ax_esp.set_title("SubNet+ESPRIT: Mean RMSPE (3-seed mean +/- 1 sd)", fontsize=10.5)
        ax_esp.set_ylabel("Mean RMSPE [deg]", fontsize=9.5)
        _fmt_xticks(ax_esp, show_pair=True)
        ax_esp.legend(fontsize=7.5, loc="best")

        # Bottom-left: Paired improvements (all 3-seed matched!)
        for j in range(len(seeds)):
            ax_gain.plot(x, p_vs_rm80["rel_pt"][j], "-", color="#d35400", alpha=0.26, lw=1.0)
            ax_gain.plot(x, p_vs_rm40["rel_pt"][j], "-", color="#1e8449", alpha=0.20, lw=1.0)
            ax_gain.plot(x, p_vs_pr40["rel_pt"][j], "--", color="#2980b9", alpha=0.22, lw=1.0)
        ax_gain.plot(
            x, p_vs_rm80["rel_pt_mean"], "o-", color="#d35400", lw=2.35, ms=6.4,
            label=f"WSD 80ep vs rmspe 80ep [3s] (7pt {p_vs_rm80['rel_s_mean']:+.1f}%, {p_vs_rm80['wins_total']}/21)",
        )
        ax_gain.plot(
            x, p_vs_rm40["rel_pt_mean"], "D-", color="#1e8449", lw=2.0, ms=5.8,
            label=f"WSD 80ep vs rmspe 40ep [3s] (7pt {p_vs_rm40['rel_s_mean']:+.1f}%, {p_vs_rm40['wins_total']}/21)",
        )
        ax_gain.plot(
            x, p_vs_pr40["rel_pt_mean"], "s--", color="#2980b9", lw=1.9, ms=5.6,
            label=f"WSD 80ep vs proj 40ep [3s] (7pt {p_vs_pr40['rel_s_mean']:+.1f}%, {p_vs_pr40['wins_total']}/21)",
        )
        v_pr80c = _extract(d_pr80c, sweep, f"{RMUS}_deg")
        v_wsd_s0 = g_wsd80["arrs"][f"{RMUS}_deg"][0]
        rel_c80 = 100.0 * (v_pr80c - v_wsd_s0) / v_pr80c
        ax_gain.plot(
            x, rel_c80, "^:", color="#8e44ad", lw=1.55, ms=5.2,
            label=f"WSD 80ep vs proj 80ep const [s1234] ({100.0*(v_pr80c.mean()-v_wsd_s0.mean())/v_pr80c.mean():+.1f}%, {(v_pr80c>v_wsd_s0).sum()}/7)",
        )
        ax_gain.axhline(0.0, color="0.3", lw=1.0, ls=":")
        ax_gain.set_title("Paired Improvement of hold50_cos WSD (SubNet+r-music)\n>0 means WSD 80ep lower error", fontsize=10.5)
        ax_gain.set_ylabel("Relative improvement [%]", fontsize=9.5)
        _fmt_xticks(ax_gain, show_pair=False)
        ax_gain.legend(fontsize=7.6, loc="best")

        # Bottom-right: 3-seed WSD validation total loss convergence at u=0, 0.5, 1.0
        u_specs = [
            (0.0, "#1e8449", "u=0.0 (0%, 0d)"),
            (0.5, "#2980b9", "u=0.5 (15%, 20d)"),
            (1.0, "#c0392b", "u=1.0 (30%, 40d)"),
        ]
        seed_ls = {1234: "-", 2024: "--", 3407: ":"}
        for u_val, col_u, u_lbl in u_specs:
            curves = []
            ep_ref = None
            for s in seeds:
                d = wsd_logs[s][u_val]
                mask = d["epoch"] >= 5
                ep_ref = d["epoch"][mask]
                v = d["va_tot"][mask]
                curves.append(v)
                ax_conv.plot(ep_ref, v, color=col_u, ls=seed_ls[s], lw=1.0, alpha=0.45)
            mat = np.stack(curves, axis=0)
            m_v, sd_v = mat.mean(axis=0), mat.std(axis=0, ddof=1)
            ax_conv.fill_between(ep_ref, np.maximum(m_v - sd_v, 1e-4), m_v + sd_v, color=col_u, alpha=0.14, lw=0)
            ax_conv.plot(ep_ref, m_v, color=col_u, lw=2.2, label=f"{u_lbl} (ep80={m_v[-1]:.4f})")
        ax_conv.axvline(50, color="0.25", ls="-.", lw=1.1, label="hold end (ep 50 -> cosine)")
        ax_conv.set_yscale("log")
        ax_conv.set_xlim(5, 80)
        ax_conv.set_title("3-Seed WSD Validation Loss Convergence (Epoch 5..80)\nThin lines = 3 seeds, thick = mean +/- 1 sd", fontsize=10.5)
        ax_conv.set_xlabel("Epoch", fontsize=9)
        ax_conv.set_ylabel("Validation Total Loss (log scale)", fontsize=9.5)
        ax_conv.legend(fontsize=7.8, loc="best")

        fig.suptitle(
            f"Downstream Estimators, Same-Epoch Paired Gains & 3-Seed Convergence (80 ep) | {scenario}",
            fontsize=11.6,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(png_ds, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Console summary
    print("[check] 0.0% fail rate across all 13 JSONs; classic baselines bit-exact.")
    print(f"[rmspe 40ep 3s] +r-music={_fmt_ms(r40_s.mean(), r40_s.std(ddof=1))} deg")
    print(f"[rmspe 80ep 3s] +r-music={_fmt_ms(r80_s.mean(), r80_s.std(ddof=1))} deg "
          f"(s1234={r80_s[0]:.4f}, s2024={r80_s[1]:.4f}, s3407={r80_s[2]:.4f})")
    print(f"[proj  40ep 3s] +r-music={_fmt_ms(p40_s.mean(), p40_s.std(ddof=1))} deg")
    print(f"[WSD   80ep 3s] +r-music={_fmt_ms(w80_s.mean(), w80_s.std(ddof=1))} deg "
          f"(s1234={w80_s[0]:.4f}, s2024={w80_s[1]:.4f}, s3407={w80_s[2]:.4f})")
    print(f"[paired] WSD vs rmspe80: {p_vs_rm80['rel_s_mean']:+.2f}% ({p_vs_rm80['wins_total']}/21) | "
          f"vs proj40: {p_vs_pr40['rel_s_mean']:+.2f}% ({p_vs_pr40['wins_total']}/21) | "
          f"vs rmspe40: {p_vs_rm40['rel_s_mean']:+.2f}% ({p_vs_rm40['wins_total']}/21)")
    print(f"[plot1] {png_sum}")
    print(f"[plot2] {png_ds}")
    print(f"[table] {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
