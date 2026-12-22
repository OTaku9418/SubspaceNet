"""Generate comparison plots & Markdown tables for Gain/Phase: SubspaceNet vs KASB-MEC vs SBAC.

All matplotlib labels are in English and use clean plain-decimal ticks (no scientific notation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "data" / "simulations" / "figures"

RCP = {
    "font.size": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.dpi": 160,
}


def _load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _agg_subnet_seeds(paths: list[str | Path], sweep: str = "severity_u") -> dict:
    payloads = [_load(p) for p in paths]
    xs = [float(r[sweep]) for r in payloads[0]["rows"]]
    metrics = [
        "SubNet+r-music_deg",
        "SubNet+r-music_med",
        "SubNet+r-music_trim95",
        "SubNet+r-music_tail5",
        "SubNet+r-music_p99",
        "SubNet+r-music_fail",
        "SubNet+esprit_deg",
        "SubNet+music_deg",
        "r-music_deg",
        "r-music_med",
        "r-music_trim95",
        "r-music_tail5",
        "r-music_p99",
        "r-music_fail",
    ]
    out: dict[str, np.ndarray] = {"x": np.asarray(xs, dtype=float)}
    for m in metrics:
        vals = [[float(r[m]) for r in pl["rows"]] for pl in payloads if all(m in r for r in pl["rows"])]
        if vals:
            arr = np.asarray(vals, dtype=float)
            out[m] = arr.mean(axis=0)
    out["n_seeds"] = len(payloads)
    return out


def _extract_method(path: str | Path, prefix: str, sweep: str = "severity_u") -> dict:
    pl = _load(path)
    rows = pl["rows"]
    return {
        "x": np.asarray([float(r[sweep]) for r in rows], dtype=float),
        "deg": np.asarray([float(r[f"{prefix}_rmspe_deg"]) for r in rows], dtype=float),
        "med": np.asarray([float(r[f"{prefix}_med"]) for r in rows], dtype=float),
        "trim95": np.asarray([float(r[f"{prefix}_trim95"]) for r in rows], dtype=float),
        "tail5": np.asarray([float(r[f"{prefix}_tail5"]) for r in rows], dtype=float),
        "p99": np.asarray([float(r[f"{prefix}_p99"]) for r in rows], dtype=float),
        "fail": np.asarray([float(r[f"{prefix}_fail_rate"]) for r in rows], dtype=float),
        "ms_batched": np.asarray([float(r[f"{prefix}_ms_per_sample_batched"]) for r in rows], dtype=float),
        "ms_single": rows[0].get(f"{prefix}_ms_per_sample_single"),
    }


def _apply_clean_log_yaxis(ax, y_min: float, y_max: float) -> None:
    ax.set_yscale("log")
    lo = max(y_min * 0.72, 1e-3)
    hi = y_max * 1.25
    ax.set_ylim(lo, hi)
    ratio = hi / lo
    mults = (1.0, 1.5, 2.0, 3.0, 5.0, 7.0) if ratio <= 12.0 else (1.0, 2.0, 5.0)
    cand = []
    for exp in range(-3, 4):
        base = 10.0 ** exp
        for m in mults:
            v = round(m * base, 10)
            if lo * 0.999 <= v <= hi * 1.001:
                cand.append(v)
    cand = sorted(set(cand))
    if len(cand) >= 3:
        ax.yaxis.set_major_locator(FixedLocator(cand))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.yaxis.set_major_locator(LogLocator(base=10.0))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.35)
    ax.grid(True, which="minor", axis="y", alpha=0.14, linestyle=":")


def plot_gain_phase_kasb(
    rmspe_jsons: list[str],
    proj_jsons: list[str],
    kasb_blind_json: str,
    kasb_matched_json: str,
    sbac_ramp_json: str,
    out_prefix: Path,
    logy: bool = True,
):
    rmspe = _agg_subnet_seeds(rmspe_jsons)
    proj = _agg_subnet_seeds(proj_jsons)
    kb = _extract_method(kasb_blind_json, "KASB")
    km = _extract_method(kasb_matched_json, "KASB")
    sb = _extract_method(sbac_ramp_json, "SBAC")
    xs = proj["x"]
    xticks_lbl = [f"{u:g}\n({30*u:.0f}%,{40*u:.0f}°)" for u in xs]

    panels = [
        ("RMSPE Mean [deg]", "SubNet+r-music_deg", "r-music_deg", "deg"),
        ("Median Error [deg]", "SubNet+r-music_med", "r-music_med", "med"),
        ("Trimmed-95% Mean [deg]", "SubNet+r-music_trim95", "r-music_trim95", "trim95"),
        ("Outlier Rate (>5 deg) [%]", "SubNet+r-music_tail5", "r-music_tail5", "tail5"),
        ("99th Percentile Error [deg]", "SubNet+r-music_p99", "r-music_p99", "p99"),
    ]

    with plt.rc_context(RCP):
        fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.4))
        axes_f = axes.ravel()

        for idx, (title, sn_k, cl_k, mk) in enumerate(panels):
            ax = axes_f[idx]
            ax.plot(xs, proj[cl_k], "s--", color="gray", lw=1.4, ms=4.8, label="Classic Root-MUSIC")
            ax.plot(xs, rmspe[sn_k], "o-", color="tab:orange", lw=1.8, ms=5.2,
                    label=f"SubNet rmspe ({rmspe['n_seeds']}s 80ep)")
            ax.plot(xs, proj[sn_k], "o-", color="tab:blue", lw=2.3, ms=5.8,
                    label=f"SubNet proj+WSD ({proj['n_seeds']}s 80ep)")
            ax.plot(xs, kb[mk], "^-.", color="tab:red", lw=1.9, ms=5.8,
                    label="KASB-MEC (blind prior, TAP 2026)")
            ax.plot(xs, km[mk], "v-.", color="tab:purple", lw=1.8, ms=5.5,
                    label="KASB-MEC (matched prior, TAP 2026)")
            ax.plot(xs, sb[mk], "D:", color="tab:green", lw=1.6, ms=4.8, alpha=0.85,
                    label="SBAC Type II (ramp ref, TSP 2013)")

            ax.set_title(title, fontweight="bold")
            ax.set_xticks(xs)
            ax.set_xticklabels(xticks_lbl, fontsize=6.8)
            ax.set_xlabel("Combined severity u (gain std, phase std)")
            if logy and mk != "tail5":
                ys_all = np.concatenate([proj[cl_k], rmspe[sn_k], proj[sn_k], kb[mk], km[mk], sb[mk]])
                pos = ys_all[ys_all > 0]
                _apply_clean_log_yaxis(ax, float(pos.min()), float(pos.max()))
            if idx == 0:
                ax.legend(fontsize=7.6, loc="upper left")

        # Panel 6: 7-point Mean Summary Bar Chart
        ax = axes_f[5]
        names = [
            "Classic\nr-MUSIC",
            "SubNet\nrmspe",
            "SubNet\nproj+WSD",
            "KASB-MEC\n(blind)",
            "KASB-MEC\n(matched)",
            "SBAC\n(ramp ref)",
        ]
        vals = [
            float(np.mean(proj["r-music_deg"])),
            float(np.mean(rmspe["SubNet+r-music_deg"])),
            float(np.mean(proj["SubNet+r-music_deg"])),
            float(np.mean(kb["deg"])),
            float(np.mean(km["deg"])),
            float(np.mean(sb["deg"])),
        ]
        colors = ["gray", "tab:orange", "tab:blue", "tab:red", "tab:purple", "tab:green"]
        bars = ax.bar(np.arange(len(names)), vals, color=colors, alpha=0.88, width=0.58)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + max(vals) * 0.025,
                f"{v:.2f}°",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, fontsize=8.0)
        ax.set_ylabel("7-pt Mean RMSPE [deg]")
        ax.set_title("7-Point Mean Summary (gain_phase)", fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.18)

        fig.suptitle(
            "Gain/Phase Mismatch (shared_array_mismatch=True, ramp gauge, N=8, M=2, T=100, 5000 MC/pt):\n"
            "SubspaceNet (80ep 3-seed) vs KASB-MEC (IEEE TAP 2026) & SBAC (ramp ref)",
            fontsize=12.4,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        png_path = Path(f"{out_prefix}.png")
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[plot] saved -> {png_path}")

    # Write Markdown summary table
    lines = [
        "# Gain/Phase Mismatch: SubspaceNet vs KASB-MEC (IEEE TAP 2026) & SBAC (ramp ref)",
        "",
        "Protocol: `N=8`, `M=2`, `T=100`, `SNR_DB=10` (effective 20 dB power SNR), `shared_array_mismatch=True`, `phase_gauge='ramp'`, `5000` test samples/pt.",
        "",
        "| u (sigma_g, sigma_phi) | Classic r-MUSIC | SubNet rmspe (80ep 3s) | SubNet proj+WSD (80ep 3s) | KASB-MEC (blind) | KASB-MEC (matched) | SBAC (ramp ref) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(xs):
        lines.append(
            f"| `{u:g}` ({30*u:.1f}%, {40*u:.1f} deg) | "
            f"{proj['r-music_deg'][i]:.4f} | "
            f"{rmspe['SubNet+r-music_deg'][i]:.4f} | "
            f"**{proj['SubNet+r-music_deg'][i]:.4f}** | "
            f"{kb['deg'][i]:.4f} | "
            f"{km['deg'][i]:.4f} | "
            f"{sb['deg'][i]:.4f} |"
        )
    lines.append(
        f"| **7-pt Mean** | **{np.mean(proj['r-music_deg']):.4f}** | "
        f"**{np.mean(rmspe['SubNet+r-music_deg']):.4f}** | "
        f"**{np.mean(proj['SubNet+r-music_deg']):.4f}** | "
        f"**{np.mean(kb['deg']):.4f}** | "
        f"**{np.mean(km['deg']):.4f}** | "
        f"**{np.mean(sb['deg']):.4f}** |"
    )
    lines.extend([
        "",
        "## Robust & Latency Summary (7-pt Mean)",
        "",
        "| Method | Mean [deg] | Med [deg] | Trim95 [deg] | >5 deg [%] | p99 [deg] | Fail [%] | Batched GPU [ms/s] | Single [ms/s] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Classic Root-MUSIC | {np.mean(proj['r-music_deg']):.4f} | {np.mean(proj['r-music_med']):.4f} | {np.mean(proj['r-music_trim95']):.4f} | {np.mean(proj['r-music_tail5']):.2f} | {np.mean(proj['r-music_p99']):.2f} | {100*np.mean(proj['r-music_fail']):.2f} | - | - |",
        f"| SubNet rmspe (80ep 3s) | {np.mean(rmspe['SubNet+r-music_deg']):.4f} | {np.mean(rmspe['SubNet+r-music_med']):.4f} | {np.mean(rmspe['SubNet+r-music_trim95']):.4f} | {np.mean(rmspe['SubNet+r-music_tail5']):.2f} | {np.mean(rmspe['SubNet+r-music_p99']):.2f} | {100*np.mean(rmspe['SubNet+r-music_fail']):.2f} | 0.08 | 3.8 |",
        f"| SubNet proj+WSD (80ep 3s) | {np.mean(proj['SubNet+r-music_deg']):.4f} | {np.mean(proj['SubNet+r-music_med']):.4f} | {np.mean(proj['SubNet+r-music_trim95']):.4f} | {np.mean(proj['SubNet+r-music_tail5']):.2f} | {np.mean(proj['SubNet+r-music_p99']):.2f} | {100*np.mean(proj['SubNet+r-music_fail']):.2f} | 0.08 | 3.8 |",
        f"| KASB-MEC (blind prior) | {np.mean(kb['deg']):.4f} | {np.mean(kb['med']):.4f} | {np.mean(kb['trim95']):.4f} | {np.mean(kb['tail5']):.2f} | {np.mean(kb['p99']):.2f} | {100*np.mean(kb['fail']):.2f} | {np.mean(kb['ms_batched']):.2f} | {kb['ms_single'] or 0:.1f} |",
        f"| KASB-MEC (matched prior) | {np.mean(km['deg']):.4f} | {np.mean(km['med']):.4f} | {np.mean(km['trim95']):.4f} | {np.mean(km['tail5']):.2f} | {np.mean(km['p99']):.2f} | {100*np.mean(km['fail']):.2f} | {np.mean(km['ms_batched']):.2f} | {km['ms_single'] or 0:.1f} |",
        f"| SBAC Type II (ramp ref) | {np.mean(sb['deg']):.4f} | {np.mean(sb['med']):.4f} | {np.mean(sb['trim95']):.4f} | {np.mean(sb['tail5']):.2f} | {np.mean(sb['p99']):.2f} | {100*np.mean(sb['fail']):.2f} | {np.mean(sb['ms_batched']):.2f} | {sb['ms_single'] or 0:.1f} |",
        "",
    ])
    md_path = Path(f"{out_prefix}.md")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[md  ] saved -> {md_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rmspe", nargs="+", required=True)
    p.add_argument("--proj", nargs="+", required=True)
    p.add_argument("--kasb_blind", required=True)
    p.add_argument("--kasb_matched", required=True)
    p.add_argument("--sbac_ramp", required=True)
    p.add_argument("--out", default=str(FIG_DIR / "kasb_mec_vs_subnet_gain_phase"))
    p.add_argument("--linear", action="store_true")
    args = p.parse_args()
    plot_gain_phase_kasb(
        args.rmspe,
        args.proj,
        args.kasb_blind,
        args.kasb_matched,
        args.sbac_ramp,
        Path(args.out),
        logy=not args.linear,
    )


if __name__ == "__main__":
    main()
