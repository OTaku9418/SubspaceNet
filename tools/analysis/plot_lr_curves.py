"""80-epoch 不同学习率调度（const lr vs Cosine）的训练/验证 Loss 随 Epoch 变化折线图。

从两次 80-epoch 训练日志中解析全部 7 个失配点（u = 0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0）
逐 epoch 的 Train/Val total、rmspe、sub 曲线与每轮实际训练学习率，生成两张互补诊断图：
  1. ``<tag>_all7.png`` (2x4): 全部 7 个失配点的 Val/Train Total Loss（Epoch 5..80 线性放大，
     标出各自 best_epoch 星标）+ 右下第 8 格学习率曲线与有效步长积分对比；
  2. ``<tag>_components.png`` (2x3): 代表点 u=0.0 / 0.5 / 1.0 的验证集分项拆解
     （上排 Val RMSPE [deg]、下排 Val Subspace Loss），直观定位 Cosine 在低/中/高失配下的行为差异。

图内文字用英文（避免 matplotlib 缺中文字形）。

用法：
    python tools/analysis/plot_lr_curves.py \\
        --const_log <path_to_const_log> \\
        --cos_log   <path_to_cos_log>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reproduce_array_mismatch import DATA_ROOT, PLOT_RCP, SCENARIOS  # noqa: E402

R2D = 180.0 / np.pi

EP_RE = re.compile(
    r"epoch\s*:\s*(\d+)/(\d+),\s*Train total\s*=\s*([0-9.eE+-]+)\s*"
    r"\(rmspe=([0-9.eE+-]+),\s*sub=([0-9.eE+-]+)\),\s*"
    r"Val total\s*=\s*([0-9.eE+-]+)\s*\(rmspe=([0-9.eE+-]+),\s*sub=([0-9.eE+-]+)\)"
    r"[^\n]*\n\s*lr\s+([0-9.eE+-]+)"
)
U_RE = re.compile(r"severity_u=([0-9p.]+)")


def parse_log(
    log_paths: Path | list[Path],
    init_lr: float = 1e-3,
    tag_filter: str | None = None,
) -> dict[float, dict[str, np.ndarray]]:
    paths = [log_paths] if isinstance(log_paths, (str, Path)) else list(log_paths)
    out: dict[float, dict[str, np.ndarray]] = {}
    for lp in paths:
        txt = Path(lp).read_text(encoding="utf-8", errors="ignore")
        blocks = txt.split("---Start Training Stage ---")
        for idx in range(1, len(blocks)):
            if tag_filter and tag_filter not in blocks[idx] and tag_filter not in blocks[idx - 1][-1500:]:
                continue
            post_matches = U_RE.findall(blocks[idx])
            pre_matches = U_RE.findall(blocks[idx - 1][-1500:])
            u_str = post_matches[0] if post_matches else (pre_matches[-1] if pre_matches else None)
            if u_str is None:
                continue
            u = float(u_str.replace("p", "."))
            eps = EP_RE.findall(blocks[idx])
            if not eps:
                continue
            epochs = np.array([int(e[0]) for e in eps], dtype=int)
            post_lrs = np.array([float(e[8]) for e in eps], dtype=float)
            # train_model 在每轮训练结束后调用 schedular.step() 再打印 lr，
            # 因此第 k 轮实际使用的训练学习率是上一轮结束后的 lr（第 1 轮为 init_lr）。
            eff_lrs = np.concatenate(([init_lr], post_lrs[:-1]))
            out[u] = {
                "epoch": epochs,
                "tr_tot": np.array([float(e[2]) for e in eps], dtype=float),
                "tr_rmspe": np.array([float(e[3]) for e in eps], dtype=float),
                "tr_sub": np.array([float(e[4]) for e in eps], dtype=float),
                "va_tot": np.array([float(e[5]) for e in eps], dtype=float),
                "va_rmspe": np.array([float(e[6]) for e in eps], dtype=float),
                "va_sub": np.array([float(e[7]) for e in eps], dtype=float),
                "lr": eff_lrs,
            }
    if not out:
        raise SystemExit(f"{paths}: 未解析到任何训练 epoch 曲线 (filter={tag_filter!r})")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="绘制 80-epoch 不同学习率调度的 Loss 曲线对比图")
    p.add_argument("--const_log", type=Path, required=True, help="恒定 lr=1e-3 的训练日志路径")
    p.add_argument("--cos_log", type=Path, required=True, help="全程 Cosine 退火的训练日志路径")
    p.add_argument("--wsd_logs", type=Path, nargs="+", default=None,
                   help="可选：WSD (hold+cosine) 的一个或多个训练日志路径（可跨文件合并全部 7 点）")
    p.add_argument("--wsd_filter", type=str, default="cos_h50_min1em05",
                   help="解析 --wsd_logs 时的模型名过滤串（防止混入同一日志里的其他调度，默认 cos_h50_min1em05）")
    p.add_argument("--wsd_label", type=str, default="hold50_cos",
                   help="WSD 曲线图例简称（默认 hold50_cos）")
    p.add_argument("--start_epoch", type=int, default=5,
                   help="折线图起始 epoch（跳过前几轮巨大初始落差以便看清中后期差异，默认 5）")
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--tag", type=str, default="lr_schedule_80ep_base_proj_s1234")
    args = p.parse_args(argv)

    const_runs = parse_log(args.const_log)
    cos_runs = parse_log(args.cos_log)
    wsd_runs = parse_log(args.wsd_logs, tag_filter=args.wsd_filter) if args.wsd_logs else None
    common = set(const_runs) & set(cos_runs)
    if wsd_runs is not None:
        common &= set(wsd_runs)
    us = sorted(common)
    if not us:
        raise SystemExit("日志间没有共同的 severity_u 点")

    fig_dir = Path(args.out_dir) if args.out_dir else DATA_ROOT / "simulations" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_all = fig_dir / f"{args.tag}_all7.png"
    png_comp = fig_dir / f"{args.tag}_components.png"

    pair_scale = (SCENARIOS.get("gain_phase") or {}).get("pair_scale", (0.3, 40.0))
    c_const = "#1a4e9b"
    c_cos = "#d97706" if wsd_runs is not None else "#c0392b"
    c_wsd = "#15803d"
    s0 = max(1, int(args.start_epoch)) - 1  # 0-based slice start

    # ---------------- 图 1：2x4 全 7 点 Total Loss + 学习率曲线 ----------------
    with plt.rc_context(PLOT_RCP):
        fig, axes = plt.subplots(2, 4, figsize=(18.8, 9.0))
        flat_axes = axes.ravel()

        for idx, u in enumerate(us[:7]):
            ax = flat_axes[idx]
            rc, rk = const_runs[u], cos_runs[u]
            ep = rc["epoch"][s0:]

            # Train total (虚线浅色；3 路时只画 const 与 wsd 保持画面清爽)
            ax.plot(ep, rc["tr_tot"][s0:], color=c_const, ls="--", lw=0.95, alpha=0.38,
                    label="const train")
            if wsd_runs is None:
                ax.plot(ep, rk["tr_tot"][s0:], color=c_cos, ls="--", lw=0.95, alpha=0.38,
                        label="cos train")
            else:
                rw = wsd_runs[u]
                ax.plot(ep, rw["tr_tot"][s0:], color=c_wsd, ls="--", lw=1.0, alpha=0.45,
                        label=f"{args.wsd_label} train")

            # Val total (实线主曲线)
            b_c = int(np.argmin(rc["va_tot"]))
            b_k = int(np.argmin(rk["va_tot"]))
            ax.plot(ep, rc["va_tot"][s0:], color=c_const, ls="-", lw=1.55, alpha=0.82,
                    label=f"const val (min {rc['va_tot'][b_c]:.4f} @ep{b_c + 1})")
            ax.plot(ep, rk["va_tot"][s0:], color=c_cos, ls="-", lw=1.55, alpha=0.85,
                    label=f"cos_full val (min {rk['va_tot'][b_k]:.4f} @ep{b_k + 1})")
            ax.scatter([b_c + 1], [rc["va_tot"][b_c]], color=c_const, marker="*", s=85,
                       edgecolors="white", linewidths=0.4, zorder=6)
            ax.scatter([b_k + 1], [rk["va_tot"][b_k]], color=c_cos, marker="*", s=85,
                       edgecolors="white", linewidths=0.4, zorder=6)

            if wsd_runs is not None:
                rw = wsd_runs[u]
                b_w = int(np.argmin(rw["va_tot"]))
                ax.plot(ep, rw["va_tot"][s0:], color=c_wsd, ls="-", lw=2.0, alpha=0.96,
                        label=f"{args.wsd_label} val (min {rw['va_tot'][b_w]:.4f} @ep{b_w + 1})")
                ax.scatter([b_w + 1], [rw["va_tot"][b_w]], color=c_wsd, marker="*", s=110,
                           edgecolors="white", linewidths=0.5, zorder=7)
                ax.axvline(50, color=c_wsd, ls=":", lw=0.9, alpha=0.65)
            else:
                ax.axvline(40, color="0.55", ls=":", lw=0.9)

            g_pct = 100.0 * pair_scale[0] * u
            ph_deg = pair_scale[1] * u
            ax.set_title(f"u={u:g} ({g_pct:.0f}%, {ph_deg:.0f} deg)", fontsize=10.5)
            ax.set_xlabel("Epoch", fontsize=9)
            if idx % 4 == 0:
                ax.set_ylabel("Total Loss (RMSPE + 0.25*sub)", fontsize=9)
            ax.set_xlim(args.start_epoch, int(rc["epoch"][-1]) + 1)
            ax.legend(fontsize=6.7, loc="upper right", framealpha=0.88)

        # 第 8 格：学习率曲线与有效步长积分
        ax_lr = flat_axes[7]
        ref_c = const_runs[us[0]]
        ref_k = cos_runs[us[0]]
        ep_full = ref_c["epoch"]
        sum_c = float(ref_c["lr"].sum())
        sum_k = float(ref_k["lr"].sum())
        ax_lr.plot(ep_full, ref_c["lr"] * 1e3, color=c_const, lw=2.0,
                   label=f"const lr=1e-3 (sum={sum_c:.4f})")
        ax_lr.plot(ep_full, ref_k["lr"] * 1e3, color=c_cos, lw=2.0,
                   label=f"cos_full (sum={sum_k:.4f}, {100.0 * sum_k / sum_c:.1f}%)")
        if wsd_runs is not None:
            ref_w = wsd_runs[us[0]]
            sum_w = float(ref_w["lr"].sum())
            ax_lr.plot(ep_full, ref_w["lr"] * 1e3, color=c_wsd, lw=2.3,
                       label=f"{args.wsd_label} (sum={sum_w:.4f}, {100.0 * sum_w / sum_c:.1f}%)")
            ax_lr.fill_between(ep_full, ref_k["lr"] * 1e3, ref_w["lr"] * 1e3, color=c_wsd, alpha=0.14)
            ax_lr.axvline(50, color=c_wsd, ls=":", lw=1.0, alpha=0.7, label="hold end (ep 50)")
        else:
            ax_lr.fill_between(ep_full, 0, ref_k["lr"] * 1e3, color=c_cos, alpha=0.14)
            ax_lr.axvline(40, color="0.55", ls=":", lw=1.0, label="epoch 40 reference")
        ax_lr.set_title("Learning Rate Schedule & Step Integral", fontsize=10.5)
        ax_lr.set_xlabel("Epoch", fontsize=9)
        ax_lr.set_ylabel("Learning Rate [1e-3]", fontsize=9)
        ax_lr.set_xlim(1, int(ep_full[-1]))
        ax_lr.set_ylim(0, 1.15)
        ax_lr.legend(fontsize=7.2, loc="lower left", framealpha=0.92)

        sched_title = (
            f"Const vs Cos_Full vs {args.wsd_label} (WSD)"
            if wsd_runs is not None
            else "Constant LR vs Cosine Annealing"
        )
        fig.suptitle(
            f"80-Epoch Training/Validation Loss Curves: {sched_title} | "
            f"base + subspace_proj (beta=0.25) | seed=1234 | Epoch {args.start_epoch}..80",
            fontsize=12.5,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.955])
        fig.savefig(png_all, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---------------- 图 2：2x3 代表点 (u=0, 0.5, 1.0) 分项拆解 ----------------
    rep_us = [u for u in (0.0, 0.5, 1.0) if u in us]
    if rep_us:
        with plt.rc_context(PLOT_RCP):
            fig, axes = plt.subplots(2, len(rep_us), figsize=(5.5 * len(rep_us), 7.9))
            if len(rep_us) == 1:
                axes = axes[:, None]

            for j, u in enumerate(rep_us):
                rc, rk = const_runs[u], cos_runs[u]
                ep = rc["epoch"][s0:]
                g_pct = 100.0 * pair_scale[0] * u
                ph_deg = pair_scale[1] * u

                # 上排：Val RMSPE [deg]
                ax_r = axes[0, j]
                ax_r.plot(ep, rc["va_rmspe"][s0:] * R2D, color=c_const, ls="-", lw=1.6, alpha=0.82,
                          label=f"const val (min {rc['va_rmspe'].min() * R2D:.3f} deg)")
                ax_r.plot(ep, rk["va_rmspe"][s0:] * R2D, color=c_cos, ls="-", lw=1.6, alpha=0.85,
                          label=f"cos_full val (min {rk['va_rmspe'].min() * R2D:.3f} deg)")
                if wsd_runs is not None:
                    rw = wsd_runs[u]
                    ax_r.plot(ep, rw["va_rmspe"][s0:] * R2D, color=c_wsd, ls="-", lw=2.05, alpha=0.96,
                              label=f"{args.wsd_label} val (min {rw['va_rmspe'].min() * R2D:.3f} deg)")
                    ax_r.axvline(50, color=c_wsd, ls=":", lw=0.9, alpha=0.65)
                else:
                    ax_r.axvline(40, color="0.55", ls=":", lw=0.9)
                ax_r.set_title(f"u={u:g} ({g_pct:.0f}%, {ph_deg:.0f} deg) | RMSPE Term", fontsize=10.5)
                ax_r.set_xlabel("Epoch", fontsize=9)
                if j == 0:
                    ax_r.set_ylabel("Validation RMSPE Loss [deg]", fontsize=9.5)
                ax_r.set_xlim(args.start_epoch, int(rc["epoch"][-1]) + 1)
                ax_r.legend(fontsize=7.5, loc="upper right")

                # 下排：Val Subspace Loss
                ax_s = axes[1, j]
                ax_s.plot(ep, rc["va_sub"][s0:], color=c_const, ls="-", lw=1.6, alpha=0.82,
                          label=f"const val (min {rc['va_sub'].min():.4f})")
                ax_s.plot(ep, rk["va_sub"][s0:], color=c_cos, ls="-", lw=1.6, alpha=0.85,
                          label=f"cos_full val (min {rk['va_sub'].min():.4f})")
                if wsd_runs is not None:
                    rw = wsd_runs[u]
                    ax_s.plot(ep, rw["va_sub"][s0:], color=c_wsd, ls="-", lw=2.05, alpha=0.96,
                              label=f"{args.wsd_label} val (min {rw['va_sub'].min():.4f})")
                    ax_s.axvline(50, color=c_wsd, ls=":", lw=0.9, alpha=0.65)
                else:
                    ax_s.axvline(40, color="0.55", ls=":", lw=0.9)
                ax_s.set_title(f"u={u:g} | Subspace Proj Term (raw, unscaled)", fontsize=10.5)
                ax_s.set_xlabel("Epoch", fontsize=9)
                if j == 0:
                    ax_s.set_ylabel("Validation Subspace Loss", fontsize=9.5)
                ax_s.set_xlim(args.start_epoch, int(rc["epoch"][-1]) + 1)
                ax_s.legend(fontsize=7.5, loc="upper right")

            fig.suptitle(
                f"Loss Component Breakdown (RMSPE vs Subspace Proj): {sched_title} | "
                f"seed=1234 | Epoch {args.start_epoch}..80",
                fontsize=12,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.955])
            fig.savefig(png_comp, dpi=150, bbox_inches="tight")
            plt.close(fig)

    print(f"[plot1] {png_all}")
    if rep_us:
        print(f"[plot2] {png_comp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
