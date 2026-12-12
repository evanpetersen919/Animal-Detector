"""Analyse one experiment session (tables + figures).
Usage: python experiments/analyze.py experiments/results/<session>"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import COMPONENTS, COMPONENT_LABELS

# Lambda price, rough estimate
PRICE_GB_S = 0.0000166667
PRICE_REQ = 0.20 / 1e6


def pct(x, q):
    return float(np.percentile(x, q))


def observed_concurrency(g):
    # peak and average parallel images
    iv = list(zip(g["handler_start_ms"], g["done_ms"]))
    pts = sorted({x for p in iv for x in p})
    peak = max(sum(1 for a, b in iv if a <= p < b) for p in pts)
    span = max(b for _, b in iv) - min(a for a, _ in iv)
    mean = sum(b - a for a, b in iv) / span if span else float("nan")
    return peak, mean


def per_run_table(raw, runs):
    rows = []
    for (arm, run), g in raw.groupby(["arm", "run"]):
        peak, mean_conc = observed_concurrency(g)
        meta = runs[(runs.arm == arm) & (runs.run == run)].iloc[0]
        n_ok = len(g)
        wall = meta["wall_s"]
        gb_s = ((g["done_ms"] - g["handler_start_ms"]).sum() / 1000.0) * (g["memory_mb"].iloc[0] / 1024.0)
        rows.append({
            "arm": arm, "run": run, "n": n_ok, "n_expected": int(meta["n_expected"]), "n_dlq": int(meta["n_dlq"]),
            "p50_s": pct(g["e2e_ms"], 50) / 1000, "p95_s": pct(g["e2e_ms"], 95) / 1000,
            "max_s": g["e2e_ms"].max() / 1000, "wall_s": wall,
            "throughput_img_s": n_ok / wall if wall else np.nan,
            "cold_frac": float(g["cold_start"].astype(str).str.lower().eq("true").mean()),
            "obs_peak_conc": peak, "obs_mean_conc": round(mean_conc, 2),
            "infer_p50_s": pct(g["infer_ms"], 50) / 1000,
            "cost_usd_per_1000": ((gb_s * PRICE_GB_S) + n_ok * PRICE_REQ) / n_ok * 1000,
        })
    return pd.DataFrame(rows).sort_values(["arm", "run"]).reset_index(drop=True)


def bootstrap_reduction(base, treat, metric="p95_s", n=10000, seed=1):
    # percent drop with bootstrap CI
    rng = np.random.default_rng(seed)
    b, t = base[metric].to_numpy(), treat[metric].to_numpy()
    red = 1 - t.mean() / b.mean()
    # resample runs
    boots = [1 - rng.choice(t, len(t)).mean() / rng.choice(b, len(b)).mean() for _ in range(n)]
    return red, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fig_spread(per_run, out, metric):
    arms = sorted(per_run.arm.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, m, title in zip(axes, ["p50_s", "p95_s"], ["p50 latency per run", "p95 latency per run"]):
        data = [per_run[per_run.arm == a][m].to_numpy() for a in arms]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(arms) + 1))
        ax.set_xticklabels([str(a) for a in arms])
        for i, d in enumerate(data, 1):
            ax.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d, s=22, alpha=0.8, zorder=3)
        ax.set_xlabel("max concurrency (arm)")
        ax.set_ylabel("seconds (S3 upload event -> result stored)")
        ax.set_title(title + " (each dot = one run)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig1_run_to_run_spread.png", dpi=150)
    plt.close(fig)


def fig_ecdf(raw, out):
    arms = sorted(raw.arm.unique())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for ci, a in enumerate(arms):
        for run, g in raw[raw.arm == a].groupby("run"):
            x = np.sort(g["e2e_ms"].to_numpy()) / 1000
            ax.step(x, np.arange(1, len(x) + 1) / len(x), color=colors[ci % len(colors)], alpha=0.45, lw=1)
        ax.plot([], [], color=colors[ci % len(colors)], label=f"{a} concurrent")
    ax.axhline(0.95, color="k", ls=":", lw=1)
    ax.text(ax.get_xlim()[0], 0.955, "p95", fontsize=8)
    ax.set_xlabel("end-to-end latency (s)")
    ax.set_ylabel("fraction of images done")
    ax.set_title("Latency ECDF (one thin line per run)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig2_latency_ecdf.png", dpi=150)
    plt.close(fig)


def fig_breakdown(raw, out):
    arms = sorted(raw.arm.unique())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bottom = np.zeros(len(arms))
    for comp in COMPONENTS:
        # means add up to the total
        vals = np.array([raw[raw.arm == a][comp].mean() / 1000 for a in arms])
        ax.bar([str(a) for a in arms], vals, bottom=bottom, label=COMPONENT_LABELS[comp])
        bottom += vals
    ax.set_xlabel("max concurrency (arm)")
    ax.set_ylabel("mean seconds per image")
    ax.set_title("Where the time goes (mean of each component)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig3_latency_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_throughput(per_run, out):
    arms = sorted(per_run.arm.unique())
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, a in enumerate(arms, 1):
        d = per_run[per_run.arm == a].throughput_img_s.to_numpy()
        ax.errorbar(i, d.mean(), yerr=d.std(ddof=1) if len(d) > 1 else 0, fmt="o", capsize=5, color="C0")
        ax.scatter(np.full(len(d), i) + np.linspace(-0.08, 0.08, len(d)), d, s=18, color="C1", alpha=0.7, zorder=3)
    ax.set_xticks(range(1, len(arms) + 1))
    ax.set_xticklabels([str(a) for a in arms])
    ax.set_xlabel("max concurrency (arm)")
    ax.set_ylabel("images / second")
    ax.set_title("Throughput (mean +/- SD; dots = runs)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig4_throughput.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--threshold", type=float, default=0.60, help="required fractional p95 reduction (hypothesis)")
    ap.add_argument("--metric", default="p95_s", choices=["p95_s", "p50_s"])
    a = ap.parse_args()

    sd = Path(a.session)
    raw = pd.read_csv(sd / "raw.csv")
    runs = pd.read_csv(sd / "runs.csv")
    fig_dir = sd / "figures"
    fig_dir.mkdir(exist_ok=True)

    per_run = per_run_table(raw, runs)
    per_run.to_csv(sd / "per_run.csv", index=False)

    arms = sorted(per_run.arm.unique())
    arm_rows = []
    for ar in arms:
        pr = per_run[per_run.arm == ar]
        g = raw[raw.arm == ar]
        arm_rows.append({
            "arm": ar, "runs": len(pr), "images": len(g),
            "pooled_p50_s": pct(g.e2e_ms, 50) / 1000, "pooled_p95_s": pct(g.e2e_ms, 95) / 1000,
            "run_p95_mean_s": pr.p95_s.mean(), "run_p95_sd_s": pr.p95_s.std(ddof=1) if len(pr) > 1 else np.nan,
            "run_p95_min_s": pr.p95_s.min(), "run_p95_max_s": pr.p95_s.max(),
            "run_p50_mean_s": pr.p50_s.mean(), "run_p50_sd_s": pr.p50_s.std(ddof=1) if len(pr) > 1 else np.nan,
            "throughput_mean": pr.throughput_img_s.mean(), "throughput_sd": pr.throughput_img_s.std(ddof=1) if len(pr) > 1 else np.nan,
            "obs_peak_conc_max": pr.obs_peak_conc.max(), "obs_mean_conc": pr.obs_mean_conc.mean(),
            "cold_frac": pr.cold_frac.mean(), "failed_images": int((pr.n_expected - pr.n).sum()),
            "cost_per_1000_usd_est": pr.cost_usd_per_1000.mean(),
        })
    per_arm = pd.DataFrame(arm_rows)
    per_arm.to_csv(sd / "per_arm.csv", index=False)

    fig_spread(per_run, fig_dir, a.metric)
    fig_ecdf(raw, fig_dir)
    fig_breakdown(raw, fig_dir)
    fig_throughput(per_run, fig_dir)

    # highest vs lowest setting
    base, top = arms[0], arms[-1]
    red, lo, hi = bootstrap_reduction(per_run[per_run.arm == base], per_run[per_run.arm == top], a.metric)
    if lo >= a.threshold:
        verdict = "SUPPORTED"
    elif hi < a.threshold:
        verdict = "REFUTED"
    else:
        verdict = "CONDITIONAL / INCONCLUSIVE (the 95% CI straddles the threshold)"

    md = [f"# Analysis of {sd.name}", "",
          f"Hypothesis test: **{a.metric}** at {top} concurrent vs {base} (baseline), threshold = {a.threshold:.0%} reduction.", "",
          f"- Observed reduction of the mean per-run {a.metric}: **{red:.1%}** (bootstrap 95% CI over runs: {lo:.1%} to {hi:.1%})",
          f"- Verdict: **{verdict}**", "",
          "## Per arm (latency = S3 upload event -> result stored)", "",
          per_arm.round(3).to_markdown(index=False), "",
          "## Per run", "", per_run.round(3).to_markdown(index=False), "",
          "## Figures", "",
          "- figures/fig1_run_to_run_spread.png: per-run p50 and p95 by arm (run-to-run spread)",
          "- figures/fig2_latency_ecdf.png: latency distribution, one line per run",
          "- figures/fig3_latency_breakdown.png: where the time goes (queue vs cold start vs inference ...)",
          "- figures/fig4_throughput.png: throughput by arm", "",
          "## Notes / threats to validity (complete these in the report)", "",
          "- Few runs per arm: the CI is wide; report it, do not hide it.",
          "- The SQS max-concurrency setting is not a hard cap (see obs_peak_conc / obs_mean_conc); the arms are the "
          "configured setting, and the achieved concurrency is reported alongside.",
          "- Clock skew between S3, SQS and Lambda timestamps is not measured (all AWS-side, usually a few ms).",
          "- done_ms is taken just before the DynamoDB write (a few ms short of true end).",
          "- Cost is a lower-bound estimate (excludes init/model load billing and CloudWatch).",
          "- Single region, single account, fixed 100-image set; results may not generalise.",
          ]
    (sd / "analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:8]))
    print(f"\nWrote {sd / 'analysis.md'} and figures in {fig_dir}")


if __name__ == "__main__":
    main()
