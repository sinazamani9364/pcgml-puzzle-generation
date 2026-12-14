"""Proof-of-concept figures and metrics: requested vs measured difficulty, and validity.

    python scripts/plot_poc.py --name poc

Inputs:  outputs/generated/<name>_summary.json, outputs/verifier/<name>_<system>/,
         outputs/difficulty/<name>_<system>_scored.jsonl, outputs/difficulty/model.json
Outputs: outputs/figures/<name>_difficulty.png, <name>_validity.png, <name>_metrics.json,
         <name>_ladder.png, <name>_ladder_coverage.png

Two difficulty measures, both reported in <name>_metrics.json:
  - PoC (Nov 17): the logistic difficulty model's predicted probability that a human team finds
    the group (lower = harder); tiers are that probability's OCW-train quartiles. Kept so the
    progress-presentation numbers stay reproducible ("systems.<s>.*").
  - Current: the solver-ladder tier (conngen.difficulty.ladder), "systems.<s>.ladder".
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conngen.difficulty.ladder import ladder_tier  # noqa: E402
from conngen.difficulty.model import DifficultyModel  # noqa: E402

SYSTEMS = {"gen": "Fine-tuned (stage 1)", "qwen8b": "Base Qwen3-8B, one-step prompt (B2)"}
# Reference palette (dataviz skill, references/palette.md): categorical slots in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = {"gen": "o", "qwen8b": "s"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def boot_mean_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    means = [rng.choice(x, size=len(x)).mean() for _ in range(n)]
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def ladder_metrics(groups: list[dict]) -> dict:
    """Requested tier vs solver-ladder tier for groups that carry solver features."""
    from scipy.stats import spearmanr

    pairs = [(g["requested_tier"], ladder_tier(g["features"])) for g in groups]
    pairs = [(r, m) for r, m in pairs if m is not None]
    req = np.array([r for r, _ in pairs])
    meas = np.array([m for _, m in pairs])
    rho = spearmanr(req, meas)
    return {
        "groups": len(pairs),
        "spearman_requested_vs_measured": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
        "exact_tier_match": float(np.mean(req == meas)),
        "mean_abs_tier_error": float(np.mean(np.abs(req - meas))),
        "measured_tier_share": {f"T{t}": float(np.mean(meas == t)) for t in (1, 2, 3, 4)},
        "mean_measured_by_requested": {f"T{t}": float(meas[req == t].mean()) for t in (1, 2, 3, 4) if (req == t).any()},
        "requested_to_measured": {f"T{a}": {f"T{b}": int(((req == a) & (meas == b)).sum()) for b in (1, 2, 3, 4)} for a in (1, 2, 3, 4)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="poc")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    model = DifficultyModel.load(ROOT / "outputs" / "difficulty" / "model.json")
    gen_summary = json.loads((ROOT / "outputs" / "generated" / f"{args.name}_summary.json").read_text())
    n_req = gen_summary["requests"]

    metrics: dict = {"requests": n_req, "tier_cuts": model.cuts, "systems": {}}
    groups: dict[str, list[dict]] = {}
    puzzles: dict[str, list[dict]] = {}
    for sys_ in SYSTEMS:
        P = [json.loads(l) for l in (ROOT / "outputs" / "difficulty" / f"{args.name}_{sys_}_scored.jsonl").read_text().splitlines()]
        puzzles[sys_] = P
        groups[sys_] = [g for p in P for g in p["groups"]]
        verdicts = Counter()
        for l in (ROOT / "outputs" / "verifier" / f"{args.name}_{sys_}" / "results.jsonl").read_text().splitlines():
            verdicts[json.loads(l)["reason"]] += 0  # keep key order stable
        res = {json.loads(l)["id"]: json.loads(l)["reason"] for l in (ROOT / "outputs" / "verifier" / f"{args.name}_{sys_}" / "results.jsonl").read_text().splitlines()}
        verdicts = Counter(res.values())
        req = np.array([g["requested_tier"] for g in groups[sys_]])
        tier = np.array([g["tier"] for g in groups[sys_]])
        p = np.array([g["p_found"] for g in groups[sys_]])
        rho = spearmanr(req, -p)
        pairs = []
        for pz in P:
            gs = pz["groups"]
            for i in range(4):
                for j in range(i + 1, 4):
                    if gs[i]["requested_tier"] != gs[j]["requested_tier"]:
                        pairs.append((gs[i]["p_found"] > gs[j]["p_found"]) == (gs[i]["requested_tier"] < gs[j]["requested_tier"]))
        herr = Counter((pz["request"]["herrings"], pz["misdirection"]) for pz in P)
        metrics["systems"][sys_] = {
            "label": SYSTEMS[sys_],
            "candidates_after_cheap_checks": gen_summary[sys_]["kept"],
            "cheap_check_rejects": gen_summary[sys_]["rejected"],
            "verifier": dict(verdicts),
            "valid_per_100_requests": 100 * verdicts.get("ok", 0) / n_req,
            "groups_scored": int(len(req)),
            "spearman_requested_tier_vs_difficulty": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
            "exact_tier_match": float(np.mean(req == tier)),
            "mean_abs_tier_error": float(np.mean(np.abs(req - tier))),
            "within_puzzle_order_agreement": float(np.mean(pairs)) if pairs else None,
            "measured_tier_share": {f"T{t}": float(np.mean(tier == t)) for t in (1, 2, 3, 4)},
            "misdirection_exact_match": sum(v for (a, b), v in herr.items() if a == b) / max(len(P), 1),
            "misdirection_requested_to_measured": {a: {b: herr[(a, b)] for b in ("none", "low", "high")} for a in ("none", "low", "high")},
            "ladder": ladder_metrics(groups[sys_]),
        }
    ocw_tiers = [ladder_tier(json.loads(l)) for l in (ROOT / "outputs" / "difficulty" / "groups.jsonl").read_text().splitlines()]
    ocw_tiers = np.array([t for t in ocw_tiers if t is not None])
    metrics["ocw_ladder_share"] = {f"T{t}": float(np.mean(ocw_tiers == t)) for t in (1, 2, 3, 4)}

    # ---- Figure 1: requested tier vs measured difficulty (mean predicted find probability, 95% CI)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    lo, hi = 0.45, 1.0
    cuts = [hi] + list(model.cuts) + [lo]
    for t in range(4):  # recessive tier bands from the OCW-train quartiles
        if t % 2 == 0:
            ax.axhspan(cuts[t + 1], cuts[t], color=GRID, alpha=0.45, lw=0, zorder=0)
        ax.text(4.42, (cuts[t] + cuts[t + 1]) / 2, f"T{t + 1}", va="center", ha="left", fontsize=9, color=INK2)
    xs = np.array([1, 2, 3, 4])
    for k, (sys_, label) in enumerate(SYSTEMS.items()):
        stats = [boot_mean_ci([g["p_found"] for g in groups[sys_] if g["requested_tier"] == t]) for t in xs]
        m = np.array([s[0] for s in stats])
        err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
        off = (k - 0.5) * 0.12
        rho = metrics["systems"][sys_]["spearman_requested_tier_vs_difficulty"]["rho"]
        ax.errorbar(xs + off, m, yerr=err, color=SERIES[k], lw=2, marker=MARKERS[sys_], ms=8,
                    mec=SURFACE, mew=2, capsize=0, elinewidth=1.5, label=f"{label}  (Spearman ρ = {rho:.2f})", zorder=3)
    ax.set_xticks(xs, [f"T{t}" for t in xs])
    ax.set_xlim(0.7, 4.6)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Requested tier (T1 easiest, T4 hardest)")
    ax.set_ylabel("Predicted human find probability\n(lower = harder)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_title("Requested vs measured group difficulty", loc="left", fontsize=12, color=INK, pad=30)
    ax.text(0, 1.02, f"Mean per requested tier, 95% bootstrap CI. Bands: tiers T1-T4 (OCW-train quartiles).\n{n_req} requests per system; groups of puzzles that passed the verifier.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_difficulty.png", facecolor=SURFACE)
    plt.close(fig)

    # ---- Figure 2: what happens to 200 requests, per system (stacked horizontal bars)
    cats = [
        ("Valid (passes verifier)", lambda s: metrics["systems"][s]["verifier"].get("ok", 0)),
        ("Fails verifier", lambda s: sum(v for k, v in metrics["systems"][s]["verifier"].items() if k != "ok")),
        ("Duplicate / overlapping words", lambda s: sum(v for k, v in gen_summary[s]["rejected"].items() if k in ("duplicate word", "contains another word", "empty or overlong word", "duplicate connection"))),
        ("Copies an OCW group", lambda s: gen_summary[s]["rejected"].get("near-copy of an OCW group", 0)),
        ("Unparseable", lambda s: sum(v for k, v in gen_summary[s]["rejected"].items() if k == "unparseable" or k.startswith("error"))),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ys = np.arange(len(SYSTEMS))[::-1]
    for y, sys_ in zip(ys, SYSTEMS):
        left = 0
        for k, (name, f) in enumerate(cats):
            v = f(sys_)
            if v:
                ax.barh(y, v - 0.6, left=left + 0.3, height=0.55, color=SERIES[k], lw=0, label=name if y == ys[0] else None)
                if v >= 12:
                    ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=9, color="white" if k in (0, 1) else INK)
            left += v
    ax.set_yticks(ys, ["Fine-tuned\n(stage 1)", "Base (B2)"])
    ax.set_xlim(0, n_req)
    ax.set_xlabel(f"Outcome of {n_req} difficulty requests")
    ax.set_title("Validity per request", loc="left", fontsize=12, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_validity.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: requested tier vs solver-ladder tier (mean, 95% CI), diagonal = perfect control
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.plot([0.8, 4.2], [0.8, 4.2], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(3.62, 3.3, "perfect control", ha="left", va="top", fontsize=8, color=INK2)
    for k, (sys_, label) in enumerate(SYSTEMS.items()):
        pairs = [(g["requested_tier"], ladder_tier(g["features"])) for g in groups[sys_]]
        stats = [boot_mean_ci([m for r, m in pairs if r == t and m is not None]) for t in xs]
        m = np.array([s[0] for s in stats])
        err = np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]])
        off = (k - 0.5) * 0.12
        rho = metrics["systems"][sys_]["ladder"]["spearman_requested_vs_measured"]["rho"]
        ax.errorbar(xs + off, m, yerr=err, color=SERIES[k], lw=2, marker=MARKERS[sys_], ms=8,
                    mec=SURFACE, mew=2, capsize=0, elinewidth=1.5, label=f"{label}  (Spearman ρ = {rho:.2f})", zorder=3)
    ax.set_xticks(xs, [f"T{t}" for t in xs])
    ax.set_yticks(xs, [f"T{t}" for t in xs])
    ax.set_xlim(0.7, 4.3)
    ax.set_ylim(0.8, 4.2)
    ax.set_xlabel("Requested tier (T1 easiest, T4 hardest)")
    ax.set_ylabel("Measured tier (solver ladder)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_title("Requested vs measured group difficulty (solver ladder)", loc="left", fontsize=12, color=INK, pad=30)
    ax.text(0, 1.02, "Mean measured tier per requested tier, 95% bootstrap CI. Measured tier = first solver that finds the group:\nT1 Qwen2.5-3B, T2 Llama-3.1-8B, T3 Qwen2.5-32B, T4 none. Groups of puzzles that passed the verifier.",
            transform=ax.transAxes, fontsize=8, color=INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_ladder.png", facecolor=SURFACE)
    plt.close(fig)

    # ---- Figure 4: share of groups at each ladder tier (OCW for reference), sequential blue ramp
    RAMP = ["#c9dcf4", "#8cb6ea", "#2a78d6", "#174c8f"]
    rows = [("OCW (human-made)", metrics["ocw_ladder_share"])] + [
        (lab.replace(", one-step prompt", ""), metrics["systems"][s]["ladder"]["measured_tier_share"]) for s, lab in SYSTEMS.items()
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ys = np.arange(len(rows))[::-1]
    for y, (lab, share) in zip(ys, rows):
        left = 0.0
        for k, t in enumerate(("T1", "T2", "T3", "T4")):
            v = 100 * share[t]
            if v:
                ax.barh(y, v - 0.4, left=left + 0.2, height=0.55, color=RAMP[k], lw=0, label=f"{t}" if y == ys[0] else None)
                if v >= 7:
                    ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white" if k >= 2 else INK)
            left += v
    ax.set_yticks(ys, [lab for lab, _ in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of groups (%) at each measured tier (solver ladder)")
    ax.set_title("Difficulty range covered", loc="left", fontsize=12, color=INK)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=4, frameon=False, fontsize=8, labelcolor=INK,
              title="T1 easiest ... T4 no solver finds it", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_ladder_coverage.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    (out / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({s: {k: v for k, v in m.items() if k in ("valid_per_100_requests", "spearman_requested_tier_vs_difficulty", "exact_tier_match", "mean_abs_tier_error", "within_puzzle_order_agreement", "misdirection_exact_match", "measured_tier_share")} for s, m in metrics["systems"].items()}, indent=2))


if __name__ == "__main__":
    main()
