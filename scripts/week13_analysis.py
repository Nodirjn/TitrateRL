"""Week 13 analyses (RQ3 and secondary outcomes) on top of the full-protocol evaluation.

1. Outcomes by insulin-sensitivity tertile (primary agent vs Treat-to-Target), from the
   committed per-patient results.
2. Dose behaviour: how the agent and Treat-to-Target change the dose at matched fasting
   glucose, by tertile (new simulations, 30 test patients x 3 scenarios, 5 seeds).
3. Generalization gap: full-period TIR on training, validation and test patients.
4. Secondary outcomes: time to target, dose burden, overbasalization, nocturnal lows.

Writes docs/results/week13/ (CSV, report.md, figures). Run:
    python scripts/week13_analysis.py            # about 10 minutes on one core
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from titraterl.cohort import default_cohort
from titraterl.evaluation import evaluate
from titraterl.evaluation.runner import per_patient, pool_training_seeds
from titraterl.policies import TreatToTarget
from titraterl.policies.sb3 import SB3Policy

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FPG_BINS = [0, 90, 100, 110, 130, 160, 1000]
FPG_LABELS = ["<90", "90-100", "100-110", "110-130", "130-160", ">=160"]


def agents(cfg: str = "ppo_rstar_shield", shield: bool = True) -> list[SB3Policy]:
    return [
        SB3Policy.load(
            ROOT / "models" / "full" / f"{cfg}_s{s}" / "best_model.zip",
            policy_id=f"{cfg}_s{s}",
            shield=shield,
        )
        for s in range(5)
    ]


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------- 1. tertiles
def by_tertile() -> pd.DataFrame:
    pp = pd.read_csv(RES / "test_full" / "per_patient.csv")
    cols = ["maintenance_tir", "full_tbr70", "final_dose_u_per_kg", "time_to_target_days"]
    rows = []
    for pol in ("ppo_rstar_shield", "b2_treat_to_target"):
        for t in (1, 2, 3):
            sub = pp[(pp.policy_id == pol) & (pp.si_tertile == t)]
            rows.append({"policy_id": pol, "si_tertile": t, "n": len(sub), **sub[cols].median().to_dict()})
    a = pp[pp.policy_id == "ppo_rstar_shield"].set_index("patient_id")
    b = pp[pp.policy_id == "b2_treat_to_target"].set_index("patient_id")
    diff = (a.maintenance_tir - b.maintenance_tir).rename("tir_gain")
    tert = a.si_tertile
    for t in (1, 2, 3):
        d = diff[tert == t]
        rows.append(
            {
                "policy_id": "gain_vs_b2",
                "si_tertile": t,
                "n": len(d),
                "maintenance_tir": d.median(),
                "share_patients_gain_pos": float((d > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 2. dose behaviour
def dose_behaviour(n_scenarios: int) -> pd.DataFrame:
    cohort = default_cohort()
    test = cohort.split("test")
    rows = []
    for pol in [*agents(), TreatToTarget()]:
        _, results = evaluate([pol], cohort, test, n_scenarios, base_seed=7, keep_records=True)
        group = "ppo_rstar_shield" if pol.policy_id.startswith("ppo") else "b2_treat_to_target"
        tert = {p.patient_id: p.si_tertile for p in test}
        for res in results:
            rec = res.records
            for i in range(1, len(rec)):
                rows.append(
                    {
                        "policy": group,
                        "policy_id": pol.policy_id,
                        "patient_id": res.patient_id,
                        "si_tertile": tert[res.patient_id],
                        "day": rec[i].day,
                        "fasting_smbg": rec[i - 1].fasting_smbg,
                        "dose_change_u": rec[i].applied_u,
                        "dose_u": rec[i].dose_u,
                    }
                )
    return pd.DataFrame(rows)


def dose_summary(dd: pd.DataFrame) -> pd.DataFrame:
    dd = dd.copy()
    dd["fpg_bin"] = pd.cut(dd.fasting_smbg, FPG_BINS, labels=FPG_LABELS, right=False)
    # weekly-equivalent titration rate: mean daily change x 7
    g = dd.groupby(["policy", "si_tertile", "fpg_bin"], observed=True)
    out = g.agg(
        n_days=("dose_change_u", "size"), mean_change_u_per_day=("dose_change_u", "mean")
    ).reset_index()
    out["u_per_week"] = 7 * out.mean_change_u_per_day
    return out


def fig_dose(summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    x = np.arange(len(FPG_LABELS))
    for ax, pol, title in zip(
        axes,
        ("ppo_rstar_shield", "b2_treat_to_target"),
        ("PPO R* + shield", "Treat-to-Target (B2)"),
        strict=True,
    ):
        for t, col, name in ((1, BLUE, "low ρSI"), (2, ORANGE, "mid ρSI"), (3, AQUA, "high ρSI")):
            s = summary[(summary.policy == pol) & (summary.si_tertile == t)].set_index("fpg_bin")
            y = [
                s.u_per_week.get(lab, np.nan) if s.n_days.get(lab, 0) >= 30 else np.nan for lab in FPG_LABELS
            ]
            ax.plot(x, y, color=col, lw=2, marker="o", ms=4, label=name)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, FPG_LABELS, rotation=30)
        ax.set_xlabel("Previous fasting glucose (mg/dL)", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("Mean dose change (U/week)", fontsize=8, color=INK)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Dose change by fasting glucose and insulin-sensitivity tertile (test, in silico)", fontsize=9
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_trajectory(dd: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for pol, col, name in (
        ("ppo_rstar_shield", BLUE, "PPO R* + shield"),
        ("b2_treat_to_target", ORANGE, "B2"),
    ):
        s = dd[dd.policy == pol].groupby("day").dose_u.median()
        q1 = dd[dd.policy == pol].groupby("day").dose_u.quantile(0.25)
        q3 = dd[dd.policy == pol].groupby("day").dose_u.quantile(0.75)
        ax.fill_between(s.index / 7, q1, q3, color=col, alpha=0.15, lw=0)
        ax.plot(s.index / 7, s, color=col, lw=2, label=name)
    ax.set_xlabel("Week", fontsize=8, color=INK)
    ax.set_ylabel("Basal dose (U)", fontsize=8, color=INK)
    ax.set_xlim(0, 24.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Median basal dose, IQR band (test, in silico)", fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


PREREG_BINS = [100, 130, 180, 1000]
PREREG_LABELS = ["100-130", "130-180", ">180"]


def boot_diff(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Difference of means a - b with a 95 % bootstrap CI (patients resampled within groups)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan"), float("nan")
    reps = rng.choice(a, (n, len(a))).mean(1) - rng.choice(b, (n, len(b))).mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def so3_dose_test(dd: pd.DataFrame) -> pd.DataFrame:
    """SO3 (ii): lowest minus highest rho_SI tertile in mean dose change at matched fasting glucose.

    Unit of analysis: patient (mean daily change over all seeds and scenarios in that bin, x 7 = U/week).
    """
    dd = dd.copy()
    dd["bin"] = pd.cut(dd.fasting_smbg, PREREG_BINS, labels=PREREG_LABELS, right=False)
    pm = (
        dd.dropna(subset=["bin"])
        .groupby(["policy", "patient_id", "si_tertile", "bin"], observed=True)
        .dose_change_u.mean()
        .mul(7)
        .reset_index(name="u_per_week")
    )
    rows = []
    for pol in ("ppo_rstar_shield", "b2_treat_to_target"):
        for lab in PREREG_LABELS:
            s = pm[(pm.policy == pol) & (pm.bin == lab)]
            low, high = s[s.si_tertile == 1].u_per_week, s[s.si_tertile == 3].u_per_week
            d, lo, hi = boot_diff(low.to_numpy(), high.to_numpy())
            rows.append(
                {
                    "policy": pol,
                    "fasting_bin": lab,
                    "n_low": len(low),
                    "n_high": len(high),
                    "low_si_u_per_week": low.mean(),
                    "high_si_u_per_week": high.mean(),
                    "diff": d,
                    "ci_low": lo,
                    "ci_high": hi,
                    "ci_excludes_zero": bool(lo > 0 or hi < 0),
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 3. generalization
def generalization(n_scenarios_train: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full-period TIR and TBR<70 on train, validation and test patients (SO3 iii)."""
    cohort = default_cohort()
    test_pp = pd.read_csv(RES / "test_full" / "per_patient_by_seed.csv")
    rows, train_pp = [], []
    for cfg, shield in (("ppo_r1", False), ("ppo_r2", False), ("ppo_r3", False), ("ppo_rstar_shield", True)):
        for s, pol in enumerate(agents(cfg, shield)):
            sel = json.loads((ROOT / "models" / "full" / f"{cfg}_s{s}" / "selection.json").read_text())[
                "best"
            ]
            df, _ = evaluate([pol], cohort, cohort.split("train"), n_scenarios_train, base_seed=101)
            tr = per_patient(df)
            tr["config"] = cfg
            train_pp.append(tr)
            te = test_pp[test_pp.policy_id == f"{cfg}_s{s}"]
            rows.append(
                {
                    "config": cfg,
                    "seed": s,
                    "train_full_tir": float(np.median(tr.full_tir)),
                    "val_full_tir": sel["median_tir"],
                    "test_full_tir": float(np.median(te.full_tir)),
                    "train_full_tbr70": float(np.median(tr.full_tbr70)),
                    "val_full_tbr70": sel["median_tbr70"],
                    "test_full_tbr70": float(np.median(te.full_tbr70)),
                }
            )
    seeds = pd.DataFrame(rows)
    # gap with CI: per-patient values averaged over seeds, test minus train, patients resampled
    trp = (
        pd.concat(train_pp).groupby(["config", "patient_id"])[["full_tir", "full_tbr70"]].mean().reset_index()
    )
    tep = test_pp.assign(config=test_pp.policy_id.str.replace(r"_s\d+$", "", regex=True))
    tep = tep.groupby(["config", "patient_id"])[["full_tir", "full_tbr70"]].mean().reset_index()
    gaps = []
    for cfg in seeds.config.unique():
        for m in ("full_tir", "full_tbr70"):
            d, lo, hi = boot_diff(tep[tep.config == cfg][m].to_numpy(), trp[trp.config == cfg][m].to_numpy())
            gaps.append({"config": cfg, "metric": m, "test_minus_train": d, "ci_low": lo, "ci_high": hi})
    return seeds, pd.DataFrame(gaps)


# ----------------------------------------------------------------------------- 4. secondary
def secondary() -> pd.DataFrame:
    pp = pool_training_seeds(pd.read_csv(RES / "test_full" / "per_patient_by_seed.csv"))
    pp = per_patient(pp) if "scenario_index" in pp.columns else pp
    base = pd.read_csv(RES / "test_full" / "per_patient.csv")
    cols = [
        "time_to_target_days",
        "dose_changes_per_week",
        "final_dose_u_per_kg",
        "overbasalization_dose",
        "nocturnal_tbr70",
        "full_gmi",
        "full_tar250",
        "shield_rate",
    ]
    cols = [c for c in cols if c in base.columns]
    return base.groupby("policy_id")[cols].median().reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=3, help="scenarios per test patient (dose behaviour)")
    ap.add_argument("--train-scenarios", type=int, default=2, help="scenarios per training patient")
    ap.add_argument("--out", type=Path, default=RES / "week13")
    args = ap.parse_args()
    out = args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)

    tert = by_tertile()
    tert.to_csv(out / "by_tertile.csv", index=False)
    sec = secondary()
    sec.to_csv(out / "secondary.csv", index=False)
    print("tertiles and secondary outcomes done", flush=True)

    dd = dose_behaviour(args.scenarios)
    dsum = dose_summary(dd)
    dsum.to_csv(out / "dose_by_fpg_tertile.csv", index=False)
    dd.to_parquet(out / "dose_days.parquet", index=False)
    so3 = so3_dose_test(dd)
    so3.to_csv(out / "so3_dose_test.csv", index=False)
    final = dd[dd.day == dd.day.max()].groupby(["policy", "si_tertile"]).dose_u.median().unstack()
    final.to_csv(out / "final_dose_by_tertile.csv")
    fig_dose(dsum, out / "figures" / "dose_by_fpg_tertile.png")
    fig_trajectory(dd, out / "figures" / "dose_trajectory.png")
    print("dose behaviour done", flush=True)

    gen, gaps = generalization(args.train_scenarios)
    gen.to_csv(out / "generalization.csv", index=False)
    gaps.to_csv(out / "generalization_gap.csv", index=False)
    print("generalization done", flush=True)

    g = gen.groupby("config").median(numeric_only=True).drop(columns="seed")
    lines = [
        "# Week 13 analyses (in silico)",
        "",
        "## Maintenance TIR by insulin-sensitivity tertile (median)",
        "",
        "Tertile 1 = lowest insulin sensitivity (most insulin resistant).",
        "",
        tert.to_markdown(index=False, floatfmt=".3f"),
        "",
        "## Final dose (U) by tertile, median",
        "",
        final.to_markdown(floatfmt=".1f"),
        "",
        "## Generalization: full-period TIR (median over patients, median over 5 seeds)",
        "",
        g.to_markdown(floatfmt=".3f"),
        "",
        "## SO3 (ii): dose change at matched fasting glucose, lowest minus highest rho_SI tertile (U/week)",
        "",
        so3.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## SO3 (iii): generalization gap, test minus training patients (mean, 95 % bootstrap CI)",
        "",
        gaps.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Secondary outcomes on the test cohort (median per patient)",
        "",
        sec.to_markdown(index=False, floatfmt=".3f"),
        "",
        "Figures: `figures/dose_by_fpg_tertile.png`, `figures/dose_trajectory.png`.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
