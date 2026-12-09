"""Print what TitrateRL did and what it found, then re-run the final agents live.

Run in PyCharm (right click -> Run) or in a terminal::

    python scripts/show_results.py            # summary + live check on 5 test patients
    python scripts/show_results.py --no-live  # summary only (instant)

Part 1 reads the committed results in docs/results/ (the full evaluation took about 20 minutes).
Part 2 loads the trained agents from models/full/ and simulates them right now, so anyone can see
that the models are real and give results close to the report.
In silico research only, not medical advice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"

NAMES = {
    "ppo_r1": "PPO R1 (no shield)",
    "ppo_r2": "PPO R2 (no shield)",
    "ppo_r3": "PPO R3 (no shield)",
    "ppo_rstar_shield": "PPO R* + shield (PRIMARY)",
    "b0_fixed": "B0 fixed dose",
    "b1_atlantus": "B1 AT.LANTUS",
    "b2_treat_to_target": "B2 Treat-to-Target",
    "b3_insight": "B3 INSIGHT",
}


def header(text: str) -> None:
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def cohort_part() -> None:
    from titraterl.cohort import default_cohort

    header("1. Virtual cohort")
    cohort = default_cohort()
    for split in ("train", "val", "test"):
        print(f"  {split:<6} {len(cohort.split(split)):>3} patients")
    print("  total  150 patients, seed 2026, split stratified by insulin sensitivity")


def selection_part() -> None:
    header("2. Training: 20 PPO runs, reward selection on validation patients")
    sel = json.loads((RES / "reward_selection_full.json").read_text())
    print(f"  {'reward':<8}{'seeds':>6}{'val TIR':>10}{'meet hypo targets':>20}")
    for name, r in sel["rewards"].items():
        tir, share = 100 * r["median_tir"], 100 * r["share_meeting_targets"]
        print(f"  {name:<8}{r['n_seeds']:>6}{tir:>9.1f}%{share:>19.0f}%")
    print(f"  -> selected R* = {sel['selected'].upper()} (pre-registered rule)")


def table(folder: str, title: str) -> None:
    header(title)
    ci = pd.read_csv(RES / folder / "ci_table.csv").set_index("policy_id")
    ci = ci.sort_values("maintenance_tir_median", ascending=False)
    print(f"  {'policy':<28}{'TIR wk21-24 (95% CI)':>24}{'TBR<70':>9}{'meet targets':>14}")
    for pid, r in ci.iterrows():
        tir = (
            f"{100 * r.maintenance_tir_median:.1f} "
            f"({100 * r.maintenance_tir_ci_low:.1f}-{100 * r.maintenance_tir_ci_high:.1f})"
        )
        print(
            f"  {NAMES.get(pid, pid):<28}{tir:>24}{100 * r.full_tbr70_median:>8.1f}%"
            f"{100 * r.share_meeting_targets:>13.0f}%"
        )


def hypotheses_part() -> None:
    header("4. Hypotheses (criteria fixed before seeing test data)")
    h1 = json.loads((RES / "test_full" / "h1.json").read_text())
    h2 = json.loads((RES / "test_full" / "h2.json").read_text())
    h3 = json.loads((RES / "test_full" / "h3.json").read_text())
    verdict = {True: "SUPPORTED", False: "NOT supported"}
    print(
        f"  H1  R3 lowers hypoglycemia vs R1, TIR loss <= 5 pp: loss {h1['median_tir_loss_pp']:.1f} pp, "
        f"p = {h1['p_value']:.1e} -> {verdict[h1['supported']]}"
    )
    gains = ", ".join(f"{NAMES[r['baseline']].split()[0]} +{r['tir_gain_hl_pp']:.1f} pp" for r in h2)
    print(f"  H2  primary beats B1-B3 by >= 5 pp and is not less safe: {gains}")
    print(
        f"      significant: {all(r['superior'] for r in h2)}, non-inferior on TBR: "
        f"{all(r['non_inferior'] for r in h2)}, >= 5 pp: {all(r['clinically_meaningful'] for r in h2)}"
        f" -> {verdict[all(r['supported'] for r in h2)]}"
    )
    print(
        f"  H3  gain grows as insulin sensitivity falls: Spearman rho = {h3['spearman_rho']:.2f}, "
        f"p = {h3['p_value']:.2f} -> {verdict[h3['supported']]}"
    )


def live_part(n_patients: int) -> None:
    from titraterl.cohort import default_cohort
    from titraterl.evaluation import run_episode
    from titraterl.policies import TreatToTarget
    from titraterl.policies.sb3 import SB3Policy

    header(f"6. LIVE re-run now: primary agent vs Treat-to-Target on {n_patients} test patients")
    cohort = default_cohort()
    agent = SB3Policy.load(
        ROOT / "models" / "full" / "ppo_rstar_shield_s0" / "best_model.zip",
        policy_id="ppo_rstar_shield_s0",
        shield=True,
    )
    rule = TreatToTarget()
    print(f"  {'patient':<10}{'agent TIR':>11}{'T2T TIR':>10}{'agent TBR<70':>14}{'agent dose':>12}")
    for patient in cohort.split("test")[:n_patients]:
        a = run_episode(agent, cohort, patient, seed=7).metrics
        b = run_episode(rule, cohort, patient, seed=7).metrics
        print(
            f"  {patient.patient_id:<10}{100 * a['maintenance_tir']:>10.1f}%"
            f"{100 * b['maintenance_tir']:>9.1f}%"
            f"{100 * a['full_tbr70']:>13.2f}%{a['final_dose_u']:>10.0f} U"
        )
    print("  (one scenario per patient; the report uses 10 scenarios x 30 patients and 5 seeds)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--no-live", action="store_true", help="skip the live re-run")
    ap.add_argument("--patients", type=int, default=5, help="test patients in the live re-run")
    args = ap.parse_args()

    cohort_part()
    selection_part()
    table("test_full", "3. Final evaluation: 30 unseen test patients x 10 scenarios")
    hypotheses_part()
    table("test_calibrated", "5. Robustness: patients miss 15 % of injections (no retraining)")
    if not args.no_live:
        live_part(args.patients)
    print("\nDetails: docs/results/full_protocol.md   |   In silico only, not medical advice.")


if __name__ == "__main__":
    main()
