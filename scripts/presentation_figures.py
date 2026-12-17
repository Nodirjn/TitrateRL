"""Figures for the final presentation, generated from the simulator itself.

1. ``dose_too_low_high.png`` - what happens with a dose that is too low, titrated, or too high:
   morning (fasting) glucose over 24 weeks and one full day of CGM in week 24.
2. ``observation_example.png`` - the 33 numbers the agent sees on one real day of one episode.

Run:  python scripts/presentation_figures.py [--out docs/results/figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from titraterl.cohort import default_cohort
from titraterl.envs.observation import FULL_FEATURES
from titraterl.evaluation import run_episode
from titraterl.policies import FixedDose, TreatToTarget
from titraterl.policies.sb3 import SB3Policy

ROOT = Path(__file__).resolve().parents[1]
TEAL, ORANGE, NAVY = "#0E7C86", "#E4572E", "#3D5A80"
INK, MUTED, GRID = "#1F2A30", "#6B7A80", "#E3E9EA"
BAND = "#D7EDEA"
PATIENT = "T2D-003"
SEED = 7


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def episode(policy, cohort, patient):
    return run_episode(policy, cohort, patient, seed=SEED)


def fig_dose(out: Path) -> None:
    cohort = default_cohort()
    patient = next(p for p in cohort.split("test") if p.patient_id == PATIENT)
    runs = {
        "Dose too low (0.2 U/kg, no titration)": (FixedDose(0.2), ORANGE, "--"),
        "Titrated to target (clinical rule)": (TreatToTarget(), TEAL, "-"),
        "Dose too high (0.6 U/kg, no titration)": (FixedDose(0.6), NAVY, ":"),
    }
    results = {name: episode(pol, cohort, patient) for name, (pol, _, _) in runs.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.1), width_ratios=[1.25, 1])

    ax1.axhspan(80, 130, color=BAND, zorder=0)
    ax1.axhline(70, color=ORANGE, lw=1.2, ls="--")
    ax1.text(0.3, 45, "below 70 = hypoglycemia", color=ORANGE, fontsize=8.5)
    ax1.text(24.3, 105, "fasting\ntarget", color="#0A6F79", fontsize=8.5, va="center")
    for name, (_, col, ls) in runs.items():
        rec = results[name].records
        days = np.array([r.day for r in rec]) / 7
        fpg = np.array([r.fasting_true for r in rec])
        k = 7
        sm = np.convolve(fpg, np.ones(k) / k, mode="valid")
        ax1.plot(days[k - 1 :], sm, color=col, lw=2, ls=ls, label=name)
    ax1.set_xlabel("Week", fontsize=9.5, color=INK)
    ax1.set_ylabel("Morning glucose (mg/dL)", fontsize=9.5, color=INK)
    ax1.set_xlim(0, 28)
    ax1.set_ylim(40, 240)
    ax1.set_title("Morning glucose over 24 weeks", fontsize=10, color=INK)
    style(ax1)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax2.axhspan(70, 180, color=BAND, zorder=0)
    hours = np.arange(288) * 5 / 60
    for name, (_, col, ls) in runs.items():
        cgm = results[name].records[-1].result.glucose_cgm
        ax2.plot(hours, cgm, color=col, lw=1.6, ls=ls)
    ax2.set_xlabel("Hours of one day in week 24", fontsize=9.5, color=INK)
    ax2.set_ylabel("Sensor glucose (mg/dL)", fontsize=9.5, color=INK)
    ax2.set_xlim(0, 24)
    ax2.set_xticks([0, 6, 12, 18, 24])
    ax2.set_ylim(40, 320)
    ax2.set_title("One day: meals push glucose up, insulin pulls it down", fontsize=10, color=INK)
    ax2.text(8.6, 76, "healthy range 70-180", color="#0A6F79", fontsize=8.5)
    style(ax2)

    fig.tight_layout()
    fig.savefig(out / "dose_too_low_high.png", dpi=200)
    plt.close(fig)
    for name, res in results.items():
        m = res.metrics
        print(f"  {name:<36} TIR {100 * m['maintenance_tir']:5.1f} %  TBR<70 {100 * m['full_tbr70']:5.2f} %")


# name, format for the real value, scale text, lo, hi.  lo/hi are the bounds used by
# titraterl.envs.observation._scale, so real = lo + scaled * (hi - lo).
LABELS = {
    "fasting_smbg": ("Morning finger-stick", "{:.0f} mg/dL", "0 - 400 mg/dL", 0, 400),
    "dose_per_kg": ("Dose per body weight", "{:.2f} U/kg", "0 - 1 U/kg", 0, 1),
    "applied_change": ("Yesterday's dose change", "{:+.0f} U", "-10 - +10 U", -10, 10),
    "cgm_tir": ("Time in range 70-180", "{:.0%}", "0 - 100 %", 0, 1),
    "cgm_tbr70": ("Time below 70", "{:.0%}", "0 - 100 %", 0, 1),
    "cgm_tar180": ("Time above 180", "{:.0%}", "0 - 100 %", 0, 1),
    "cgm_mean": ("Mean sensor glucose", "{:.0f} mg/dL", "0 - 400 mg/dL", 0, 400),
    "cgm_cv": ("Glucose variability (CV)", "{:.0%}", "0 - 100 %", 0, 1),
    "hypo_events_72h": ("Low events, last 72 h", "{:.0f} lows", "0 - 5 lows", 0, 5),
    "body_weight": ("Body weight", "{:.0f} kg", "50 - 150 kg", 50, 150),
    "time_fraction": ("Part of the 24 weeks done", "day {:.0f}", "0 - 168 days", 0, 168),
}
# Rows whose underlying quantity can fall outside the scaling bounds, so a scaled 0.00
# or 1.00 means the value was clipped rather than exactly at the bound.
CAN_SATURATE = {"fasting_smbg", "applied_change", "cgm_mean", "hypo_events_72h", "body_weight"}


def real_value(feature: str, scaled: float) -> str:
    fmt, _, lo, hi = LABELS[feature][1:]
    txt = fmt.format(lo + scaled * (hi - lo))
    if feature in CAN_SATURATE and (scaled <= 1e-6 or scaled >= 1 - 1e-6):
        return ("\u2264 " if scaled <= 1e-6 else "\u2265 ") + txt
    return txt


def observation_matrix(day: int = 60) -> np.ndarray:
    """The 33 inputs the trained agent receives on ``day``, as features x 3 days."""
    cohort = default_cohort()
    patient = next(p for p in cohort.split("test") if p.patient_id == PATIENT)
    model = ROOT / "models" / "full" / "ppo_rstar_shield_s0" / "best_model.zip"
    policy = SB3Policy.load(model, policy_id="ppo_rstar_shield_s0", shield=True)

    seen: list[np.ndarray] = []
    original_act = policy.act

    def spy(obs, info):  # record every observation the agent receives
        seen.append(np.asarray(obs, dtype=float).copy())
        return original_act(obs, info)

    policy.act = spy  # type: ignore[method-assign]
    run_episode(policy, cohort, patient, seed=SEED)
    return seen[day].reshape(3, len(FULL_FEATURES)).T  # features x days, oldest first


def draw_observation(obs: np.ndarray, out: Path, day: int = 60) -> None:
    cmap = LinearSegmentedColormap.from_list("t", ["#FFFFFF", "#9FD6D2", "#0E7C86"])
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.imshow(obs, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2], ["3 days ago", "2 days ago", "yesterday"], fontsize=10.5, color=INK)
    ax.xaxis.set_ticks_position("top")
    names = [LABELS[f][0] for f in FULL_FEATURES]
    ax.set_yticks(range(len(FULL_FEATURES)), names, fontsize=10, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, feature in enumerate(FULL_FEATURES):
        for j in range(3):
            v = obs[i, j]
            dark = v > 0.55
            ax.text(
                j, i - 0.17, f"{v:.2f}", ha="center", va="center", fontsize=10.5,
                color="#FFFFFF" if dark else INK, fontweight="bold",
            )
            ax.text(
                j, i + 0.22, real_value(feature, v), ha="center", va="center",
                fontsize=8, color="#DCEFEE" if dark else MUTED,
            )
        ax.text(2.58, i, LABELS[feature][2], fontsize=9, color=MUTED, va="center")
    ax.text(2.58, -0.8, "scaled from", fontsize=9, color=MUTED, style="italic")
    ax.set_xlim(-0.5, 4.05)
    ax.set_title(
        f"11 daily numbers x 3 days = 33 inputs   (patient {PATIENT}, day {day})\n"
        "bold = the 0-1 value the network receives,  grey = the same number in real units",
        fontsize=10.5,
        color=INK,
        pad=24,
    )
    fig.tight_layout()
    fig.savefig(out / "observation_example.png", dpi=200)
    plt.close(fig)
    real = [real_value(f, obs[i, 2]) for i, f in enumerate(FULL_FEATURES)]
    print(f"  observation day {day}, yesterday column: {', '.join(real)}")


def fig_observation(out: Path, day: int = 60, cache: Path | None = None) -> None:
    if cache is not None and cache.exists():
        obs = np.load(cache)
    else:
        obs = observation_matrix(day)
        if cache is not None:
            np.save(cache, obs)
    draw_observation(obs, out, day)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "figures")
    ap.add_argument("--only", choices=("all", "dose", "observation"), default="all")
    ap.add_argument("--cache", type=Path, help="reuse/store the recorded observation (.npy)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "dose"):
        fig_dose(args.out)
    if args.only in ("all", "observation"):
        fig_observation(args.out, cache=args.cache)
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
