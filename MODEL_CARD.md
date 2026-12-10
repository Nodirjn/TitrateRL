# Model card — TitrateRL

## Overview

TitrateRL is a simulation environment and a set of reinforcement-learning and rule-based policies
that adjust a once-daily basal insulin dose for **virtual** adults with Type 2 diabetes.

| | |
|---|---|
| Developers | Team TitrateRL, Central Asian University (course 4-SRC-10-804) |
| Version | 1.0.0 (M4 `v1.0-mvp`, December 2026) |
| License | MIT |
| Type | Research software; Gymnasium environment; PPO/DQN agents (Stable-Baselines3) |

## Intended use

* **In silico research** on basal-insulin titration algorithms: benchmarking RL against clinical
  titration rules, studying reward design and personalization.
* Teaching and demonstration of safe-RL methodology.

## Out-of-scope and prohibited uses

* **Any dosing decision for a real person.** TitrateRL is not a medical device, is not validated
  or cleared for clinical use, and its outputs are not medical advice.
* Inferring real-world efficacy or safety of any insulin regimen.
* Use with real patient data. The dashboard accepts only virtual-patient identifiers and offers
  no input for real glucose values or doses.

## Data

No human data. 150 virtual patients generated from published model parameters and
distributions approximating the baseline of the Treat-to-Target trial (see
[docs/model.md](docs/model.md)).

## Evaluation

Policies are compared on 30 held-out virtual patients × 10 scenarios with common random numbers,
using consensus CGM metrics (time in range, time below range) computed from noise-free glucose and
pre-specified statistical tests ([docs/evaluation.md](docs/evaluation.md)).

## Models

20 PPO checkpoints in `models/full/` (rewards R1, R2, R3 without shield and R* = R1 with the
safety shield; 5 training seeds each; 10^6 simulated days per run; selected on validation patients).
The primary policy is `ppo_rstar_shield_s0`-`s4`.

## Results (in silico, 30 test patients × 10 scenarios)

| Policy | TIR weeks 21-24 | TBR<70 | Patients meeting hypoglycemia targets |
|---|---|---|---|
| PPO R* + shield (primary) | 58.0 % | 0.4 % | 100 % |
| Treat-to-Target / INSIGHT / AT.LANTUS | 55.1 / 54.6 / 54.1 % | 0.0 % | 100 % |

* Gain over the clinical algorithms 2.2-3.8 pp (significant, non-inferior in hypoglycemia) but
  below the pre-specified 5 pp (H2 not supported). Gain does not depend on insulin sensitivity (H3
  not supported). R3 removes hypoglycemia at a 4 pp TIR cost (H1 supported).
* With 15 % missed injections the advantage disappears; agents without the shield leave 17-37 % of
  patients above the hypoglycemia targets, the shielded agent none.
* The shield intervenes on about half of the days, mostly after noisy CGM readings.
* Agents exceed 0.5 U/kg (overbasalization marker) more often than the clinical rules (72 % vs 59 %).

Details: [docs/results/full_protocol.md](docs/results/full_protocol.md),
[docs/results/week13/report.md](docs/results/week13/report.md), paper in [docs/paper/](docs/paper).

## Known limitations

* **No glucagon / counter-regulation** in the model: hypoglycemia depth and duration can be
  exaggerated; hypoglycemia results are comparative, not absolute risks.
* Model parameters were identified from single-meal data of a small group of subjects; 24-week
  simulation is an extrapolation.
* The main virtual cohort does not reproduce all Treat-to-Target trial outcomes (check V4: the
  week-24 fasting glucose is lower than in the trial). Adding 15 % missed injections closes the gap;
  this setting is used only as a robustness test ([docs/validation.md](docs/validation.md)).
* Agents were trained with perfect adherence; no exercise, illness, stress, background-therapy
  effects or disease progression.
* A policy that performs well in simulation may fail in reality (sim-to-real gap).
* The safety shield is rule-based and gives no formal safety guarantee.

## Ethical considerations

Only simulated patients are used; no human subjects, personal data or clinical records are
involved. Every output of the dashboard and the evaluation pipeline is labelled as a simulation
result.
