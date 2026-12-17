# TitrateRL: what we did, how, and what we found

Short guide to every experiment in this repository, and how to re-run and check each one.
In silico research only, not medical advice.

**English** below · **O‘zbekcha** further down.

---

## 1. The question

People with Type 2 diabetes who start a once-daily basal insulin (glargine) must raise the dose
step by step for weeks. Too slow and blood sugar stays high; too fast and it drops dangerously low
(hypoglycemia). Today doctors use fixed rules (AT.LANTUS, Treat-to-Target, INSIGHT).

**We ask:** can a reinforcement learning (RL) agent choose the dose better than these rules and stay
just as safe? Testing this on people is not ethical, so everything runs in a simulator.

| | Research question | Hypothesis (fixed before seeing test data) |
|---|---|---|
| RQ1 | How does the reward design change the efficacy–safety balance? | H1: a hypoglycemia penalty (R3) lowers lows vs R1 at a TIR cost of at most 5 pp |
| RQ2 | Is a shielded RL agent better than the clinical rules on unseen patients? | H2: ≥ 5 pp more TIR than each rule, and not worse on hypoglycemia (1 pp margin) |
| RQ3 | Does the benefit depend on the patient? | H3: the gain is larger for patients with low insulin sensitivity |

**Metrics.** TIR = share of time with glucose 70–180 mg/dL in weeks 21–24 (higher is better).
TBR<70 and TBR<54 = time below 70 and 54 mg/dL (lower is better). pp = percentage points.

## 2. What we built and ran (methodology, step by step)

| Step | What | Why |
|---|---|---|
| 1. Simulator | Dalla Man T2D glucose–insulin model (15 ODEs) + our glargine absorption model, solved with RK4 at 1-minute steps (Numba); CGM and finger-stick sensor noise; 3 meals a day with random size and timing | A virtual patient body to test dosing safely. One 24-week course takes about 0.2 s |
| 2. Cohort | **150 virtual patients**, each with own weight, starting glucose, insulin sensitivity ρ_SI and beta-cell function ρ_β (seed 2026). Split **90 train / 30 validation / 30 test**, balanced by insulin sensitivity | **Train**: agents learn only on these 90. **Validation**: pick the best model and reward. **Test**: used once, at the end, for the final comparison, so results are not over-optimistic |
| 3. Simulator checks V1–V5 | Numerical accuracy, match with the open-source simglucose, flat glargine profile, glucose-test response, replay of the Treat-to-Target clinical trial (V4) | Trust the simulator before trusting results |
| 4. Environment | Gymnasium env `TitrateRL/T2D-v0`: 1 step = 1 day, 168 days; action = change dose by −4, −2, 0, +2, +4 U; 33 inputs (11 daily features × last 3 days); hard limits ≤ 8 U rise per week, ≤ 1 U/kg | Turn dosing into an RL problem |
| 5. Agents | PPO (Stable-Baselines3) with three rewards: R1 = TIR, R2 = −risk index, R3 = TIR − 5·TBR70 − 10·TBR54 | RQ1: which reward works best |
| 6. Safety shield | After a low (< 70) no dose increase; after a severe low (< 54) dose −20 % | Keep the agent safe even when it makes mistakes |
| 7. Clinical baselines | B0 fixed dose, B1 AT.LANTUS, B2 Treat-to-Target, B3 INSIGHT, as published | What the agent must beat |
| 8. Training | Phase 1: R1, R2, R3 × 5 seeds × 10⁶ simulated days (15 runs). Pre-registered rule picks R* on validation patients. Phase 2: R* + shield × 5 seeds (5 runs). **20 runs in total** | 5 seeds show the result is stable, not luck |
| 9. Evaluation | 30 test patients × 10 scenarios; every policy gets the same meals and noise (common random numbers) | Fair comparison: differences come only from dosing |
| 10. Statistics | Bootstrap 95 % CI, paired Wilcoxon tests, Holm correction, Hodges–Lehmann effect size, Spearman correlation | Decide H1–H3 with the criteria fixed in advance |
| 11. Robustness | Same agents, no retraining, on patients who miss 15 % of injections | Test in more realistic conditions |

## 3. Results

**System tests:** 11 of 12 pass (92 unit tests pass, runtime, determinism, dose limits, shield,
all 21 trained agents load). The one failure is V4 (next line), kept on purpose.

**Simulator check V4:** our virtual patients do better than real trial patients
(week-24 fasting glucose ≈ 100 vs 117 mg/dL). We tested 27 settings: the reason is that real
patients miss injections. With 15 % missed injections V4 passes.

**Reward selection:** R1 60.7 % / 97 % meet targets, R2 60.5 % / 93 %, R3 59.5 % / 100 % → **R* = R1**.

**Final evaluation (30 unseen patients × 10 scenarios):**

| Policy | TIR % (95 % CI) | TBR<70 | Patients meeting hypo targets |
|---|---|---|---|
| PPO R1 | 59.3 (54.2–67.1) | 0.5 % | 97 % |
| PPO R2 | 58.5 (53.4–65.7) | 0.4 % | 90 % |
| **PPO R* + shield (primary)** | **58.0 (52.9–66.0)** | **0.4 %** | **100 %** |
| PPO R3 | 55.3 (52.5–62.4) | 0.0 % | 100 % |
| B2 Treat-to-Target | 55.1 (51.4–63.0) | 0.0 % | 100 % |
| B3 INSIGHT | 54.6 (49.8–62.2) | 0.0 % | 100 % |
| B1 AT.LANTUS | 54.1 (49.2–60.8) | 0.0 % | 100 % |
| B0 fixed dose | 35.0 (21.2–53.2) | 0.0 % | 100 % |

- **H1 supported:** R3 removes lows (0.5 % → 0.0 %) at a TIR cost of 4.0 pp.
- **H2 not supported:** the agent is significantly better (+2.2 to +3.8 pp, p < 0.001) and as safe, but the gain is below the 5 pp we set as clinically meaningful.
- **H3 not supported:** ρ = −0.18, p = 0.17. At the same fasting glucose the agent raises the dose by similar amounts for insulin-resistant and insulin-sensitive patients (no explicit personalization); it titrates much faster than the rules (target reached in 22 vs 26–40 days).
- **Generalization:** test vs training patients differ by only −0.3 pp TIR, so no overfitting to the training patients.
- **Robustness:** with missed injections the RL advantage disappears; agents without the shield leave 17–37 % of patients above the hypoglycemia targets, the shielded agent keeps **all** patients within them.

**One sentence:** RL beats guideline rules by 2–4 points of time in range with very little
hypoglycemia, but less than clinically meaningful; in realistic conditions only the safety shield
keeps dosing safe.

## 4. How to run and check everything (PyCharm)

**Once:** open the `TitrateRL` folder in PyCharm → *Settings → Project → Python Interpreter →
Add Interpreter → Virtualenv* (Python 3.11 or newer) → open the **Terminal** tab at the bottom and run:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev,dashboard]"
pip install simglucose            # optional: enables the 6 cross-check tests
```

**Intel Mac (x86_64)?** The newest PyTorch for Intel Macs is 2.2.2, so install with version limits instead:

```bash
pip install -c constraints-macos-intel.txt -e ".[dev,dashboard]"
```

Then, in the PyCharm Terminal:

| # | Command | What it shows | Time |
|---|---|---|---|
| 1 | `python scripts/show_results.py` | **All results in one place** + live re-run of the final agent vs Treat-to-Target | ~10 s |
| 2 | `pytest -m "not slow"` | 92 unit and integration tests pass | ~15 s |
| 3 | `titraterl validate --quick` | Simulator checks V1–V5 (V4 fails, as reported) | ~10 s |
| 4 | `titraterl system-test --skip-unit` | 12 system tests, 11 pass | ~1 min |
| 5 | `python examples/quickstart.py` | One patient, all clinical rules side by side | ~5 s |
| 6 | `titraterl dashboard` | Interactive app in the browser: pick patient T2D-005, compare B2 and `ppo_rstar_shield_s0` | live |
| 7 | `titraterl evaluate --config configs/eval/test_full.yaml` | Full final evaluation from scratch (writes `results/test_full/`) | ~20 min |
| 8 | `python scripts/run_protocol.py --status` | Training protocol: the 20 runs | instant |

You can also right-click `scripts/show_results.py` → **Run**. Retraining all 20 agents takes
about 15 CPU-hours, so the trained agents are saved in `models/full/`.

## 5. Where everything is

| What | Where |
|---|---|
| Final results and interpretation | `docs/results/full_protocol.md` |
| Evaluation report, CSVs, figures | `docs/results/test_full/` |
| Robustness test (missed injections) | `docs/results/test_calibrated/` |
| System test report | `docs/testing/system_test_report.md` |
| Simulator checks and V4 analysis | `docs/validation.md` |
| Reward selection | `docs/results/reward_selection_full.json` |
| 20 trained agents | `models/full/` |
| Experiment settings (YAML) | `configs/train/`, `configs/eval/` |
| Source code | `src/titraterl/` (simulation, cohort, envs, policies, training, evaluation, validation) |
| RQ3 analyses: dose behaviour by insulin sensitivity, generalization gap | `docs/results/week13/report.md` (`python scripts/week13_analysis.py`, ~25 min) |
| **Final paper** | `docs/paper/TitrateRL_paper.pdf` (source `.tex` next to it) |

---

# O‘zbekcha

## 1. Savol

2-tip diabetli bemor kuniga bir marta bazal insulin (glargin) boshlaganda dozani haftalar davomida
asta-sekin oshiradi. Sekin oshirilsa qand baland qoladi; tez oshirilsa qand xavfli darajada
tushadi (gipoglikemiya). Bugun shifokorlar qat’iy qoidalardan foydalanadi (AT.LANTUS,
Treat-to-Target, INSIGHT).

**Savolimiz:** sun’iy intellekt agenti (reinforcement learning) dozani shu qoidalardan yaxshiroq va
xuddi shunday xavfsiz tanlay oladimi? Odamda sinash mumkin emas, shuning uchun hammasi simulyatorda.

- **RQ1 / H1:** mukofotga gipoglikemiya jazosini qo‘shish (R3) past qandni kamaytiradimi, TIR yo‘qotish ≤ 5 pp bo‘lsa?
- **RQ2 / H2:** shield’li agent ko‘rilmagan bemorlarda klinik qoidalardan ≥ 5 pp yaxshimi va xavfsizlik bo‘yicha yomon emasmi?
- **RQ3 / H3:** insulinga sezgirligi past bemorlarda foyda kattaroqmi?

**TIR** — 21–24-haftalarda qand 70–180 mg/dL oralig‘ida bo‘lgan vaqt (ko‘p = yaxshi).
**TBR<70** — qand 70 dan past bo‘lgan vaqt (kam = yaxshi). **pp** — foiz punkt.

## 2. Nima qildik (metodologiya)

1. **Simulyator:** Dalla Man T2D modeli (15 tenglama) + bizning glargin modelimiz; 1 daqiqalik qadam bilan RK4; sensor shovqini, kuniga 3 ta ovqat. Bitta 24 haftalik kurs ≈ 0,2 soniya.
2. **Kohorta: 150 ta virtual bemor** (vazn, boshlang‘ich qand, insulin sezgirligi ρ_SI, beta-hujayra ρ_β har xil). Bo‘linish:
   - **90 ta — o‘qitish (train):** agentlar faqat shularda o‘rganadi;
   - **30 ta — validatsiya:** eng yaxshi model va mukofotni tanlash uchun;
   - **30 ta — test:** faqat oxirida, yakuniy taqqoslash uchun bir marta ishlatiladi. Shunda natija haqqoniy bo‘ladi.
3. **Simulyatorni tekshirish V1–V5:** sonli aniqlik, simglucose bilan moslik, glargin profili, haqiqiy klinik sinovni (Treat-to-Target) takrorlash (V4).
4. **Muhit:** 1 qadam = 1 kun, 168 kun; harakat: dozani −4, −2, 0, +2, +4 birlikka o‘zgartirish; 33 ta kirish; qat’iy chegaralar (haftasiga ≤ 8 U, ≤ 1 U/kg).
5. **Agentlar:** PPO, uchta mukofot: R1 = TIR, R2 = xavf indeksi, R3 = TIR − past qand jazosi.
6. **Shield (xavfsizlik filtri):** past qanddan keyin doza oshirilmaydi; juda past qanddan keyin doza −20 %.
7. **Taqqoslash:** B0 qat’iy doza, B1 AT.LANTUS, B2 Treat-to-Target, B3 INSIGHT.
8. **O‘qitish:** R1, R2, R3 × 5 seed × 1 million kun (15 run) → oldindan belgilangan qoida R* ni tanladi → R* + shield × 5 seed (5 run). **Jami 20 ta agent.**
9. **Baholash:** 30 ta test bemor × 10 stsenariy, hamma usulga bir xil ovqat va shovqin (adolatli taqqoslash).
10. **Statistika:** bootstrap ishonch oralig‘i, Wilcoxon, Holm, Hodges–Lehmann, Spearman.
11. **Robustlik:** xuddi shu agentlar, ukollarning 15 % ini o‘tkazib yuboradigan bemorlarda.

## 3. Natijalar

- **System testlar:** 12 tadan 11 tasi o‘tdi (92 ta unit test, tezlik, takrorlanuvchanlik, doza chegaralari, shield, 21 ta agent).
- **V4:** virtual bemorlar haqiqiylardan yaxshiroq (≈ 100 ga qarshi 117 mg/dL); sabab — haqiqiy bemorlar ukolni o‘tkazib yuboradi. 15 % o‘tkazib yuborishda V4 o‘tadi.
- **Mukofot tanlovi:** R* = R1.
- **Yakuniy natija:** asosiy agent **58,0 %** TIR, klinik qoidalar **54–55 %**, past qand atigi **0,4 %**.
- **H1 qo‘llab-quvvatlandi** (TIR yo‘qotish 4,0 pp); **H2 qo‘llab-quvvatlanmadi** (ustunlik 2–4 pp, ahamiyatli, lekin 5 pp dan kam); **H3 qo‘llab-quvvatlanmadi**.
- **Robustlik:** bemorlar ukolni o‘tkazib yuborganda RL ustunligi yo‘qoladi; shield’siz agentlarda bemorlarning 17–37 % i xavfli past qandga tushadi, shield’li agentda — hech kim.

**Bir jumlada:** RL klinik qoidalardan biroz yaxshi va xavfsiz, lekin farq klinik jihatdan katta emas;
real sharoitda esa xavfsizlik shield’i hal qiluvchi.

## 4. PyCharm’da qanday ko‘rsatish kerak

Yuqoridagi 4-bo‘lim jadvalidagi buyruqlarni PyCharm’ning pastdagi **Terminal** oynasida tartib
bilan ishga tushiring. Eng muhimi — **`python scripts/show_results.py`**: u hamma natijani bir joyda
chiqaradi va yakuniy agentni hozirning o‘zida qayta ishga tushirib ko‘rsatadi.
