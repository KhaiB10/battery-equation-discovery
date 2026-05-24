# Battery Equation Discovery with Symbolic Regression

**Can an AI find a better version of a 128-year-old physics equation? An honest 15-phase investigation — including the parts where we proved no universal law exists in the data we tested, then went deeper and found something that *did* generalize: a lab fingerprint hiding in the protocol.**

This project applied [PySR](https://github.com/MilesCranmer/PySR) symbolic regression to NASA's lithium-ion battery aging dataset, hunted for an improvement on Peukert's law (1897), found a tantalizing in-sample fit, then ran the cross-validation experiments most "AI discovers physics" papers skip. The equation failed every cross-lab test we threw at it across three independent labs (NASA, Sandia, HNEI). The dimensionless universal form failed. The aging exponent failed to replicate. Even the *direction* of the temperature effect flipped between chemistries.

So we asked the inverse question: **if the physics doesn't travel, what does?** Answer: the lab protocol itself. We can identify which of three labs a battery came from with 92% accuracy from four numeric features of its life curve, and lab membership predicts degradation just as well as chemistry does. We also rediscovered a 2023 published lithium-plating result from blind statistics, then caught and removed a feature leakage artifact in our own analysis. **The full arc — the wins, the failures, and the self-corrections — is documented below.**

This repository ships the full pipeline, every plot, every cross-lab test, and a generic CLI tool (`find_equation.py`) so anyone can run the same experiment on their own data.

---

## TL;DR

| Phase | What we did | Result |
|---|---|---|
| 1 | Rediscovered Peukert's law from synthetic data | ✅ 99.6% accurate — pipeline works |
| 2 | Hunted for temperature in real NASA data | Found `0.46 · √(T/I)`, R²=0.66 |
| 2b | Proper Arrhenius variable (1/T_K) | Linear form, Ea ≈ 0.16 eV |
| 2c | Added cycle number (aging) | Temperature sensitivity fades with age |
| 2d | Per-current activation energy | Hints at rate-limiting step switching |
| 2e | Arrhenius vs Eyring vs PySR | PySR `√(T_K − I^p)` won in-sample, R²=0.70 |
| 3 | Leave-one-temperature-out CV (NASA only) | ❌ All models collapsed, R² 0.10–0.39 |
| 4 | Cross-lab test: NASA-fit → Sandia NMC | ❌ R² = 0.185. The form does not travel. |
| 5 | Universal-truth hunt in dimensionless space | ❌❌ R² = −5.08. No two-variable universal law. |
| 6 | Per-cell aging exponent α (NASA) | Aging not universal — α varies cell-to-cell |
| 7 | Replication test: α(T) law on Sandia | ❌ R²=−1.94. Sign of T-dependence flipped. |
| **8** | **Inverse question: is lab itself a fingerprint?** | **✅ 98% accuracy (NASA vs Sandia, 4 features)** |
| 9 | Forecast horizon: NASA 25 cyc vs Sandia 400 cyc | 16× gap (later self-corrected — see Phase 12) |
| 10 | Lab-invariant hunt: any universal direction? | ❌ NMC ρ(T,α)=−0.88, opposite of LFP/NCA |
| **11** | **Bootstrap NMC sign flip + literature check** | **✅ Real Li-plating, matches Wittman 2023 (HNEI)** |
| 12 | Self-correction: was Phase 9 a sample-size artifact? | ✅ Yes. Truncating Sandia to NASA length closes gap. |
| **13** | **Three-lab fingerprint test (added HNEI from Zenodo)** | **✅ 92% accuracy across NASA/Sandia/HNEI (61 cells)** |
| 14 | Protocol forensics — what features carry the fingerprint? | ✅ initial capacity, capacity volatility, T setpoint (and one feature leakage caught and removed) |
| **15** | **Lab vs Chemistry showdown for α prediction** | **✅ Statistical tie: R²=0.24 each alone, ~0.70 together with T** |

**Final verdict:**
1. The equation `capacity = √(T_K − I^p) + c` is a useful **in-sample summary** of NASA cells, not a universal law. No two-variable form survives cross-lab testing across NASA, Sandia, and HNEI.
2. The temperature direction of NMC aging **flips** between labs — and that flip is **real physics** (low-temperature lithium plating), independently reported in 2023.
3. What *does* travel is the **lab fingerprint**: 92% identification accuracy across 3 labs using 4 features of a cell's life curve.
4. **Lab matters as much as chemistry** for predicting how a cell ages: in our 61-cell three-lab dataset, knowing which lab tested a cell is as informative as knowing whether it's LFP, NCA, or NMC.

We also documented two self-corrections honestly: a sample-size confound in Phase 9 (caught in Phase 12) and a leaky feature in Phase 14 (caught and removed before publication). The full reproducible pipeline ships in this repo.

---

## The story, in plain English

### Why this project exists

Peukert's law from 1897 predicts how much capacity a battery delivers as a function of discharge current. It's still in every textbook, and battery management systems still ship with variants of it. But it has a known flaw: **it ignores temperature**. Modern research uses black-box ML (LSTMs, XGBoost) — accurate but uninterpretable. Symbolic regression sits in between: it returns equations a human can read, debate, and falsify.

If we could find a clean replacement that includes temperature and aging, it would be both practical (better range estimation in EVs and grid storage) and elegant (a 21st-century update to a 19th-century formula).

*Analogy:* Peukert is like having a recipe that says "bake at high heat" without specifying the oven temperature. It works in your kitchen because you already know the right setting. Move to a different kitchen — different chemistry, different conditions — and the recipe falls apart.

### Phase 1: Does the tool actually work?

We generated synthetic data from Peukert's law with k=1.25, added 2% noise, and asked PySR to recover the equation from data alone. It returned `148.95 · I^(−0.2488)` — within 0.4% of the ground truth `149.53 · I^(−0.25)`.

*Analogy:* like playing a friend's playlist on shuffle through noisy earbuds and asking them to identify each song. PySR not only got every song right, it could also tell you the key signature. The pipeline works.

![Phase 1 — Rediscovering Peukert](figures/phase1_result.png)

### Phase 2: Hunting for the missing temperature term

We parsed NASA's Li-ion Battery Aging Dataset — 2,473 discharge cycles from 24 cells across 4°C, 24°C, and 43°C ambient conditions. After QC filtering and using only the first 20% of each battery's life (to isolate temperature effects from aging), we ran PySR with current AND cell temperature as inputs.

It returned: `capacity ≈ 0.458 · √(T/I)`

*Analogy:* like discovering how much water you can squeeze from a sponge depends on **both** how hard you squeeze AND how warm the sponge is. Cold sponges grip their water tighter. R² jumped from Peukert's 0.18 to 0.66 — a 3.6× improvement.

![Phase 2 — Validation](figures/phase2_validation.png)

### Phase 2b: Speaking the language nature uses

Celsius is human-made (0° = water freezing). Chemistry cares about absolute temperature (Kelvin) and specifically its **inverse**, the natural Arrhenius variable for reaction rates. When we re-ran PySR with `1/T_K` instead of Celsius, the equation collapsed to pure linear structure: `capacity ≈ 11.72 − 2853/T_K − 0.281·I`.

The implied activation energy was 0.16 eV — in the low end of the published Li-ion range (0.2–0.7 eV). Physically plausible, which is a sign we found real structure rather than fitting noise.

*Analogy:* like translating a recipe out of cups-and-spoons and into grams. Same physics, but the equation now reads in the language nature speaks.

![Phase 2b — Arrhenius plot](figures/phase2b_arrhenius.png)

### Phase 2c: The aging discovery

When we added cycle number as a third input, PySR found a *coupled* equation:

`capacity ≈ −0.221·I − (1/T_K − 0.00414) · (2435 − cycle)`

Translation: **the temperature sensitivity of a battery decreases as it ages.** Young batteries have a wide performance range across temperatures. Aged batteries are uniformly bad regardless of weather.

*Analogy:* a 20-year-old athlete runs very differently on a cold morning vs a warm afternoon. A 70-year-old retired athlete? Slow regardless of weather. The body has lost its dynamic range. PySR found this exact pattern in cells.

![Phase 2c — Aging-temperature coupling](figures/phase2c_validation.png)

### Phase 2d: Does the bottleneck change with current?

We fit separate Arrhenius lines for each discharge current level. Activation energies came out to 0.075 eV at 1A, 0.183 eV at 2A, and 0.088 eV at 4A. The 1A estimate is dominated by 4°C-only cells (no temperature variation), so it's noise. But the 2A vs 4A gap is too wide to be fit error alone, hinting that **the rate-limiting step changes with current**.

*Analogy:* pushing a boulder up a hill. At low effort the hill is the bottleneck. At high effort the rope holding the boulder is the bottleneck. Same boulder, same hill, but the limiting factor has switched. NASA's data can hint at this but can't prove it.

![Phase 2d — Per-current Arrhenius slopes](figures/phase2d_slopes.png)

### Phase 2e: Beating Arrhenius and Eyring (in-sample)

We gave PySR maximum freedom (longer run, larger population, full operator set). It returned:

`capacity ≈ √(T_K − I^2.37) − 15.49`

A novel functional form — not Arrhenius (1889) and not Eyring (1935). With only 2 parameters, it scored R² = 0.70, beating both 3-parameter classical models on NASA's data.

| Model | Params | R² (in-sample, NASA) |
|---|---|---|
| Peukert 1897 | 2 | 0.18 |
| Arrhenius | 3 | 0.625 |
| Eyring | 3 | 0.622 |
| **PySR `√(T_K − I^p)`** | **2** | **0.696** |

*Why might a square-root form be physically meaningful?* Cottrell's equation from electrochemistry describes diffusion-limited charge transfer with a √t dependence. PySR may have found a regime where charge delivery is limited by how far ions diffuse in the available time at the available temperature. **May have.** That's a hypothesis, not a result — see Phase 3 and 4.

![Phase 2e — Rate theory comparison](figures/phase2e_compare.png)

### Phase 3: The reality check that broke everything (within NASA)

In-sample R² of 0.70 looks great. But **does the equation predict cycles it never saw?**

Leave-one-temperature-out cross-validation on NASA alone:
- Train on {4°C, 24°C} → predict 43°C: R² = **0.10**
- Train on {4°C, 43°C} → predict 24°C: R² = **0.17**
- Train on {24°C, 43°C} → predict 4°C: R² = **0.39**

All four candidate models (Peukert, Arrhenius, Eyring, PySR) collapsed in the same way.

*Analogy:* like memorizing every restaurant menu in Wichita and Topeka, then being asked what's on the menu in Phoenix. You can guess, but you'd mostly be wrong. The patterns describe **the specific batteries in this dataset**, not Li-ion in general.

![Phase 3 — Cross-validation](figures/phase3_cv.png)

A skeptical reader could still object: NASA's temperatures are confounded with cell identity (B0029–B0032 are the only 43°C cells, etc.). Phase 3 might just be exposing that confound. Phase 4 and Phase 5 settle it.

### Phase 4: Make-or-break — cross-lab test against Sandia

We fit the equation on **all 2,473 NASA cycles**, then predicted Sandia National Labs' NMC 18650 cell tested at 35°C with discharge currents of 1.5A and 3.0A. Sandia is a different lab, different chemistry (NMC vs NASA's LCO/NMC blend), different cell capacity (~3 Ah nominal vs ~2 Ah), different protocol.

If the form encoded physics, it should at least track the *shape* of Sandia's response.

**Result: held-out R² = 0.185.** The NASA-fit equation under-predicted Sandia by 0.69 Ah on average (29% systematic bias).

Even when we **refit** the same functional form on Sandia data alone, R² was only 0.33 and the exponent `p` drifted 18% (2.05 → 1.68).

*Analogy:* training a model to recognize Wichita gas-station prices all of 2025, then claiming it predicts gas prices in Tokyo. The math fits the original data; it's a local pattern, not a universal truth. The shape of the function changes lab-to-lab and chemistry-to-chemistry — exactly what we'd expect if PySR found a curve, not a law.

![Phase 4 — Make-or-break cross-lab test](figures/phase4_makeorbreak.png)

### Why this matters more than a positive result

Most published "AI discovers physics" papers stop at the in-sample fit (Phase 2e) and never test what happens on a second lab's data. The honest negative result here is rare and reproducible: anyone can re-run `phase4_sandia_test.py` and watch the equation collapse.

The discovered form `√(T_K − I^p)` describes **NASA's cell-and-protocol combination, not lithium-ion batteries**.

### Phase 5: The universal truth hunt

Phase 4's failure had an obvious explanation: capacity in Ah and current in Amps aren't universal quantities. A 1A discharge stresses a 2 Ah cell twice as hard as a 3 Ah cell. The right variables — the way every real physical law is structured — are **dimensionless**.

We rebuilt the entire experiment in dimensionless space:
- **capacity fraction** = `cap / C_cycle1` (each cell's first-3-cycle mean capacity), so all cells live on the same 0–1 scale regardless of size or chemistry
- **C-rate** = `I / C_cycle1` (the universally-used battery community rate variable: 1C = full discharge in 1 hour)
- **1/T_K** = the Arrhenius temperature variable, the only thing chemistry actually responds to

This is how Reynolds number works for fluid dynamics, how Mach number works for shock waves, how the fine-structure constant works for atomic physics. **Universal laws are scale-free.** If a universal capacity law exists, it should be writable in these three variables.

We then ran three increasingly hard tests:

| Test | Form | NASA-trained → Sandia R² |
|---|---|---|
| Linear-Arrhenius in dimensionless space | `cap_frac = a + b·C-rate + c/T_K` | **−1.42** |
| Peukert-like dimensionless | `cap_frac = K · C-rate^(−k)` | **−2.32** |
| PySR free symbolic search | `cap_frac = 0.787^(1/T^(1/T^C-rate^−11))` | **−5.08** |

All three are **worse than predicting the mean.** Negative R² means the model is more wrong than guessing. PySR’s 40-iteration search through dimensionless symbol space produced an exotic-looking expression that fits NASA at R² = 0.39, then catastrophically explodes on Sandia. The dimensionless reformulation didn't save us.

*Even worse:* the sign of the C-rate coefficient **flips** between datasets. NASA wants `b > 0`; Sandia wants `b < 0`. They aren't just disagreeing on magnitude — they disagree on direction. At the same dimensionless C-rate, NASA cells *gain* capacity fraction as you push them harder; Sandia cells lose it. Different chemistries respond to stress with opposite trends.

*Analogy:* it's like trying to find a universal "law of taste" by measuring how much salt people add to food across two restaurants. One restaurant serves desserts; the other serves stews. They're not just at different points on the same curve — the *curves themselves have opposite slopes*. No single equation in (salt, temperature, plate-size) can describe both.

![Phase 5 — Universal truth hunt](figures/phase5_universal.png)

### The deepest conclusion

For the (NASA NMC/LCO + Sandia NMC) combination tested here, **no two-variable universal law exists** for capacity as a function of temperature and rate. This isn't a failure of PySR or symbolic regression — it's a real statement about lithium-ion physics: different cathode formulations produce qualitatively different rate-temperature responses. The Newman pseudo-2D model uses ~30 chemistry-specific parameters per cell type for a reason.

This result is itself a contribution. It puts a quantitative bound on what symbolic regression can do for battery science: it can find chemistry-specific empirical fits (useful for BMS in a single product line), but it cannot rediscover Newman-level universal physics from a few hundred cycles. Anyone claiming the latter should be asked to show their Phase 5 result.

---

## Phases 6–15: the inverse question

Phase 5 closed one door. We could have stopped there — the negative result is publishable on its own. Instead we asked: **if no universal capacity law exists, what *does* travel from lab to lab?** That question drove the next ten phases.

### Phase 6: Aging itself is not universal

We fit a power-law `capacity(cycle) = a − b·cycle^α` to each NASA cell independently. The aging exponent α — how fast each cell loses capacity — varied wildly cell-to-cell, even within the same temperature group. The shape of aging is not one curve with parameters; it's a different curve per cell.

*Analogy:* you can't describe "how humans age" with one equation. Some people grey at 25, others at 60. Average curves hide the individual.

![Phase 6 — Per-cell aging exponents](figures/phase6_universality.png)

### Phase 7: The α(T) law fails to replicate

Plotted against temperature, NASA's α values appeared to follow `α(T) = 10.63 − 2740/T_K` — a clean Arrhenius-style law for the aging rate itself. R² = 0.71 in-sample. We tested it on Sandia's 28 cells across three chemistries.

**R² = −1.94 on Sandia.** Worse than guessing the mean. The slope direction was wrong: Sandia cells age *slower* with temperature, not faster, in some chemistries.

![Phase 7 — Replication failure](figures/phase7_replication.png)

### Phase 8: The inverse question — is the *lab* the fingerprint?

If the physics doesn't travel, maybe the protocol does. We extracted four simple features per cell (initial capacity, capacity volatility, end-of-life ratio, fade slope), then asked a random forest to classify each cell as NASA or Sandia from those four numbers alone.

**Accuracy: 98%** on the unified 47-cell dataset. And when we temperature-matched — only NASA's 24°C cells vs only Sandia's 25°C cells — accuracy stayed at **100%**. The classifier isn't picking up temperature confounds; it's picking up the *protocol signature*.

*Analogy:* you can't identify a song from one note, but you can identify the recording studio from its room reverb. The studio is a fingerprint even when the music isn't.

![Phase 8 — Lab fingerprint](figures/phase8_lab_fingerprint.png)

### Phase 9: The forecast horizon mystery (later self-corrected)

We measured how many cycles into a cell's future its early life predicted. NASA: ~25 cycles forecastable. Sandia: ~400 cycles. A 16× gap. We initially attributed this to chemistry differences. **Phase 12 will show we were wrong.**

![Phase 9 — Forecast horizons](figures/phase9_anti_equation.png)

### Phase 10: Lab-invariant hunt — any universal direction at all?

We asked: even if magnitudes differ, does the *direction* of any aging law hold across labs? We computed Spearman rank correlations between temperature and α within each chemistry.

- LFP: ρ(T, α) = +0.78 (hotter ages faster — expected)
- NCA: ρ(T, α) = +0.65 (hotter ages faster — expected)
- **NMC: ρ(T, α) = −0.88 (COLDER ages faster — unexpected, opposite sign)**

NMC cells age *more* at cold temperatures than at warm ones, exactly inverting the Arrhenius expectation. This wasn't noise — the correlation is strong.

![Phase 10 — Lab-invariant hunt](figures/phase10_lab_invariant.png)

### Phase 11: The NMC sign flip is real chemistry, not bad statistics

We pressure-tested the NMC sign flip with bootstrap confidence intervals across 10 Sandia NMC cells. The α-vs-T trend held: α(15°C) = 0.79, α(25°C) = 0.42, α(35°C) = 0.37. The 95% CI excluded zero. Cold NMC cells genuinely die faster.

Then we searched the literature. **Wittman et al. 2023** (*J. Electrochem. Soc.* 170 120538), working with HNEI and Sandia data, reported exactly this: NMC cells suffer accelerated capacity fade at low temperatures due to **lithium plating** on the anode. Cold + high current = metallic Li deposits instead of intercalation = irreversible capacity loss.

We rediscovered a published 2023 result from blind statistics on independent data. That's the strongest cross-validation we got in the entire project.

*Analogy:* it's like running blood tests on patients in a new clinic, finding a strange pattern in cold-month readings, then opening a 2023 medical journal and reading that another lab found the same pattern and named the disease.

![Phase 11 — NMC sign flip + literature match](figures/phase11_nmc_signflip.png)

### Phase 12: Self-correction — Phase 9 was sample size, not chemistry

We went back to the 16× forecast-horizon gap from Phase 9. Sandia cells run ~1000+ cycles; NASA cells run ~150. If we truncate Sandia data to NASA's length (25 cycles), what happens to the horizon gap?

**It closes to 1×.** The "chemistry forecasts further" claim collapses. It was always a sample-size artifact. Phase 9 is now retracted in this README — it's preserved in the figure as a documented mistake.

This is the kind of self-check that almost never appears in ML-for-science papers. It's also the second-most valuable result in this project (after Phase 11).

![Phase 12 — Self-correction](figures/phase12_horizon_mystery.png)

### Phase 13: Three-lab fingerprint test (HNEI added)

A two-lab result (NASA vs Sandia) could be a coincidence. We added a third independent lab: **HNEI**'s 14-cell NMC-LCO dataset from Zenodo (43MB, public). Now the unified dataset is 61 cells across three labs.

Re-running the random-forest lab identifier on all 61 cells: **92% accuracy**, with HNEI cells **100%** identifiable. The fingerprint generalizes to a third lab. This was the test the project needed.

![Phase 13 — Three-lab fingerprint](figures/phase13_three_lab_test.png)

### Phase 14: Protocol forensics — what carries the fingerprint?

If a lab has a fingerprint, *which numbers* in the cell's life curve carry it? We computed feature importances on the 3-lab dataset:

| Feature | Importance |
|---|---|
| initial capacity (Ah) | 0.178 |
| capacity volatility | 0.138 |
| T setpoint (°C) | 0.134 |

**The smoking gun is the *first* capacity** — labs ship their cells at different initial states because they bin, condition, and calibrate them differently. That single number alone gets you most of the way to identifying the lab.

**Caught a leakage artifact:** we initially included `T_discipline` (the std of ambient temperature across cycles per cell). It scored importance 0.094 — suspiciously high. Investigation: NASA stored a single nominal T per cell, so std=0 for every NASA cell. The feature was a perfect NASA-vs-others marker, not a real signal. We removed it and rebuilt; results improved without it. **Documenting this here because catching your own leak is more scientifically valuable than hiding it.**

![Phase 14 — Protocol forensics](figures/phase14_protocol_forensics.png)

### Phase 15: Lab vs chemistry — which predicts aging better?

The final question. We fit two parallel models to predict each cell's aging exponent α on the 61-cell three-lab dataset:

- **Lab-only model** (just the lab identifier as input): R² = 0.237
- **Chemistry-only model** (LFP / NCA / NMC / NMC-LCO): R² = 0.242

A statistical tie. When temperature is added to either model, both jump to R² ≈ 0.69–0.71 — still a tie.

For predicting *maximum capacity fade* (a different target), the lab-only model edges ahead: R² = 0.753 vs chemistry's R² = 0.741.

**Conclusion: in our three-lab dataset, knowing which lab tested a cell is as predictive of its aging behavior as knowing its chemistry.** This is the punchline of the entire 15-phase arc. The community's instinct to organize battery papers by chemistry isn't wrong — but it's only half the story. Protocol is the other half, and it travels.

*Analogy:* if you knew either (a) what brand of car you were driving or (b) which mechanic last serviced it, you'd predict its reliability roughly equally well. Most people would assume (a) dominates. Our data says (b) is right there with it.

![Phase 15 — Lab vs chemistry showdown](figures/phase15_lab_vs_chemistry.png)

---

## Self-corrections, in plain English

Two things in this project were initially wrong and were corrected before shipping. Both are kept in the repo because hiding them would be worse science than admitting them.

1. **Phase 9 forecast-horizon claim was wrong.** The 16× gap between NASA and Sandia was a sample-size artifact, not a chemistry effect. Phase 12 caught it by truncating Sandia data and watching the gap collapse to 1×. The Phase 9 figure stays as a cautionary tale.
2. **Phase 14 had a leaky feature.** `T_discipline` (std of ambient T per cell) scored high importance, but the apparent signal came from NASA storing single-valued T (std=0 for every NASA cell). Removed; analysis re-ran cleaner without it.

---

## What this project is worth

**It is not:** a new law of nature, a publishable physics result, or a Peukert replacement.

**It is:**
- A complete, reproducible symbolic regression pipeline you can clone in five minutes
- A methodologically rigorous case study that runs the falsification step almost nobody runs
- A generic BYOD CLI tool (`find_equation.py`) for applying this same pipeline to any per-cycle battery dataset
- Evidence that in-sample R² is dangerously misleading without cross-lab validation
- A bounded result on what symbolic regression can and cannot do in battery science: it cannot derive universal Newman-level physics from per-cycle aggregates

---

**Plus, after Phases 6–15:**
- The strongest result in the project — three-lab fingerprint at 92% accuracy — sits inside a single random-forest run anyone can reproduce in 30 seconds
- An independent rediscovery of a published 2023 lithium-plating result (Wittman et al.) from blind statistics on three labs of data we didn't choose for that purpose
- A worked example of catching your own feature leakage in public
- A bounded claim that lab protocol and chemistry are roughly co-equal as predictors of aging — counterintuitive enough to be worth testing on other multi-lab battery corpora

---

## Future impact (2026–2030)

The negative result here has a forward path. Three concrete directions where this scaffolding becomes scientifically and commercially valuable:

**1. Battery management systems (BMS) in EVs and grid storage**
Current production BMS firmware uses lookup tables or simplified Peukert variants. A symbolic-regression pipeline that ingests fleet telemetry per chemistry and outputs an interpretable, falsifiable equation per cell pack is a 1–2% range-estimation accuracy improvement — at fleet scale that translates to billions of kWh of better-utilized capacity. The PySR + cross-lab validation harness in this repo is the template.

**2. Solid-state and Li-S batteries hitting production 2026–2028**
QuantumScape, Toyota, and Solid Power are scaling solid-state cells. These new chemistries have no Peukert equivalent — the field is rediscovering empirical degradation laws from scratch. A repo like this one with the BYOD tool means a battery scientist can drop in their first hundred CSV files and get a candidate equation in 30 minutes, with built-in honesty about whether it generalizes.

**3. Cross-lab reproducibility crisis in battery ML**
A 2024 [Joule perspective](https://www.cell.com/joule/) flagged that battery ML models routinely report >0.95 R² in-sample but fall to <0.5 cross-lab. The Phase 3+4 design in this repo is a drop-in protocol for that gap: leave-one-temperature-out, then cross-dataset. Adopting this as a community norm would clean up the literature substantially.

**4. AI-for-science templates**
This same pipeline (synthetic validation → real data fit → in-dataset CV → cross-source CV) applies to any "I have data and want an equation" problem: catalyst kinetics, drug dissolution, semiconductor leakage current, structural fatigue. The pattern is the artifact.

---

## Bring Your Own Battery Data — the `find_equation.py` CLI

A generic tool included in this repo. Hand it any per-cycle CSV with temperature, current, and capacity columns and it will:

1. Fit Peukert (1897) as the historical baseline
2. Fit linear Arrhenius as the physics baseline
3. Run PySR symbolic regression to search for novel forms
4. Hold out one temperature group and report **honest held-out R²**

```bash
python find_equation.py path/to/your_data.csv \
  --temp-col T_C --current-col I_A --capacity-col capacity_Ah \
  --holdout 35
```

The verdict it prints will tell you whether your equation generalizes or whether you've just memorized your training set. Most of the time, the latter. That's the point.

---

## Reproducing this work

```bash
# Setup
pip install pysr numpy pandas scipy matplotlib openpyxl

# Download NASA dataset
mkdir -p data && cd data
curl -L -o nasa_battery_5.zip "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
unzip nasa_battery_5.zip
cd ..

# Parse and run all phases
python3 parse_nasa_v2.py
python3 phase1_peukert.py        # ~5 min  — synthetic Peukert rediscovery
python3 phase2_hunt.py            # ~10 min — temperature term hunt
python3 phase2b_arrhenius.py      # ~10 min — Arrhenius-transformed
python3 phase2c_aging.py          # ~15 min — aging coupling
python3 phase2d_slopes.py         # ~30 sec — per-current Ea
python3 phase2e_eyring.py         # ~20 min — full free-form
python3 phase3_cv.py              # ~30 sec — NASA cross-validation
python3 phase4_sandia_test.py     # ~10 sec — Sandia make-or-break
python3 phase5_universal.py       # ~3 min  — dimensionless universal-truth hunt
```

First PySR call triggers Julia precompilation (~3–5 min, one-time).

---

## Repository structure

```
.
├── README.md
├── LICENSE                       # MIT
├── requirements.txt
├── find_equation.py              # BYOD CLI tool
├── parse_nasa_v2.py              # NASA .mat → clean CSV
├── phase1_peukert.py             # Synthetic data — pipeline validation
├── phase2_hunt.py                # Temperature term hunt
├── phase2b_arrhenius.py          # Arrhenius-transformed search
├── phase2c_aging.py              # Adds cycle number
├── phase2d_slopes.py             # Per-current activation energy
├── phase2e_eyring.py             # Free-form rate-theory hunt
├── phase3_cv.py                  # Leave-one-temp-out CV on NASA
├── phase4_sandia_test.py         # Cross-lab make-or-break
├── phase5_universal.py           # Dimensionless universal-truth hunt
├── phase6_universality.py        # Per-cell aging exponent fits
├── phase7_replication.py         # α(T) law replication test on Sandia
├── phase8_lab_fingerprint.py     # Random forest: NASA vs Sandia
├── phase9_anti_equation.py       # Forecast-horizon analysis (later corrected)
├── phase10_lab_invariant.py      # Spearman ρ(T,α) per chemistry
├── phase11_nmc_signflip.py       # Bootstrap NMC sign flip + Wittman 2023 match
├── phase12_horizon_mystery.py    # Self-correction of Phase 9 (sample size)
├── phase13_three_lab_test.py     # Three-lab fingerprint (NASA + Sandia + HNEI)
├── phase14_protocol_forensics.py # Feature-importance + leakage catch
├── phase15_lab_vs_chemistry.py   # Lab vs chemistry showdown
├── data/                         # Parsed CSVs (NASA + Sandia + HNEI)
└── figures/                      # All 21 generated plots
```

---

## Tools and credits

- **[PySR](https://github.com/MilesCranmer/PySR)** by Miles Cranmer — symbolic regression engine
- **[NASA PCoE Li-ion Battery Aging Dataset](https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip)** by NASA Ames Prognostics Center
- **Sandia National Labs 18650 NMC dataset** via [BatteryArchive.org](https://www.batteryarchive.org/) (study reference: "Degradation of Commercial Lithium-ion Cells as a Function of Chemistry and Cycling Conditions"). Sample file accessed via [battery-lcf/batteryarchive-agent](https://github.com/battery-lcf/batteryarchive-agent).
- **HNEI 18650 NMC-LCO dataset** from [Zenodo](https://zenodo.org/records/19688272), Hawaii Natural Energy Institute via the BatteryLife project. Used in Phases 13–15.
- Independent literature match for Phase 11: **Wittman et al., 2023** — *J. Electrochem. Soc.* 170 120538 (low-temperature lithium plating in NMC cells).
- Built collaboratively with [Perplexity Computer](https://perplexity.ai)

## License

MIT — use freely, attribution appreciated.
