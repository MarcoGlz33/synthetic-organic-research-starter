# E0b v1.7 synthetic validation · 15 December 2026

**1. Spike availability drives the causal collapse of prior transfer—and one-sided weak-prior censoring amplifies silent-sweep gains.** At a locked target-specific near-threshold input (`14/18` discordant targets across all `6/6` groups), `S` reduced mean CRPS by **15.57%** (`+0.002606`, `14/14` targets) on silent repeats (`0` spikes) and fell **tenfold** to **1.90%** (`+0.000256`, `9/14` targets) on active repeats (`1–3` spikes) at the **exact same stimulus amplitude** (within-neuron shift `+0.002351`, `14/14` targets, sign & Wilcoxon $p = 1.22 \times 10^{-4}$). Holding silence fixed (`0` spikes), raising input from `25%` to near-threshold nearly **doubled** `S` gain (`+8.67% → +15.36%`, `15/16` targets, Wilcoxon $p = 6.10 \times 10^{-5}$) because higher subthreshold peaks censor `W`'s uniform `[5, 45]` mV threshold prior upward (`gap` bias `-0.32 → +6.72 mV`, predicted spikes `19.6 → 7.4`)—and even caused the deliberately mismatched higher-excitability prior `S+` to beat matched `S` (`+19.50%` vs `+15.57%`) on near-threshold silent repeats.

**2. Unbiased second-difference estimation plus joint `(log_sd, rho)` propagation resolves the v1.6 measurement-noise undercoverage and matches oracle controls.** Across `2,748/2,748` `joint` fits (`48` sources + `2,700` targets at `N = 16,384`), every fit passed `ESS >= 200` (`min ESS = 1,468`, zero optimizer warnings, zero errors), whereas v1.6 `plugin` failed ESS once (`115.3` on `correlated_high`) and severely undercovered noise timescales under correlated recording noise (`9/18` at $\rho = 0.65$, `4/18` at $\rho = 0.80$, `6/17` on `correlated_mix`).

**Keep cohort work closed.** All findings remain strictly synthetic; biological validity, real action-potential event detection, and non-stationary drift are untested.

![Within-neuron causal scarcity and noise-timescale interval coverage](../../results/e0b_v17_validation.png)

## What was tested

The [locked protocol](e0b_v17_plan.md) (`SHA256 c6c067e2…`) generated six fresh independent groups (two each of base, fast, and slow adaptation families), 66 fresh identities (`48` sources, `18` targets), and `12` fresh base waveforms, all verified disjoint from v1.3–v1.6 and `v17-dev`.

- **Causal scarcity (`joint`):** Seven independently seeded pilot simulations per target located each cell's median spike-onset amplitude (`level`, range `0.4333–0.9210`, median `0.6244`, `0/18` boundary hits). Five independent first-sweep realizations (`near0..near4`) at fixed `level` shared an identical full-strength second sweep and identical held-out prediction sweeps with `quarter` (`25%`) and `continuous` (`100%`). Pilot simulations never entered scored fits.
- **Measurement uncertainty (`joint` vs `plugin` vs `oracle`):** Six matched reference conditions (`continuous`, `offgrid`, `random_mix`, `correlated` at $\rho = 0.65$, `correlated_high` at $\rho = 0.80$, and compound `correlated_mix` = `random_mix` + $\rho = 0.65$) compared `joint` (v1.7 second-difference 98%-trimmed variogram + joint `(log_sd, rho)` inference + mixture fast-timescale ridge anchors), `plugin` (v1.6 first-difference MAD plug-in), and `oracle` (exact true `(block_sd, rho)` plugged into v1.6), sharing identical raw traces, held-out responses (`19.81–20.44` mean spikes), and learned group priors.
- **Additional stresses (`joint`):** On-grid `variable_switch` (`400/600` ms, $t_4$), out-of-grid `offgrid_switch` (`320/450/700` ms, $t_4$, intentionally outside the `{400, 500, 600}` ms screening grid), and `gradual` ramped resets.

## 1. Information scarcity and causal mechanism

Across the `90` near-threshold repeats (`18` targets × `5`), `41` (`45.6%`) were silent and `49` (`54.4%`) were active, yielding **`14/18` discordant targets spanning all `6/6` groups** (`2` targets stayed silent in all five repeats; `2` fired in all five). To account for repeated measures statistically, each target's silent repeats and active repeats were averaged within target before pooling (equal weight per neuron).

### Within-neuron silence vs. spiking at identical fixed input (`k = 1`, `n = 14` discordant targets)

| Arm vs W | Silent raw gain (ratio, wins) | Active raw gain (ratio, wins) | Within-neuron $\Delta$ (sil − act) | $\Delta > 0$ (groups+) | Wilcoxon $p$ | Pred spikes (sil / act) | `gap` bias mV (sil / act) | `A` bias pA (sil / act) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **W** (ref) | `0` (W CRPS `.016736`) | `0` (W CRPS `.013475`) | `0` | — | — | `7.20 / 20.56` | `+6.68 / −0.08` | `+111.0 / +12.4` |
| **S (learned)** | **`+.002606` (+15.57%, 14/14)** | **`+.000256` (+1.90%, 9/14)** | **`+.002351`** | **`14/14` (6/6)** | `1.22e−4` | `15.13 / 19.92` | `+2.03 / −0.11` | `−1.6 / −1.3` |
| **S− (lower exc.)** | `−.000016` (−0.09%, 9/14) | `+.000298` (+2.21%, 9/14) | `−.000314` | `9/14` (4/6) | `0.855` | `8.35 / 19.15` | `+6.14 / −0.01` | `+26.7 / +12.9` |
| **S+ (higher exc.)** | **`+.003263` (+19.50%, 14/14)** | `+.000106` (+0.79%, 6/14) | `+.003157` | `14/14` (6/6) | `1.22e−4` | `20.45 / 21.39` | `+0.79 / −0.18` | `−23.4 / −12.7` |
| **S×3 (widened)** | `+.001487` (+8.89%, 14/14) | `+.000233` (+1.73%, 10/14) | `+.001254` | `14/14` (6/6) | `1.22e−4` | `10.77 / 20.32` | `+5.09 / −0.09` | `+14.0 / +3.6` |

Leave-one-group-out range for `S`'s within-neuron shift $\Delta$: `[+.002139, +.002501]`. After adding the normal full-strength second sweep (`k = 2`), the advantage vanishes completely (`S` gain `−0.08%` silent-first vs `−0.00%` active-first, `7/14` wins). Across all `18` targets averaged equally over their five repeats, pooled `near` `S` gain is `+9.99%` (`18/18` wins, `6/6` groups) at `k = 1` and `+0.01%` at `k = 2`.

**Step-function collapse on the very first spike (target-weighted strata within fixed `level`, `k = 1`):**

| Detected spikes | Repeats | Distinct targets | S raw gain (ratio) | S wins | W `gap` bias (mV) | W `A` bias (pA) | Pred spikes (W / S) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0` | 41 | 16 | `+.002630` (+15.36%) | `16/16` | `+6.72` | `+102.5` | `7.4 / 15.7` |
| `1` | 35 | 15 | `+.000307` (+2.39%) | `11/15` | `−0.08` | `+10.9` | `20.0 / 19.6` |
| `2` | 11 | 6 | `+.000181` (+1.84%) | `3/6` | `−0.27` | `+8.6` | `16.9 / 16.5` |
| `3+` | 3 | 3 | `+.000197` (+1.40%) | `2/3` | `−0.03` | `+5.4` | `22.8 / 22.2` |
| `100%` full (`continuous`) | 18 | 18 | `−.000012` (−0.10%) | `11/18` | `−0.05` | `+0.6` | `20.0 / 20.0` |

**Mechanistic interpretation:** Under full-trace intracellular Kalman replay (`src/e0b_v13.py`–`v17.py`), a **single observed spike** immediately constrains threshold gap (`W` bias `+6.72 → −0.08 mV`) and reveals the post-spike hyperpolarizing adaptation decay directly in the 1 kHz voltage trace (`W` `A` relative MAE drops from `437.9%` to `59.9%` vs `S`'s `18.7%`). A small residual `S` benefit (`+1.9–2.4%`) persists at 1–2 spikes because adaptation remains noisier than threshold, then disappears by `~10+` spikes.

### Critical artifact & censoring-geometry finding: amplitude contrast holding silence fixed (`n = 16` neurons silent in both `quarter` and `near`)

| Arm | `25%` silent (`peak−E_L = 14.7 mV`) gain | Near silent (`peak−E_L = 28.7 mV`) gain | $\Delta$ (Near − 25%) | Wins (groups+) | Wilcoxon $p$ | `gap` bias (25% / Near) | Pred spikes (25% / Near) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W** (ref) | `0` (W CRPS `.016031`) | `0` (W CRPS `.017129`) | — | — | — | `−0.32 / +6.72` | `19.55 / 7.41` |
| **S** | `+.001390` (+8.67%) | `+.002630` (+15.36%) | **`+.001240`** | `15/16` (6/6) | `6.10e−5` | `−0.28 / +2.08` | `22.44 / 15.66` |
| **S−** | `−.000711` (−4.43%) | `−.000060` (−0.35%) | `+.000651` | `14/16` (5/6) | `0.0183` | `+5.90 / +6.24` | `9.75 / 8.51` |
| **S+** | **`−.006009` (−37.49%)** | **`+.003182` (+18.58%)** | **`+.009192`** | `16/16` (6/6) | `3.05e−5` | `−6.32 / +0.74` | `51.66 / 21.62` |
| **S×3** | `+.000770` (+4.80%) | `+.001513` (+8.83%) | `+.000742` | `15/16` (6/6) | `1.53e−4` | `−0.23 / +5.10` | `24.70 / 11.26` |

**Why this matters scientifically:** This explains why v1.6 saw a *larger* gain at `50%` (`13.08%`) than at `25%` (`8.76%`) and flags an important caveat:
1. **Genuine scarcity transfer exists without censoring bias:** At `25%` input (all `18/18` silent, `k = 1` gain `+9.26%`, `15/18` wins; `k = 0` gain `+27.48%`, `18/18` wins), `W` has virtually zero threshold bias (`−0.32 mV`), and `S` beats `W` cleanly (`S` beats `B0` +33.0%, `B1` +25.4%, `B2` +33.0%, `rate_only` +24.4%) because `W`'s broad uniform adaptation box (`[0, 300]` pA, mean `150` vs population centers `20/40/80`) carries `+102.3 pA` bias while `S−` (`−4.41%`) and `S+` (`−37.86%`) properly incur mismatch penalties.
2. **One-sided censoring amplifies `W` error and reverses `S+` mismatch near threshold:** At higher silent amplitude (`peak − E_L = 28.7 mV`), conditioning on `0` spikes truncates every prior's `gap` distribution from below (`gap > ~29 mV`). For `W` (`Uniform[5, 45]`), this pushes the posterior mean to `~37 mV` (`+6.72 mV` bias), making `W`'s CRPS **worse** at higher silent input (`.016031 → .017129`) and collapsing predicted counts (`19.6 → 7.4`). Even matched `S` shifts `+2.08 mV` upward (exact Bayesian conditioning on the post-hoc event of staying silent at a 50%-firing input!), which accidentally cancels `S+`'s `−6.32 mV` low-threshold mismatch (`gap` bias `+0.74 mV`, `21.6` predicted vs `19.8` observed spikes), letting mismatched `S+` **beat matched `S` (`+18.58%` vs `+15.36%`)** on near-threshold silent repeats!
3. **Excitability correlations (`n = 14–16`):** Larger `near_silent` `S` gains correlate with higher input resistance (`r = +0.59`, $p = 0.028$) and higher held-out firing (`Spearman = +0.67`, $p = 0.063$ Pearson); `quarter` `S` gain correlates with lower onset `level` (`r = −0.52`, $p = 0.040$) and higher held-out firing (`r = +0.56`, $p = 0.024$)—meaning more excitable cells with higher held-out spike counts suffer more CRPS penalty when `W` under-predicts.

## 2. Recording-noise estimation and uncertainty calibration

### Calibration-only estimator bias (`d2` 2nd-difference trimmed vs `d1` v1.4 1st-difference MAD, `36` sweeps/condition)

| Condition | `d2` `block_sd` bias (MAE / max) | `d1` `block_sd` bias (MAE / max) | `d2` $\rho$ bias | `d1` $\rho$ bias | Event recall / prec / timing MAE |
|---|---:|---:|---:|---:|---:|
| `continuous` / `offgrid` / `random_mix` | **`+0.09%`** (`0.18%` / `0.52%`) | `+0.95%` (`0.98%` / `2.68%`) | `+0.0015` | `+0.0061` | `1.000 / 1.000 / 0.000 ms` |
| `correlated` ($\rho = 0.65$) | **`+0.95%`** (`2.06%` / `6.41%`) | `+3.31%` (`3.66%` / `11.80%`) | `+0.0027` | `+0.0109` | `1.000 / 1.000 / 0.000 ms` |
| `correlated_high` ($\rho = 0.80$) | **`+2.39%`** (`4.67%` / `17.28%`) | `+6.82%` (`7.36%` / `22.48%`) | `+0.0048` | `+0.0146` | `1.000 / 1.000 / 0.000 ms` |
| `correlated_mix` ($\rho = 0.65$) | **`+0.99%`** (`2.07%` / `6.41%`) | `+3.00%` (`3.60%` / `10.90%`) | `+0.0029` | `+0.0098` | `1.000 / 1.000 / 0.000 ms` |
| `gradual` (ramped resets) | **`+0.07%`** (`0.16%` / `0.45%`) | `+1.07%` (`1.11%` / `2.77%`) | `+0.0018` | `+0.0062` | `1.000 / 1.000 / 0.010 ms` |

Second differences cancel local linear voltage slope $V'(t)\,\Delta t$, cutting white-noise `block_sd` bias **10×** and correlated `block_sd` / $\rho$ biases **3×–4×** before joint inference even starts.

### Matched three-way uncertainty calibration (`W`, `k = 2` primary and `k = 1` in parentheses; nominal 90% = `16.2/18`)

| Condition (target param) | Method | Family ok | $\tau_m$ MAE (cov) | $\sigma$ cov | Primary $\tau_n$ bias / MAE (cov) | Slow $\tau_n$ / share cov | `block_sd` / $\rho$ cov |
|---|---|---:|---:|---:|---:|---:|---:|
| **`continuous`** (`time_ms`) | `plugin` | 18 | `.472` (17) | 15 | `+.048 / .214` (15; k1: 16) | — | — |
| | **`joint`** | 18 | `.466` (17) | 13 | **`−.018 / .211`** (15; k1: 15) | — | **17/18** (k1: 15) / — |
| | `oracle` | 18 | `.466` (17) | 15 | `−.016 / .204` (16; k1: 15) | — | — |
| **`offgrid`** (`fast_ms`) | `plugin` | 18 | `.650` (16) | 14 | `+.142 / .180` (12; k1: 15) | 17 / 14 | — |
| | **`joint`** | 18 | `.647` (16) | 14 | **`−.001 / .195`** (14; k1: **18**) | 16 / 13 | **16/18** (k1: 17) / — |
| | `oracle` | 18 | `.649` (16) | 15 | `+.009 / .177` (14; k1: 17) | 16 / 16 | — |
| **`random_mix`** (`fast_ms`) | `plugin` | 18 | `.579` (16) | 15 | `+.115 / .142` (15; k1: 16) | 16 / 14 | — |
| | **`joint`** | 18 | `.576` (16) | 13 | **`−.000 / .148`** (14; k1: **17**) | 15 / 15 | **16/18** (k1: 17) / — |
| | `oracle` | 18 | `.580` (16) | 14 | `+.010 / .143` (14; k1: 16) | 15 / 14 | — |
| **`correlated`** ($\rho=.65$, `time_ms`) | `plugin` | 18 | `.582` (16) | 12 | `+.321 / .424` (**9**; k1: 15) | — | — |
| | **`joint`** | 18 | `.517` (17) | **16** | **`+.011 / .256`** (**14**; k1: 15) | — | **15/18** (k1: 16) / **14/18** (k1: 18) |
| | `oracle` | 18 | `.514` (17) | 15 | `+.003 / .231` (15; k1: 15) | — | — |
| **`correlated_high`** ($\rho=.80$, `time_ms`) | `plugin` | 18 (k1: 17) | `.673` (15) | **9** | **`+.756 / .883`** (**4**; k1: **4/17**) | — | — |
| | **`joint`** | **18** | **`.547`** (16) | **16** | **`+.028 / .274`** (**13**; k1: **16**) | — | **17/18** (k1: 17) / **14/18** (k1: 18) |
| | `oracle` | 18 | `.542` (17) | 16 | `+.019 / .246` (14; k1: 16) | — | — |
| **`correlated_mix`** ($\rho=.65$, `fast_ms`) | `plugin` | 17 | `.608` (15) | **6** | **`+.497 / .592`** (**6/17**; k1: 9/17) | 16 / **8/17** | — |
| | **`joint`** | **18** | `.591` (15) | **16** | **`+.010 / .185`** (**17**; k1: **18**) | **17 / 15** | **18/18** (k1: 18) / **17/18** (k1: 17) |
| | `oracle` | 18 | `.589` (15) | 15 | `+.007 / .187` (16; k1: 16) | 15 / 15 | — |

**Key calibration conclusions:**
1. **`joint` removes the plug-in noise bias completely and tracks `oracle` across all six conditions:** On `correlated`, `correlated_high`, and `correlated_mix`, `joint` slashes timescale bias by **27×–50×**, slashes MAE by **1.7×–3.2×**, restores `sigma` coverage from `6–12/18` to `16/18`, achieves `15–18/18` `block_sd` coverage (`rel_bias <= 0.0025`) and `14–18/18` $\rho$ coverage (`|bias| <= 0.0067`), and matches `oracle` CRPS within `−0.26%` to `+0.35%`.
2. **Honest residual limitation:** Even `oracle` (exact true measurement `block_sd` and $\rho$) lands at `14/18` (~78%, within 95% binomial sampling variability `[13, 18]` for `Binom(18, 0.90)`) on `offgrid`, `random_mix`, and `correlated_high` at `k = 2` (and `13–14/18` for `joint`), while `k = 1` hits `15–18/18` across all six conditions. Recording-noise propagation is therefore no longer the bottleneck; any tiny remaining `k = 2` tightness comes from finite-sample fluctuation or the approximate Gaussian threshold-event likelihood itself.
3. **Switching schedules (`variable_switch` vs `offgrid_switch`):** On-grid `variable_switch` recovered `18/18` families and `18/18` periods (`tau_m` `16/18`, `fast_ms` `17/18` MAE `.052 ms`, `slow_ms` `18/18`). Out-of-grid `offgrid_switch` (`320/450/700` ms) fell back cleanly to stationary `mixture` in `18/18` targets with well-calibrated physical recovery (`tau_m` `16/18` MAE `.494 ms`, `sigma` `16/18`, `block_sd` `15/18`) and matching held-out CRPS (`.012204` vs `.012369` on-grid), while confirming that the fixed `{400, 500, 600}` ms grid does not identify arbitrary switching clocks.

## 3. Audit, numerical reliability, and limitations

The single `v17-confirm-01` confirmation ran in **2,018 seconds** on 16 workers (`0` exceptions, `0` blocked groups, `0` optimizer warnings across all `4,908` fits):

| Fit set | Passed / Total | Min ESS | Max particle weight | Notes |
|---|---:|---:|---:|---|
| `sources_joint` | **48 / 48** | `4,124` | `0.00146` | 47 `single`, 1 false `switching` (`2.1%` FPR at $\Delta\text{LL} \ge 8$) |
| `joint` targets (all 15 conds) | **2,700 / 2,700** | **`1,468`** | **`0.00759`** | 100% pass; right-truncated silent gap & mixture fast-anchors effective |
| `plugin` targets (6 ref conds) | `1,079 / 1,080` | `115.3` | `0.09054` | **1 failure retained:** `panel=2, cell=1, correlated_high, k=1, arm=S` (`3` events) |
| `oracle` targets (6 ref conds) | **1,080 / 1,080** | `794.7` | `0.03389` | Lower min ESS than `joint` (`795` vs `1,468`) because `oracle` uses v1.6's unanchored `df=8` proposal |

**Remaining limitations & honest scope boundaries:**
1. **Strictly synthetic:** Synthetic hard/ramped LIF resets (`100%` detection recall/precision) do not prove performance on biological action potentials, dendritic/ionic currents, or session drift (which E0a already measured on the development cell).
2. **Weak-prior sensitivity under silence:** Because `W`'s uniform bounds (`A ∈ [0, 300]` pA, `gap ∈ [5, 45]` mV) drive both the `+102 pA` silent adaptation bias and the `+6.7 mV` near-threshold censoring shift, silent-sweep transfer gains depend quantitatively on the choice of weak prior and population center.
3. **Full-trace vs. spike-only identifiability:** The rapid 1-spike collapse (`+15.6% → +1.9%`) is a property of observing the clean 1 kHz intracellular voltage trajectory after every spike; on real cells with noisy/complex post-spike conductance dynamics (where 1 spike does NOT cleanly identify `(A, tau_a)`), prior transfer at 1–5 spikes could differ substantially.
4. **Fixed switching grid & AR(1) recording-noise assumption:** Arbitrary switching periods fall back to `mixture`, and real patch-clamp noise may include 1/f or multi-pole electrode spectra beyond AR(1).

## Artifacts and reproduction

[Protocol](e0b_v17_plan.md) · [Model](../../src/e0b_v17.py) · [Driver](../../scripts/e0b_v17_validation.py) · [Audit/Summary](../../scripts/e0b_v17_summary.py) · [Plot](../../scripts/e0b_v17_plot.py) · [Full run](../../results/e0b_v17_full.json) · [Summary JSON](../../results/e0b_v17_summary.json) · [Tests](../../tests/test_e0b_v17.py)

Run `scripts/e0b_v17_summary.py` and `scripts/e0b_v17_plot.py` to regenerate all numbers and `results/e0b_v17_validation.png` without refitting. All `68` synthetic regression tests pass. No cohort files, real recordings, or frozen specifications were accessed or modified.

## Recommendations for next steps

1. **Before touching real cohort data, test two synthetic realism gaps revealed by v1.7:**
   - *Model-mismatch & non-stationary drift transfer at 1–2 active sweeps:* Does `S` retain a practical advantage at `1–5` spikes when the true neuron has omitted biological mechanisms (e.g., voltage-gated subthreshold current, non-exponential adaptation, or session threshold drift D1) that prevent 1 spike's voltage trace from pinning `(gap, A, tau_a)`?
   - *Weak-prior sensitivity check on silent sweeps:* Verify silent-sweep transfer under an alternative weakly informative prior (e.g., log-normal / weakly-centered `gap` and `A`) so claims separate genuine hierarchical transfer from uniform-box censoring geometry.
2. **Owner decision gate:** With v1.7 resolving measurement-uncertainty calibration (`2,748/2,748` fits valid, `min ESS = 1,468`, matching oracle across correlated and mixed noise) and clarifying the exact synthetic mechanism of scarce-evidence transfer, the owner can decide whether to run a synthetic model-mismatch/drift transfer study (v1.8) or draft a formal protocol amendment (with biological action-potential masking and drift handling) before authorizing any development-cell or cohort work.
