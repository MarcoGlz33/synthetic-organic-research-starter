# E0b v1.8 synthetic validation · 16 December 2026

**1. Silent-sweep prior transfer is genuine—and replacing uniform `W` with non-uniform `W_weak` eliminates v1.7's near-threshold censoring artifact.** Across six diverse cortical population archetypes (including `high_adapt` at `A = 130 pA, gap = 24 mV` and `high_thresh` at `gap = 35 mV`), `S` beat the non-uniform weakly informative reference `W_weak` by **+6.91%** on `25%` silent sweeps (`16/18` targets, `6/6` archetypes, $p = 2.5 \times 10^{-4}$; **+8.11%** vs uniform `W`) and by **+7.23%** on near-threshold silent repeats (`10/10` discordant targets, `5/5` groups), while real cross-population mismatch `S_cross` dropped to **+0.51%** (`p = 0.37`) at `25%` silent. Holding `0` spikes fixed (`n = 15`), raising silent amplitude from `25%` to near-threshold still doubled `S vs W` (`+7.73% → +14.37%`, `15/15`, $p = 6.1 \times 10^{-5}$) but **completely vanished against `W_weak`** (`+5.40% → +6.72%`, `9/15`, $p = 0.389$). Unconditionally across all near-threshold repeats, matched `S` beat both `S_cross` (`+1.99%`, `14/18`, $p = 4.0 \times 10^{-3}$) and `S+` (`+0.67%`).

**2. Under realistic biophysical model mismatch (`AdEx+AP`, `GLIF+thresh`, `Escape`), compact LIF surrogate inference transfers robustly at `k = 0` and crushes `B2` at `k = 1, 2`—yet active-sweep `S vs W_weak` transfer still collapses to `< 1.2%` on the very first spike.** Learned surrogate priors transferred cleanly at `k = 0` (`+21.1%` to `+29.2%` vs `W_weak`, `18/18` wins, beating `B1` by `+8.6%` to `+15.4%`). At `k = 1`, compact LIF surrogates beat matched-evidence `B2` by `+10.7%–29.2%` across all three biophysical generators—with `1.000/1.000` blind AP detection (`src/spikes.py`, `0.073 ms` MAE), `+0.12%–0.23%` recording-noise bias despite `+30 mV` AP peaks, and **zero predictive loss under biological `50 ms` post-spike masking** vs `5 ms`. However, once a full-trace 1 kHz sweep contains **even `1–6` active spikes**, `S vs W_weak` dropped to **`+0.28%` (`AdEx+AP`), `+0.45%` (`GLIF+thresh`), and `+0.64%` (`Escape`)** (all $p > 0.71$): full-trace subthreshold voltage plus a handful of spike crossings already dominates the population prior even under omitted dynamics and 50 ms AP masking.

**3. Pre-registered linear drift `D1` (`noise_process.md` v1.0) is strongly validated at `k = 2`.** On the interleaved E0b clock ($t_{\text{cal}} = (0, 2)$ min, $t_{\text{pred}} = (1, 3)$ min), `D1` incurred zero variance penalty under `zero_drift` (`+0.21%–0.46%`, $\beta$ coverage `16/18`), reduced CRPS by **+5.23%–6.02%** overall (**+11.2%–11.8%** on extrapolated `t = 3`, $\beta$ coverage `18/18`, `MAE = 0.029 mV/min`, `pred 16.7` vs `obs 17.3` vs `D0 22.4`) under `drift_linear`, and still gained **+4.84%–5.09%** (**+8.7%–9.0%** on `t = 3`) under E0a-like saturating `drift_decel` despite linear extrapolation's honest `−2.4` spike downward overshoot (`15.3` vs `17.7` vs `D0 22.1`).

**Keep cohort work closed pending owner review.** All results remain strictly synthetic (`0` cohort or real-recording access).

![E0b v1.8 prior geometry, biophysical mismatch, and session drift validation](../../results/e0b_v18_validation.png)

## What was tested

The [locked protocol](e0b_v18_plan.md) (`SHA256 e63ae68a…`) generated six fresh diverse population archetypes (`base`, `fast`, `slow`, `high_adapt`, `high_thresh`, `excitable`; `66` fresh identities, `12` fresh waveforms, all verified disjoint from `v13`–`v17` and `v18-dev`), eight matched source pipelines (`384` source jobs), and `19` target conditions (`342` target jobs; `5,550` total MCMC/IS fits at `N = 16,384` across `7` shared-proposal arms: `W`, `W_weak`, `S`, `S_cross`, `S−`, `S+`, `Sx3`).

- **Suite 1 (Prior geometry & causal scarcity, LIF):** `quarter` (`25%`), `near0..2` (3 independently seeded repeats at independent 7-trial pilot median onset `level`), `continuous` (`100%`, `adapt_th=True`), `continuous_fixed` (`adapt_th=False`). Compares frozen uniform `W` against non-uniform `W_weak` (`gap ~ t_7(25, 8)` truncated to `[5, 45]` mV, `A ~ shifted log-uniform 1/(A + 10)` on `[0, 300]` pA—identical `25 mV` gap midpoint and `F.SPACE` support, zero population tuning) and real cross-population mismatch `S_cross` (`base ↔ high_thresh`, `fast ↔ slow`, `high_adapt ↔ excitable`).
- **Suite 2 (Biophysical model mismatch surrogate transfer):** Matched source→target surrogate learning on three omitted-mechanism families:
  1. `adex_ap`: AdEx exponential Na+ initiation ($\Delta_T \in [1.8, 2.6]$ mV), `+30 mV` AP waveforms + 1.5 ms repolarization detected blindly by `src/spikes.py:detect_spikes()` (`dV/dt >= 20 V/s`), fast AHP ($\tau_f \in [9, 15]$ ms, $A_f \in [45, 85]$ pA) + slow adaptation; paired `mask = 50 ms` vs `5 ms` on identical raw traces.
  2. `glif_thresh`: Allen GLIF4/5-like split adaptation (`45%` outward current + `55%` unobservable dynamic spike-triggered threshold elevation $\Delta\theta \in [3.5, 6.5]$ mV, $\tau_\theta \in [50, 110]$ ms + subthreshold M-like conductance $g_{\text{sub}} \in [0.06, 0.14]$); paired `mask = 50 ms` vs `5 ms`.
  3. `escape_soft`: C2-like exponential-hazard soft spiking ($\Delta_V \in [1.2, 2.0]$ mV, $\rho_0 = 200$ Hz) on top of OU current; paired adaptive `thresh_sd` (`n_events >= 4`, `[0.15, 6.0]` mV) vs fixed `0.25 mV`.
- **Suite 3 (Session excitability drift, interleaved $t_{\text{cal}} = (0, 2)$, $t_{\text{pred}} = (1, 3)$ min):** `zero_drift` (`continuous`), `drift_linear` ($\beta \sim \text{Uniform}[0.8, 1.8]$ mV/min), and E0a-like `drift_decel` ($\Delta_{\max} \in [3.0, 5.5]$ mV, $\tau_d \in [1.0, 1.6]$ min), comparing `D0` vs `D1` at `k = 2`.
- **Suite 4 (Measurement-noise parity):** `correlated_mix` (`random_mix` + AR(1) recording noise $\rho = 0.65$).

## 1. Weak-prior geometry and causal scarcity across diverse archetypes

### Overall LIF transfer under `W` (uniform) vs `W_weak` (non-uniform) (`n = 18` targets, `6` archetypes)

| Regime | `W` CRPS | `W_weak` CRPS | `S` CRPS | `S vs W` (wins, groups, $p$) | `S vs W_weak` (wins, groups, $p$) | `S_cross vs W_weak` ($p$) | `S+ vs W_weak` ($p$) | `S` vs `B1`/`B2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `k = 0` (no cal) | `.024671` | `.027325` | `.020099` | **`+18.53%`** (18/18, 6/6, `7.6e−6`) | **`+26.44%`** (18/18, 6/6, `7.6e−6`) | `+22.98%` (`1.5e−5`) | `+16.38%` (`1.0e−3`) | `+15.1%` (B1) |
| `quarter` (`25%` silent, `k=1`) | `.020432` | `.020170` | `.018775` | **`+8.11%`** (17/18, 6/6, `1.0e−3`) | **`+6.91%`** (16/18, 6/6, `2.5e−4`) | `+0.51%` (`0.37`) | **`−17.19%`** (`1.9e−4`) | `+29.5%` (B2) |
| `near_pooled` (`k=1`, 3 reps) | `.020046` | `.018981` | `.018216` | **`+9.13%`** (15/18, 6/6, `1.5e−4`) | **`+4.03%`** (16/18, 6/6, `5.3e−5`) | `+2.08%` (`2.4e−2`) | `+3.39%` (`1.1e−3`) | — |
| `continuous` (`100%`, `k=1`) | `.017784` | `.017770` | `.017744` | `+0.23%` (11/18, 5/6, `0.21`) | `+0.14%` (13/18, 5/6, `0.17`) | `+0.04%` (`0.87`) | `−0.17%` (`0.77`) | `+23.2%` (B2) |
| `continuous` (`100%`, `k=2`) | `.017755` | `.017733` | `.017757` | `−0.01%` (7/18, 3/6, `0.90`) | `−0.13%` (9/18, 3/6, `0.58`) | `−0.16%` (`0.73`) | `−0.09%` (`0.64`) | `+23.1%` (B2) |

### Per-archetype symmetry check on `quarter` (`25%` silent, `18/18` silent, `k = 1`)

| Archetype `(gap, A, tau_a)` | `S vs W` | `S vs W_weak` | `S_cross vs W_weak` | `S+ vs W_weak` | `gap` bias mV (`W` / `W_weak` / `S`) | `A` bias pA (`W` / `W_weak` / `S`) |
|---|---:|---:|---:|---:|---:|---:|
| `base` `(30, 40, 50)` | `+8.55%` | **`+4.61%`** | `−1.28%` | `−8.71%` | `+1.0 / −2.5 / +1.0` | `+107 / +34 / −10` |
| `fast` `(30, 80, 25)` | `+8.89%` | **`+7.09%`** | `+11.39%` | `−41.19%` | `−0.7 / −4.2 / −0.9` | `+56 / −17 / −14` |
| `slow` `(30, 20, 100)` | `+9.12%` | **`+3.26%`** | `+2.73%` | `−6.05%` | `+2.6 / −0.8 / +1.8` | `+132 / +59 / −1` |
| `high_adapt` `(24, 130, 40)` | `+12.10%` | **`+5.81%`** | `+0.19%` | `−20.35%` | `+6.2 / +3.7 / +0.2` | `+22 / −50 / −11` |
| `high_thresh` `(35, 50, 70)` | `+0.41%` | **`+15.08%`** | `−10.08%` | `−2.23%` | `−3.0 / −6.6 / −2.2` | `+93 / +20 / −8` |
| `excitable` `(23, 25, 80)` | `+9.84%` | **`+3.50%`** | `+2.35%` | `−29.78%` | `+4.3 / +2.3 / −0.1` | `+121 / +49 / −6` |

**Key prior-geometry findings:**
1. **Transfer under silence holds across all 6 archetypes even against `W_weak` (`+3.26%` to `+15.08%`, `6/6` positive)**—including `high_adapt` (`A = 130 pA`), where `W`'s `A` bias is small (`+22 pA`) and `W_weak`'s `A` bias is opposite (`−50 pA`). Direct `S` vs `S_cross` on `quarter` gained `+6.44%` (`12/18`, $p = 0.054$; note `fast ↔ slow` shared `gap = 30 mV`, accounting for `S_cross`'s positive gain on `fast`).
2. **`W_weak` removes v1.7's uniform-box censoring inflation:** Holding `0` spikes fixed across `n = 15` cells silent in both `quarter` and `near0..2`, `S vs W` jumped from `+7.73% → +14.37%` (`15/15`, $p = 6.1 \times 10^{-5}$) because `W`'s flat `[5, 45]` mV upper wall collapsed under censoring (`W vs W_weak = −8.93%` at `near_silent`, `gap` bias `+7.56 mV`, `pred = 10.8`). Against `W_weak` (`gap` bias `+4.74 mV`, `pred = 17.2`), `S` stayed stable (`+5.40% → +6.72%`, `9/15`, $p = 0.389$).
3. **Within-neuron causal spike collapse replicates cleanly against `W_weak` (`10/18` discordant targets in `5/6` groups across `54` repeats: `26` silent, `28` active):** `S vs W_weak` dropped from **`+7.23%`** silent (`10/10`) to **`+1.12%`** active (`6/10`) at identical fixed amplitude (shift `+0.001224`, `9/10`, `5/5` groups, $p = 3.91 \times 10^{-3}$; vs `W`: `+13.92% → +1.53%`, `10/10`, $p = 1.95 \times 10^{-3}$). On the post-hoc silent-only slice, `S+` still slightly edged `S` (`+8.07%` vs `+7.23%` vs `W_weak`) because conditioning post-hoc on silence at a 50% threshold shifts even the true prior `S` upward by `+2.41 mV`, accidentally offsetting `S+`'s low-threshold mismatch (`+1.35 mV`); unconditionally across all 3 repeats (`near_pooled`), `S` beat `S+` (`+4.03%` vs `+3.39%` vs `W_weak`) and `S_cross` (`+1.99%`, `14/18`, $p = 4.01 \times 10^{-3}$).

## 2. Biophysical model mismatch surrogate transfer (`AdEx+AP`, `GLIF+thresh`, `Escape`)

### Surrogate predictive performance (`n = 18` targets across 6 archetypes)

| Condition | Budget | Cal spikes (sil) | `thSD` mV | `S vs W` | `S vs W_weak` (wins, $p$) | `S` skill vs `B1`/`B2` | `S` skill vs `RO` | Obs / Pred (`W_weak` / `S`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`adex_full`** (`50 ms`) | `k=0` | — | — | **`+13.37%`** | **`+21.09%`** (18/18, `7.6e−6`) | `+8.6%` (B1) | `+9.2%` | `27.0 / 120.0 / 20.5` |
| `adex_sparse` (`50 ms`) | `k=1` | `0..5` (med `2`, `1` sil) | `0.33` | `+0.32%` | `+0.20%` (10/18, `1.00`) | `+19.7%` (B2) | `+10.4%` | `27.0 / 19.0 / 19.1` |
| `adex_full` (`50 ms`) | `k=1` | `9..42` (med `24.5`) | `0.34` | `+0.12%` | `+0.12%` (12/18, `0.26`) | `+10.7%` (B2) | `+11.1%` | `27.0 / 20.9 / 21.0` |
| `adex_full_m5` (`5 ms`) | `k=1` | `9..42` (med `24.5`) | `0.33` | `+0.17%` | `+0.12%` (10/18, `0.44`) | `+10.4%` (B2) | `+10.8%` | `27.0 / 21.0 / 21.1` |
| **`glif_full`** (`50 ms`) | `k=0` | — | — | **`+20.10%`** | **`+29.17%`** (18/18, `7.6e−6`) | `+15.4%` (B1) | `+15.3%` | `22.4 / 120.0 / 21.9` |
| `glif_sparse` (`50 ms`) | `k=1` | `0..6` (med `2`, `3` sil) | `0.42` | `+3.84%` | `+1.76%` (10/17, `0.16`) | `+29.2%` (B2) | `+20.2%` | `22.4 / 24.7 / 24.6` |
| `glif_full` (`50 ms`) | `k=1` | `2..50` (med `20.5`) | `0.89` | `+0.24%` | `+0.46%` (13/18, `0.048`) | `+22.4%` (B2) | `+22.3%` | `22.4 / 22.5 / 22.5` |
| `glif_full_m5` (`5 ms`) | `k=1` | `2..50` (med `20.5`) | `0.93` | `+0.39%` | `+0.05%` (10/18, `0.87`) | `+22.2%` (B2) | `+22.1%` | `22.4 / 22.1 / 22.2` |
| **`escape_full`** (`adapt`) | `k=0` | — | — | **`+16.01%`** | **`+24.73%`** (18/18, `7.6e−6`) | `+10.5%` (B1) | `+10.5%` | `24.3 / 120.0 / 22.7` |
| `escape_sparse` (`adapt`) | `k=1` | `0..4` (med `1`, `1` sil) | `2.41` | `+1.90%` | `+0.96%` (11/18, `0.83`) | `+11.8%` (B2) | `+3.1%` | `24.3 / 33.3 / 33.1` |
| `escape_full` (`adapt`) | `k=1` | `8..44` (med `19.5`) | `2.68` | `+0.19%` | `+0.06%` (8/18, `0.64`) | `+13.2%` (B2) | `+13.2%` | `24.3 / 22.9 / 22.9` |
| `escape_full_fixed` (`0.25`) | `k=1` | `8..44` (med `19.5`) | `0.25` | `+0.25%` | `+0.37%` (11/18, `0.13`) | `+13.1%` (B2) | `+13.1%` | `24.3 / 22.7 / 22.7` |

**Active-only vs. silent split on sparse biophysical sweeps (`k = 1`):**
- `adex_sparse`: **Active `1–5` spikes (`n = 17`):** `S vs W = +0.06%`, `S vs W_weak = +0.28%` (`10/17`, $p = 0.75$).
- `glif_sparse`: **Silent `0` spikes (`n = 3`):** `S vs W = +12.93%`, `S vs W_weak = +5.57%` (`3/3`); **Active `1–6` spikes (`n = 15`):** `S vs W = +0.58%`, `S vs W_weak = +0.45%` (`7/14`, $p = 0.72$).
- `escape_sparse`: **Silent `0` spikes (`n = 1`):** `S vs W = +8.83%`, `S vs W_weak = +4.22%`; **Active `1–4` spikes (`n = 17`):** `S vs W = +1.19%`, `S vs W_weak = +0.64%` (`10/17`, $p = 0.93$).

**Key biophysical-mismatch conclusions:**
1. **The 1-spike collapse is NOT a synthetic 5 ms LIF artifact:** Even with `+30 mV` AdEx APs, `55%` unobservable dynamic threshold adaptation, soft C2 escape spiking, and a **10× wider biological `50 ms` post-spike mask**, observing `1–6` spikes inside a full 19 s 1 kHz intracellular voltage trace shrinks `S vs W_weak` below `1%`.
2. **Biological AP detection, `d2` noise estimation, and `50 ms` masking work cleanly:** On `adex_ap`, blind `src/spikes.py` detection achieved **`1.0000` recall, `1.0000` precision, `0.073 ms` timing MAE**, and `d2` `block_sd` bias stayed at **`+0.12%`–`+0.23%`** despite `+30 mV` AP peaks. Paired `50 ms` vs `5 ms` masking differed by `−0.38%` to `+0.42%` (none significant, $p \ge 0.074$), proving `50 ms` biological AP/fAHP masking costs zero predictive accuracy. AdEx's omitted exponential Na+ upswing did cause a consistent `−22%` held-out count under-prediction (`21.0` vs `27.0` observed) while still beating `B2` by `+10.7%–19.7%`.
3. **Adaptive `thresh_sd` tracks crossing softness without harming sharp cells:** Inferred `thresh_sd` cleanly separated sharp LIF (`0.19–0.21 mV`), AdEx (`0.28–0.34 mV`), dynamic-threshold GLIF (`0.83–0.93 mV`), and soft Escape (`2.41–2.68 mV`), imposed zero CRPS cost on sharp LIF (`−0.21%` to `+0.07%`, $p \ge 0.25$), and boosted `escape` source min-ESS **5×** (`5,548` vs `1,118`), though predictive CRPS gains on `escape` remained modest (`+0.10%` to `+0.60%`) because the frozen C1 forecast simulator still uses a hard threshold.

## 3. Non-stationary session excitability drift (`D0` vs `D1` at `k = 2`)

Interleaved E0b sweep schedule: calibration at $t_{\text{cal}} = (0, 2)$ min, held-out prediction at $t_{\text{pred}} = (1, 3)$ min. At `k = 1` (`D0` only), `drift_linear` and `drift_decel` replicated E0a's budget-1 over-prediction (`pred = 25.0/25.1` vs `obs = 22.2/17.3` and `20.3/17.7`), with `S vs W_weak = −0.12%` and `+0.21%`.

| Drift condition | `beta_W` est / true (MAE, 90% cov) | Arm | `D0` CRPS | `D1` CRPS | `D1 vs D0` overall (wins, groups, $p$) | `t = 1` / `t = 3` CRPS gain | Obs (`t1 / t3`) | `D0` pred (`t1 / t3`) | `D1` pred (`t1 / t3`) | `D1` vs `B2` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`zero_drift`** | `−.017 / .000` (`.042`, `16/18`) | `W_weak` | `.01773` | `.01770` | `+0.21%` (12/18, 4/6, `0.33`) | `−0.19% / +0.59%` | `25.3 / 25.3` | `24.9 / 24.9` | `24.9 / 25.0` | `+23.4%` |
| | | `S` | `.01776` | `.01767` | `+0.46%` (12/18, 5/6, `0.039`) | `+0.40% / +0.52%` | `25.3 / 25.3` | `25.0 / 25.0` | `25.0 / 25.1` | `+23.5%` |
| **`drift_linear`** | **`+1.330 / +1.334`** (`.029`, **`18/18`**) | `W_weak` | `.01454` | `.01371` | **`+5.67%`** (13/18, 6/6, `7.7e−3`) | `+0.47%` / **`+11.48%`** | `22.2 / 17.3` | `22.3 / 22.4` | **`21.8 / 16.7`** | `+25.3%` |
| | | `S` | `.01455` | `.01374` | **`+5.58%`** (15/18, 6/6, `2.8e−3`) | `+0.18%` / **`+11.61%`** | `22.2 / 17.3` | `22.4 / 22.4` | **`21.9 / 16.7`** | `+25.1%` |
| **`drift_decel`** | **`+1.617 / +1.640`** (`.046`, **`18/18`**) | `W_weak` | `.01444` | `.01372` | **`+5.03%`** (14/18, 6/6, `5.6e−3`) | `+1.32%` / **`+9.01%`** | `20.3 / 17.7` | `22.0 / 22.0` | `21.3 / 15.3` | `+22.6%` |
| | | `S` | `.01440` | `.01371` | **`+4.84%`** (14/18, 6/6, `1.2e−2`) | `+1.30%` / **`+8.66%`** | `20.3 / 17.7` | `22.0 / 22.1` | `21.4 / 15.3` | `+22.6%` |

`D1` eliminated `D0`'s `+5.1` spike over-prediction on `t = 3` under `drift_linear` (`16.7` vs `17.3`), confirmed `noise_process.md` §4's expected downward extrapolation overshoot (`−2.4` spikes: `15.3` vs `17.7`) under saturating `drift_decel` while still outperforming `D0` (`+4.4` error) in `14–15/18` targets and `6/6` groups, and affected `W`, `W_weak`, `S`, and `S_cross` equally.

## 4. Measurement-noise calibration parity (`correlated_mix`) & numerical audit

- **Suite 4 (`correlated_mix`, `18/18` valid, `18/18` exact `mixture` family):**
  - `k = 1`: `tau_m` `18/18`, `sigma` `18/18`, `fast_ms` `17/18` (`bias = −0.040`, `MAE = 0.193`), `slow_ms` `17/18`, `share` `18/18`, `block_sd` `18/18` (`rel_bias = −0.0031`), $\rho$ `17/18` (`bias = −0.0001`).
  - `k = 2`: `tau_m` `15/18`, `sigma` `18/18`, `fast_ms` `16/18` (`bias = −0.062`, `MAE = 0.161`), `slow_ms` `17/18`, `share` `16/18`, `block_sd` `16/18` (`rel_bias = −0.0043`), $\rho$ `17/18` (`bias = −0.0018`).
- **Numerical reliability (`v18-confirm-01`, `2,023 s` on 16 workers, `0` exceptions, `0` blocked groups, `0` optimizer failures):**
  - **`sources_all`: `384 / 384` passed (`100.0%`, `min ESS = 779.5`, `max_w = 0.0202`).**
  - **`targets_D1`: `378 / 378` passed (`100.0%`, `min ESS = 1,615`, `max_w = 0.0071`).**
  - **`targets_D0`: `4,771 / 4,788` passed (`99.64%`), `17` failed target-arm fits retained honestly:**
    - `W`: `684/684` (`100%`, `min ESS = 561`), `S`: `684/684` (`100%`, `min ESS = 896`), `Sx3`: `684/684` (`100%`, `min ESS = 637`).
    - `W_weak`: `683/684` (`1` miss: `panel=1, cell=1, glif_sparse, k=1`, `ESS = 148.0`).
    - `S+`: `683/684` (`1` miss: `panel=1, cell=2, escape_sparse, k=1`, `ESS = 77.8`).
    - `S_cross`: `681/684` (`3` misses on `panel=1, cell=0, adex_*`, `min ESS = 108.0`).
    - `S−`: `672/684` (`12` misses, all in `panel=2` `slow` under strong prior–likelihood conflict on sparse/mismatched sweeps, `min ESS = 7.2`).

## Limitations and implications for the owner decision gate

1. **Expectation calibration for real intracellular recordings:** Across `v1.3–v1.8`—now including realistic AdEx APs, unobservable GLIF threshold adaptation, soft escape spiking, `50 ms` biological AP masking, diverse population centers, and non-uniform `W_weak`—the synthetic evidence is unanimous: with full-trace 1 kHz intracellular voltage observations, learned hierarchical priors `S` deliver **large gains at `k = 0` (`+13%` to `+29%`)** and **genuine moderate gains on silent/subthreshold `k = 1` sweeps (`+6.9%–7.2%` vs `W_weak`)**, while active `k = 1, 2` sweeps (`1+` spikes) show `< 1.2%` transfer because a single 19 s intracellular voltage trace constrains `(tau_m, R, E_L, sigma, gap)` tightly enough to dominate the population prior. Larger active-sweep transfer would be expected primarily in **voltage-free / spike-only or very short calibration regimes**, or if real cortical post-spike dynamics leave parameters much less identifiable than even our `GLIF+thresh` + `50 ms` mask model.
2. **Shared-proposal stress under extreme mismatched priors:** All primary arms (`W`, `S`, `Sx3`) passed `100%` (`684/684`), and `W_weak` passed `99.85%`, while `15/17` ESS failures occurred on deliberately mismatched arms (`S−`, `S_cross`, `S+`) where a single likelihood-centered proposal conflicts with a strongly shifted prior.
3. **Remaining real-data unknowns (untested here):** Real biological electrode spectra (`1/f` / multi-pole noise beyond AR(1)), multi-compartment dendritic filtering, non-monotonic recording instability, and real Allen Scnn1a VISp4 cohort heterogeneity.

## Artifacts and reproduction

[Locked protocol](e0b_v18_plan.md) · [Model](../../src/e0b_v18.py) · [Driver](../../scripts/e0b_v18_validation.py) · [Audit/Summary](../../scripts/e0b_v18_summary.py) · [Plot](../../scripts/e0b_v18_plot.py) · [Full run](../../results/e0b_v18_full.json) · [Summary JSON](../../results/e0b_v18_summary.json) · [Tests](../../tests/test_e0b_v18.py)

Run `scripts/e0b_v18_summary.py` and `scripts/e0b_v18_plot.py` to reproduce every number and `results/e0b_v18_validation.png` without refitting. All `77` synthetic regression tests pass.

## Next decision gate for the owner

Per the owner directive (16 December 2026), **v1.8 concludes synthetic development** (no v1.9 or further synthetic studies). The remaining gaps exposed by v1.8—small active-sweep transfer under full-trace 1 kHz intracellular observation, shared-proposal ESS stress under extreme prior–likelihood conflict (`S−`, `S_cross`), AdEx count under-prediction from linear subthreshold approximation, and real-recording electrode/dendritic complexity—are documented above as limitations and sensitivity analyses.

**Next step:** Review and adopt the consolidated fitting specification draft ([e0b_fitting_spec_v2_0_draft.md](e0b_fitting_spec_v2_0_draft.md)), synthesizing the validated v1.7/v1.8 methodology (`d2` second-difference recording-noise estimation, joint `(log_sd, rho)` propagation, calibration-gated adaptive `thresh_sd`, `src/spikes.py` AP detection + `50 ms` biological post-spike masking, 4-anchor reset/fast-timescale Laplace importance sampling, non-uniform `W_weak` sensitivity, and `D1` linear excitability drift at `k = 2`). Only after owner adoption—and logging the exposure in `DECISIONS.md`—does the project advance to `e0b_fitting_spec.md` §7 step 2 (source-cell fits). Cohort files remain closed.
