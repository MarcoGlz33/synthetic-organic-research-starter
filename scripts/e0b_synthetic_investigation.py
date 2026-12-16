"""Diagnostic experiments on generated currents only. No NWB inputs."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
from pathlib import Path
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize_scalar, minimize
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import e0b_synthetic_check as C
from src import e0b_fit as F
from src import e0b_v12 as V
from src.stimulus import NoiseLayout


def save(label, data):
    path = ROOT / "results" / f"e0b_diagnostic_{label}.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


def template(seed, amplitude=1.):
    rng = np.random.default_rng(seed)
    cur = np.zeros(210200)
    cur[50:150] = 50.
    rho = np.exp(-1 / (C.RATE * .005))
    for j, level in enumerate((30, 60, 90)):
        start = 20200 + j * 80000
        noise = lfilter([np.sqrt(1-rho*rho)], [1., -rho], rng.standard_normal(30000))
        cur[start:start+30000] = level * (1 + amplitude * .5 * noise)
    cur *= 1e-12
    epochs = tuple((a, a + 30000) for a in (20200, 100200, 180200))
    layout = NoiseLayout(C.RATE, (50, 150), epochs, 20200, cur.size)
    edges, segments = layout.bins()
    return cur, layout.scored_start, len(edges)-1, segments


def block(tau):
    """Map [voltage residual, R*OU] to next state and 1 ms mean, in mV.
    Unit stationary SD for R*OU. Drive at step k enters V[k+1] before OU advances.
    """
    a, b = np.exp(-.1 / tau), np.exp(-.1 / 5.)
    state = np.eye(2, 12)
    mean = np.zeros(12)
    for i in range(10):
        state[0] = a * state[0] + (1-a) * state[1]
        mean += state[0] / 10
        state[1] *= b
        state[1, 2+i] += np.sqrt(1-b*b)
    mat = np.vstack([state, mean])
    return mat[:, :2], mat[:, 2:] @ mat[:, 2:].T


@njit(cache=True)
def innovations(residuals, h, q, scale, recording_sd):
    """Kalman prediction with common process noise for next state and block mean."""
    p00, p01, p11 = 0., 0., scale**2
    a, b, c = h[0, 0], h[0, 1], h[1, 1]
    d, e = h[2, 0], h[2, 1]
    noise = q * scale**2
    value = 0.
    for y in residuals:
        x, u = 0., 0.
        p00, p01, p11 = 0., 0., scale**2
        for obs in y:
            t0, t1 = d*p00 + e*p01, d*p01 + e*p11
            var = d*t0 + e*t1 + noise[2,2] + recording_sd**2
            cov0 = a*t0 + b*t1 + noise[0,2]
            cov1 = c*t1 + noise[1,2]
            if np.isnan(obs):
                x, u = a*x + b*u, c*u
                p00, p01, p11 = (a*a*p00 + 2*a*b*p01 + b*b*p11 + noise[0,0],
                                 c*(a*p01 + b*p11) + noise[0,1], c*c*p11 + noise[1,1])
                continue
            error = obs - d*x - e*u
            value -= .5 * (np.log(2*np.pi*var) + error**2/var)
            x, u = a*x + b*u + cov0*error/var, c*u + cov1*error/var
            p00, p01, p11 = (a*a*p00 + 2*a*b*p01 + b*b*p11 + noise[0,0] - cov0**2/var,
                             c*(a*p01 + b*p11) + noise[0,1] - cov0*cov1/var,
                             c*c*p11 + noise[1,1] - cov1**2/var)
    return value


def passive(seed, amplitude, mask_ms=0, inc=40., decay=50.):
    # No threshold/reset for the linear control. Same OU and 1 kHz recording pipeline.
    cur, start, n, seg = template(5001, amplitude)
    cur = cur[:100200] - 5e-12
    if mask_ms:
        cur[20200:50200] += 55e-12
    truth = F.SPACE.to_z([40., 350., -75., 30., decay, inc, 20.])
    p, sigma = F.to_model_parameters(truth)
    if not mask_ms:
        p = replace(p, threshold_v=10.)
    sw = F.FitSweep(0, cur, C.RATE, start, 200, n, seg)
    rng = np.random.default_rng(seed)
    observed = []
    for _ in range(2):
        r = C.simulate_stochastic_lif(cur, 1/C.RATE, p, C.CurrentNoise(sigma, F.TAU_N_S),
                                      rng, initial_v=p.rest_v + p.resistance_ohm * cur[0])
        observed.append(r.voltage_v[1:].reshape(-1, 10).mean(1)*1000 + rng.normal(0, .1, 10020))
        if mask_ms:
            keep = F.spike_mask_1khz(r.spike_times_s, 10020, after=mask_ms / 1000)
            observed[-1][~keep] = np.nan
    return truth, sw, np.array(observed)


def profile(job):
    seed, amplitude, *mask = job
    z, sw, obs = passive(seed, amplitude, *mask)
    ok = np.isfinite(obs)
    row = dict(seed=seed, amplitude=amplitude, mask_ms=mask[0] if mask else 0,
               missing=float(1-ok.mean()))
    def residual(tau):
        z[0] = np.log10(tau)
        return obs - 1000*F.passive_voltage(z, sw)
    y = residual(40.)
    pairs = ok[:, 1:] & ok[:, :-1]
    phi = (y[:, 1:][pairs]*y[:, :-1][pairs]).sum() / (y[:, :-1][pairs]**2).sum()
    err = y[:, 1:] - min(phi, .999)*y[:, :-1]
    triples = pairs[:, :-1] & pairs[:, 1:]
    row["lag1"] = float(np.corrcoef(err[:, :-1][triples], err[:, 1:][triples])[0,1])
    for mode in ("ar1", "ou_known", "ou_free"):
        def ll(tau):
            y = residual(tau)
            if mode == "ar1":
                return sum(F.ar1_profile_loglik(v/1000, m) for v,m in zip(y, ok))
            h, q = block(tau)
            def score(sigma):
                return innovations(y, h, q, sigma*.35, .1)
            if mode == "ou_known":
                return score(20.)
            result = minimize_scalar(lambda s: -score(s), bounds=(.01, 200.), method="bounded",
                                     options={"xatol": .003})
            if not result.success:
                raise RuntimeError(result.message)
            return -result.fun
        best = minimize_scalar(lambda tau: -ll(tau), bounds=(3., 80.), method="bounded",
                               options={"xatol": .01})
        if not best.success:
            raise RuntimeError(best.message)
        row[mode] = dict(peak_ms=float(best.x), twice_drop=float(2*(-best.fun - ll(40.))))
    return row


def voltage():
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(seed, amp) for amp in (1., 3.) for seed in range(6400, 6448)]
    profile(jobs[0])
    with ProcessPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(profile, jobs))
    save("voltage", rows)
    for amp in (1., 3.):
        subset = [r for r in rows if r["amplitude"] == amp]
        print("amplitude", amp, "mean AR residual lag 1", np.mean([r["lag1"] for r in subset]))
        for mode in ("ar1", "ou_known", "ou_free"):
            dif = np.array([r[mode]["peak_ms"] - 40 for r in subset])
            lr = np.array([r[mode]["twice_drop"] for r in subset])
            print(mode, "bias MAE LR<=1 LR<=3.84", dif.mean(), abs(dif).mean(),
                  sum(lr <= 1), sum(lr <= 3.84), flush=True)


PANELS = (("base", 40., 50.), ("fast", 80., 25.), ("slow", 20., 100.))


def population(panel, n, seed):
    name, inc, decay = PANELS[panel]
    truth = C.draw_population(n, np.random.default_rng(seed))
    truth[:, 4] += np.log10(decay / 50.)
    truth[:, 5] *= inc / 40.
    return truth.clip(F.SPACE.lo + 1e-6, F.SPACE.hi - 1e-6)


def stimuli():
    return {"calibration": template(5001), "prediction": template(5002)}


def recovery(res, truth):
    w, x = res.weights, res.particles
    # All coordinates in the spec's z scale. Add log10 of the adaptation area in pA ms.
    a = np.c_[x, x[:, 4] + np.log10(x[:, 5].clip(1e-12))]
    t = np.r_[truth, truth[4] + np.log10(truth[5])]
    mu = w @ a
    sd = np.sqrt(w @ ((a - mu)**2))
    corr = (w @ ((x[:, 4]-mu[4])*(x[:, 5]-mu[5]))) / (sd[4]*sd[5])
    return dict(mean=mu.tolist(), truth=t.tolist(), sd=sd.tolist(), error_sd=((mu-t)/sd).tolist(),
                adaptation_correlation=float(corr))


def sources():
    st = F.Settings()
    templates = stimuli()
    for i, (name, inc, decay) in enumerate(PANELS):
        t0 = time.perf_counter()
        truth = population(i, 8, 7200+i)
        cells = [C.make_cell(z, templates, seed=7500+100*i+j) for j, z in enumerate(truth)]
        sets = {f"{name}{j}": c["calibration"] for j, c in enumerate(cells)}
        out = dict(name=name, increment=inc, decay=decay, fits=[], learned=None,
                   b1=C.population_rate(cells).tolist())
        results = []
        with F.make_pool(sets) as pool:
            for j, key in enumerate(sets):
                res, sec = C.fit(pool, key, F.WeakPrior(), st, ("panel", i, j), True)
                row = dict(cell=j, ess=res.ess, seconds=sec, converged=res.converged, rounds=res.rounds,
                           history=res.history, truth=F.SPACE.as_dict(truth[j]))
                if res.converged:
                    row.update(recovery=recovery(res, truth[j]))
                    results.append(res)
                out["fits"].append(row)
                save("sources_"+name, out)
                print("FIT", key, res.converged, res.ess, res.rounds, flush=True)
        if len(results) == len(cells):
            _, out["learned"] = F.learn_source_prior([r.particles for r in results],
                                                      [r.weights for r in results])
        out["seconds"] = time.perf_counter()-t0
        save("sources_"+name, out)
        print("PANEL", name, out["seconds"], out["learned"], flush=True)




def stress():
    rows = []
    for amp, mask in ((.25, 0), (1., 100), (1., 250)):
        for seed in range(6400, 6448):
            rows.append(profile((seed, amp, mask)))
        save("voltage_stress", rows)
        print("amplitude, mask", amp, mask, "finished", flush=True)




@njit(cache=True)
def whiten(data, h, q, scale):
    """Same filter as innovations(), applied to observations and design together."""
    a, b, c = h[0,0], h[0,1], h[1,1]
    d, e = h[2,0], h[2,1]
    noise = q * scale**2
    total = 0.
    normal = np.zeros((3,3))
    for sweep in data:
        p00, p01, p11 = 0., 0., scale**2
        x, u, err = np.zeros(3), np.zeros(3), np.zeros(3)
        for obs in sweep:
            pred00 = a*a*p00 + 2*a*b*p01 + b*b*p11 + noise[0,0]
            pred01 = c*(a*p01+b*p11) + noise[0,1]
            pred11 = c*c*p11 + noise[1,1]
            if np.isnan(obs[0]):
                for j in range(3):
                    x[j], u[j] = a*x[j]+b*u[j], c*u[j]
                p00, p01, p11 = pred00, pred01, pred11
                continue
            t0, t1 = d*p00+e*p01, d*p01+e*p11
            var = d*t0+e*t1 + noise[2,2]+.01
            cov0, cov1 = a*t0+b*t1+noise[0,2], c*t1+noise[1,2]
            total += np.log(2*np.pi*var)
            for j in range(3):
                err[j] = obs[j]-d*x[j]-e*u[j]
                x[j], u[j] = a*x[j]+b*u[j]+cov0*err[j]/var, c*u[j]+cov1*err[j]/var
                for k in range(j+1):
                    normal[j,k] += err[j]*err[k]/var
            p00, p01, p11 = pred00-cov0*cov0/var, pred01-cov0*cov1/var, pred11-cov1*cov1/var
    return total, normal + np.tril(normal, -1).T


def linear_fit(matrix):
    params = np.linalg.solve(matrix[1:, 1:], matrix[1:,0])
    return matrix[0,0] - params @ matrix[1:,0], params


def ar_joint(data):
    # Exact residual cross-products for each sweep, with the production AR coefficient cap.
    moments = []
    for sweep in data:
        pairs = np.isfinite(sweep[:-1,0]) & np.isfinite(sweep[1:,0])
        x, y = sweep[:-1][pairs], sweep[1:][pairs]
        moments.append((x.T@x, x.T@y + y.T@x, y.T@y, len(x)))
    _, coeff = linear_fit(sum(m[2] for m in moments))
    for _ in range(200):
        v = np.r_[1., -coeff]
        total, loss = 0., 0.
        for xx, xy, yy, n in moments:
            phi = np.clip((v@xy@v)/(2*v@xx@v), -.999, .999)
            m = yy - phi*xy + phi**2*xx
            variance = v@m@v/n
            total += m / variance
            loss += n * np.log(variance)
        _, updated = linear_fit(total)
        if np.max(abs(updated-coeff)) < 1e-4:
            return loss, coeff
        coeff = updated
    # Near-unit roots make feasible GLS updates slow. Finish the same objective directly.
    def objective(params):
        v = np.r_[1., -params]
        total = 0.
        for xx, xy, yy, n in moments:
            phi = np.clip((v@xy@v)/(2*v@xx@v), -.999, .999)
            total += n*np.log((v@(yy-phi*xy+phi**2*xx)@v)/n)
        return total
    opt = minimize(objective, coeff, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.fun, opt.x


def joint_case(seed, inc, decay, mask):
    z, sw, obs = passive(seed, 1., mask, inc, decay)
    output = dict(seed=seed, inc=inc, decay=decay, mask=mask, missing=float(np.isnan(obs).mean()))
    output.update(passive_fit(z, sw, obs))
    return output


def passive_fit(z, sw, obs, models=("ar", "ou")):
    output = {}
    z = z.copy()
    z[1:3] = [np.log10(350.), -75.]
    data = np.empty((*obs.shape, 3))
    data[:,:,0], data[:,:,1] = obs+75., 1.
    for model in models:
        def solve(tau):
            z[0] = np.log10(tau)
            data[:,:,2] = (F.passive_voltage(z, sw)*1000+75.) / 350.
            if model == "ar":
                return ar_joint(data)
            h, q = block(tau)
            def solve_at(scale):
                logdet, mat = whiten(data, h, q, scale)
                loss, coeff = linear_fit(mat)
                return logdet+loss, coeff
            opt = minimize_scalar(lambda scale: solve_at(scale)[0], bounds=(.01, 200.),
                                  method="bounded", options={"xatol": .001})
            if not opt.success:
                raise RuntimeError(opt.message)
            loss, params = solve_at(opt.x)
            return loss, np.r_[params, 1000*opt.x/params[1]]
        best = minimize_scalar(lambda tau: solve(tau)[0], bounds=(3., 80.), method="bounded",
                               options={"xatol": .015})
        if not best.success:
            raise RuntimeError(best.message)
        loss, params = solve(best.x)
        output[model] = dict(tau=float(best.x), twice_drop=float(solve(40.)[0]-loss),
                             el=float(params[0]-75.), resistance=float(params[1]))
        if model == "ou":
            output[model]["sigma"] = float(params[2])
    return output


def joint():
    rows = []
    for name, inc, decay in PANELS:
        for mask in (100, 250):
            for seed in range(8500, 8524):
                rows.append(joint_case(seed, inc, decay, mask))
            save("joint", rows)
            print(name, mask, "done", flush=True)




def paired_arms(panel, idx, n, info):
    """Use the same underlying normal draws for the paired directional shifts."""
    rng = np.random.default_rng(12000+panel*100+idx)
    x = rng.standard_normal((n, F.SPACE.dim))
    if info is None:
        z = population(panel, n, 14000+panel*100+idx)
        shifted = z.copy()
        shifted[:, 3] += 2*C.TRUE_TAU_Z["gap_mv"]
        shifted[:, 5] += .6 * PANELS[panel][1]
        return {"W": V.from_normal(x, F.WeakPrior()), "oracle": z,
                "oracle_minus": shifted.clip(F.SPACE.lo, F.SPACE.hi)}
    tau = np.asarray(info["tau_z"])
    prior = F.StudentTPrior(info["mu_z"], tau*np.sqrt(1+1/8))
    return {label: V.from_normal(x, F.mismatched(prior, tau, shift))
            for label, shift in (("S", 0.), ("S-", 2.), ("S+", -2.))}


def panel_score(ensemble, sw):
    score = C.score_target(ensemble, sw.counts, sw.segment)
    return [float(score["method_crps"]), float(ensemble.sum(1).mean())]


def forecast(panel, info, b1=None):
    name = PANELS[panel][0]
    templates = stimuli()
    truth = population(panel, 24, 10000+panel)
    result = []
    st = F.Settings()
    for j, z in enumerate(truth):
        cell = C.make_cell(z, templates, seed=11000+100*panel+j)
        arms = paired_arms(panel, j, st.ensemble, info)
        rows = []
        for k, sw in enumerate(cell["prediction"]):
            seeds = [F.seed_for("panel-pred", panel, j, k, i) for i in range(st.ensemble)]
            row = dict(observed=int(sw.counts.sum()), B0=[float(sw.counts.mean()), 0.])
            if b1 is not None:
                row["B1"] = [float(C.score_target(b1, sw.counts, sw.segment)["method_crps"]), float(b1.sum())]
            for arm, draws in arms.items():
                ens = np.stack([V.simulate_counts(point, sw, 1, seed)[0]
                                for point, seed in zip(draws, seeds)])
                row[arm] = panel_score(ens, sw)
                if arm in ("S", "S-", "oracle", "oracle_minus"):
                    rate = C.segment_constant_rate(ens, sw.segment)
                    row[arm+"_rate"] = [float(C.score_target(rate, sw.counts, sw.segment)["method_crps"]),
                                        float(rate.sum())]
            rows.append(row)
        result.append(dict(cell=j, truth=F.SPACE.as_dict(z), sweeps=rows))
        print(name, j, flush=True)
    return result


def oracle():
    for i, (name, _, _) in enumerate(PANELS):
        save("oracle_"+name, forecast(i, None))


def learned():
    for i, (name, _, _) in enumerate(PANELS):
        path = ROOT / "results" / f"e0b_diagnostic_sources_{name}.json"
        if not path.exists():
            continue
        src = json.loads(path.read_text(encoding="utf8"))
        if src["learned"] is not None:
            save("learned_"+name, forecast(i, src["learned"], np.array(src["b1"])))




@njit(cache=True)
def replay(current, events, dt, rest, resistance, decay, a_decay, inc, refractory):
    """Conditional mean template driven by the observed events, using the generator's update order."""
    out = np.empty(len(current))
    v, adaptation, until = rest + resistance*current[0], 0., -np.inf
    for k in range(len(current)):
        eq = rest + resistance*(current[k] - adaptation)
        v = rest if k*dt < until else eq + (v-eq)*decay
        adaptation *= a_decay
        if events[k]:
            v = rest
            adaptation += inc
            until = (k+1)*dt + refractory
        out[k] = v
    return out


def recorded(z, seed, reset_offset_mv=0.):
    # Reproduce the two calibration sweeps from make_cell. Draw extra recording
    # noise from a separate stream so the second simulation remains unchanged.
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng(800000+seed)
    p, sigma = F.to_model_parameters(z, reset_offset_mv=reset_offset_mv)
    current = template(5001)[0] - 5e-12
    for _ in range(2):
        r = C.simulate_stochastic_lif(current, 1/C.RATE, p, C.CurrentNoise(sigma, F.TAU_N_S),
                                      rng, initial_v=p.rest_v + p.resistance_ohm*current[0])
        noise = np.r_[rng.standard_normal(10020), extra.standard_normal(11000)]
        v = r.voltage_v[1:].reshape(-1, 10).mean(1)*1000 + noise*.1
        events = np.zeros(len(current), bool)
        events[np.rint(r.spike_times_s*C.RATE).astype(int)-1] = True
        yield current, events, v, r.spike_times_s


def discrimination_case(panel, j, z):
    seed = 11000 + panel*100+j
    cell = C.make_cell(z, {"calibration": template(5001)}, seed)
    observed = list(recorded(z, seed))
    truth = F.SPACE.as_dict(z)
    row = dict(panel=panel, cell=j, truth=truth,
               early=sum(int((r[3] < 10.02).sum()) for r in observed),
               total=sum(int(len(r[3])) for r in observed), scores={})
    h, q = block(truth["tau_m_ms"])
    for label, factor in (("truth", 1.), ("faster", .5), ("slower", 2.)):
        point = z.copy()
        point[4] += np.log10(factor)
        point[5] /= factor
        if not F.SPACE.inside(point)[0]:
            continue
        p, sigma = F.to_model_parameters(point)
        scores = np.zeros(3)
        for k, (cur, events, v, times) in enumerate(observed):
            sw = cell["calibration"][k]
            np.testing.assert_allclose(sw.v_obs_1khz*1000, v[:10020], atol=1e-10)
            sim = V.simulate_counts(point, sw, 32, F.seed_for("disc", panel, j, k))
            scores[0] += F.spike_loglik(sim, sw.counts, sw.segment, 1., 1e-4, 2.)
            pred = replay(cur, events, sw.dt, p.rest_v, p.resistance_ohm, np.exp(-sw.dt/p.tau_m_s),
                          np.exp(-sw.dt/p.tau_a_s), p.adaptation_increment_a, p.refractory_s)
            diff = v - 1000*pred.reshape(-1,10).mean(1)
            diff[~F.spike_mask_1khz(times, len(v), after=.005)] = np.nan
            for idx, stop in ((1, 10020), (2, len(diff))):
                scores[idx] += innovations(diff[None,:stop], h, q, sigma*p.resistance_ohm*1000, .1)
        row["scores"][label] = scores.tolist()
    return row


def discrimination():
    rows = []
    for i, (name, _, _) in enumerate(PANELS):
        for j, z in enumerate(population(i, 24, 10000+i)):
            rows.append(discrimination_case(i, j, z))
        save("discrimination", rows)
        print(name, "done", flush=True)




def fit_adaptation(observed, passive_params, mask, estimate_reset=False):
    tau = passive_params["tau"]
    resistance = passive_params["resistance"] * 1e6
    rest = passive_params["el"]/1000
    scale = passive_params["sigma"] * resistance * 1e-9
    h, q = block(tau)
    data = np.zeros((2, 21020, 3))
    dt = 1/C.RATE
    d = np.exp(-.1/tau)
    for i, (cur, events, voltage, times) in enumerate(observed):
        baseline = replay(cur, events, dt, rest, resistance, d, 0., 0., F.REFRACTORY_S)
        if estimate_reset:
            data[i,:,2] = reset_basis(events, dt, d, F.REFRACTORY_S).reshape(-1,10).mean(1)
        data[i,:,0] = voltage - baseline.reshape(-1,10).mean(1)*1000
        data[i,~F.spike_mask_1khz(times, len(voltage), after=mask/1000),0] = np.nan

    def objective(decay):
        # At fixed event times and decay the conditional template is affine in A.
        for i, (cur, events, _, _) in enumerate(observed):
            response = replay(np.zeros_like(cur), events, dt, 0., resistance, d,
                              np.exp(-.1/decay), 1e-12, F.REFRACTORY_S)
            data[i,:,1] = response.reshape(-1,10).mean(1)*1000
        _, m = whiten(data, h, q, scale)
        if m[1,1] <= 0:
            raise ValueError("No post-spike data")
        inv = 1/m[2,2] if estimate_reset else 0.
        inc = np.clip((m[1,0]-m[1,2]*m[2,0]*inv)/(m[1,1]-m[1,2]**2*inv), 0., 300.)
        offset = (m[2,0] - inc*m[2,1]) * inv
        v = np.array([1., -inc, -offset])
        return v@m@v, float(inc), float(offset)

    grid = np.geomspace(10., 500., 15)
    scores = [objective(t) for t in grid]
    idx = int(np.argmin([v[0] for v in scores]))
    result = minimize_scalar(lambda t: objective(t)[0],
                             bounds=(grid[max(0,idx-1)], grid[min(len(grid)-1, idx+1)]),
                             method="bounded", options={"xatol": .01})
    if not result.success:
        raise RuntimeError(result.message)
    best = result.x if result.fun < scores[idx][0] else grid[idx]
    _, inc, offset = objective(best)
    return dict(decay=float(best), inc=inc, offset=offset, missing=float(np.isnan(data[:,:,0]).mean()))


def recovery_panel():
    rows = []
    for i, (name, _, _) in enumerate(PANELS):
        for j, z in enumerate(population(i, 24, 10000+i)):
            seed = 11000+100*i+j
            cell = C.make_cell(z, {"calibration": template(5001)}, seed)
            sweeps = cell["calibration"]
            obs = np.array([np.where(s.v_mask_1khz, s.v_obs_1khz*1000, np.nan) for s in sweeps])
            passive_params = passive_fit(z, sweeps[0], obs, ("ou",))["ou"]
            observed = list(recorded(z, seed))
            row = dict(panel=i, cell=j, truth=F.SPACE.as_dict(z), estimated=passive_params)
            for mask in (5, 100):
                row[str(mask)] = fit_adaptation(observed, passive_params, mask)
            rows.append(row)
            print(name, j, flush=True)
        save("adaptation", rows)


def predict_panel():
    # Point estimates, fixed population gap, fresh paired forecast noise across arms.
    rows = json.loads((ROOT/"results/e0b_diagnostic_adaptation.json").read_text())
    templates = stimuli()
    for row in rows:
        i, j = row["panel"], row["cell"]
        z = population(i, 24, 10000+i)[j]
        cell = C.make_cell(z, templates, 11000+100*i+j)
        p = row["estimated"]
        row["predictions"] = []
        for k, sw in enumerate(cell["prediction"]):
            forecast = dict(observed=int(sw.counts.sum()))
            for label in ("fixed", "5", "100"):
                a = row[label] if label != "fixed" else {"decay": 50., "inc": 40.}
                point = F.SPACE.to_z([p["tau"], p["resistance"], p["el"], 30.,
                                      a["decay"], a["inc"], p["sigma"]])
                if not F.SPACE.inside(point)[0]:
                    raise ValueError("Estimate outside model support")
                ens = V.simulate_counts(point, sw, 200, F.seed_for("replay-pred", i, j, k))
                forecast[label] = panel_score(ens, sw)
            row["predictions"].append(forecast)
        print(i, j, flush=True)
    save("replay_forecast", rows)




@njit(cache=True)
def reset_basis(events, dt, d, refractory):
    v, until = 0., -np.inf
    out = np.empty(len(events))
    for k in range(len(events)):
        if events[k]:
            until = (k+1)*dt+refractory
        v = 1. if events[k] or k*dt < until else v*d
        out[k] = v
    return out


def reset_check():
    rows = []
    for j, z in enumerate(population(0, 24, 10000)):
        for reset in (0., 8.):
            seed = 11000+j
            cells = C.make_cell(z, {"calibration": template(5001)}, seed, reset_offset_mv=reset)
            sweeps = cells["calibration"]
            obs = np.array([np.where(s.v_mask_1khz, s.v_obs_1khz*1000, np.nan) for s in sweeps])
            params = passive_fit(z, sweeps[0], obs, ("ou",))["ou"]
            observed = list(recorded(z, seed, reset))
            rows.append(dict(cell=j, reset=reset, truth=F.SPACE.as_dict(z),
                             fixed=fit_adaptation(observed, params, 5),
                             estimated=fit_adaptation(observed, params, 5, True)))
        print(j, flush=True)
    save("reset", rows)




def paired():
    results = []
    for i, (name, _, _) in enumerate(PANELS):
        path = ROOT / "results" / f"e0b_diagnostic_sources_{name}.json"
        src = json.loads(path.read_text(encoding="utf8"))
        for j, z in enumerate(population(i, 8, 7200+i)):
            row = src["fits"][j]
            assert row["truth"] == F.SPACE.as_dict(z)
            sweeps = C.make_cell(z, {"calibration":template(5001)}, 7500+100*i+j)["calibration"]
            obs = np.array([np.where(s.v_mask_1khz,s.v_obs_1khz*1000,np.nan) for s in sweeps])
            fit = passive_fit(z, sweeps[0], obs)
            fit.update(panel=name, cell=j, truth=row["truth"], v12=None)
            if row["converged"]:
                fit["v12"] = F.SPACE.as_dict(np.asarray(row["recovery"]["mean"][:7]))
            results.append(fit)
    save("paired", results)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["voltage", "sources", "stress", "joint", "oracle", "learned", "discrimination", "recovery_panel", "predict_panel", "reset_check", "paired"])
    globals()[parser.parse_args().stage]()
