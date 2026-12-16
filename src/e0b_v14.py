"""Generated-observation front end for the v1.4 synthetic robustness study."""
import numpy as np
from scipy.signal import find_peaks

from src import e0b_fit as F
from src import e0b_v13 as model


def estimate_recording_noise(raw_mv):
    """Estimate raw stationary AR(1) noise from robust short-lag variograms.

    For measurement noise alone, variance of lag-2 differences divided by
    variance of lag-1 differences is 1+rho. The voltage trajectory is assumed
    locally smooth at 10 kHz. Report the implied SD of a 10-sample average.
    """
    def variance(lag):
        diff = raw_mv[lag:] - raw_mv[:-lag]
        return (np.median(np.abs(diff-np.median(diff)))/.6744897501960817)**2
    v1, v2 = variance(1), variance(2)
    if not np.isfinite(v1+v2) or v1 <= 0:
        raise ValueError("Cannot estimate recording noise on a constant or nonfinite trace")
    rho = np.clip(v2/v1-1., -.1, .9)
    raw_sd = np.sqrt(v1/(2*(1-rho)))
    lags = np.arange(1,10)
    block_sd = raw_sd*np.sqrt((10+2*np.sum((10-lags)*rho**lags))/100)
    return dict(raw_sd=float(raw_sd),rho=float(rho),block_sd=float(block_sd))


def correct_events(raw_mv, labels, raw_sd):
    """Check supplied labels and search for missed synthetic LIF reset edges.

    Indices refer to post-step voltage samples. This relies on hard resets
    and is not a detector for biological action potentials.
    """
    before = np.convolve(raw_mv, np.ones(4)/4, mode="valid")
    drop = before[:-4]-before[4:]
    peaks = find_peaks(drop, height=max(4.,5*raw_sd),distance=18)[0]
    label_mask = np.zeros(len(raw_mv), bool)
    label_mask[labels] = True
    corrected = []
    for peak in peaks:
        step = peak+4
        nearby = label_mask[max(0,step-10):step+11].any()
        if not nearby and drop[peak] < max(8., 8*raw_sd):
            continue
        corrected.append(step)
    return np.asarray(corrected, dtype=int)


def prepare(current, raw_mv, labels, template, correct=True):
    """No generating parameters, reference events or held-out data enter here."""
    noise = estimate_recording_noise(raw_mv)
    events = correct_events(raw_mv,labels,noise["raw_sd"]) if correct else np.unique(labels)
    flags = np.zeros(len(current), bool)
    flags[events] = True
    times = (events+1)*.0001
    y = raw_mv.reshape(-1,10).mean(1)
    keep = F.spike_mask_1khz(times,len(y),before=.001,after=.005)
    rec = model.Recording(current*1e12,y,flags,keep,noise["block_sd"])
    _, start, n, _ = template
    return rec, np.histogram(times,(start+np.arange(n+1)*200)*.0001)[0], noise


def detection_stats(actual, detected, tolerance=10):
    """One-to-one nearest matching within 1 ms, for reporting only."""
    remaining = set(map(int,actual))
    timing = []
    for step in detected:
        if not remaining:
            break
        best = min(remaining,key=lambda x: (abs(x-step),x))
        if abs(step-best)<=tolerance:
            remaining.remove(best)
            timing.append(float(abs(best-step)*.1))
    return dict(actual=len(actual), detected=len(detected), matched=len(timing),
                missed=len(remaining), extra=len(detected)-len(timing), sum_abs_ms=sum(timing))
