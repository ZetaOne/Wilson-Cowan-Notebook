"""Stochastic (Markov) Wilson–Cowan models for Part V of the Wilson–Cowan book.

Neurons are two-state units: an active neuron decays to quiescence at rate alpha; a quiescent one becomes active at
rate f(s), where s is its input (Cowan, Neuman & van Drongelen 2016, Sec. 4; Benayoun et al. 2010). Exact
simulation by the Gillespie algorithm, compiled with Numba (XPPAUT is not built for event-driven jump processes
with thousands of units). Everything else in the book uses XPPAUT through pyauto-xpp.

Response functions (kind):
  0  f(s) = beta * tanh(s) for s > 0, else 0           (Benayoun et al. 2010)
  1  f(s) = beta / (1 + exp(-a (s - th)))              (logistic, Wilson–Cowan style)
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def rate_f(s, kind, beta, a, th):
    if kind == 0:
        return beta * np.tanh(s) if s > 0 else 0.0
    return beta / (1.0 + np.exp(-a * (s - th)))


# ---------------------------------------------------------------------------------------------
# one excitatory population (master equation (12) of Cowan et al. 2016)
@njit(cache=True)
def gillespie_e(N, w, h, alpha, T, dt_out, seed, n0, kind=0, beta=1.0, a=1.0, th=0.0):
    """n active of N; birth rate (N - n) f(w n/N + h), death rate alpha n. Returns n on a grid of step dt_out."""
    np.random.seed(seed)
    m = int(T / dt_out) + 1
    out = np.zeros(m, np.int64)
    t, n, k = 0.0, n0, 0
    while k < m:
        b = (N - n) * rate_f(w * n / N + h, kind, beta, a, th)
        d = alpha * n
        R = b + d
        if R <= 0:
            while k < m:
                out[k] = n; k += 1
            break
        t_next = t + np.random.exponential(1.0 / R)
        while k < m and k * dt_out < t_next:
            out[k] = n; k += 1
        t = t_next
        if np.random.random() * R < b:
            n += 1
        else:
            n -= 1
    return out


def stationary_e(N, w, h, alpha, kind=0, beta=1.0, a=1.0, th=0.0):
    """Exact stationary distribution of the one-population birth-death chain (detailed balance holds in 1-D):
    P_n / P_{n-1} = b_{n-1} / d_n. Requires b_0 > 0 (h > 0 or a logistic f)."""
    n = np.arange(N + 1)
    b = np.array([(N - k) * rate_f(w * k / N + h, kind, beta, a, th) for k in n])
    d = alpha * n
    logP = np.zeros(N + 1)
    for k in range(1, N + 1):
        logP[k] = logP[k - 1] + np.log(b[k - 1]) - np.log(d[k])
    logP -= logP.max()
    P = np.exp(logP)
    return P / P.sum()


# ---------------------------------------------------------------------------------------------
# excitatory + inhibitory populations (master equation (15)); all-to-all
@njit(cache=True)
def gillespie_ei(NE, NI, wEE, wEI, wIE, wII, hE, hI, alpha, T, dt_out, seed, kE0, kI0,
                 kind=0, beta=1.0, a=1.0, th=0.0, max_spikes=0):
    """Returns (E, I) fractions on a grid of step dt_out and the times of E activations (up to max_spikes)."""
    np.random.seed(seed)
    m = int(T / dt_out) + 1
    E = np.zeros(m); I = np.zeros(m)
    spikes = np.zeros(max(max_spikes, 1))
    ns = 0
    t, k, l, j = 0.0, kE0, kI0, 0
    while j < m:
        sE = wEE * k / NE - wEI * l / NI + hE
        sI = wIE * k / NE - wII * l / NI + hI
        r1 = (NE - k) * rate_f(sE, kind, beta, a, th)
        r2 = alpha * k
        r3 = (NI - l) * rate_f(sI, kind, beta, a, th)
        r4 = alpha * l
        R = r1 + r2 + r3 + r4
        if R <= 0:
            while j < m:
                E[j] = k / NE; I[j] = l / NI; j += 1
            break
        t_next = t + np.random.exponential(1.0 / R)
        while j < m and j * dt_out < t_next:
            E[j] = k / NE; I[j] = l / NI; j += 1
        t = t_next
        u = np.random.random() * R
        if u < r1:
            k += 1
            if ns < max_spikes:
                spikes[ns] = t; ns += 1
        elif u < r1 + r2:
            k -= 1
        elif u < r1 + r2 + r3:
            l += 1
        else:
            l -= 1
    return E, I, spikes[:ns]


def wc_mean_field(wEE, wEI, wIE, wII, hE, hI, alpha, x0, T, dt=0.01, kind=0, beta=1.0, a=1.0, th=0.0):
    """dE/dt = -alpha E + (1 - E) f(sE), the same for I (Euler-free RK4 on a fine grid)."""
    f = np.vectorize(lambda s: rate_f(s, kind, beta, a, th))

    def F(x):
        E, I = x
        return np.array([-alpha * E + (1 - E) * f(wEE * E - wEI * I + hE),
                         -alpha * I + (1 - I) * f(wIE * E - wII * I + hI)])
    n = int(T / dt)
    X = np.empty((n + 1, 2)); X[0] = x0; x = np.array(x0, float)
    for i in range(n):
        k1 = F(x); k2 = F(x + dt / 2 * k1); k3 = F(x + dt / 2 * k2); k4 = F(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); X[i + 1] = x
    return X


def avalanches_from_times(times, bin_width, t0=0.0, t1=None):
    """Bin event times; an avalanche is a run of non-empty bins bounded by empty ones (Beggs & Plenz 2003).
    Returns sizes (events per avalanche) and durations (bins)."""
    times = np.asarray(times)
    t1 = times.max() if t1 is None else t1
    counts = np.histogram(times, bins=np.arange(t0, t1 + bin_width, bin_width))[0]
    sizes, durs, cur, d = [], [], 0, 0
    for c in counts:
        if c > 0:
            cur += c; d += 1
        elif d > 0:
            sizes.append(cur); durs.append(d); cur, d = 0, 0
    return np.array(sizes), np.array(durs)


def logbins(x, nb=30, xmin=1):
    x = np.asarray(x)
    edges = np.unique(np.logspace(np.log10(xmin), np.log10(x.max() + 1), nb).astype(int))
    h, e = np.histogram(x, edges)
    c = np.sqrt(e[:-1] * e[1:])
    ok = h > 0
    return c[ok], (h / np.diff(e) / len(x))[ok]


# ---------------------------------------------------------------------------------------------
# a spatial (1-D ring) Wilson–Cowan field with conduction delays and additive noise (Part V, Chapter 21)
@njit(cache=True)
def field_1d(Nx, dx, T, dt, tauE, tauI, wEE, wEI, wIE, wII, sE, sI, aE, thE, aI, thI, v,
             stim_amp, stim_x0, stim_w, stim_t0, stim_t1, stimI, hE, hI, noise, seed, rec_every):
    """tau_E E' = -E + f_E(wEE K_E*E(t - |x-y|/v) - wEI K_I*I + hE + stim) + noise, and the same for I: both
    populations receive the long-range excitation through conduction delays; the short-range inhibition acts at once. Exponential kernels K(x) = exp(-|x|/s)/(2 s). f logistic shifted so f(0) = 0.
    The stimulus (amplitude stim_amp on |x - stim_x0| < stim_w for stim_t0 <= t < stim_t1) reaches E, and I with weight stimI.
    Returns E and I on the space-time grid (every rec_every steps)."""
    np.random.seed(seed)
    xs = np.arange(Nx) * dx
    dmax = 0
    for i in range(Nx):
        dd = min(xs[i], Nx * dx - xs[i])
        dmax = max(dmax, int(dd / v / dt) + 1)
    H = dmax + 1                           # history length (steps)
    histE = np.zeros((H, Nx))
    E = np.zeros(Nx); I = np.zeros(Nx)
    KE = np.zeros(Nx); KI = np.zeros(Nx); lag = np.zeros(Nx, np.int64)
    for i in range(Nx):
        dd = min(xs[i], Nx * dx - xs[i])
        KE[i] = np.exp(-dd / sE) / (2 * sE) * dx
        KI[i] = np.exp(-dd / sI) / (2 * sI) * dx
        lag[i] = int(dd / v / dt)
    f0E = 1 / (1 + np.exp(aE * thE)); f0I = 1 / (1 + np.exp(aI * thI))
    nsteps = int(T / dt)
    nrec = nsteps // rec_every + 1
    RE = np.zeros((nrec, Nx)); RI = np.zeros((nrec, Nx))
    r = 0
    for n in range(nsteps):
        t = n * dt
        histE[n % H] = E
        newE = np.empty(Nx); newI = np.empty(Nx)
        for i in range(Nx):
            ue = 0.0; ui = 0.0; ue_i = 0.0
            for j in range(Nx):
                o = (j - i) % Nx
                ue += KE[o] * histE[(n - lag[o]) % H, j]
                ui += KI[o] * I[j]
                ue_i += KE[o] * E[j]
            st = 0.0
            if stim_t0 <= t < stim_t1:
                dd = abs(xs[i] - stim_x0)
                if dd < stim_w:
                    st = stim_amp
            inE = wEE * ue - wEI * ui + hE + st
            inI = wIE * ue - wII * ui + hI + stimI * st
            fE = 1 / (1 + np.exp(-aE * (inE - thE))) - f0E
            fI = 1 / (1 + np.exp(-aI * (inI - thI))) - f0I
            newE[i] = E[i] + dt / tauE * (-E[i] + fE) + noise * np.sqrt(dt) / tauE * np.random.normal()
            newI[i] = I[i] + dt / tauI * (-I[i] + fI) + noise * np.sqrt(dt) / tauI * np.random.normal()
        E = newE; I = newI
        if n % rec_every == 0:
            RE[r] = E; RI[r] = I; r += 1
    return RE[:r], RI[:r]
