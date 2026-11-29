# # 6. The stochastic Wilson–Cowan model: master equation, bursts and avalanches (Chapters 18–20)
# **Picture first:** each neuron is a two-state switch (active → quiescent at rate $\alpha$, quiescent → active at rate $f(s)$). A Gillespie simulation follows the exact random jumps; its average is the Wilson–Cowan equation. In a balanced E–I network the noise turns into bursts (Benayoun et al. 2010).

import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})
@njit
def gillespie_ei(N, wE, wI, h, alpha, T, seed):
    np.random.seed(seed); k = l = N // 2; t = 0.0; times = []
    while t < T:
        s = wE * k / N - wI * l / N + h
        f = np.tanh(s) if s > 0 else 0.0
        r1, r2, r3, r4 = (N - k) * f, alpha * k, (N - l) * f, alpha * l
        R = r1 + r2 + r3 + r4
        if R == 0: break
        t += np.random.exponential(1 / R); u = np.random.random() * R
        if u < r1: k += 1; times.append(t)
        elif u < r1 + r2: k -= 1
        elif u < r1 + r2 + r3: l += 1
        else: l -= 1
    return np.array(times)

def avalanches(times, width):
    c = np.histogram(times, np.arange(0, times.max() + width, width))[0]
    out, cur = [], 0
    for x in c:
        if x: cur += x
        elif cur: out.append(cur); cur = 0
    return np.array(out)
for tot, col in [(0.8, 'C0'), (13.8, 'C3')]:
    wE, wI = (tot + 0.2) / 2, (tot - 0.2) / 2
    sp = gillespie_ei(800, wE, wI, 0.001, 0.1, 20000.0, 1)
    sp = sp[sp > 500]; s = avalanches(sp, np.mean(np.diff(sp)))
    e = np.unique(np.logspace(0, np.log10(s.max() + 1), 25).astype(int)); h, e = np.histogram(s, e)
    c = np.sqrt(e[:-1] * e[1:]); ok = h > 0
    plt.loglog(c[ok], (h / np.diff(e) / len(s))[ok], 'o', color=col, label=f'wE + wI = {tot}')
x = np.logspace(0, 3, 20); plt.loglog(x, 0.4 * x ** -1.5, 'k--', label='s^-3/2')
plt.xlabel('avalanche size (spikes)'); plt.ylabel('P(s)'); plt.legend();

# **Try:** keep $w_E - w_I = 0.2$ and try $w_E + w_I = 3, 6, 10$. Where does the power law appear? Then set $h = 0$ in a purely excitatory network and find the critical coupling (Chapter 20).
