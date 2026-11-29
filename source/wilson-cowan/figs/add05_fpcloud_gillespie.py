"""Addition (item 5), part 1 of 2: long Gillespie runs of the Benayoun et al. (2010) E–I network for the
2-D Fokker–Planck figure of Chapter 19 (ch19_fpcloud).  Saves 2-D histograms, moments and Sigma/Delta samples
to data/ch19_fpcloud_gill.npz.  Needs Numba (project .venv).
Run:  flock /tmp/figkit-wc.lock .venv/bin/python scripts/wilson-cowan/figs/add05_fpcloud_gillespie.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.optimize import brentq
import stoch_lib as S
import figkit as K

ALPHA, H, W0, NN = 0.1, 0.001, 0.2, 800
SUMS = [0.8, 1.8, 13.8]
T, DT, BURN = 400_000.0, 1.0, 2000          # ms of model time, output step (ms), discarded samples
NB = 120                                     # histogram bins per axis on [0, 1]


def sigma0():
    return brentq(lambda x: -ALPHA * x + (1 - x) * np.tanh(W0 * x + H), 1e-6, 0.999)


def main():
    s0 = sigma0()
    out = dict(sums=np.array(SUMS), T=T, dt=DT, edges=np.linspace(0, 1, NB + 1), sigma0=s0)
    for j, tot in enumerate(SUMS):
        wE, wI = (tot + W0) / 2, (tot - W0) / 2
        E, I, _ = S.gillespie_ei(NN, NN, wE, wI, wE, wI, H, H, ALPHA, T, DT, 101 + j, int(s0 * NN), int(s0 * NN))
        E, I = E[BURN:], I[BURN:]
        Hh, _, _ = np.histogram2d(E, I, bins=NB, range=[[0, 1], [0, 1]], density=True)
        Sg, Dl = (E + I) / 2, (E - I) / 2
        out[f"H{tot}"] = Hh.T                     # rows = I, columns = E
        out[f"mean{tot}"] = np.array([E.mean(), I.mean()])
        out[f"cov{tot}"] = np.cov(np.vstack([E, I]))
        out[f"S{tot}"] = Sg[::5].astype(np.float32)
        out[f"D{tot}"] = Dl[::5].astype(np.float32)
        print(f"sum {tot}: mean E {E.mean():.4f}, I {I.mean():.4f}; var Sigma {Sg.var():.3e}, var Delta {Dl.var():.3e}, "
              f"ratio {Sg.var() / Dl.var():.2f}")
    K.savedata("ch19_fpcloud_gill", **out)


if __name__ == "__main__":
    main()
