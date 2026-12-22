Every number and figure in this book was computed by code that you can read and run. Each figure caption ends with a **code ↗** link to the script that made it, shown as a syntax-highlighted page in the browser with a download link, and the [code index](code/index.html) lists them all. The study kit on the landing page adds ready-to-run `.ode` files and notebooks. This appendix describes the tools, the shared library, the checks we made against independent calculations, and the commands that rebuild everything.

## The tools

Most of the computation runs through **pyauto-xpp** ([zetaone.github.io/pyauto-xpp](https://zetaone.github.io/pyauto-xpp/)), which makes XPPAUT 8.4, Bard Ermentrout's dynamical-systems program, and its AUTO interface available as a Python library (Ermentrout, 2002, documents XPPAUT itself). Every trajectory, steady state, network simulation, neural field, Langevin simulation, adjoint and bifurcation diagram in the book is computed by XPPAUT's own C code. A typical session loads a model from its `.ode` text, changes parameters, integrates, finds a steady state and continues it with AUTO:
```python
import pyxpp
m = pyxpp.load(text=ode_text)          # an XPP model from its .ode text
m.set(p=1.25)                          # change parameters or initial conditions
tr = m.run(total=100)                  # Initialconds > Go: a Trajectory
eq = m.equilibrium({"e": 0.2, "i": 0.1})            # Newton for a steady state
br = m.auto.run("p", start="steady", ds=-0.02)      # AUTO from an equilibrium
po = m.auto.run(grab=br.special("HB")[0].label, choice="periodic")
```

Large systems use XPP features that are less familiar. Arrays (`u[0..N-1]'=...`) define many units at once. The `conv` special computes spatial convolutions for the neural fields of Chapters 9–10, `mmult` multiplies by a weight table read from a file for the Hopfield network of Chapter 12, and `sum(0,N-1)of(shift(...))` gives the all-to-all coupling of the θ-neuron networks. Langevin equations use `wiener` variables (Chapter 15). XPP limits the number of parameters to a few hundred, so networks whose neurons have individual parameters use at most 300 neurons.

NumPy handles three tasks XPP cannot do directly: two-dimensional neural fields by FFT convolution (Chapter 10), exact Gillespie simulations of the stochastic population (Chapters 15–16), and numerical integrals (Chapters 9, 16). The figures are drawn with matplotlib, and the chapter decks are made with ManimGX and Manim Slides.

The theme switcher at the bottom right of the HTML book offers the book's own style (Classic, the default) and 17 open-source (MIT) stylesheets from GitHub projects, among them Tufte CSS, LaTeX.css, Pico, Water.css, Simple.css, Sakura, new.css, MVP.css, awsm.css, github-markdown-css, Bamboo and Marx.

## The numerics library: `wc_lib.py`

Code shared between chapters lives in [`wc_lib.py`](code/wc_lib.html). The table lists its main entries and where they are used.

| function | what it does | chapters |
|---|---|---|
| `MODELS`, `load(name)` | models as XPP `.ode` text: one population (`pop1`, `pop1x`), the Wilson–Cowan pair (`wc`), its STM form (`stm`) | all |
| `WC_OSC`, `WC_HYST`, `WC_FIG6`, `WC_FIG7`, `WC_FIG10` | Wilson and Cowan's 1972 parameter sets | 5–7 |
| `wc_rhs`, `wc_nullclines` | the vector field; both nullclines exactly (the $E$-nullcline through the inverse sigmoid) | 5–7 |
| `wc_fixed_points`, `wc_steady_states_fast` | all steady states with stability | 5–7 |
| `wc_branch_in_P`, `wc_emax` | the exact steady-state curve against $P$, parametrised by $E$; folds and Hopf points from it | 7, 8 |
| `theta_network` | XPP text for $N$ θ-neurons with Lorentzian excitabilities and shared synapses | 1, 4, 13 |
| `traj`, `periodic_orbit`, `floquet`, `phase_map` | trajectories, cycles, adjoint PRCs and isochrons (shared with the isochron book) | 7 |

## Checks

Wherever an independent calculation existed, we compared the numerical result against it. The checks, with their outcomes, are:

- the steady-state network rate of 150 θ-neurons against the analytic gain (0.1703 measured, 0.1700 predicted; Chapter 4);
- the cusp of the one-population model against the analytic $4/\beta$ (Chapter 3);
- the Hopf point and period from the exact steady-state curve ($P = 1.878$, $T = 2.36$) against AUTO ($P = 1.879$, $T = 2.358$; Chapter 7);
- neural-field front speeds against $c = (1-2\theta)/2\theta$ to three digits, and the bump width against Amari's condition (1.88 vs 1.94, within half a grid cell; Chapter 9);
- the exact MPR mean field against a 300-neuron network (Chapter 14);
- the variance of the stochastic population against the linear noise approximation, switching times against the quasi-potential barrier, and the mean shift against the one-loop correction (Chapters 15–16).

## Reproducing everything

The commands below, run from the repository root, regenerate the figures, the code pages, the book with its PDF and theme switcher, the decks, the notebooks and the site, in that order.

```sh
for f in scripts/wilson-cowan/figs/ch*_figs.py; do .venv/bin/python "$f"; done
.venv/bin/python scripts/wilson-cowan/book/build_code.py
node scripts/wilson-cowan/book/build.mjs --pdf
.venv/bin/python scripts/wilson-cowan/book/themes.py        # adds the theme switcher
bash scripts/wilson-cowan/decks/render_all.sh
.venv/bin/python scripts/wilson-cowan/study/make_notebooks.py
.venv/bin/python scripts/wilson-cowan/site/build.py
```

## References

- Ermentrout, B. (2002). *Simulating, Analyzing, and Animating Dynamical Systems: A Guide to XPPAUT for Researchers and Students*. SIAM, Philadelphia. https://doi.org/10.1137/1.9780898718195
