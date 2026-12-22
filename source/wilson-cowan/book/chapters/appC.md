## Notation

| symbol | meaning | first used |
|---|---|---|
| $a_i$, $a(t)$ | activity of population $i$ (fraction active, or rate) | 1 |
| $s_i$ | input (synaptic drive) to population $i$ | 1, 5 |
| $f$, $\mathcal S$ | gain (activation) function; Wilson–Cowan's shifted logistic $\mathcal S(x) = 1/(1+e^{-a(x-\theta)}) - 1/(1+e^{a\theta})$ | 1, 4 |
| $\beta$ or $a$, $\theta$ | steepness and threshold of a sigmoid | 3, 4 |
| $w_{ij}$, $W$ | connection weight from population $j$ to $i$ | 1 |
| $r$, $k$ | refractory period; maximum of the sigmoid ($k = \max\mathcal S$) | 4, 5 |
| $E$, $I$ | excitatory and inhibitory activities | 5 |
| $c_1, c_2, c_3, c_4$ | E→E, I→E, E→I, I→I connection strengths | 5 |
| $P$, $Q$ | external inputs to $E$ and $I$ | 5 |
| $\tau$, $\tau_E$, $\tau_I$ | time constants | 1, 5 |
| $J$, $\operatorname{tr}J$, $\det J$ | Jacobian, its trace and determinant | 6 |
| $T$, $\vartheta$ | period of a limit cycle; phase | 7 |
| $u(x, t)$, $w(x - y)$ | neural field; spatial connectivity kernel | 9 |
| $W(a) = \int_0^a w$ | integrated kernel (Amari's bump condition) | 9 |
| $\hat w(k)$, $\lambda(k)$, $k_c$ | Fourier transform of $w$; growth rate; critical wavenumber | 10 |
| $\gamma = f'(u_0)$ | gain at a uniform state | 10 |
| $L(\vec u)$ | Lyapunov (energy) function | 12 |
| $\vec\xi^{\,\mu}$, $m_\mu$ | stored pattern; overlap with it | 12 |
| $\eta(s)$, $\kappa(s)$, $\hat t$ | refractory and response kernels; last spike time | 13 |
| $A(t)$ | population activity (spikes per neuron per unit time) | 13 |
| $\theta_i$, $F(\theta, s)$ | phase of a spiking neuron; its speed | 14 |
| $\eta_i(\theta, t)$ | phase density (Klimontovich) | 14 |
| $\eta_0$, $\Delta$ | centre and half-width of the Lorentzian distribution of excitabilities | 13, 14 |
| $r$, $v$ | rate and mean voltage in the MPR equations | 14 |
| $N$ | number of neurons | 1, 15 |
| $F(a)$, $G(a)$ | drift and diffusion of the stochastic population | 15 |
| $C$, $\sigma^2$ | covariance / variance | 15, 16 |
| $\Phi(a)$ | quasi-potential | 15 |
| $S$, $\epsilon$ | action; small parameter ($1/N$) | 16 |
| $\Gamma[a]$, $\Gamma[a, C]$ | effective actions | 16 |

## Glossary

- **Activity equation**: first-order ODE for an activity, with a gain function of a weighted sum of inputs.
- **Coarse-graining**: describing a system at lower resolution, averaging out microscopic detail.
- **Mean field theory**: the approximation that each unit feels only the average of the others; all correlations neglected.
- **Quasi-stationarity**: activity changes slowly compared with the averaging window (one interspike interval).
- **Nullcline**: curve where one component of the flow vanishes.
- **Hysteresis**: the state depends on the history of the input, because of coexisting stable states.
- **Hopf bifurcation**: a steady state loses stability with complex eigenvalues and a small limit cycle appears.
- **Homoclinic bifurcation**: a limit cycle collides with a saddle; its period diverges.
- **Bump, front, pulse**: localised stationary activity; a travelling switch between two states; a travelling localised excitation.
- **Turing instability**: a uniform state loses stability to a spatial pattern of preferred wavelength.
- **Lyapunov function**: a quantity that never increases along trajectories.
- **Klimontovich equation**: the continuity equation for the exact (singular) density of particles or phases.
- **Master equation, Fokker–Planck, Langevin**: exact, diffusion and stochastic-trajectory descriptions of a random process.
- **Linear noise approximation**: Gaussian fluctuations around mean field, variance $\propto 1/N$.
- **Loop expansion**: expansion of a path integral around its critical point, organised by Feynman diagrams; each loop adds a power of $\epsilon$.
- **Effective action**: Legendre transform of the cumulant generating functional; its stationary point gives the exact mean.

## Reading list

The list is grouped by topic and, within each group, roughly in the order a reader new to the subject might take it. Each entry says why it is worth reading. Entries marked *(PDF)* are open access.

### The original papers and overviews

- Wilson, H. R., Cowan, J. D. (1972). Excitatory and inhibitory interactions in localized populations of model neurons. *Biophysical Journal* 12, 1–24. https://doi.org/10.1016/S0006-3495(72)86068-5 *(PDF)* The derivation from sensitive fractions, the phase-plane analysis, hysteresis and limit cycles. Chapters 5–8 follow it closely.
- Wilson, H. R., Cowan, J. D. (1973). A mathematical theory of the functional dynamics of cortical and thalamic nervous tissue. *Kybernetik* 13, 55–80. https://doi.org/10.1007/BF00288786 The extension to space, with active transients, travelling waves and localised responses to strong stimuli (Chapters 9 and 21).
- Chow, C. C., Karimipanah, Y. (2020). Before and beyond the Wilson–Cowan equations. *Journal of Neurophysiology* 123, 1645–1656. https://doi.org/10.1152/jn.00404.2019 A short history of activity equations from McCulloch and Pitts to field theory, and the main source for Parts III and IV. Read it for the argument that many microscopic models lead to the same equations.
- Cowan, J. D., Neuman, J., van Drongelen, W. (2016). Wilson–Cowan equations for neocortical dynamics. *Journal of Mathematical Neuroscience* 6, 1. https://doi.org/10.1186/s13408-015-0034-5 The stochastic Markov version of the equations and its application to resting spectra, avalanches, waves and correlations. Part V is built on it.
- Wilson, H. R., Cowan, J. D. (2021). Evolution of the Wilson–Cowan equations. *Biological Cybernetics* 115, 643–653. https://doi.org/10.1007/s00422-021-00912-7 The authors' own account of how the equations arose and what was added later.
- Destexhe, A., Sejnowski, T. J. (2009). The Wilson–Cowan model, 36 years later. *Biological Cybernetics* 101, 1–2. https://doi.org/10.1007/s00422-009-0328-3 A two-page editorial introducing a special issue, useful as a map of where the model was being used in 2009.
- Kilpatrick, Z. P. (2013). Wilson–Cowan model. In *Encyclopedia of Computational Neuroscience*. Springer, New York. https://doi.org/10.1007/978-1-4614-7320-6_80-1 *(PDF)* A five-page summary of the equations and their main behaviours, good for a first orientation.

### Before Wilson and Cowan, and alongside them

- Griffith, J. S. (1963). On the stability of brain-like structures. *Biophysical Journal* 3, 299–308. https://doi.org/10.1016/S0006-3495(63)86822-8 Griffith's argument that a network of excitatory cells needs a stabilising mechanism to keep a low level of spontaneous activity (Chapter 11).
- Griffith, J. S. (1963). A field theory of neural nets: I. Derivation of field equations. *Bulletin of Mathematical Biophysics* 25, 111–120. https://doi.org/10.1007/BF02477774 An early continuum description of neural tissue, which anticipates the neural fields of Chapter 9.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *Proceedings of the National Academy of Sciences* 79, 2554–2558. https://doi.org/10.1073/pnas.79.8.2554 *(PDF)* Memories as minima of an energy function in a network of binary units (Chapter 12).
- Hopfield, J. J. (1984). Neurons with graded response have collective computational properties like those of two-state neurons. *Proceedings of the National Academy of Sciences* 81, 3088–3092. https://doi.org/10.1073/pnas.81.10.3088 *(PDF)* The same energy argument for continuous, sigmoidal units, which brings Hopfield's network close to an activity equation.
- Cohen, M. A., Grossberg, S. (1983). Absolute stability of global pattern formation and parallel memory storage by competitive neural networks. *IEEE Transactions on Systems, Man, and Cybernetics* SMC-13, 815–826. https://doi.org/10.1109/TSMC.1983.6313075 The Lyapunov function for a broad class of shunting networks, which includes Hopfield's as a special case (Chapter 12).
- Gerstner, W. (2000). Population dynamics of spiking neurons: fast transients, asynchronous states, and locking. *Neural Computation* 12, 43–89. https://doi.org/10.1162/089976600300015899 The integral equation for population activity and the clearest account of when rate equations fail (Chapter 13).

### Neural fields and pattern formation

- Amari, S. (1977). Dynamics of pattern formation in lateral-inhibition type neural fields. *Biological Cybernetics* 27, 77–87. https://doi.org/10.1007/BF00337259 Bumps and their stability with a Heaviside gain, the source of the bump-width condition in Chapter 9.
- Ermentrout, G. B., Cowan, J. D. (1979). A mathematical theory of visual hallucination patterns. *Biological Cybernetics* 34, 137–150. https://doi.org/10.1007/BF00336965 Turing instabilities of a cortical field, mapped to the visual field, as the origin of geometric hallucinations (Chapter 10).
- Bressloff, P. C., Cowan, J. D., Golubitsky, M., Thomas, P. J., Wiener, M. C. (2001). Geometric visual hallucinations, Euclidean symmetry and the functional architecture of striate cortex. *Philosophical Transactions of the Royal Society B* 356, 299–330. https://doi.org/10.1098/rstb.2000.0769 The full theory with orientation tuning and lateral connections, which explains a wider set of hallucination patterns.
- Bressloff, P. C., Cowan, J. D., Golubitsky, M., Thomas, P. J., Wiener, M. C. (2002). What geometric visual hallucinations tell us about the visual cortex. *Neural Computation* 14, 473–491. https://doi.org/10.1162/089976602317250861 *(PDF)* A shorter, more accessible version of the 2001 paper.
- Ermentrout, B. (1998). Neural networks as spatio-temporal pattern-forming systems. *Reports on Progress in Physics* 61, 353–430. https://doi.org/10.1088/0034-4885/61/4/002 *(PDF)* A long review of patterns, waves and their bifurcations in neural networks and fields, written for physicists.
- Coombes, S. (2005). Waves, bumps, and patterns in neural field theories. *Biological Cybernetics* 93, 91–108. https://doi.org/10.1007/s00422-005-0574-y A compact tutorial on the standard neural-field calculations, including the Amari and Evans-function methods.
- Bressloff, P. C. (2012). Spatiotemporal dynamics of continuum neural fields. *Journal of Physics A: Mathematical and Theoretical* 45, 033001. https://doi.org/10.1088/1751-8113/45/3/033001 The most complete review of neural-field theory, including stochastic fields.
- Ermentrout, G. B., Folias, S. E., Kilpatrick, Z. P. (2014). Spatiotemporal pattern formation in neural fields with linear adaptation. In S. Coombes, P. beim Graben, R. Potthast, J. Wright (eds), *Neural Fields*, 119–151. Springer, Berlin. https://doi.org/10.1007/978-3-642-54593-1_4 *(PDF)* Amplitude equations, bumps, breathers and travelling patterns in fields with adaptation, a good next step after Chapter 10.

### Exact mean fields for spiking networks

- Ott, E., Antonsen, T. M. (2008). Low dimensional behavior of large systems of globally coupled oscillators. *Chaos* 18, 037113. https://doi.org/10.1063/1.2930766 The invariant-manifold reduction on which all exact mean fields of oscillator networks rest.
- Luke, T. B., Barreto, E., So, P. (2013). Complete classification of the macroscopic behavior of a heterogeneous network of theta neurons. *Neural Computation* 25, 3207–3234. https://doi.org/10.1162/NECO_a_00525 The Ott–Antonsen reduction applied to θ-neurons, with every macroscopic state of the network.
- Montbrió, E., Pazó, D., Roxin, A. (2015). Macroscopic description for networks of spiking neurons. *Physical Review X* 5, 021028. https://doi.org/10.1103/PhysRevX.5.021028 Exact equations for the firing rate and mean voltage of quadratic integrate-and-fire neurons (Chapter 14). Short and readable.
- Bick, C., Goodfellow, M., Laing, C. R., Martens, E. A. (2020). Understanding the dynamics of biological and neural oscillator networks through exact mean-field reductions: a review. *Journal of Mathematical Neuroscience* 10, 9. https://doi.org/10.1186/s13408-020-00086-9 A review of these reductions and their applications, with their conditions of validity stated clearly.
- Byrne, Á., O'Dea, R. D., Forrester, M., Ross, J., Coombes, S. (2020). Next-generation neural mass and field modeling. *Journal of Neurophysiology* 123, 726–742. https://doi.org/10.1152/jn.00406.2019 The Montbrió–Pazó–Roxin equations used as a Wilson–Cowan-style population model that can change its synchrony, applied to MEG data.

### Beyond mean field: fluctuations and field theory

- Hildebrand, E. J., Buice, M. A., Chow, C. C. (2007). Kinetic theory of coupled oscillators. *Physical Review Letters* 98, 054101. https://doi.org/10.1103/PhysRevLett.98.054101 *(PDF, arXiv:nlin/0612029)* The Klimontovich and moment-hierarchy approach to finite networks of oscillators that Chapter 14 follows.
- Buice, M. A., Chow, C. C. (2007). Correlations, fluctuations, and stability of a finite-size network of coupled oscillators. *Physical Review E* 76, 031118. https://doi.org/10.1103/PhysRevE.76.031118 *(PDF, arXiv:0704.1650)* The detailed version of the kinetic theory, with the stability of the asynchronous state at finite size.
- Buice, M. A., Cowan, J. D. (2007). Field-theoretic approach to fluctuation effects in neural networks. *Physical Review E* 75, 051919. https://doi.org/10.1103/PhysRevE.75.051919 The Markov model of Part V written as a field theory, and the link to directed percolation (Chapter 20).
- Buice, M. A., Cowan, J. D., Chow, C. C. (2010). Systematic fluctuation expansion for neural network activity equations. *Neural Computation* 22, 377–426. https://doi.org/10.1162/neco.2009.02-09-960 *(PDF, arXiv:0902.3925)* Generalised activity equations for means and correlations from a loop expansion (Chapter 16).
- Buice, M. A., Chow, C. C. (2013). Beyond mean field theory: statistical field theory for neural networks. *Journal of Statistical Mechanics: Theory and Experiment* 2013, P03003. https://doi.org/10.1088/1742-5468/2013/03/P03003 A tutorial review of the field-theory methods used in Chapter 16.
- Buice, M. A., Chow, C. C. (2013). Generalized activity equations for spiking neural network dynamics. *Frontiers in Computational Neuroscience* 7, 162. https://doi.org/10.3389/fncom.2013.00162 *(PDF)* Activity equations with correlations derived for networks of spiking neurons.
- Buice, M. A., Chow, C. C. (2013). Dynamic finite size effects in spiking neural networks. *PLoS Computational Biology* 9, e1002872. https://doi.org/10.1371/journal.pcbi.1002872 *(PDF)* How finite size changes the dynamics of a spiking network, computed with the same methods.
- Chow, C. C., Buice, M. A. (2015). Path integral methods for stochastic differential equations. *Journal of Mathematical Neuroscience* 5, 8. https://doi.org/10.1186/s13408-015-0018-5 *(PDF, arXiv:1009.5966)* The best place to learn the response-field formalism step by step, starting from the Ornstein–Uhlenbeck process.
- Ocker, G. K., Josić, K., Shea-Brown, E., Buice, M. A. (2017). Linking structure and activity in nonlinear spiking networks. *PLoS Computational Biology* 13, e1005583. https://doi.org/10.1371/journal.pcbi.1005583 *(PDF)* A diagrammatic expansion that relates network connectivity to correlations of spiking activity.
- Qiu, S.-W., Chow, C. C. (2018). Finite-size effects for spiking neural networks with spatially dependent coupling. *Physical Review E* 98, 062414. https://doi.org/10.1103/PhysRevE.98.062414 *(PDF, arXiv:1805.03601)* The kinetic theory extended to networks with spatial structure.
- Helias, M., Dahmen, D. (2020). *Statistical Field Theory for Neural Networks*. Lecture Notes in Physics 970. Springer, Cham. https://doi.org/10.1007/978-3-030-46444-8 *(PDF of the arXiv lecture notes, arXiv:1901.10416)* A full course from Gaussian integrals to the dynamic mean-field theory of random networks.

### The stochastic cortex and criticality

- Beggs, J. M., Plenz, D. (2003). Neuronal avalanches in neocortical circuits. *Journal of Neuroscience* 23, 11167–11177. https://doi.org/10.1523/JNEUROSCI.23-35-11167.2003 The discovery of power-law avalanches in cortical slices (Chapters 17 and 20).
- Buice, M. A., Cowan, J. D. (2009). Statistical mechanics of the neocortex. *Progress in Biophysics and Molecular Biology* 99, 53–86. https://doi.org/10.1016/j.pbiomolbio.2009.07.003 A long review that connects the Markov Wilson–Cowan model, field theory and cortical data.
- Benayoun, M., Cowan, J. D., van Drongelen, W., Wallace, E. (2010). Avalanches in a stochastic model of spiking neurons. *PLoS Computational Biology* 6, e1000846. https://doi.org/10.1371/journal.pcbi.1000846 Power-law avalanches from balanced amplification in a network that is not at a critical point (Chapter 19).
- Hinrichsen, H. (2000). Non-equilibrium critical phenomena and phase transitions into absorbing states. *Advances in Physics* 49, 815–958. https://doi.org/10.1080/00018730050198152 The standard review of directed percolation and absorbing-state transitions (Chapter 20).
- Wilting, J., Priesemann, V. (2019). 25 years of criticality in neuroscience: established results, open controversies, novel concepts. *Current Opinion in Neurobiology* 58, 105–111. https://doi.org/10.1016/j.conb.2019.08.002 A short review of the criticality debate, arguing that cortex in vivo operates slightly below criticality.

### Textbooks

- Strogatz, S. H. (2015). *Nonlinear Dynamics and Chaos*, 2nd edn. Westview Press, Boulder. The background in flows, phase planes and bifurcations assumed by Chapters 0–8 and Appendix A.
- Ermentrout, G. B., Terman, D. H. (2010). *Mathematical Foundations of Neuroscience*. Springer, New York. Chapters 11–12 cover firing-rate models and neural fields with the dynamical-systems tools used here.
- Gerstner, W., Kistler, W. M., Naud, R., Paninski, L. (2014). *Neuronal Dynamics: From Single Neurons to Networks and Models of Cognition*. Cambridge University Press, Cambridge. https://doi.org/10.1017/CBO9781107447615 Chapters 12–15 derive population equations from spiking neurons, and the full text is free online at https://neuronaldynamics.epfl.ch/.
- Ermentrout, B. (2002). *Simulating, Analyzing, and Animating Dynamical Systems: A Guide to XPPAUT for Researchers and Students*. SIAM, Philadelphia. https://doi.org/10.1137/1.9780898718195 The manual for XPPAUT, the program behind every simulation in the book.
