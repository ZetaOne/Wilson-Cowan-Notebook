This appendix collects the mathematics the book relies on, each tool with the picture that goes with it. It assumes calculus and a first course in differential equations. Strogatz (2015), chapters 2–8, is the natural companion for the first three sections, and van Kampen (2007) for the last.

## A.1 Flows on a line

A one-dimensional system $\dot x = F(x)$ is understood by drawing $F$ against $x$. Where $F > 0$ the state moves right, and where $F < 0$ it moves left. Zeros of $F$ are **fixed points**. A fixed point is stable where $F$ crosses zero going down ($F' < 0$) and unstable where it crosses going up, so stable and unstable points alternate along the line.

As a parameter changes, two fixed points can collide and vanish where the curve becomes tangent to the axis. This is a **saddle-node (fold) bifurcation**. Just past the fold the flow is still slow where the pair used to be (a “ghost”), and the time to pass through the bottleneck grows as $\propto 1/\sqrt{\text{distance from the fold}}$. Used in Chapters 3, 8, 11 and 15.

## A.2 Flows in the plane: linear stability

For $\dot{\vec x} = \vec F(\vec x)$ in two dimensions, the behaviour near a fixed point $\vec x^*$ is set by the **Jacobian** $J = D\vec F(\vec x^*)$. Two numbers classify it, the trace $\tau = J_{11} + J_{22}$ (the sum of the eigenvalues) and the determinant $\Delta = J_{11}J_{22} - J_{12}J_{21}$ (their product):

| condition | type |
|---|---|
| $\Delta < 0$ | saddle |
| $\Delta > 0$, $\tau < 0$, $\tau^2 > 4\Delta$ | stable node |
| $\Delta > 0$, $\tau < 0$, $\tau^2 < 4\Delta$ | stable focus (spiral in) |
| $\Delta > 0$, $\tau > 0$ | unstable node or focus |

The geometry is read from the **nullclines**, the curves $\dot x_1 = 0$ and $\dot x_2 = 0$. They cross at fixed points, and where they touch tangentially $\Delta = 0$, which marks a fold. A **Hopf bifurcation** occurs where $\tau$ passes through zero while $\Delta > 0$. The eigenvalues are then $\pm i\sqrt\Delta$, and a small cycle of period $\approx 2\pi/\sqrt\Delta$ is born. Closed orbits can also be inferred without computing them. By the **Poincaré–Bendixson** theorem, a trajectory confined to a bounded region that contains no fixed points approaches a closed orbit. Used in Chapters 6–8.

## A.3 Fourier modes and dispersion relations

A linear equation with translation-invariant coupling, $\partial_t u = -u + \gamma\int w(x - y)u(y)\,\dd y$, is diagonalised by waves $e^{ikx}$. Convolution with $w$ multiplies a wave by the Fourier transform $\hat w(k) = \int w(x)e^{-ikx}\,\dd x$, so each mode grows or decays independently at the rate $\lambda(k) = -1 + \gamma\hat w(k)$. This dispersion relation tells us which pattern appears first as $\gamma$ increases, namely the one at the maximum of $\hat w$. If the maximum is at $k = 0$, the whole field switches together (a uniform fold). If it is at some $k_c > 0$, a pattern of wavelength $2\pi/k_c$ forms, which is a **Turing instability**. The Gaussian transform used throughout is $\int e^{-x^2/\sigma^2}e^{-ikx}\,\dd x = \sigma\sqrt\pi\,e^{-\sigma^2k^2/4}$. Used in Chapter 10.

## A.4 Continuity equations

When objects move along a line or circle with velocity $F(\theta)$ and none is created or destroyed, their density $\eta$ obeys $\partial_t\eta + \partial_\theta(F\eta) = 0$. The equation says that the change in a small interval equals inflow minus outflow. At steady state the flux $F\eta$ is the same everywhere, so $\eta \propto 1/F$: objects crowd where they move slowly. Used in Chapter 14.

## A.5 Gaussian integrals and Wick's theorem

The basic integral is $\int e^{-x^2/(2\sigma^2)}\,\dd x = \sqrt{2\pi}\,\sigma$. Its vector form, with a source term $\vec J$, is $\int e^{-\frac12\vec x^{\,T}A\vec x + \vec J\cdot\vec x}\,\dd^n x = (2\pi)^{n/2}(\det A)^{-1/2}e^{\frac12\vec J^{\,T}A^{-1}\vec J}$. Differentiating with respect to $\vec J$ and setting $\vec J = 0$ generates the moments. For a zero-mean Gaussian every moment follows from the covariance $C = A^{-1}$ by summing over all ways of pairing the variables. This is **Wick's theorem**, for example $\langle x_1x_2x_3x_4\rangle = C_{12}C_{34} + C_{13}C_{24} + C_{14}C_{23}$. The pairings become the propagator lines of the diagrams in Chapter 16. Used in Chapter 16.

## A.6 Laplace's method

For small $\epsilon$, the integral $\int e^{-S(x)/\epsilon}\,g(x)\,\dd x$ is dominated by the neighbourhood of the minimum $x_0$ of $S$. Expanding $S$ to second order there turns the integrand into a Gaussian of variance $\epsilon/S''(x_0)$, and higher-order terms give corrections in powers of $\epsilon$. The first of these is an asymmetry. A non-zero $S'''$ shifts the mean from $x_0$ by $-\epsilon S'''/(2S''^2) + O(\epsilon^2)$, which is the one-dimensional version of the one-loop correction to the mean in Chapter 16. Used in Chapter 16.

## A.7 Stochastic processes

Four descriptions of noise appear in the book, and they are related. The most detailed is the **master equation** for a jump process, $\dot P(n) = \sum(\text{rate into } n)P - \sum(\text{rate out of } n)P$, which tracks the probability of every state. Its sample paths can be simulated exactly with the **Gillespie algorithm** (Gillespie, 1977). One waits an exponentially distributed time whose rate is the total rate of all jumps, then chooses which jump occurs with probability proportional to its rate.

When jumps are small and many, the master equation is approximated by a diffusion. The trajectory form is the **Langevin equation** $\dot x = F(x) + \sqrt{D(x)}\,\xi(t)$, with white noise $\langle\xi(t)\xi(t')\rangle = \delta(t - t')$. The equivalent equation for the probability density is the **Fokker–Planck equation** $\partial_t p = -\partial_x(Fp) + \tfrac12\partial_x^2(Dp)$. XPPAUT integrates Langevin equations with `wiener` variables and the Euler method.

Linearising a Langevin equation around a stable fixed point gives the **Ornstein–Uhlenbeck process** $\dot x = -kx + \sqrt D\,\xi$, whose stationary variance is $D/(2k)$. This is the linear noise approximation of Chapters 15 and 19. Far from the fixed point the linearisation fails, and rare large excursions take over. **Kramers' law** (Kramers, 1940) gives the mean time to escape a potential well of depth $\Delta\Phi$. When the noise strength is $\propto 1/N$, it grows like $e^{N\Delta\Phi}$, which is why large populations stay in one state for so long.

Used in Chapters 15 and 16.

## References

- Gillespie, D. T. (1977). Exact stochastic simulation of coupled chemical reactions. *Journal of Physical Chemistry* 81, 2340–2361. https://doi.org/10.1021/j100540a008
- Kramers, H. A. (1940). Brownian motion in a field of force and the diffusion model of chemical reactions. *Physica* 7, 284–304. https://doi.org/10.1016/S0031-8914(40)90098-2
- Strogatz, S. H. (2015). *Nonlinear Dynamics and Chaos: With Applications to Physics, Biology, Chemistry, and Engineering*, 2nd edn. Westview Press, Boulder.
- van Kampen, N. G. (2007). *Stochastic Processes in Physics and Chemistry*, 3rd edn. Elsevier, Amsterdam.
