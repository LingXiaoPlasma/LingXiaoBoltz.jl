---
---

# Demo 5: Collisionless Kinetic Landau Damping {#Demo-5:-Collisionless-Kinetic-Landau-Damping}

This tutorial demonstrates collisionless kinetic Landau damping of Langmuir waves in `VlasovDG.jl`, benchmarked against the standard electrostatic Vlasov-Poisson problem formulation in [`JuliaVlasov/VlasovSolvers.jl`](https://github.com/JuliaVlasov/VlasovSolvers.jl).

Discovered theoretically by Lev Landau in 1946, Landau damping is a cornerstone of kinetic plasma physics: electrostatic waves in a collisionless plasma damp exponentially without particle collisions due to resonant energy exchange with particles whose velocity matches the wave phase velocity ($v \approx v_{\text{phase}}$).


---


## 1. Physical Formulation & Kinetic Resonance {#1.-Physical-Formulation-and-Kinetic-Resonance}

We solve the 1D1V electrostatic Vlasov-Poisson system for electrons in a neutralizing background:

$$\frac{\partial f}{\partial t} + v \frac{\partial f}{\partial x} - E \frac{\partial f}{\partial v} = 0$$

$$\frac{\partial E}{\partial x} = \rho(x) = -(n_e(x) - n_0) = 1 - \int_{-\infty}^{\infty} f(x, v)\,dv$$

where $q_e / m_e = -1.0$, $n_0 = 1.0$, and spatial periodic boundary conditions are applied on $x \in [0, L]$ with $L = 2\pi / k$.

### Wave Dispersion & Collisionless Damping {#Wave-Dispersion-and-Collisionless-Damping}

For a thermal Maxwellian background with electron thermal speed $v_{\text{th}} = 1.0$ and perturbation wavenumber $k = 0.5$:
- The Langmuir wave oscillates at the Bohm-Gross frequency: $\omega_r \approx 1.4156 \quad (T \approx 4.44\,\omega_{pe}^{-1})$
    
- Resonant energy exchange between the wave electric field and electrons near the phase velocity $v_{\text{phase}} = \omega_r / k \approx 2.83$ leads to collisionless exponential damping: $\gamma_L \approx 0.1533$
    
- The electric field amplitude oscillates and decays according to: $|E_x(t)| \approx E_0 e^{-\gamma_L t} |\cos(\omega_r t - \phi)|$
    


---


## 2. Simulation Setup {#2.-Simulation-Setup}

We configure the kinetic Vlasov-Poisson simulation with `setup_landau_damping`:

```julia
using VlasovDG
using KernelAbstractions

# Physical parameters: k = 0.5 (L = 4π), v ∈ [-6, 6], vth = 1.0, α = 0.05
sim = setup_landau_damping(
    Nx = 24,
    Nv = (48, 1, 1),
    k = 0.5,
    alpha = 0.05,
    vth = 1.0,
    stepper = :poisson_rk2
)
```


The initial distribution is a thermal Maxwellian with a spatial density perturbation:

$$f(x, v_x, 0) = \frac{1}{\sqrt{2\pi} v_{\text{th}}} [1 + \alpha \cos(k x)] \exp\left(-\frac{v_x^2}{2 v_{\text{th}}^2}\right)$$

The self-consistent electric field $E_x(x)$ is computed at each time step using `solve_poisson_1d!`, which performs exact polynomial degree-4 antiderivative integration on Gauss-Lobatto-Legendre (GLL) nodes, eliminating grid-scale interface discontinuities.


---


## 3. Running Time Integration & TimerOutputs Profiling {#3.-Running-Time-Integration-and-TimerOutputs-Profiling}

Advance the coupled Vlasov-Poisson solver using `run_demo_landau_damping`:

```julia
# Advance the collisionless Landau damping simulation to t = 10.0
res = run_demo_landau_damping(
    n_steps = 250,
    dt = 0.04
)

# Print fine-grained execution profile
print_timer(stdout, res.sim.timer)
```


The execution profile demonstrates the extreme efficiency of the DG-GLL spectral element Poisson and Vlasov operators:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Positivity Limiter           500   3.09s   54.6%  6.18ms   94.8MiB   57.7%  194KiB
 Vlasov DG RHS                500   1.76s   31.0%  3.51ms   68.8MiB   41.9%  141KiB
 Moment Reductions            750   810ms   14.3%  1.08ms    621KiB    0.4%    848B
 Poisson Solver               750   496μs    0.0%   662ns        ∅       ∅       ∅
 ──────────────────────────────────────────────────────────────────────────────────
```



---


## 4. Visualizing Collisionless Damping & Phase Space with CairoMakie {#4.-Visualizing-Collisionless-Damping-and-Phase-Space-with-CairoMakie}

We plot the decaying wave oscillations $|E_x(t)|$, the 2D kinetic phase space $f(x, v_x)$ exhibiting phase mixing, and the spatial wave profile $E_x(x)$ across cycles:


![](../assets/figures/fig_demo_landau_damping.png)


_Figure 5: Collisionless kinetic Landau damping of Langmuir waves in the electrostatic Vlasov-Poisson system. (a) Time history of wave amplitude $|E_x(t)|$ on a logarithmic scale demonstrating high-frequency Langmuir oscillations decaying along the theoretical Landau rate $\gamma_L = 0.1533$ (red dashed line). (b) 2D kinetic phase space $f(x, v_x)$ at $t = 10.0\,\omega_{pe}^{-1}$ showing fine-scale phase-space filamentation and phase mixing. (c) Electrostatic wave profiles $E_x(x)$ comparing the initial state ($t=0$), intermediate damped state ($t=5.0$), and final decayed wave ($t=10.0$)._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Benchmark Agreement:** The simulation reproduces the exact dispersion frequency $\omega_r \approx 1.4156$ and collisionless damping rate $\gamma_L \approx 0.1533$ established by analytical kinetic theory and verified in `JuliaVlasov/VlasovSolvers.jl`.
    
2. **Spectral Element Poisson Solver:** The DG-GLL Poisson solver `solve_poisson_1d!` provides smooth, interface-continuous electrostatic fields with sub-microsecond runtimes and zero memory allocations.
    
3. **Reproducibility:** Run directly with `julia examples/demo_landau_damping.jl`.
    
