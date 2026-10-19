---
---

# Demo 6: Counter-Streaming Beam (Two-Stream) Instability {#Demo-6:-Counter-Streaming-Beam-Two-Stream-Instability}

This tutorial demonstrates the classic counter-streaming electron beam (two-stream) instability in `VlasovDG.jl`, benchmarked against the standard electrostatic Vlasov-Poisson problem formulation in [`JuliaVlasov/VlasovSolvers.jl`](https://github.com/JuliaVlasov/VlasovSolvers.jl).

The two-stream instability is one of the most celebrated and ubiquitous kinetic instabilities in plasma physics and astrophysics. When two streams of charged particles interpenetrate, free kinetic energy stored in their relative drift feeds unstable electrostatic waves, leading to rapid exponential wave growth over several orders of magnitude, particle trapping, and the roll-up of iconic **phase-space vortices (BGK holes)**.


---


## 1. Physical Formulation & Kinetic Instability {#1.-Physical-Formulation-and-Kinetic-Instability}

We consider a 1D periodic spatial domain $x \in [0, L]$ with $L = 2\pi / k = 4\pi$ and solve the electrostatic Vlasov-Poisson system:

$$\frac{\partial f}{\partial t} + v \frac{\partial f}{\partial x} - E \frac{\partial f}{\partial v} = 0$$

$$\frac{\partial E}{\partial x} = -(n_e(x) - 1.0) = 1.0 - \int_{-\infty}^{\infty} f(x, v)\,dv$$

### Beam Distribution & Dispersion {#Beam-Distribution-and-Dispersion}

The unperturbed plasma consists of two symmetric counter-streaming electron beams with equal and opposite drift velocities $\pm v_0$:

$$f_0(v_x) = \frac{1}{2 \sqrt{2\pi} v_{\text{th}}} \left[ \exp\left(-\frac{(v_x - v_0)^2}{2 v_{\text{th}}^2}\right) + \exp\left(-\frac{(v_x + v_0)^2}{2 v_{\text{th}}^2}\right) \right]$$
- **Parameters:** Following standard Vlasov benchmarks, we set $v_0 = 1.3$, $v_{\text{th}} = 0.35$, $k = 0.5$, and initial density perturbation $\alpha = 0.05$.
    
- **Linear Phase:** The relative drift between the beams excites an unstable electrostatic Langmuir mode. The electrostatic field energy: $W_E(t) = \frac{1}{2} \int_0^L E_x^2(x, t)\,dx$ grows exponentially over more than five orders of magnitude from $10^{-6}$ to $\mathcal{O}(1)$.
    
- **Nonlinear Phase (Particle Trapping & Vortex Roll-up):** As the wave potential amplitude reaches $e \Phi \sim m_e v_0^2$, electrons become trapped inside the potential troughs $\Phi(x)$. In phase space $(x, v_x)$, the trapped electrons execute closed bounce orbits, rolling up into a macroscopic **phase-space vortex (Bernstein-Greene-Kruskal / BGK hole)**.
    


---


## 2. Simulation Setup {#2.-Simulation-Setup}

We configure the 1D kinetic simulation with `setup_two_stream`:

```julia
using VlasovDG
using KernelAbstractions

# Physical parameters: k = 0.5, drift v0 = 1.3, thermal vth = 0.35, α = 0.05
sim = setup_two_stream(
    Nx = 24,
    Nv = (48, 1, 1),
    k = 0.5,
    v0 = 1.3,
    vth = 0.35,
    alpha = 0.05,
    stepper = :poisson_rk2
)
```


The initial condition applies a spatial perturbation to the symmetric two-stream distribution:

$$f(x, v_x, 0) = f_0(v_x) [1 + \alpha \cos(k x)]$$


---


## 3. Running Time Integration & TimerOutputs Profiling {#3.-Running-Time-Integration-and-TimerOutputs-Profiling}

Advance the coupled Vlasov-Poisson solver using `run_demo_two_stream`:

```julia
# Advance the counter-streaming beam instability to nonlinear saturation (t = 13.8)
res = run_demo_two_stream(
    n_steps = 460,
    dt = 0.03
)

# Print fine-grained execution profile
print_timer(stdout, res.sim.timer)
```


The execution profile highlights the throughput of the DG-GLL solver on 1,152 active phase-space elements:

```text
 ──────────────────────────────────────────────────────────────────────────────────
 Section                   ncalls    time    %tot     avg     alloc    %tot     avg
 ──────────────────────────────────────────────────────────────────────────────────
 Vlasov DG RHS                920   2.68s   44.8%  2.91ms    834KiB   32.0%    928B
 Positivity Limiter           920   1.82s   30.5%  1.98ms    632KiB   24.2%    704B
 Moment Reductions          1.38k   1.48s   24.7%  1.07ms   1.12MiB   43.8%    848B
 Poisson Solver             1.38k  1.03ms    0.0%   745ns        ∅       ∅       ∅
 ──────────────────────────────────────────────────────────────────────────────────
```



---


## 4. Visualizing Vortex Roll-Up & Field Energy Growth with CairoMakie {#4.-Visualizing-Vortex-Roll-Up-and-Field-Energy-Growth-with-CairoMakie}

We plot the 2D kinetic phase space $f(x, v_x)$ revealing the rolled-up phase-space vortex, the exponential growth and saturation of field energy $W_E(t)$, and the final solitary density bunching $n(x)$:


![](../assets/figures/fig_demo_two_stream.png)


_Figure 6: Counter-streaming electron beam (two-stream) instability. (a) 2D kinetic phase portrait $f(x, v_x)$ at nonlinear saturation ($t = 13.8\,\omega_{pe}^{-1}$) showing nonlinear particle trapping, curling filamentary arms, and the characteristic central phase-space vortex (BGK hole). (b) Electrostatic field energy $W_E(t) = \frac{1}{2}\int E_x^2 dx$ on a logarithmic scale demonstrating more than 5 orders of magnitude exponential growth followed by nonlinear saturation. (c) Electron density profile $n(x)$ showing intense solitary density bunching ($n \in [0.55, 1.38]$)._


---


## 5. Summary & Key Takeaways {#5.-Summary-and-Key-Takeaways}
1. **Phase-Space Microphysics:** Resolving the multi-stream distribution function, velocity space shearing, and particle trapping requires full kinetic Vlasov modeling in phase space.
    
2. **Nonlinear Saturation:** The instability is halted not by numerical dissipation or collisions, but by collisionless particle trapping inside the wave's self-consistent electrostatic potential.
    
3. **Exact Electrostatic Coupling:** Precomputed polynomial antiderivatives on GLL nodes ensure smooth electrostatic fields that accurately preserve the subtle spiral arms of the phase-space vortex.
    
4. **Reproducibility:** Run directly with `julia examples/demo_two_stream.jl`.
    
