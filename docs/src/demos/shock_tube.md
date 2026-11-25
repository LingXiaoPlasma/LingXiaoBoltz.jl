# Demo 3: Canonical 1D Shock Tubes — Sod (HD) & Brio–Wu (MHD)

This tutorial compares `LingXiaoBoltz.jl`'s 1D3V kinetic-ion / fluid-electron hybrid Vlasov–Maxwell solver against two classical Riemann benchmarks using the adiabatic indices of the original papers:

1. **Sod Hydrodynamic Shock Tube** ([Sod, 1978](https://doi.org/10.1016/0021-9991(78)90023-2), $\gamma = 1.4$, $\mathbf{B} = \mathbf{0}$): An unmagnetized plasma expanding across an $8\times$ density and $10\times$ pressure jump on $x \in [-0.5, 0.5]$ to $t = 0.2$, compared against the **exact analytical 1D compressible Euler Riemann solution**.
2. **Brio–Wu Coplanar MHD Shock Tube** ([Brio & Wu, 1988](https://doi.org/10.1016/0021-9991(88)90120-9), $\gamma = 2.0$, $B_x = 0.75$): A magnetized Riemann problem with tangential field reversal $B_y: +1 \to -1$ on a macro-scale domain $x \in [-L/2, L/2]$ ($L \gg d_i$) evolved to scaled time $t / L = 0.1$ with automatic whistler-CFL Faraday subcycling (`n_sub = :auto`), compared against a **converged 1D ideal-MHD reference**.

---

## 1. Physical Formulation & Initial Conditions

Both benchmarks share the canonical Sod density and total pressure jumps across $x = 0$:

- **Left State ($x < 0$):**
  $$n_L = 1.0, \qquad \mathbf{u}_L = \mathbf{0}, \qquad P_{\text{tot},L} = 1.0$$
- **Right State ($x > 0$):**
  $$n_R = 0.125, \qquad \mathbf{u}_R = \mathbf{0}, \qquad P_{\text{tot},R} = 0.1$$

In `LingXiaoBoltz.jl`, electrons obey the barotropic adiabatic fluid closure $P_e(n) = T_{e0}\,n^{\gamma_e}$ (`electron_model = :adiabatic`), while kinetic ions are initialized as a discrete-quadrature-normalized Maxwellian carrying the remaining thermal pressure $P_i(x, 0) = P_{\text{tot}}(x, 0) - P_e(x, 0)$ so that $\int f_i\,d^3\mathbf{v} = n(x, 0)$ to machine precision.

### Benchmark A: Unmagnetized Sod Shock Tube ($\gamma = 1.4$, $\mathbf{B} = \mathbf{0}$)

With $\mathbf{B} = \mathbf{0}$, magnetic forces and Hall currents vanish identically, leaving electrostatic ambipolar coupling through Generalized Ohm's law:

$$E_x = -\frac{1}{n}\frac{\partial P_e}{\partial x}, \qquad P_e = T_{e0}\,n^{1.4}.$$

The exact Euler Riemann solution at $\gamma = 1.4$ features a leftward rarefaction fan, a rightward contact discontinuity at velocity $u_* = 0.9275$ with star pressure $P_* = 0.3031$ ($\rho_{*L} = 0.4263 \to \rho_{*R} = 0.2656$), and a rightward hydrodynamic shock at speed $S_R = 1.7522$. In the collisionless hybrid plasma, the acoustic rarefaction fan and bulk expansion plateau follow Euler hydrodynamics closely, whereas free-streaming kinetic ions smooth the contact jump and produce a laminar ion-acoustic dispersive front at the shock.

### Benchmark B: Magnetized Brio–Wu Shock Tube ($\gamma = 2.0$, $B_x = 0.75$)

Adding the normal field $B_x = 0.75$ and reversing the transverse field $B_{y,L} = +1.0 \to B_{y,R} = -1.0$ ($B_z(x,0) = 0$) produces the non-convex coplanar MHD Riemann problem of Brio & Wu (1988) with $\gamma = 2.0$. Ideal MHD corresponds to the macro-scale limit $d_i / L \to 0$. Evolving with reference length $L = 40\,d_i$ to $t = 0.1\,L$ (using `pad_factor = 1.75` buffer zones outside $[-L/2, L/2]$ so fast dispersive whistler precursors do not reflect back from the domain ends) places every wave at the same scaled coordinate $x / L \in [-0.5, 0.5]$ while resolving ion inertial ($d_i$) and Larmor ($\rho_i$) physics:

1. **Five-wave MHD envelope:** Left-going fast rarefaction, slow compound wave (intermediate shock attached to a slow rarefaction where $B_y$ changes sign), contact discontinuity, right-going slow shock, and right-going fast rarefaction.
2. **Hall-kinetic fine structure ($B_z \neq 0$):** Unlike ideal MHD (where coplanarity enforces $B_z \equiv 0$ for all time), the Hall electric field $E_y = +(J_z B_x)/n$ in Generalized Ohm's law breaks coplanarity via $\partial_t B_z = -\partial_x E_y$, generating out-of-plane Hall $B_z$ and dispersive whistler wave trains at steep current layers.

---

## 2. Simulation Setup & Automatic Whistler Subcycling

In the rarefied right state ($n_R = 0.125, |\mathbf{B}_R| = 1.25$), the Hall whistler frequency $\omega_w \propto (|\mathbf{B}| / n)\,k_{\max}^2$ is $10\times$ stiffer than in a unit-density plasma. Passing `n_sub = :auto` to `run_simulation!` invokes `compute_faraday_nsub` each step to choose an even SSP-RK3 Faraday subcycle count satisfying the whistler, resistive, and advective CFL bounds, while `PostStage1D` enforces open outflow field boundary conditions across every Faraday RK sub-stage:

```julia
using LingXiaoBoltz
using KernelAbstractions

include("examples/demo_shock_tube.jl")

# 1. Unmagnetized Sod shock tube (γ = 1.4, B = 0) on x ∈ [-0.5, 0.5] to t = 0.2
sod = run_sod_shock_tube(; Nx = 48, Nv = (18, 2, 2), t_end = 0.2, gamma_e = 1.4, Te0 = 0.85)

# 2. Magnetized Brio–Wu shock tube (γ = 2.0, Bx = 0.75) on x / L ∈ [-0.5, 0.5] at t / L = 0.1
briowu = run_briowu_shock_tube(;
    L = 40.0, pad_factor = 1.75, Nx = 56, Nv = (6, 5, 5), t_scaled = 0.1, Bx = 0.75, gamma_e = 2.0, Te0 = 0.5
)
```

Or run both benchmarks together via the unified entry point:

```julia
res = run_demo_shock_tube()
```

---

## 3. Comparison Against Analytical HD & Ideal-MHD Solutions

![Canonical 1D Shock Tubes: Sod HD and Brio-Wu MHD](../assets/figures/fig_demo_shock_tube.png)

*Figure 3: Canonical 1D shock tube comparisons. Top row (a–c): Unmagnetized hybrid Sod shock tube ($\gamma = 1.4$, $\mathbf{B} = \mathbf{0}$, $t = 0.2$) compared against the exact 1D Euler Riemann solution for density $n(x)$, bulk velocity $u_x(x)$, and normal stress $P_{xx}(x) = P_e + P_{i,xx}$. Bottom row (d–f): Magnetized hybrid Brio–Wu shock tube ($\gamma = 2.0$, $B_x = 0.75$, $L = 40\,d_i$, $t/L = 0.1$) compared in scaled coordinate $x/L$ against the 2400-cell ideal-MHD reference for density $n$, magnetic components $(B_y, B_z)$, and bulk velocity $u_x$.*

---

## 4. Summary & Key Takeaways

1. **Hydrodynamic Limit ($\mathbf{B} = \mathbf{0}$, Sod 1978, $\gamma = 1.4$):** Reproduces the rarefaction fan, star-region flow velocity, and normal pressure jump with $L^1(n) \approx 0.03$, while displaying physical collisionless ion Landau smoothing across the contact discontinuity.
2. **Magnetohydrodynamic Limit ($L \gg d_i$, Brio & Wu 1988, $\gamma = 2.0$):** Captures the fast rarefactions, slow compound density peak, and $B_y$ polarity reversal alongside kinetic Hall $B_z$ generation at $d_i$ scales.
3. **Whistler-Safe Open-Boundary Stepping:** Combines `n_sub = :auto` (`compute_faraday_nsub`), sub-stage `PostStage1D` field boundary pinning, and `run_simulation!` `dt`-collapse / `max_steps` guards. Run directly with `julia --threads=auto --project=. examples/demo_shock_tube.jl`.
