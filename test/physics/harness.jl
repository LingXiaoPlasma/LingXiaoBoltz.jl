# ==============================================================================
# Physics-deck harness.
#
# Shared machinery for the linear physics decks:
#   * one `DeckSpec` per deck, with a `ci`/`full` tier selected by
#     `LINGXIAODG_PHYSICS_TIER` (mirrors `LINGXIAODG_EXAMPLE_STEPS` in examples/);
#   * physical initialisation (Maxwellian, Bi-Maxwellian, density/tranverse-B
#     seeds) normalised with the *discrete* quadrature, so ∫f d³v = n₀ exactly;
#   * measurements (single-mode complex amplitude, growth-rate/phase fit,
#     polarisation helicity, pressure anisotropy, energy partition).
#
# The decks are deliberately written as measurements, not as pass/fail bands:
# `fit_mode` returns (ω, γ) and the deck compares them with theory.
#
# Nothing here allocates in the step loop beyond the sampled history.
# ==============================================================================

using LingXiaoBoltz
using KernelAbstractions
using LinearAlgebra

"""
    physics_tier() -> Symbol

Deck resolution tier from `LINGXIAODG_PHYSICS_TIER` (`:ci` by default, `:full` for
production runs). Throws on an unknown value so a typo cannot silently run the
cheap configuration.
"""
function physics_tier()
    raw = lowercase(
        strip(get(ENV, "LINGXIAOBOLTZ_TEST_TIER", get(ENV, "LINGXIAODG_PHYSICS_TIER", "ci")))
    )
    raw in ("ci", "full") ||
        error("LINGXIAOBOLTZ_TEST_TIER / LINGXIAODG_PHYSICS_TIER must be `ci` or `full`, got \"$raw\"")
    return Symbol(raw)
end

"""
    DeckSpec

Numerical + physical specification of one deck. All temperatures are in
LingXiaoBoltz hybrid units (`v_A = Ω_ci = d_i = m_i = 1`), so `T_e = 1` means
`c_s = 1` for the isothermal closure.
"""
struct DeckSpec
    name::Symbol
    tier::Symbol
    Nx::Int
    P::Int
    Nv::NTuple{3, Int}
    x_bounds::Tuple{Float64, Float64}
    v_bounds::NTuple{3, Tuple{Float64, Float64}}
    Bx::Float64
    Te::Float64
    T_par::Float64
    T_perp::Float64
    drift::NTuple{3, Float64}
    dt::Float64
    t_end::Float64
    use_limiter::Bool
    electron_model::Symbol
    gamma_e::Float64
    electron_mass::Float64
    eta::Float64
end

function DeckSpec(;
        name::Symbol,
        tier::Symbol = physics_tier(),
        Nx::Integer = 8,
        P::Integer = 3,
        Nv::NTuple{3, Integer} = (16, 8, 8),
        x_bounds::Tuple{Real, Real} = (0.0, 1.0),
        v_bounds::NTuple{3, Tuple{Real, Real}} = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        Bx::Real = 1.0,
        Te::Real = 0.0,
        T_par::Real = 1.0,
        T_perp::Real = 1.0,
        drift::NTuple{3, Real} = (0.0, 0.0, 0.0),
        dt::Real = 0.02,
        t_end::Real = 1.0,
        use_limiter::Bool = false,
        electron_model::Symbol = :isothermal,
        gamma_e::Real = 5 / 3,
        electron_mass::Real = 0.0,
        eta::Real = 0.0
    )
    return DeckSpec(
        name, tier, Int(Nx), Int(P), NTuple{3, Int}(Nv),
        (Float64(x_bounds[1]), Float64(x_bounds[2])),
        ntuple(i -> (Float64(v_bounds[i][1]), Float64(v_bounds[i][2])), 3),
        Float64(Bx), Float64(Te), Float64(T_par), Float64(T_perp),
        ntuple(i -> Float64(drift[i]), 3), Float64(dt), Float64(t_end), use_limiter,
        electron_model, Float64(gamma_e), Float64(electron_mass), Float64(eta)
    )
end

"""
    build_deck(spec) -> Simulation

Allocate a 1D3V `Simulation` matching `spec` and hand it back empty (`f = 0`).
"""
function build_deck(spec::DeckSpec)
    return Simulation(
        CPU();
        dim = 1,
        Nx = spec.Nx,
        Nv = spec.Nv,
        x_bounds = spec.x_bounds,
        v_bounds = spec.v_bounds,
        Bx = spec.Bx,
        Te = spec.Te,
        gamma_e = spec.gamma_e,
        electron_model = spec.electron_model,
        electron_mass = spec.electron_mass,
        P = spec.P,
        FT = Float64,
        FTF = Float64,
        periodic_x = true,
        periodic_v = false
    )
end

"""
    x_nodes(grid, basis, Nx) -> Vector{Float64}

Spatial GLL nodes, ordered element-major (`ix` outer, `α` inner), matching the
weight vector returned by `x_weights`.
"""
function x_nodes(grid, basis, Nx)
    P = length(basis.ξ)
    xs = Vector{Float64}(undef, P * Nx)
    for ix in 1:Nx, α in 1:P
        xs[(ix - 1) * P + α] = grid.xmin + (ix - 1) * grid.dx + 0.5 * (basis.ξ[α] + 1) * grid.dx
    end
    return xs
end

"""
    x_weights(grid, basis, Nx) -> Vector{Float64}

GLL quadrature weights for the spatial grid (element-major, same order as
`x_nodes`).
"""
function x_weights(grid, basis, Nx)
    P = length(basis.ξ)
    ws = Vector{Float64}(undef, P * Nx)
    for ix in 1:Nx, α in 1:P
        ws[(ix - 1) * P + α] = 0.5 * grid.dx * basis.w[α]
    end
    return ws
end

"""
    mode_coeff(field, basis, grid, k) -> ComplexF64

Complex Fourier coefficient `(1/L) ∫ field(x) e^{-ikx} dx` of a nodal field,
with the GLL quadrature. For `field = 1 + a cos(kx)` this returns `a/2` at `+k`.
"""
function mode_coeff(field, basis, grid, k)
    Nx = size(field, 2)
    ξ = basis.ξ
    acc = zero(ComplexF64)
    for ix in 1:Nx, α in eachindex(ξ)
        x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
        acc += 0.5 * grid.dx * basis.w[α] * field[α, ix] * cis(-k * x)
    end
    return acc / (Nx * grid.dx)
end

"""
    mode_spectrum(field, basis, grid) -> (k::Vector{Float64}, amp::Vector{Float64})

Amplitude of every Fourier mode representable on the grid (`k = 2π m / L`,
`m = 0 … Nx·P/2`). Used for the single-mode-purity gate; no FFT dependency.
"""
function mode_spectrum(field, basis, grid)
    Nx = size(field, 2)
    P = length(basis.ξ)
    L = Nx * grid.dx
    nmax = div(Nx * P, 2)
    ks = [2π * m / L for m in 0:nmax]
    amps = [abs(mode_coeff(field, basis, grid, k)) for k in ks]
    return ks, amps
end

"""
    unwrap_phase(φ) -> Vector{Float64}

Unwrap a phase sequence sampled densely enough that `|Δφ| < π`.
"""
function unwrap_phase(φ)
    out = copy(collect(float.(φ)))
    for i in 2:length(out)
        d = out[i] - out[i - 1]
        while d > π
            out[i] -= 2π
            d = out[i] - out[i - 1]
        end
        while d < -π
            out[i] += 2π
            d = out[i] - out[i - 1]
        end
    end
    return out
end

"""
    fit_mode(t, A; t1, t2) -> NamedTuple

Least-squares fit of `A(t) ≈ A₀ exp(-iωt + γt)` on the window `t1 ≤ t ≤ t2`,
where `A` is the complex single-mode coefficient. Returns `(; omega, gamma,
r2_amp, nfit)`.
"""
function fit_mode(t, A; t1 = -Inf, t2 = Inf)
    idx = findall(i -> t1 <= t[i] <= t2 && abs(A[i]) > 0, eachindex(t))
    length(idx) >= 8 || error("fit_mode: only $(length(idx)) samples in [$t1, $t2]")
    ts = t[idx]
    logs = log.(abs.(A[idx]))
    phis = unwrap_phase(angle.(A[idx]))

    # Ordinary least squares for slope/intercept (2 unknowns).
    n = length(ts)
    tm = sum(ts) / n
    ym = sum(logs) / n
    sxx = sum((ts .- tm) .^ 2)
    gamma = sum((ts .- tm) .* (logs .- ym)) / sxx

    pm = sum(phis) / n
    omega = -sum((ts .- tm) .* (phis .- pm)) / sxx

    # R² of the amplitude fit, as a sanity check on the exponential window.
    pred = ym .+ gamma .* (ts .- tm)
    ss_res = sum((logs .- pred) .^ 2)
    ss_tot = sum((logs .- ym) .^ 2)
    r2 = ss_tot == 0 ? 1.0 : 1 - ss_res / ss_tot

    return (; omega = omega, gamma = gamma, r2_amp = r2, nfit = n)
end

"""
    fill_bimaxwellian!(sim; n0=1, T_par, T_perp, drift=(0,0,0), drift_fn=nothing)

Fill `pool.f` with `n(x) g(v)`, where `g` is a drifting Bi-Maxwellian with
Gaussian widths `√T_par` (along `vx`) and `√T_perp`, normalised so that the
*discrete* velocity quadrature integrates to one. `n(x)` is uniform here; use
`seed_density!` afterwards for a density perturbation.

`drift_fn(x) -> (u_x, u_y, u_z)` overrides the constant `drift` per spatial node,
which is how a circularly polarised electromagnetic eigenmode seeds the matching
ion velocity perturbation.
"""
function fill_bimaxwellian!(
        sim; n0::Real = 1.0, T_par::Real, T_perp::Real,
        drift::NTuple{3, Real} = (0.0, 0.0, 0.0), drift_fn = nothing
    )
    (; grid, basis, pool, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    dv = grid.dv
    vol = dv[1] * dv[2] * dv[3] * 0.125
    u = (Float64(drift[1]), Float64(drift[2]), Float64(drift[3]))
    tp = Float64(T_par)
    tq = Float64(T_perp)

    shape(vx, vy, vz) = exp(
        -(
            (vx - u[1])^2 / (2 * tp) +
                ((vy - u[2])^2 + (vz - u[3])^2) / (2 * tq)
        )
    )

    # Discrete velocity integral of the shape function. Sum over *one* spatial
    # element only: the dense pool stores one copy of the velocity grid per x
    # element, so summing over every block would over-count by `Nx`.
    acc = 0.0
    coords = Array(pool.block_coords)
    for b in 1:mgr.n_active
        coords[1, b] == 1 || continue
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
            vy = grid.vmin[2] + dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
            vz = grid.vmin[3] + dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
            acc += basis.w[β] * basis.w[γ] * basis.w[δ] * shape(vx, vy, vz)
        end
    end
    acc *= vol
    acc > 0 || error("fill_bimaxwellian!: empty velocity quadrature")
    scale = Float64(n0) / acc

    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            ux1, uy1, uz1 = u
            if drift_fn !== nothing
                x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
                ux1, uy1, uz1 = drift_fn(x)
            end
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = scale * exp(
                    -(
                        (vx - ux1)^2 / (2 * tp) +
                            ((vy - uy1)^2 + (vz - uz1)^2) / (2 * tq)
                    )
                )
            end
        end
    end
    return sim
end

"""
    fill_acoustic_mode!(sim; n0=1, T, k, amp, cs, sign=+1)

Initialise the real part of a single-`+k` ion-acoustic eigenmode:
`f = n(x) g(vx - u(x))` with `n = n₀(1 + amp cos kx)` and
`u = sign·c_s·amp·cos kx`. Since `δu = (ω/k) δn/n₀` is the linear eigenmode
relation, the measured `+k` amplitude is a clean `exp(-iωt + γt)`; a pure
density seed (`seed_density!`) instead excites a standing wave whose complex
amplitude passes through zero every half period.
"""
function fill_acoustic_mode!(
        sim; n0::Real = 1.0, T::Real, k::Real, amp::Real,
        cs::Real, sign::Int = 1
    )
    (; grid, basis, pool, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    dv = grid.dv
    vol = dv[1] * dv[2] * dv[3] * 0.125
    tt = Float64(T)
    coords = Array(pool.block_coords)

    shape(vx, vy, vz) = exp(-(vx^2 + vy^2 + vz^2) / (2 * tt))

    acc = 0.0
    for b in 1:mgr.n_active
        coords[1, b] == 1 || continue
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
            vy = grid.vmin[2] + dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
            vz = grid.vmin[3] + dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
            acc += basis.w[β] * basis.w[γ] * basis.w[δ] * shape(vx, vy, vz)
        end
    end
    acc *= vol
    acc > 0 || error("fill_acoustic_mode!: empty velocity quadrature")
    scale = Float64(n0) / acc

    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
            nl = Float64(n0) * (1 + amp * cos(k * x))
            ul = sign * Float64(cs) * amp * cos(k * x)
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = nl * scale * shape(vx - ul, vy, vz)
            end
        end
    end
    return sim
end

"""
    seed_density!(sim, k, amp; phase=0.0)

Multiply `pool.f` by `1 + amp cos(kx + phase)` (a pure density perturbation).
"""
function seed_density!(sim, k::Real, amp::Real; phase::Real = 0.0)
    (; grid, basis, pool, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    coords = Array(pool.block_coords)
    for b in 1:mgr.n_active
        ix = coords[1, b]
        for α in 1:P
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
            factor = 1 + amp * cos(k * x + phase)
            for δ in 1:P, γ in 1:P, β in 1:P
                pool.f[β, γ, δ, α, b] *= factor
            end
        end
    end
    return sim
end

"""
    seed_transverse_B!(sim, k, amp; phase=0.0, handedness=:+1)

Seed a circularly polarised transverse magnetic perturbation
`B_y = amp cos(kx+φ)`, `B_z = handedness·amp sin(kx+φ)`. `handedness = +1`
gives a pure `A₊ = (1/L)∫(B_y + iB_z)e^{-ikx}dx` mode; `-1` gives `A₋`.
"""
function seed_transverse_B!(sim, k::Real, amp::Real; phase::Real = 0.0, handedness::Int = 1)
    (; grid, basis, fields) = sim
    ξ = basis.ξ
    Nx = size(fields.By, 2)
    for ix in 1:Nx, α in eachindex(ξ)
        x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
        fields.By[α, ix] = amp * cos(k * x + phase)
        fields.Bz[α, ix] = handedness * amp * sin(k * x + phase)
    end
    return sim
end

"""
    helicity(By, Bz, basis, grid, k) -> (Aplus, Aminus)

Circular-polarisation amplitudes `A± = (1/L)∫(B_y ± iB_z)e^{-ikx}dx`.
"""
function helicity(By, Bz, basis, grid, k)
    Nx = size(By, 2)
    ξ = basis.ξ
    ap = zero(ComplexF64)
    am = zero(ComplexF64)
    for ix in 1:Nx, α in eachindex(ξ)
        x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
        w = 0.5 * grid.dx * basis.w[α]
        ph = cis(-k * x)
        by = By[α, ix]
        bz = Bz[α, ix]
        ap += w * (by + im * bz) * ph
        am += w * (by - im * bz) * ph
    end
    L = Nx * grid.dx
    return ap / L, am / L
end

"""
    pressure_anisotropy(sim) -> NamedTuple

Volume-averaged `(n, T_par, T_perp, ux, uy, uz)` from the distribution function.
`T_par = ∫(vx-ux)²f / ∫f`, `T_perp = ½∫[(vy-uy)²+(vz-uz)²]f / ∫f`, so an
isotropic Maxwellian returns `T_par = T_perp = σ²`.
"""
function pressure_anisotropy(sim)
    (; grid, basis, pool, mgr, fields) = sim
    ξ = basis.ξ
    P = length(ξ)
    dv = grid.dv
    vol = dv[1] * dv[2] * dv[3] * 0.125
    coords = Array(pool.block_coords)

    m0 = 0.0
    px = 0.0
    py = 0.0
    pz = 0.0
    qpar = 0.0
    qperp = 0.0
    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            wx = 0.5 * grid.dx * basis.w[α]
            ux = fields.ux[α, ix]
            uy = fields.uy[α, ix]
            uz = fields.uz[α, ix]
            for δ in 1:P, γ in 1:P, β in 1:P
                wt = wx * basis.w[β] * basis.w[γ] * basis.w[δ] * vol
                vx = grid.vmin[1] + dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                f = pool.f[β, γ, δ, α, b]
                m0 += wt * f
                px += wt * f * (vx - ux)
                py += wt * f * (vy - uy)
                pz += wt * f * (vz - uz)
                qpar += wt * f * (vx - ux)^2
                qperp += 0.5 * wt * f * ((vy - uy)^2 + (vz - uz)^2)
            end
        end
    end
    return (
        n = m0, ux = px / m0, uy = py / m0, uz = pz / m0,
        T_par = qpar / m0, T_perp = qperp / m0,
    )
end

"""
    energy_budget(sim) -> NamedTuple

`compute_energy_partition` with the deck's `T_e` and the hybrid-Darwin electric-field
convention (`include_electric = false`). `E_elec` is still available in the returned
partition for inspection, but is not included in `E_tot`.
"""
energy_budget(sim) = compute_energy_partition(
    sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr;
    Te = Float64(get(sim.metadata, "Te", 0.0)),
    gamma_e = Float64(get(sim.metadata, "gamma_e", 5 / 3)),
    electron_model = Symbol(get(sim.metadata, "electron_model", :isothermal)),
    include_electric = false,  # hybrid-Darwin Hamiltonian, not full Maxwell energy
)

"""
    run_deck(sim, spec; measure) -> Vector{NamedTuple}

Advance `sim` to `spec.t_end` in steps of `spec.dt`, calling
`measure(sim, t)` after each step.
"""
function run_deck(sim, spec::DeckSpec; measure)
    nsteps = round(Int, spec.t_end / spec.dt)
    dt = spec.t_end / nsteps
    hist = Vector{NamedTuple}(undef, nsteps + 1)
    hist[1] = measure(sim, 0.0)
    for s in 1:nsteps
        step!(sim; dt = dt, apply_limiter = spec.use_limiter, eta = spec.eta)
        hist[s + 1] = measure(sim, s * dt)
    end
    return hist
end

"""
    series(hist, key) -> Vector{Float64}

Extract one field of the measurement history as a plain vector.
"""
series(hist, key::Symbol) = [Float64(getproperty(h, key)) for h in hist]

"""
    deck_report(name; kwargs...)

One-line, greppable summary of a deck measurement (used by `run_full.jl`).
"""
function deck_report(name; kwargs...)
    io = IOBuffer()
    print(io, rpad(string(name), 14))
    for (k, v) in kwargs
        print(io, "  ", k, " = ", round(Float64(v), digits = 5))
    end
    return String(take!(io))
end
