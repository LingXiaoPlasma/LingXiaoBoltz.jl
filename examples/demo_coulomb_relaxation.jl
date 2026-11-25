# LingXiaoBoltz.jl Demonstration: cross-species Coulomb temperature relaxation
#
# Physics: two ion species (H+ and O++) with different initial temperatures in a
# uniform plasma, evolved by the cross-species Coulomb operator alone. Coulomb
# collisions exchange energy until the species reach a common temperature; the
# total mass, momentum, kinetic energy and entropy behave as the operator's
# conservation proof demands.
#
# Observables:
# - T_s = m_s θ_s for both species at several times (they converge);
# - the relative temperature gap |T_1 - T_2| / T_mean, which must decrease;
# - total kinetic entropy, which must be non-decreasing (H-theorem);
# - mass and total energy drift against their initial values.
#
# Note on stiffness: the explicit collision step requires Δt·ν ≲ 10⁻³ for this
# configuration. Reduce Δt or raise `n_sub` if you see the operator diverge; that
# limit is a property of the explicit discretisation, not of the physics.
#
# Run:   julia --project examples/demo_coulomb_relaxation.jl
# Smoke: LINGXIAODG_EXAMPLE_STEPS=3 julia --project examples/demo_coulomb_relaxation.jl

using LingXiaoBoltz
using LingXiaoBoltz.Collisions, LingXiaoBoltz.MultiSpecies
using KernelAbstractions

include(joinpath(@__DIR__, "example_utils.jl"))

const BASIS = gll_basis(Val(4), Float64)
const FT = Float64

"""
    fill_maxwellian!(pool, grid, basis, n0, θ)

Fill a dense 1D3V pool with a stationary Maxwellian of density `n0` and
temperature `θ = T/m`. Loops run to `length(basis.ξ)`, not to a literal 4.
"""
function fill_maxwellian!(pool, grid, basis, n0, θ)
    coords = Array(pool.block_coords)
    ξ = basis.ξ
    P = length(ξ)
    nact = size(pool.f, ndims(pool.f))
    norm = FT(n0) / (2π * FT(θ))^1.5
    for b in 1:nact
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for a in 1:P, δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * FT(0.5))
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * FT(0.5))
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * FT(0.5))
            d2 = vx^2 + vy^2 + vz^2
            pool.f[β, γ, δ, a, b] = norm * exp(-d2 / (2 * FT(θ)))
        end
    end
    return nothing
end

"""
    build_two_species(; Nv=(4,4,4), vmax=4.0, n0=(0.6, 0.4), θ=(0.5, 1.8))

Return `(grid, state)` for a stationary H+/O++ mixture with the given densities and
temperatures (`θ = T/m`).
"""
function build_two_species(; Nv = (4, 4, 4), vmax = 4.0, n0 = (0.6, 0.4), θ = (0.5, 1.8))
    specs = [Proton(FT), Alpha(FT)]
    grid, pool, _, mgr = create_dense_grid_1d3v(
        CPU();
        Nx = 1, Nv = Nv, x_bounds = (0.0, 1.0),
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        FT = FT, FTF = FT
    )
    pools = [pool]
    mgrs = [mgr]
    for _ in 2:length(specs)
        _, p, _, m = create_dense_grid_1d3v(
            CPU();
            Nx = 1, Nv = Nv, x_bounds = (0.0, 1.0),
            v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
            FT = FT, FTF = FT
        )
        push!(pools, p)
        push!(mgrs, m)
    end
    for s in eachindex(specs)
        fill_maxwellian!(pools[s], grid, BASIS, n0[s], θ[s])
    end
    fl = [allocate_fields_1d(CPU(), 1; FTF = FT) for _ in specs]
    state = MultiSpeciesState1D(
        specs, pools, mgrs,
        [f.n for f in fl], [f.ux for f in fl], [f.uy for f in fl], [f.uz for f in fl]
    )
    return grid, state
end

"""
    temperatures(state, grid)

Per-species `T_s = m_s θ_s` from the discrete moments.
"""
function temperatures(state, grid)
    m = measure_species_moments(state, BASIS, grid)
    return [state.species[s].mass * m.vth2[s] for s in eachindex(state.species)]
end

"""
    total_entropy(state, grid)

Sum of the kinetic entropies `-∫ f ln f` over species.
"""
function total_entropy(state, grid)
    S = 0.0
    for (s, pool) in enumerate(state.pools)
        r = verify_h_theorem(Array(pool.f), Array(pool.f), BASIS, grid, state.mgrs[s])
        S += r.S_init
    end
    return S
end

"""
    marginal_vx(pool, grid, basis)

1D marginal velocity distribution `f(vx) = ∫ f(vx, vy, vz) dvy dvz` sorted by `vx`.
"""
function marginal_vx(pool, grid, basis)
    f = Array(pool.f)
    coords = Array(pool.block_coords)
    w = basis.w
    ξ = basis.ξ
    P = length(ξ)
    nact = size(f, ndims(f))
    area_yz = (grid.dv[2] * grid.dv[3]) * FT(0.25)

    vx_sum = Dict{Float64, Float64}()
    vx_cnt = Dict{Float64, Int}()
    for b in 1:nact
        ivx = coords[2, b]
        for β in 1:P
            vx = Float64(grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * FT(0.5)))
            vx_key = round(vx; digits = 8)
            slice_yz = 0.0
            for δ in 1:P, γ in 1:P
                slice_yz += w[γ] * w[δ] * area_yz * f[β, γ, δ, 1, b]
            end
            vx_sum[vx_key] = get(vx_sum, vx_key, 0.0) + slice_yz
            vx_cnt[vx_key] = get(vx_cnt, vx_key, 0) + 1
        end
    end
    # Note: each velocity block (ivx, ivy, ivz) contributes one (vy, vz) tile; there are
    # Nv_y * Nv_z blocks per ivx, and internal GLL endpoints (β = 1 and β = P) are shared
    # by 2 adjacent ivx blocks. Dividing by (cnt / (Nv_y * Nv_z)) averages shared GLL interfaces.
    n_yz_blocks = Int(maximum(coords[3, 1:nact])) * Int(maximum(coords[4, 1:nact]))
    vxs = sort!(collect(keys(vx_sum)))
    return vxs, [vx_sum[v] / (vx_cnt[v] / n_yz_blocks) for v in vxs]
end

"""
    relaxation_trace(; nsteps = 200, dt = 1e-4)

Run the H⁺/He²⁺ equilibration and return everything a caller (or a plot) needs:

- `steps`: step indices including 0,
- `T`: `Vector{Vector{Float64}}`, per-species temperature at every recorded step,
- `gap`: relative temperature gap at every recorded step,
- `entropy`: kinetic entropy relative to the initial value,
- `entropy_ok`: whether it was monotone (allowing 1e-10 round-off),
- `mass_drift`: max relative per-species density drift,
- `energy_drift`: max relative total thermal energy drift,
- `n_ref`: discrete per-species densities,
- `T_eq`: energy-conserving equilibrium temperature `(n₁ T₁(0) + n₂ T₂(0)) / (n₁ + n₂)`,
- `vx`, `f1_init`, `f1_final`, `f2_init`, `f2_final`: 1D velocity marginals before and after.

The `main()` entry point prints a table from this; `docs/generate_capability_figures.jl` plots it.
"""
function relaxation_trace(; nsteps::Integer = 200, dt::Real = 1.0e-4)
    grid, state = build_two_species()
    op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 1.0, n_sub = 1, sigma = 2.0)
    ws = create_coulomb_workspace(state)

    T0 = temperatures(state, grid)
    # Reference mass is the *discrete* integral of the initial condition, not the
    # analytic n0: the velocity grid is truncated at vmax, so a Maxwellian with large
    # θ loses a few percent of its tail before the operator is ever called.
    n_ref = measure_species_moments(state, BASIS, grid).n
    T_eq = sum(n_ref .* T0) / sum(n_ref)
    E0 = sum(n_ref .* T0)

    vx, f1_init = marginal_vx(state.pools[1], grid, BASIS)
    _, f2_init = marginal_vx(state.pools[2], grid, BASIS)

    gap(t) = abs(t[1] - t[2]) / (0.5 * (t[1] + t[2]))

    steps = Int[0]
    Ts = [copy(T0)]
    gaps = [gap(T0)]
    entropies = [0.0]
    energy_drift = 0.0

    S_prev = total_entropy(state, grid)
    S0 = S_prev
    entropy_ok = true

    for step in 1:nsteps
        coulomb_collision_step!(state, BASIS, grid, dt; op = op, ws = ws)

        S = total_entropy(state, grid)
        entropy_ok &= (S - S_prev) >= -1.0e-10 * abs(S0)
        S_prev = S

        T = temperatures(state, grid)
        energy_drift = max(energy_drift, abs(sum(n_ref .* T) - E0) / E0)
        push!(steps, step)
        push!(Ts, copy(T))
        push!(gaps, gap(T))
        push!(entropies, S - S0)
    end

    # Mass must be untouched by the conservative projection.
    m = measure_species_moments(state, BASIS, grid)
    mass_drift = maximum(abs.(m.n .- n_ref) ./ n_ref)
    _, f1_final = marginal_vx(state.pools[1], grid, BASIS)
    _, f2_final = marginal_vx(state.pools[2], grid, BASIS)

    return (;
        steps,
        T = Ts,
        gap = gaps,
        entropy = entropies,
        entropy_ok,
        mass_drift,
        energy_drift,
        n_ref,
        T_eq,
        vx,
        f1_init,
        f1_final,
        f2_init,
        f2_final,
        dt,
    )
end

function main()
    print_header("Cross-species Coulomb relaxation: H+ / O++ temperature equilibration")

    # 200 steps at this Δt is the configuration the test suite validates (monotone
    # entropy, conserved mass). The explicit operator is stiff: for longer runs reduce
    # dt or raise `n_sub`, otherwise the run eventually diverges -- which is a property
    # of the explicit discretisation, not of the physics.
    nsteps = example_steps(200)
    trace = relaxation_trace(; nsteps)
    (; steps, T, gap, entropy, entropy_ok, mass_drift) = trace

    println()
    println(
        "initial:  T_H+ = ", round(T[1][1]; digits = 4),
        "   T_O++ = ", round(T[1][2]; digits = 4),
        "   gap = ", round(100 * gap[1]; digits = 2), " %"
    )
    println()
    println(rpad("step", 8), rpad("T_H+", 10), rpad("T_O++", 10), rpad("gap [%]", 10), "ΔS")

    stride = max(1, nsteps ÷ 5)
    for (i, step) in enumerate(steps)
        (step == 0 || step % stride == 0 || step == nsteps) || continue
        println(
            rpad(step, 8), rpad(round(T[i][1]; digits = 4), 10),
            rpad(round(T[i][2]; digits = 4), 10),
            rpad(round(100 * gap[i]; digits = 2), 10),
            round(entropy[i]; sigdigits = 3)
        )
    end

    println()
    println(
        "temperature gap: ", round(100 * gap[1]; digits = 2), " % → ",
        round(100 * gap[end]; digits = 2), " %"
    )
    println("entropy non-decreasing: ", entropy_ok)
    println("max per-species density drift: ", round(mass_drift; sigdigits = 3))

    @assert gap[end] < gap[1] "Coulomb collisions did not relax the temperature gap"
    @assert entropy_ok "the H-theorem was violated (increase n_sub or reduce dt)"
    @assert mass_drift < 1.0e-10 "the conservative projection did not preserve species mass"

    println()
    println("Interpretation: the operator moves energy between species while the")
    println("projection keeps mass (per species), momentum and total energy fixed.")
    println("See docs/src/electron_and_collisions.md §2 and the mathematical")
    return println("derivation in docs/src/mathematical_formulation.md §7.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
