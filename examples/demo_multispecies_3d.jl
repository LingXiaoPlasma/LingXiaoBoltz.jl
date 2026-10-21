# VlasovDG.jl Demonstration: 3D3V multi-species with two ion velocities
#
# Physics: an H+/O+ mixture with equal densities but different drift velocities
# (H+ moving, O+ at rest). With more than one species the single symbol u_i hides
# two different velocities:
#
#   charge-weighted  u_c = Σ Z_s n_s u_s / Σ Z_s n_s   -> Hall term, stored in fields.u*
#   mass-weighted    u_m = Σ m_s n_s u_s / Σ m_s n_s   -> motional term -u x B, in u_bulk
#
# For H+/O+ with equal densities and H+ drifting at 1.0, u_c = 0.5 and
# u_m = 1/17 ≈ 0.059: the two differ by a factor ≈ 8.5. Using one where the other
# belongs is a real physics error, so this example prints both and asserts the gap.
#
# Observable list:
# - n, u_c (charge-weighted) and u_m (mass-weighted) at one node;
# - the ratio |u_c| / |u_m|, asserted ≥ 2;
# - quadrature-weighted mass per species before/after a few 3D3V steps.
#
# Run:   julia --project examples/demo_multispecies_3d.jl
# Smoke: VLASOVDG_EXAMPLE_STEPS=2 julia --project examples/demo_multispecies_3d.jl

using VlasovDG
using KernelAbstractions

include(joinpath(@__DIR__, "example_utils.jl"))

const MS_BASIS = gll_basis(Val(4), Float64)
const MS_FT = Float64

"""
    fill_maxwellian_3d!(pool, grid, basis, n0, u, θ)

Fill a dense 3D3V pool with a drifting Maxwellian. Every node loop runs to
`length(basis.ξ)`; the block index rows are 4/5/6 for the three velocity directions.
"""
function fill_maxwellian_3d!(pool, grid, basis, n0, u, θ)
    coords = Array(pool.block_coords)
    ξ = basis.ξ
    P = length(ξ)
    nact = size(pool.f, ndims(pool.f))
    norm = MS_FT(n0) / (2π * MS_FT(θ))^1.5
    for b in 1:nact
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for az in 1:P, ay in 1:P, ax in 1:P
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + (ξ[β] + 1) * MS_FT(0.5))
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + (ξ[γ] + 1) * MS_FT(0.5))
                vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + (ξ[δ] + 1) * MS_FT(0.5))
                d2 = (vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2
                pool.f[β, γ, δ, ax, ay, az, b] = norm * exp(-d2 / (2 * MS_FT(θ)))
            end
        end
    end
    return nothing
end

"""
    phase_mass(pool, basis, grid)

Quadrature-weighted mass of one species pool, `∫ f dx dv`.
"""
function phase_mass(pool, basis, grid)
    w = basis.w
    ξ = basis.ξ
    P = length(ξ)
    coords = Array(pool.block_coords)
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8 * grid.dx * grid.dy * grid.dz / 8
    s = 0.0
    for b in 1:size(pool.f, ndims(pool.f))
        for az in 1:P, ay in 1:P, ax in 1:P
            for δ in 1:P, γ in 1:P, β in 1:P
                wt = w[β] * w[γ] * w[δ] * w[ax] * w[ay] * w[az] * vol
                s += wt * pool.f[β, γ, δ, ax, ay, az, b]
            end
        end
    end
    return s
end

"""
    build_mixture(; Nx=2, Ny=2, Nz=2, P_nodes=2)

Return `(grid, fields, state)` for H+ (drifting at `u_H`) and O+ (at rest), both with
density 1 and θ = 0.5.
"""
function build_mixture(; Nx = 2, Ny = 2, Nz = 2, P_nodes = 2)
    opts = (; Nx, Ny, Nz, Nv = (P_nodes, P_nodes, P_nodes),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
            FT = MS_FT, FTF = MS_FT)

    grid, pool_h, fields, mgr_h = create_dense_grid_3d3v(CPU(); opts...)
    _, pool_o, _, mgr_o = create_dense_grid_3d3v(CPU(); opts...,
        qm = Oxygen(MS_FT).charge / Oxygen(MS_FT).mass)

    fill_maxwellian_3d!(pool_h, grid, MS_BASIS, 1.0, (1.0, 0.0, 0.0), 0.5)
    fill_maxwellian_3d!(pool_o, grid, MS_BASIS, 1.0, (0.0, 0.0, 0.0), 0.5)

    fh = allocate_fields_3d(CPU(), Nx, Ny, Nz)
    fo = allocate_fields_3d(CPU(), Nx, Ny, Nz)
    state = MultiSpeciesState3D(
        [Proton(MS_FT), Oxygen(MS_FT)], [pool_h, pool_o], [mgr_h, mgr_o],
        [fh.n, fo.n], [fh.ux, fo.ux], [fh.uy, fo.uy], [fh.uz, fo.uz]
    )
    return grid, fields, state
end

function main()
    print_header("3D3V multi-species: charge-weighted vs mass-weighted bulk velocity")

    grid, fields, state = build_mixture()
    ubulk = (similar(fields.n), similar(fields.n), similar(fields.n))

    compute_multispecies_moments_3d!(fields, state, MS_BASIS, grid; ubulk = ubulk)

    i = CartesianIndex(2, 2, 2, 1, 1, 1)
    u_charge = fields.ux[i]
    u_mass = ubulk[1][i]
    ratio = abs(u_charge) / abs(u_mass)

    println()
    println("density n          = ", round(fields.n[i]; digits = 6))
    println("u_charge (Hall)    = ", round(u_charge; digits = 6), "   ← fields.ux")
    println("u_mass (motional)  = ", round(u_mass; digits = 6), "   ← u_bulk[1]")
    println("ratio |u_c|/|u_m|  = ", round(ratio; digits = 3))
    println()
    println("With equal densities and masses m_H = 1, m_O = 16 this ratio is")
    println("(m_O + m_H) / (2 m_H) = 8.5 for a single drifting species.")

    @assert ratio > 2.0 "the two velocities are not distinguishable; check the mixture"

    # A few coupled steps: mass must be conserved by the conservative DG form.
    nsteps = example_steps(2)
    dt = 1.0e-4
    mass_before = [phase_mass(pool, MS_BASIS, grid) for pool in state.pools]
    for _ in 1:nsteps
        step_multispecies_3d!(
            state, fields, MS_BASIS, grid, dt;
            bcs = DomainBoundaries3D(), use_limiter = false
        )
    end
    mass_after = [phase_mass(pool, MS_BASIS, grid) for pool in state.pools]
    drift = maximum(abs.(mass_after .- mass_before) ./ mass_before)

    println()
    println(nsteps, " coupled 3D3V steps at dt = ", dt)
    println("mass per species: ", mass_before, " → ", mass_after)
    println("max relative mass drift = ", round(drift; sigdigits = 3))

    @assert drift < 1.0e-8 "mass is not conserved across the multi-species 3D step"
    @assert all(isfinite, fields.n) "non-finite fields after the 3D multi-species step"

    println()
    println("See docs/src/multispecies.md and docs/src/mathematical_formulation.md §3.0.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
