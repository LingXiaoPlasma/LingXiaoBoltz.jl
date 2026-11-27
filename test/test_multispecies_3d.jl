using Test
using KernelAbstractions
using StaticArrays
using LingXiaoBoltz
using LingXiaoBoltz.Collisions, LingXiaoBoltz.MultiSpecies

# ==============================================================================
# Multi-species 3D3V
#
# Checks:
#   1. `compute_multispecies_moments_3d!` reproduces the analytic charge-weighted
#      (Hall) velocity in `fields.u` and the mass-weighted bulk velocity in `u_bulk`;
#   2. the 3D moment reduction matches its 2D twin node by node for a spatially
#      uniform state;
#   3. `step_multispecies_3d!` conserves mass without a limiter and stays finite with
#      an outer boundary set and a Coulomb Strang split;
#   4. a single species makes `u_bulk` identical to the charge-weighted velocity.
# ==============================================================================

const MS_BASIS = gll_basis4(Float64)
const MS_P = 4

const SPEC_A = IonSpecies(:a, 1.0, 1.0, 1.0)
const SPEC_B = IonSpecies(:b, 2.0, 4.0, 2.0)

function fill_maxwell_3d!(pool, grid, n0, u, θ)
    coords = Array(pool.block_coords)
    ξ = MS_BASIS.ξ
    norm_M = n0 / (2π * θ)^1.5
    for b in 1:size(pool.f, ndims(pool.f))
        ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
        for az in 1:MS_P, ay in 1:MS_P, ax in 1:MS_P
            for δ in 1:MS_P, γ in 1:MS_P, β in 1:MS_P
                vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + (ξ[δ] + 1) * 0.5)
                d2 = (vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2
                pool.f[β, γ, δ, ax, ay, az, b] = norm_M * exp(-d2 / (2θ))
            end
        end
    end
    return nothing
end

function fill_maxwell_2d!(pool, grid, n0, u, θ)
    coords = Array(pool.block_coords)
    ξ = MS_BASIS.ξ
    norm_M = n0 / (2π * θ)^1.5
    for b in 1:size(pool.f, ndims(pool.f))
        ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
        for ay in 1:MS_P, ax in 1:MS_P
            for δ in 1:MS_P, γ in 1:MS_P, β in 1:MS_P
                vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + (ξ[β] + 1) * 0.5)
                vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + (ξ[γ] + 1) * 0.5)
                vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + (ξ[δ] + 1) * 0.5)
                d2 = (vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2
                pool.f[β, γ, δ, ax, ay, b] = norm_M * exp(-d2 / (2θ))
            end
        end
    end
    return nothing
end

"""Quadrature-weighted phase-space mass of one species pool."""
function phase_mass(pool, grid)
    w = MS_BASIS.w
    coords = Array(pool.block_coords)
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8 * grid.dx * grid.dy * grid.dz / 8
    s = 0.0
    for b in 1:size(pool.f, ndims(pool.f))
        for az in 1:MS_P, ay in 1:MS_P, ax in 1:MS_P
            for δ in 1:MS_P, γ in 1:MS_P, β in 1:MS_P
                s += w[β] * w[γ] * w[δ] * w[ax] * w[ay] * w[az] * vol *
                    pool.f[β, γ, δ, ax, ay, az, b]
            end
        end
    end
    return s
end

function make_two_species_3d(; Nx = 2, Ny = 2, Nz = 2)
    grid, pool_a, fields, mgr_a = create_dense_grid_3d3v(
        CPU(); Nx = Nx, Ny = Ny, Nz = Nz, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    _, pool_b, _, mgr_b = create_dense_grid_3d3v(
        CPU(); Nx = Nx, Ny = Ny, Nz = Nz, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        qm = SPEC_B.charge / SPEC_B.mass
    )
    fill_maxwell_3d!(pool_a, grid, 1.0, (0.3, 0.0, 0.0), 0.5)
    fill_maxwell_3d!(pool_b, grid, 0.5, (0.0, 0.2, 0.0), 0.8)

    fa = allocate_fields_3d(CPU(), Nx, Ny, Nz)
    fb = allocate_fields_3d(CPU(), Nx, Ny, Nz)
    state = MultiSpeciesState3D(
        [SPEC_A, SPEC_B], [pool_a, pool_b], [mgr_a, mgr_b],
        [fa.n, fb.n], [fa.ux, fb.ux], [fa.uy, fb.uy], [fa.uz, fb.uz]
    )
    return grid, fields, state
end

@testset "Multi-species 3D: charge- and mass-weighted velocities" begin
    grid, fields, state = make_two_species_3d()
    ubulk = (similar(fields.n), similar(fields.n), similar(fields.n))

    compute_multispecies_moments_3d!(fields, state, MS_BASIS, grid; ubulk = ubulk)

    na, nb = state.n_s[1], state.n_s[2]
    Za, Zb = SPEC_A.charge, SPEC_B.charge
    ma, mb = SPEC_A.mass, SPEC_B.mass
    i = CartesianIndex(2, 2, 2, 1, 1, 1)
    ne = Za * na[i] + Zb * nb[i]
    @test fields.n[i] ≈ ne
    # Hall velocity: charge-weighted (current-carrying) ion velocity.
    @test fields.ux[i] ≈ (Za * na[i] * state.ux_s[1][i] + Zb * nb[i] * state.ux_s[2][i]) / ne
    @test fields.uy[i] ≈ (Za * na[i] * state.uy_s[1][i] + Zb * nb[i] * state.uy_s[2][i]) / ne
    # Bulk velocity: mass-weighted, the one that enters -u x B.
    mtot = ma * na[i] + mb * nb[i]
    @test ubulk[1][i] ≈ (ma * na[i] * state.ux_s[1][i] + mb * nb[i] * state.ux_s[2][i]) / mtot
    @test ubulk[2][i] ≈ (ma * na[i] * state.uy_s[1][i] + mb * nb[i] * state.uy_s[2][i]) / mtot
    # The two velocities differ for a multi-species mixture.
    @test abs(ubulk[1][i] - fields.ux[i]) > 1.0e-3

    # A single species collapses both definitions onto the same value.
    grid1, pool1, fields1, mgr1 = create_dense_grid_3d3v(
        CPU(); Nx = 1, Ny = 1, Nz = 1, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    fill_maxwell_3d!(pool1, grid1, 1.2, (0.25, -0.1, 0.05), 0.6)
    f1 = allocate_fields_3d(CPU(), 1, 1, 1)
    state1 = MultiSpeciesState3D(
        [SPEC_A], [pool1], [mgr1], [f1.n], [f1.ux], [f1.uy], [f1.uz]
    )
    ubulk1 = (similar(fields1.n), similar(fields1.n), similar(fields1.n))
    compute_multispecies_moments_3d!(fields1, state1, MS_BASIS, grid1; ubulk = ubulk1)
    @test ubulk1[1] ≈ fields1.ux
    @test ubulk1[2] ≈ fields1.uy
    @test ubulk1[3] ≈ fields1.uz
end

@testset "Multi-species 3D: parity with the 2D twin" begin
    grid3, fields3, state3 = make_two_species_3d()
    compute_multispecies_moments_3d!(fields3, state3, MS_BASIS, grid3)

    grid2, pool_a2, fields2, _ = create_dense_grid_2d3v(
        CPU(); Nx = 2, Ny = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0))
    )
    _, pool_b2, _, _ = create_dense_grid_2d3v(
        CPU(); Nx = 2, Ny = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        qm = SPEC_B.charge / SPEC_B.mass
    )
    fill_maxwell_2d!(pool_a2, grid2, 1.0, (0.3, 0.0, 0.0), 0.5)
    fill_maxwell_2d!(pool_b2, grid2, 0.5, (0.0, 0.2, 0.0), 0.8)
    fa2 = allocate_fields_2d(CPU(), 2, 2)
    fb2 = allocate_fields_2d(CPU(), 2, 2)
    state2 = MultiSpeciesState2D(
        [SPEC_A, SPEC_B], [pool_a2, pool_b2],
        [fa2.n, fb2.n], [fa2.ux, fb2.ux], [fa2.uy, fb2.uy], [fa2.uz, fb2.uz]
    )
    compute_multispecies_moments_2d!(fields2, state2, MS_BASIS, grid2)

    # 2D fields are nodal in (x, y) only, so the 3D values are independent of the z node.
    @test all(δ -> @views(isapprox(fields3.n[:, :, δ, 1:2, 1:2, 1], fields2.n[:, :, 1:2, 1:2]; rtol = 1.0e-12)), 1:MS_P)
    @test all(δ -> @views(isapprox(fields3.ux[:, :, δ, 1:2, 1:2, 1], fields2.ux[:, :, 1:2, 1:2]; rtol = 1.0e-10)), 1:MS_P)
    @test all(δ -> @views(isapprox(fields3.uy[:, :, δ, 1:2, 1:2, 1], fields2.uy[:, :, 1:2, 1:2]; rtol = 1.0e-10)), 1:MS_P)
end

@testset "Multi-species 3D: stepping and conservation" begin
    grid, fields, state = make_two_species_3d(Nx = 2, Ny = 2, Nz = 2)

    mass0 = [phase_mass(p, grid) for p in state.pools]
    for _ in 1:2
        step_multispecies_3d!(
            state, fields, MS_BASIS, grid, 1.0e-3;
            N_sub_fields = 2, T_e = 0.5, use_limiter = false
        )
    end
    mass1 = [phase_mass(p, grid) for p in state.pools]
    # Periodic wrap + a conservative DG flux: mass is conserved to round-off.
    @test isapprox(mass1[1], mass0[1]; rtol = 1.0e-10)
    @test isapprox(mass1[2], mass0[2]; rtol = 1.0e-10)
    @test all(isfinite, fields.n)
    @test all(isfinite, state.pools[1].f)

    # Coulomb Strang split: both halves run and mass is preserved to the DG tolerance.
    # The explicit collision stage is stiff, so Δt stays well inside the stability limit
    # (Δt ν ≲ 1e-3 for these densities).
    op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 0.05)
    mass2 = [phase_mass(p, grid) for p in state.pools]
    strang_coulomb_step_3d!(
        state, fields, MS_BASIS, grid, 1.0e-5;
        op = op, N_sub_fields = 2
    )
    mass3 = [phase_mass(p, grid) for p in state.pools]
    @test all(isfinite, state.pools[1].f)
    @test isapprox(mass3[1], mass2[1]; rtol = 1.0e-10)
    @test isapprox(mass3[2], mass2[2]; rtol = 1.0e-10)

    # With an outer boundary set and an obstacle the step stays well defined.
    obs = SphericalObstacle(center = (0.5, 0.5, 0.5), radius = 0.2, particle_bc = :absorbing)
    bcs = DomainBoundaries3D(
        x_min = InflowBoundary(n0 = 1.0, u0 = (0.5, 0.0, 0.0), T0 = 0.4),
        x_max = OutflowBoundary(),
        y_min = OutflowBoundary(),
        y_max = OutflowBoundary(),
        z_min = OutflowBoundary(),
        z_max = OutflowBoundary()
    )
    step_multispecies_3d!(
        state, fields, MS_BASIS, grid, 1.0e-3;
        N_sub_fields = 2, bcs = bcs, obstacle = obs
    )
    @test all(isfinite, state.pools[2].f)
    @test all(isfinite, fields.uy)
end

@testset "Degree-parametric multi-species (P = 2, 3, 5)" begin
    function _fill_maxwell_deg_kernel!(f, coords, ξ, vmin, dv, norm_M, u, θ, ::Val{P}, ::Val{ND}) where {P, ND}
        vrow = ND + 1
        sp_ranges = ntuple(_ -> 1:P, Val(ND))
        nb = size(f, ndims(f))
        @inbounds for b in 1:nb
            ivx, ivy, ivz = coords[vrow, b], coords[vrow + 1, b], coords[vrow + 2, b]
            for sp_idx in CartesianIndices(sp_ranges)
                for δ in 1:P, γ in 1:P, β in 1:P
                    vx = vmin[1] + dv[1] * (ivx - 1 + (ξ[β] + 1) * 0.5)
                    vy = vmin[2] + dv[2] * (ivy - 1 + (ξ[γ] + 1) * 0.5)
                    vz = vmin[3] + dv[3] * (ivz - 1 + (ξ[δ] + 1) * 0.5)
                    d2 = (vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2
                    f[β, γ, δ, Tuple(sp_idx)..., b] = norm_M * exp(-d2 / (2θ))
                end
            end
        end
        return nothing
    end

    function fill_maxwell_deg!(pool, grid, basis, P, ND, n0, u, θ)
        coords = Array(pool.block_coords)
        norm_M = n0 / (2π * θ)^1.5
        return _fill_maxwell_deg_kernel!(
            pool.f, coords, basis.ξ, grid.vmin, grid.dv, norm_M, u, θ, Val(P), Val(ND)
        )
    end

    for P in (2, 3, 5)
        basis = gll_basis(Val(P), Float64)
        species = [SPEC_A, SPEC_B]
        op = CoulombCollisionOperator(lnΛ = 10.0, nu_scale = 0.05)

        # 1D3V
        g1, pa1, f1, ma1 = create_dense_grid_1d3v(
            CPU(); Nx = 2, Nv = (4, 4, 4), P = P, FT = Float64, FTF = Float64,
            x_bounds = (0.0, 1.0), v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0))
        )
        _, pb1, _, mb1 = create_dense_grid_1d3v(
            CPU(); Nx = 2, Nv = (4, 4, 4), P = P, FT = Float64, FTF = Float64,
            x_bounds = (0.0, 1.0), v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)),
            qm = SPEC_B.qm
        )
        fill_maxwell_deg!(pa1, g1, basis, P, 1, 1.0, (0.2, 0.0, 0.0), 0.35)
        fill_maxwell_deg!(pb1, g1, basis, P, 1, 0.5, (0.0, 0.2, 0.0), 0.4)
        fa1 = allocate_fields_1d(CPU(), 2; P = P)
        fb1 = allocate_fields_1d(CPU(), 2; P = P)
        st1 = MultiSpeciesState1D(species, [pa1, pb1], [ma1, mb1], [fa1.n, fb1.n], [fa1.ux, fb1.ux], [fa1.uy, fb1.uy], [fa1.uz, fb1.uz])
        ws1 = create_multispecies_workspace(f1)
        m1_0 = [compute_total_mass(p, basis, g1, m) for (p, m) in zip(st1.pools, st1.mgrs)]
        step_multispecies_1d!(st1, f1, basis, g1, 1.0e-3; N_sub_fields = 2, ws = ws1, use_limiter = false)
        m1_1 = [compute_total_mass(p, basis, g1, m) for (p, m) in zip(st1.pools, st1.mgrs)]
        @test isapprox(m1_1[1], m1_0[1]; rtol = 1.0e-10)
        @test isapprox(m1_1[2], m1_0[2]; rtol = 1.0e-10)
        @test all(isfinite, f1.n)
        strang_coulomb_step_1d!(st1, f1, basis, g1, 1.0e-5; op = op, N_sub_fields = 2)
        @test all(isfinite, st1.pools[1].f)

        # 2D3V (6-arg legacy constructor)
        g2, pa2, f2, ma2 = create_dense_grid_2d3v(
            CPU(); Nx = 2, Ny = 2, Nv = (2, 2, 2), P = P, FT = Float64, FTF = Float64,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))
        )
        _, pb2, _, _ = create_dense_grid_2d3v(
            CPU(); Nx = 2, Ny = 2, Nv = (2, 2, 2), P = P, FT = Float64, FTF = Float64,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
            qm = SPEC_B.qm
        )
        fill_maxwell_deg!(pa2, g2, basis, P, 2, 1.0, (0.2, 0.0, 0.0), 0.35)
        fill_maxwell_deg!(pb2, g2, basis, P, 2, 0.5, (0.0, 0.2, 0.0), 0.4)
        fa2 = allocate_fields_2d(CPU(), 2, 2; P = P)
        fb2 = allocate_fields_2d(CPU(), 2, 2; P = P)
        st2 = MultiSpeciesState2D(species, [pa2, pb2], [fa2.n, fb2.n], [fa2.ux, fb2.ux], [fa2.uy, fb2.uy], [fa2.uz, fb2.uz])
        ws2 = create_multispecies_workspace(f2)
        m2_0 = [compute_total_mass(p, basis, g2, size(p.f, 6)) for p in st2.pools]
        step_multispecies_2d!(st2, f2, basis, g2, 1.0e-3; N_sub_fields = 2, ws = ws2, use_limiter = false)
        m2_1 = [compute_total_mass(p, basis, g2, size(p.f, 6)) for p in st2.pools]
        @test isapprox(m2_1[1], m2_0[1]; rtol = 1.0e-10)
        @test isapprox(m2_1[2], m2_0[2]; rtol = 1.0e-10)
        @test all(isfinite, f2.n)

        # 3D3V (P == 3 is covered via Simulation/step! below; P == 4 in stepping & conservation above;
        # P == 2 is covered in 1D/2D above)
        if P == 5
            g3, pa3, f3, ma3 = create_dense_grid_3d3v(
                CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), P = P, FT = Float64, FTF = Float64,
                x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
                v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))
            )
            _, pb3, _, mb3 = create_dense_grid_3d3v(
                CPU(); Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2), P = P, FT = Float64, FTF = Float64,
                x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
                v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
                qm = SPEC_B.qm
            )
            fill_maxwell_deg!(pa3, g3, basis, P, 3, 1.0, (0.2, 0.0, 0.0), 0.35)
            fill_maxwell_deg!(pb3, g3, basis, P, 3, 0.5, (0.0, 0.2, 0.0), 0.4)
            fa3 = allocate_fields_3d(CPU(), 2, 2, 2; P = P)
            fb3 = allocate_fields_3d(CPU(), 2, 2, 2; P = P)
            st3 = MultiSpeciesState3D(species, [pa3, pb3], [ma3, mb3], [fa3.n, fb3.n], [fa3.ux, fb3.ux], [fa3.uy, fb3.uy], [fa3.uz, fb3.uz])
            ws3 = create_multispecies_workspace(f3)
            m3_0 = [compute_total_mass(p, basis, g3, m) for (p, m) in zip(st3.pools, st3.mgrs)]
            step_multispecies_3d!(st3, f3, basis, g3, 1.0e-3; N_sub_fields = 2, ws = ws3, use_limiter = false)
            m3_1 = [compute_total_mass(p, basis, g3, m) for (p, m) in zip(st3.pools, st3.mgrs)]
            @test isapprox(m3_1[1], m3_0[1]; rtol = 1.0e-10)
            @test isapprox(m3_1[2], m3_0[2]; rtol = 1.0e-10)
            @test all(isfinite, f3.n)
        end
    end
end

@testset "Multi-Species Wired into Simulation / step! (1D3V, 2D3V, 3D3V)" begin
    function _fill_ms_maxwell!(pool, grid, basis, P, dim, n0, u, θ)
        coords = Array(pool.block_coords)
        ξ = basis.ξ
        norm_M = n0 / (2π * θ)^1.5
        nb = size(pool.f, ndims(pool.f))
        if dim == 1
            for b in 1:nb
                ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
                for ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                    pool.f[β, γ, δ, ax, b] = norm_M * exp(-((vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2) / (2θ))
                end
            end
        elseif dim == 2
            for b in 1:nb
                ivx, ivy, ivz = coords[3, b], coords[4, b], coords[5, b]
                for ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                    pool.f[β, γ, δ, ax, ay, b] = norm_M * exp(-((vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2) / (2θ))
                end
            end
        else
            for b in 1:nb
                ivx, ivy, ivz = coords[4, b], coords[5, b], coords[6, b]
                for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                    vx = grid.vmin[1] + grid.dv[1] * (ivx - 1 + 0.5 * (ξ[β] + 1))
                    vy = grid.vmin[2] + grid.dv[2] * (ivy - 1 + 0.5 * (ξ[γ] + 1))
                    vz = grid.vmin[3] + grid.dv[3] * (ivz - 1 + 0.5 * (ξ[δ] + 1))
                    pool.f[β, γ, δ, ax, ay, az, b] = norm_M * exp(-((vx - u[1])^2 + (vy - u[2])^2 + (vz - u[3])^2) / (2θ))
                end
            end
        end
        return nothing
    end

    @testset "Argument Validation" begin
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = 2, species = IonSpecies{Float64}[])
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = 2, species = [Proton(), Alpha()], sparse = true)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = 2, species = [Proton(), Alpha()], stepper = :poisson_rk2)
        @test_throws ArgumentError Simulation(CPU(); dim = 1, Nx = 2, Nv = 2, species = [Proton(), Alpha()], stepper = :vlasov_rk3)
    end

    @testset "Single-Species Parity via Simulation(species = [Proton()])" begin
        for stepper in (:lowstorage_rk2, :ssprk3)
            sim_ref = Simulation(
                CPU(); dim = 1, Nx = 4, Nv = (3, 3, 3),
                x_bounds = (0.0, 2π), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, Bx = 1.0, Te = 0.5, stepper = stepper
            )
            sim_ms = Simulation(
                CPU(); dim = 1, Nx = 4, Nv = (3, 3, 3),
                x_bounds = (0.0, 2π), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
                P = 3, Bx = 1.0, Te = 0.5, stepper = stepper, species = [Proton()]
            )
            @test species_state(sim_ref) === nothing
            @test species_state(sim_ms) isa MultiSpeciesState1D
            ξ = sim_ref.basis.ξ
            for ix in 1:4, ax in 1:3
                x = sim_ref.grid.xmin + (ix - 1 + 0.5 * (ξ[ax] + 1)) * sim_ref.grid.dx
                sim_ref.fields.By[ax, ix] = 0.1 * cos(x)
                sim_ms.fields.By[ax, ix] = 0.1 * cos(x)
            end
            _fill_ms_maxwell!(sim_ref.pool, sim_ref.grid, sim_ref.basis, 3, 1, 1.0, (0.2, -0.1, 0.05), 0.5)
            copyto!(sim_ms.pool.f, sim_ref.pool.f)

            for _ in 1:3
                step!(sim_ref; dt = 0.01, n_sub = 4, apply_limiter = false)
                step!(sim_ms; dt = 0.01, n_sub = 4, apply_limiter = false)
            end
            @test sim_ms.pool.f ≈ sim_ref.pool.f rtol = 1.0e-12
            @test sim_ms.fields.By ≈ sim_ref.fields.By rtol = 1.0e-12
            @test sim_ms.fields.Ey ≈ sim_ref.fields.Ey rtol = 1.0e-12
        end
    end

    @testset "1D3V Multi-Species Temporal Convergence via Simulation / step!" begin
        function run_ms_1d(dt_val)
            sim = Simulation(
                CPU(); dim = 1, Nx = 4, Nv = (3, 3, 3),
                x_bounds = (0.0, 2π), v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
                P = 3, Bx = 1.0, Te = 0.5, stepper = :lowstorage_rk2,
                species = [Proton(), Alpha()]
            )
            ms = species_state(sim)
            ξ = sim.basis.ξ
            for ix in 1:4, ax in 1:3
                x = sim.grid.xmin + (ix - 1 + 0.5 * (ξ[ax] + 1)) * sim.grid.dx
                sim.fields.By[ax, ix] = 0.15 * cos(x)
                sim.fields.Bz[ax, ix] = 0.1 * sin(x)
            end
            _fill_ms_maxwell!(ms.pools[1], sim.grid, sim.basis, 3, 1, 0.8, (0.2, 0.05, 0.0), 0.5)
            _fill_ms_maxwell!(ms.pools[2], sim.grid, sim.basis, 3, 1, 0.1, (-0.1, 0.1, 0.0), 0.6)
            n_steps = round(Int, 0.04 / dt_val)
            for _ in 1:n_steps
                step!(sim; dt = dt_val, n_sub = 4, apply_limiter = false)
            end
            return copy(ms.pools[1].f), copy(ms.pools[2].f), copy(sim.fields.By)
        end

        f1_ref, f2_ref, By_ref = run_ms_1d(0.0025)
        f1_c, f2_c, By_c = run_ms_1d(0.02)
        f1_f, f2_f, By_f = run_ms_1d(0.01)

        order_f1 = log2(maximum(abs.(f1_c .- f1_ref)) / maximum(abs.(f1_f .- f1_ref)))
        order_f2 = log2(maximum(abs.(f2_c .- f2_ref)) / maximum(abs.(f2_f .- f2_ref)))
        order_By = log2(maximum(abs.(By_c .- By_ref)) / maximum(abs.(By_f .- By_ref)))
        @test order_f1 >= 1.8
        @test order_f2 >= 1.8
        @test order_By >= 1.8
    end

    @testset "2D3V & 3D3V H+/O+ Velocity Separation & Mass Conservation via Simulation / step!" begin
        # 2D3V
        sim2 = Simulation(
            CPU(); dim = 2, Nx = 2, Ny = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0),
            v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
            periodic_v = true,
            P = 3, Te = 0.5, stepper = :lowstorage_rk2,
            species = [Proton(), Oxygen()]
        )
        ms2 = species_state(sim2)
        fill!(sim2.fields.Bz, 1.0)
        _fill_ms_maxwell!(ms2.pools[1], sim2.grid, sim2.basis, 3, 2, 0.9, (0.5, 0.0, 0.0), 0.35)
        _fill_ms_maxwell!(ms2.pools[2], sim2.grid, sim2.basis, 3, 2, 0.1, (0.0, 0.0, 0.0), 0.35)
        m2_0 = [compute_total_mass(p, sim2.basis, sim2.grid, size(p.f, 6)) for p in ms2.pools]
        dt2 = step!(sim2; dt = 0.005, n_sub = 2, apply_limiter = false)
        @test dt2 == 0.005
        m2_1 = [compute_total_mass(p, sim2.basis, sim2.grid, size(p.f, 6)) for p in ms2.pools]
        @test isapprox(m2_1[1], m2_0[1]; rtol = 1.0e-12)
        @test isapprox(m2_1[2], m2_0[2]; rtol = 1.0e-12)
        # Charge-weighted (Hall) vs mass-weighted (bulk) velocity separation for H+/O+
        ms2_ws = sim2.metadata["multispecies_ws"]
        @test abs(sum(sim2.fields.ux) / length(sim2.fields.ux)) >
            2.0 * abs(sum(ms2_ws.ubulk[1]) / length(ms2_ws.ubulk[1]))

        # 3D3V
        sim3 = Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
            v_bounds = ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)),
            periodic_v = true,
            P = 3, Te = 0.5, stepper = :lowstorage_rk2,
            species = [Proton(), Oxygen()]
        )
        ms3 = species_state(sim3)
        fill!(sim3.fields.Bz, 1.0)
        _fill_ms_maxwell!(ms3.pools[1], sim3.grid, sim3.basis, 3, 3, 0.9, (0.5, 0.0, 0.0), 0.35)
        _fill_ms_maxwell!(ms3.pools[2], sim3.grid, sim3.basis, 3, 3, 0.1, (0.0, 0.0, 0.0), 0.35)
        m3_0 = [compute_total_mass(p, sim3.basis, sim3.grid, m) for (p, m) in zip(ms3.pools, ms3.mgrs)]
        step!(sim3; dt = 0.005, n_sub = 2, apply_limiter = false)
        m3_1 = [compute_total_mass(p, sim3.basis, sim3.grid, m) for (p, m) in zip(ms3.pools, ms3.mgrs)]
        @test isapprox(m3_1[1], m3_0[1]; rtol = 1.0e-12)
        @test isapprox(m3_1[2], m3_0[2]; rtol = 1.0e-12)
        ms3_ws = sim3.metadata["multispecies_ws"]
        @test abs(sum(sim3.fields.ux) / length(sim3.fields.ux)) >
            2.0 * abs(sum(ms3_ws.ubulk[1]) / length(ms3_ws.ubulk[1]))
    end
end
