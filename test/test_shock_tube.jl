using Test
using KernelAbstractions
using LingXiaoDG

@testset "1D3V Hybrid Shock Tube Simulation" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    # 1D domain: L = 4.0 with Nx = 4 cells
    Nx = 4
    L = 4.0
    theta_Bn = π / 3 # 60 degrees
    B0 = 1.0
    Bx = B0 * cos(theta_Bn)
    Bz0 = B0 * sin(theta_Bn)

    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = (6, 6, 4),
        x_bounds = (0.0, L),
        v_bounds = ((-2.0, 4.0), (-3.0, 3.0), (-2.0, 2.0)),
        FT = FT,
        FTF = FT,
        Bx = Bx,
        qm = 1.0,
        periodic_x = false,
        periodic_v = false
    )

    # Initial upstream supersonic flow: u_x = 2.0, n = 1.0, Bz = Bz0
    u_flow = 2.0
    vth = 0.5
    vth2 = 2 * vth^2
    norm_const = 1.0 / ((2π * vth^2)^1.5)

    fields.By .= 0.0
    fields.Bz .= Bz0

    coords = Array(pool.block_coords)
    ξ = basis.ξ
    for b in 1:mgr.n_active
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            dist2 = (vx - u_flow)^2 + vy^2 + vz^2
            pool.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = 0.1, eta = 0.01, periodic = false)

    # Boundary condition: Inflow from left, wall at right
    bc = BoundaryCondition1D(
        left = :inflow,
        right = :reflecting,
        n_sw = 1.0,
        u_sw = (u_flow, 0.0, 0.0),
        vth_sw = vth,
        B_sw = (0.0, Bz0),
        FT = FT
    )

    # Time integration
    dt = 0.02
    n_steps = 50 # Evolve for t = 1.0
    for step in 1:n_steps
        apply_boundary_conditions!(fields, pool, basis, grid, bc)
        ssp_rk3_hybrid_step!(
            pool, fields, basis, grid, mgr;
            dt = dt,
            n_sub = 4,
            Te = 0.1,
            eta = 0.01,
            use_limiter = true,
            periodic = false
        )
    end

    # 1. Positivity guarantee: Zhang-Shu limiter ensures f >= 0 everywhere
    @test minimum(pool.f) >= 0.0

    # 2. Compression: Stream pileup near right wall causes density and magnetic field enhancement
    max_n = maximum(fields.n)
    max_Bz = maximum(abs, fields.Bz)
    @test max_n > 1.2 # Density compression
    @test max_Bz > Bz0 # Magnetic field compression

    # 3. Diagnostic VDF slice extraction: Extract 2D distribution f(vx, vy) at cell 1 (upstream)
    vdf = extract_vdf_slice_vx_vy(pool, basis, grid, 1; nvx = 6, nvy = 6)
    @test size(vdf.slice) == (24, 24)
    @test maximum(vdf.slice) > 0.0

    # 4. Phase-space (x, vx) slice extraction and global invariants
    vdf_x_vx = extract_vdf_slice_x_vx(pool, basis, grid)
    @test size(vdf_x_vx.slice) == (4 * Nx, 24)
    @test maximum(vdf_x_vx.slice) > 0.0

    mass = compute_total_mass(fields, basis, grid)
    @test mass > 0.0

    energy = compute_total_energy(fields, pool, basis, grid, mgr)
    @test energy.E_tot > 0.0
    @test energy.E_mag > 0.0
    @test energy.E_kin > 0.0
end
