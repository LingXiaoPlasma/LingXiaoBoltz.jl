using Test
using KernelAbstractions
using LingXiaoBoltz

@testset "Solid-Body Gyration in 3D Velocity Space" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    # Grid: 1 spatial cell (homogeneous in x), 8x8x4 velocity blocks in [-4, 4]³
    Nx = 1
    Nv = (8, 8, 4)
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, 1.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-2.0, 2.0)),
        FT = FT,
        FTF = FT,
        Bx = 0.0,
        qm = 1.0,
        periodic_x = true,
        periodic_v = false # Open/vacuum velocity boundaries
    )

    # Constant uniform magnetic field along z: Bz = 1.0 => Ω_ci = 1.0
    fields.Bz .= 1.0
    fields.By .= 0.0
    fields.Ex .= 0.0
    fields.Ey .= 0.0
    fields.Ez .= 0.0

    # Initial drifting Maxwellian beam: centered at (vx0, vy0, vz0) = (1.5, 0.0, 0.0)
    v0 = (1.5, 0.0, 0.0)
    vth = 0.6
    vth2 = 2 * vth^2

    coords = Array(pool.block_coords)
    ξ = basis.ξ
    for b in 1:mgr.n_active
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            dist2 = (vx - v0[1])^2 + (vy - v0[2])^2 + (vz - v0[3])^2
            pool.f[β, γ, δ, α, b] = exp(-dist2 / vth2)
        end
    end

    f_init = copy(pool.f)
    initial_peak = maximum(pool.f)
    # The continuous Gaussian peak is 1.0; discrete nodal sampling on GLL points gives ~0.93
    @test initial_peak > 0.9

    # Gyroperiod T = 2π / Ω_ci = 2π ≈ 6.2831853
    Ω = 1.0
    T_gyro = 2π / Ω
    # Choose stable time step: dt ≈ 0.01 (about 628 steps per gyroperiod)
    dt = 0.01
    n_steps = round(Int, T_gyro / dt)
    actual_dt = T_gyro / n_steps

    for step in 1:n_steps
        ssp_rk3_vlasov_step!(pool, fields, basis, grid, mgr; dt = actual_dt, use_limiter = true)
    end

    final_peak = maximum(pool.f)
    # 1. DG high-order preservation: Peak amplitude decay should be minimal (> 95% retention over a full turn)
    amplitude_retention = final_peak / initial_peak
    @test amplitude_retention > 0.95

    # 2. Relative L2 error against exact analytic solution (which returns to initial state at t = 2π)
    l2_error = sqrt(sum((pool.f .- f_init) .^ 2) / sum(f_init .^ 2))
    @test l2_error < 0.1 # Less than 10% error on this coarse 8x8 grid after a full 3D rotation
end
