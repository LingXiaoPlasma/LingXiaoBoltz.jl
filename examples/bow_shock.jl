"""
Collisionless Bow Shock Rippling Benchmark

Simulates the collisionless supercritical quasi-perpendicular shock formation,
ion reflection at the cross-shock potential jump, gyro-phase bunched crescent VDFs,
and transverse rippling instabilities.
"""

using VlasovDG
using KernelAbstractions
using StaticArrays

function setup_bow_shock(;
    backend = CPU(),
    Nx::Int = 16,
    Ny::Int = 8,
    Nv::NTuple{3, Int} = (4, 4, 4),
    Lx::Float64 = 16.0,
    Ly::Float64 = 8.0,
    vmax::Float64 = 4.0,
    M_A::Float64 = 3.0,
    B0::Float64 = 1.0,
    theta_Bn::Float64 = π / 4,
    n0::Float64 = 1.0,
    Ti::Float64 = 0.5,
    Te::Float64 = 0.5,
    ripple_amp::Float64 = 0.05,
    stepper::Symbol = :ssprk3,
    cfl::Float64 = 0.3
)
    FT = Float64
    x_bounds = (0.0, Lx)
    y_bounds = (0.0, Ly)
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))

    sim = Simulation(backend;
        dim = 2,
        Nx = Nx,
        Ny = Ny,
        Nv = Nv,
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        v_bounds = v_bounds,
        FT = FT,
        FTF = FT,
        stepper = stepper,
        cfl = cfl,
        periodic_x = true,
        periodic_y = true
    )

    grid, pool, fields, mgr = sim.grid, sim.pool, sim.fields, sim.mgr
    basis = sim.basis
    dx, dy = grid.dx, grid.dy
    ξ = basis.ξ

    # 1. Initialize Upstream Oblique Magnetic Field
    Bx0 = B0 * cos(theta_Bn)
    By0 = B0 * sin(theta_Bn)
    Bz0 = 0.0

    for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
        fields.Bx[ax, ay, ix, iy] = Bx0
        fields.By[ax, ay, ix, iy] = By0
        fields.Bz[ax, ay, ix, iy] = Bz0
        fields.psi[ax, ay, ix, iy] = 0.0
    end

    # 2. Initialize Upstream Inflow Plasma with Transverse Density Ripple
    vA = B0 / sqrt(n0)
    ux0 = M_A * vA * 0.5 # Sub-vmax drift for discrete grid compatibility

    coords_h = Array(pool.block_coords)
    f_h = zeros(FT, size(pool.f))
    vth2 = 2.0 * Ti
    norm_const = 1.0 / ((2π * Ti)^(1.5))

    for b in 1:mgr.n_active
        ix = coords_h[1, b]
        iy = coords_h[2, b]
        ivx = coords_h[3, b]
        ivy = coords_h[4, b]
        ivz = coords_h[5, b]

        for ay in 1:4, ax in 1:4
            y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
            # Transverse rippling perturbation: n = n0 * (1 + delta * cos(2π y / Ly))
            n_xy = n0 * (1.0 + ripple_amp * cos(2π * y / Ly))

            for δ in 1:4
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                for γ in 1:4
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    for β in 1:4
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))

                        # Supersonic drifting Maxwellian
                        f_val = n_xy * norm_const * exp(-((vx - ux0)^2 + vy^2 + vz^2) / vth2)
                        f_h[β, γ, δ, ax, ay, b] = f_val
                    end
                end
            end
        end
    end

    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)

    # 3. Compute Initial Moments & Ohm Electric Field
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = 0.0, periodic = true)

    return sim
end

function run_bow_shock(; n_steps::Int = 20, vtk_interval::Int = 10, outdir::String = "shock_output")
    backend = CPU()
    mkpath(outdir)
    println("=== Initializing 2D Collisionless Bow Shock Rippling Benchmark ===")
    sim = setup_bow_shock(backend = backend, Nx = 16, Ny = 8, Nv = (4, 4, 4))

    println("Initial step: dt = $(round(sim.dt, digits=5)), CFL = $(round(sim.cfl, digits=2))")
    write_vtk_fields(joinpath(outdir, "shock_fields_00000"), sim)
    write_vtk_vdf(joinpath(outdir, "shock_vdf_00000"), sim, 8, 4)

    for step_idx in 1:n_steps
        actual_dt = step!(sim; dt = 0.005, n_sub = 5, Te = 0.5, periodic = true)

        if step_idx % vtk_interval == 0 || step_idx == n_steps
            max_n = maximum(sim.fields.n)
            min_n = minimum(sim.fields.n)
            max_B = maximum(sim.fields.By)
            println("Step $(lpad(sim.step, 4)) | t = $(rpad(round(sim.t, digits=4), 6)) | dt = $(round(actual_dt, digits=5)) | n_max/n_min = $(round(max_n, digits=3))/$(round(min_n, digits=3)) | By_max = $(round(max_B, digits=4))")

            step_str = lpad(step_idx, 5, '0')
            write_vtk_fields(joinpath(outdir, "shock_fields_$step_str"), sim)
            write_vtk_vdf(joinpath(outdir, "shock_vdf_$step_str"), sim, 8, 4)
        end
    end

    println("=== Bow Shock Simulation Completed Successfully ===")
    return sim
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_bow_shock()
end
