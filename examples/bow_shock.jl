"""
Collisionless Bow Shock Rippling Benchmark

Simulates the collisionless supercritical quasi-perpendicular shock formation,
ion reflection at the cross-shock potential jump, gyro-phase bunched crescent VDFs,
and transverse rippling instabilities.
"""

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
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
        shock_profile::Bool = false,
        stepper::Symbol = :ssprk3,
        cfl::Float64 = 0.3
    )
    FT = Float64
    x_bounds = (0.0, Lx)
    y_bounds = (0.0, Ly)
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))

    sim = Simulation(
        backend;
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
        periodic_x = !shock_profile,
        periodic_y = true
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; dx, dy) = grid
    (; ξ) = basis

    if shock_profile
        # Rankine-Hugoniot 2D Shock Profile with Transverse Rippling
        n1 = n0
        r = 2.6 # Compression ratio
        n2 = r * n1
        Bx0 = B0 * cos(theta_Bn)
        By1 = B0 * sin(theta_Bn)
        By2 = r * By1

        u1 = 1.8 # Inflow velocity
        u2 = u1 / r
        T1 = Ti
        T2 = 1.8

        x0 = 8.0
        A_ripple = 0.8
        delta_s = 0.6 # Ramp thickness

        # 1. Initialize Magnetic Field
        for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
            x = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
            y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))

            xs = x0 + A_ripple * cos(2π * y / Ly)
            S = 0.5 * (1.0 + tanh((x - xs) / delta_s))
            overshoot = 0.35 * exp(-((x - xs) / (1.2 * delta_s))^2)

            fields.Bx[ax, ay, ix, iy] = Bx0
            fields.By[ax, ay, ix, iy] = By1 + (By2 - By1) * S + overshoot
            fields.Bz[ax, ay, ix, iy] = 0.0
            fields.psi[ax, ay, ix, iy] = 0.0
        end

        # 2. Initialize Kinetic Distribution Function f(x, y, vx, vy, vz)
        coords_h = Array(pool.block_coords)
        f_h = zeros(FT, size(pool.f))
        norm1 = 1.0 / ((2π * T1)^1.5)

        for b in 1:mgr.n_active
            ix = coords_h[1, b]
            iy = coords_h[2, b]
            ivx = coords_h[3, b]
            ivy = coords_h[4, b]
            ivz = coords_h[5, b]

            for ay in 1:4, ax in 1:4
                x = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
                y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))

                xs = x0 + A_ripple * cos(2π * y / Ly)
                S = 0.5 * (1.0 + tanh((x - xs) / delta_s))
                n_os = 0.3 * exp(-((x - xs) / (1.2 * delta_s))^2)
                n_local = n1 + (n2 - n1) * S + n_os
                ux_local = u1 + (u2 - u1) * S

                foot_dist = (x - xs) / delta_s
                ref_frac = (-2.0 <= foot_dist <= 0.5) ? 0.22 * exp(-((foot_dist + 0.5) / 1.0)^2) : 0.0

                for δ in 1:4
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                    for γ in 1:4
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                        for β in 1:4
                            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))

                            T_local = T1 + (T2 - T1) * S
                            vth_sq = 2.0 * T_local
                            norm_local = 1.0 / ((2π * T_local)^1.5)
                            f_core = (1.0 - ref_frac) * n_local * norm_local * exp(-((vx - ux_local)^2 + vy^2 + vz^2) / vth_sq)

                            f_ref = 0.0
                            if ref_frac > 0.0
                                u_ref_x = -0.65 * u1
                                u_ref_y = 0.75 * u1
                                f_ref = ref_frac * n_local * norm1 * exp(-((vx - u_ref_x)^2 + (vy - u_ref_y)^2 + vz^2) / (2.0 * T1))
                            end

                            f_h[β, γ, δ, ax, ay, b] = f_core + f_ref
                        end
                    end
                end
            end
        end

        copyto!(pool.f, f_h)
        copyto!(pool.f0, f_h)

        compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = 0.005, periodic = false
        )
    else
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
                n_xy = n0 * (1.0 + ripple_amp * cos(2π * y / Ly))

                for δ in 1:4
                    vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                    for γ in 1:4
                        vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                        for β in 1:4
                            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))

                            f_val = n_xy * norm_const * exp(-((vx - ux0)^2 + vy^2 + vz^2) / vth2)
                            f_h[β, γ, δ, ax, ay, b] = f_val
                        end
                    end
                end
            end
        end

        copyto!(pool.f, f_h)
        copyto!(pool.f0, f_h)

        compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
        compute_ohm_electric_field_2d!(
            fields, basis, grid.dx_inv, grid.dy_inv;
            Te = Te, eta = 0.0, periodic = true
        )
    end

    return sim
end

function run_bow_shock(; n_steps::Int = example_steps(20), vtk_interval::Int = 10, outdir::String = "shock_output")
    backend = CPU()
    mkpath(outdir)
    println("=== Initializing 2D Collisionless Bow Shock Rippling Benchmark ===")
    sim = setup_bow_shock(backend = backend, Nx = 16, Ny = 8, Nv = (4, 4, 4), shock_profile = true)
    (; fields, pool, basis, grid, mgr) = sim

    coords = Array(pool.block_coords)
    inflow_blocks = findall(coords[1, :] .== 1)
    outflow_blocks = findall(coords[1, :] .== 16)
    f_inflow = copy(pool.f[:, :, :, :, :, inflow_blocks])
    f_outflow = copy(pool.f[:, :, :, :, :, outflow_blocks])

    println("Initial step: dt = $(round(sim.dt, digits = 5)), CFL = $(round(sim.cfl, digits = 2))")
    write_vtk_fields(joinpath(outdir, "shock_fields_00000"), sim)
    write_vtk_vdf(joinpath(outdir, "shock_vdf_00000"), sim, 8, 4)

    for step_idx in 1:n_steps
        actual_dt = step!(sim; dt = 0.005, n_sub = 5, Te = 0.5, periodic = false)
        # Enforce upstream inflow and downstream outflow boundaries
        pool.f[:, :, :, :, :, inflow_blocks] .= f_inflow
        pool.f[:, :, :, :, :, outflow_blocks] .= f_outflow
        compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)

        if step_idx % vtk_interval == 0 || step_idx == n_steps
            max_n = maximum(fields.n)
            min_n = minimum(fields.n)
            max_B = maximum(fields.By)
            println("Step $(lpad(sim.step, 4)) | t = $(rpad(round(sim.t, digits = 4), 6)) | dt = $(round(actual_dt, digits = 5)) | n_max/n_min = $(round(max_n, digits = 3))/$(round(min_n, digits = 3)) | By_max = $(round(max_B, digits = 4))")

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
