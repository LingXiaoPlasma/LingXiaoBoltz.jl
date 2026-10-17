"""
Geospace Environmental Modeling (GEM) Magnetic Reconnection Benchmark

Sets up the standard 2D3V kinetic-hybrid Harris current sheet with magnetic flux perturbation
(Birn et al., 2001). Solves the coupled Vlasov-Maxwell-Ohm system on GLL spectral elements.
"""

using VlasovDG
using KernelAbstractions
using StaticArrays

function setup_gem_reconnection(;
    backend = CPU(),
    Nx::Int = 16,
    Ny::Int = 8,
    Nv::NTuple{3, Int} = (4, 4, 4),
    Lx::Float64 = 25.6,
    Ly::Float64 = 12.8,
    vmax::Float64 = 3.0,
    B0::Float64 = 1.0,
    Bg::Float64 = 0.0,
    lambda::Float64 = 0.5,
    nc::Float64 = 1.0,
    nb::Float64 = 0.2,
    Ti::Float64 = 0.5 * (5.0 / 6.0),
    Te::Float64 = 0.5 * (1.0 / 6.0),
    psi0::Float64 = 0.1,
    stepper::Symbol = :ssprk3,
    cfl::Float64 = 0.3
)
    FT = Float64
    x_bounds = (-Lx / 2, Lx / 2)
    y_bounds = (-Ly / 2, Ly / 2)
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
        periodic_y = false
    )

    grid, pool, fields, mgr = sim.grid, sim.pool, sim.fields, sim.mgr
    basis = sim.basis
    dx, dy = grid.dx, grid.dy
    ξ = basis.ξ

    # 1. Initialize Magnetic Field (Harris Sheet + Flux Perturbation)
    for iy in 1:Ny, ix in 1:Nx, ay in 1:4, ax in 1:4
        x = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
        y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))

        # Equilibrium field
        Bx0 = B0 * tanh(y / lambda)
        Bz0 = Bg

        # Flux perturbation: psi(x, y) = psi0 * cos(2π x / Lx) * cos(π y / Ly)
        # B_pert = (∂psi/∂y, -∂psi/∂x, 0)
        dBx = -psi0 * (π / Ly) * cos(2π * x / Lx) * sin(π * y / Ly)
        dBy =  psi0 * (2π / Lx) * sin(2π * x / Lx) * cos(π * y / Ly)

        fields.Bx[ax, ay, ix, iy] = Bx0 + dBx
        fields.By[ax, ay, ix, iy] = dBy
        fields.Bz[ax, ay, ix, iy] = Bz0
        fields.psi[ax, ay, ix, iy] = 0.0
    end

    # 2. Initialize Ion Velocity Distribution Function f(x, y, vx, vy, vz)
    coords_h = Array(pool.block_coords)
    f_h = zeros(FT, size(pool.f))
    vth2 = 2.0 * Ti
    norm_const = 1.0 / ( (2π * Ti)^(1.5) )

    for b in 1:mgr.n_active
        ix = coords_h[1, b]
        iy = coords_h[2, b]
        ivx = coords_h[3, b]
        ivy = coords_h[4, b]
        ivz = coords_h[5, b]

        for ay in 1:4, ax in 1:4
            y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))

            # Number density: n(y) = nc * sech^2(y/lambda) + nb
            sech_val = 1.0 / cosh(y / lambda)
            sech2_val = sech_val^2
            n_y = nc * sech2_val + nb

            # Drift velocity carried by ions
            Jz = -(B0 / lambda) * sech2_val
            uz_i = (Ti / (Ti + Te)) * (Jz / n_y)

            for δ in 1:4
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                for γ in 1:4
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    for β in 1:4
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))

                        f_val = n_y * norm_const * exp(-(vx^2 + vy^2 + (vz - uz_i)^2) / vth2)
                        f_h[β, γ, δ, ax, ay, b] = f_val
                    end
                end
            end
        end
    end

    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)

    # 3. Compute Initial Moments & Self-Consistent Ohm Electric Field
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(fields, basis, grid.dx_inv, grid.dy_inv;
                                  Te = Te, eta = 0.0, periodic = false)

    return sim
end

function run_gem_reconnection(; n_steps::Int = 20, vtk_interval::Int = 10, outdir::String = "gem_output")
    backend = CPU()
    mkpath(outdir)
    println("=== Initializing GEM Magnetic Reconnection Benchmark ===")
    sim = setup_gem_reconnection(backend = backend, Nx = 16, Ny = 8, Nv = (4, 4, 4))

    println("Initial step: dt = $(round(sim.dt, digits=5)), CFL = $(round(sim.cfl, digits=2))")
    write_vtk_fields(joinpath(outdir, "gem_fields_00000"), sim)
    # Output initial VDF at the central X-line element
    write_vtk_vdf(joinpath(outdir, "gem_vdf_xline_00000"), sim, 8, 4)

    for step_idx in 1:n_steps
        actual_dt = step!(sim; dt = 0.005, n_sub = 5, Te = 0.5 * (1.0 / 6.0), periodic = false)

        if step_idx % vtk_interval == 0 || step_idx == n_steps
            max_Bz = maximum(abs, sim.fields.Bz)
            x_mid = 8
            y_mid = 4
            Ez_xline = sim.fields.Ez[2, 2, x_mid, y_mid]
            println("Step $(lpad(sim.step, 4)) | t = $(rpad(round(sim.t, digits=4), 6)) | dt = $(round(actual_dt, digits=5)) | max|Bz| (Hall) = $(round(max_Bz, digits=5)) | Ez(X) = $(round(Ez_xline, digits=5))")

            step_str = lpad(step_idx, 5, '0')
            write_vtk_fields(joinpath(outdir, "gem_fields_$step_str"), sim)
            write_vtk_vdf(joinpath(outdir, "gem_vdf_xline_$step_str"), sim, x_mid, y_mid)
        end
    end

    println("=== GEM Reconnection Completed Successfully ===")
    return sim
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_gem_reconnection()
end
