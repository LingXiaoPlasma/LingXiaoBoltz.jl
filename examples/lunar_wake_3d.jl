"""
3D Lunar Wake Benchmark

Simulates supersonic solar wind flow past an unmagnetized immersed body (such as the Moon)
with absorbing particle boundary conditions and dielectric field conditions.
Demonstrates:
- Plasma absorption at the dayside obstacle surface
- Formation of a downstream plasma wake cavity (density depletion)
- Wake refilling and ambipolar electric field expansion along magnetic field lines
"""

using VlasovDG
using KernelAbstractions
using StaticArrays

function setup_lunar_wake_3d(;
    backend = CPU(),
    Nx::Int = 4,
    Ny::Int = 4,
    Nz::Int = 4,
    Nv::NTuple{3, Int} = (2, 2, 2),
    x_bounds::Tuple{Real, Real} = (-4.0, 8.0),
    y_bounds::Tuple{Real, Real} = (-4.0, 4.0),
    z_bounds::Tuple{Real, Real} = (-4.0, 4.0),
    vmax::Real = 3.0,
    u_sw::Real = 1.2,
    n_sw::Real = 1.0,
    T_sw::Real = 0.25,
    B_imf::NTuple{3, Real} = (0.0, 0.5, 0.0),
    R_moon::Real = 1.2,
    stepper::Symbol = :ssprk3,
    cfl::Real = 0.3
)
    FT = Float64
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))

    # 1. Instantiate 3D Simulation
    sim = Simulation(backend;
        dim = 3,
        Nx = Nx,
        Ny = Ny,
        Nz = Nz,
        Nv = Nv,
        x_bounds = x_bounds,
        y_bounds = y_bounds,
        z_bounds = z_bounds,
        v_bounds = v_bounds,
        FT = FT,
        FTF = FT,
        stepper = stepper,
        cfl = cfl,
        periodic_x = false,
        periodic_y = false,
        periodic_z = false
    )

    grid, pool, fields, mgr = sim.grid, sim.pool, sim.fields, sim.mgr
    basis = sim.basis

    # 2. Setup Immersed Moon Obstacle
    moon = SphericalObstacle(
        center = (0.0, 0.0, 0.0),
        radius = R_moon,
        particle_bc = :absorbing,
        field_bc = :dielectric
    )

    # 3. Setup Directional Boundaries
    inflow = InflowBoundary(
        n0 = n_sw,
        u0 = (u_sw, 0.0, 0.0),
        T0 = T_sw,
        B1_ext = B_imf
    )
    outflow = OutflowBoundary()
    bcs = DomainBoundaries3D(
        x_min = inflow,
        x_max = outflow,
        y_min = outflow,
        y_max = outflow,
        z_min = outflow,
        z_max = outflow
    )

    # 4. Initialize IMF and Drifting Solar Wind
    fields.Bx .= B_imf[1]
    fields.By .= B_imf[2]
    fields.Bz .= B_imf[3]
    fields.psi .= 0.0

    vth2 = 2.0 * T_sw
    norm_const = n_sw / ((2π * T_sw)^1.5)
    ξ = basis.ξ

    for b in 1:mgr.n_active
        ivx = pool.block_coords[4, b]
        ivy = pool.block_coords[5, b]
        ivz = pool.block_coords[6, b]

        for δ in 1:4
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
            for γ in 1:4
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                for β in 1:4
                    vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                    f_val = norm_const * exp(-((vx - u_sw)^2 + vy^2 + vz^2) / vth2)
                    for az in 1:4, ay in 1:4, ax in 1:4
                        pool.f[β, γ, δ, ax, ay, az, b] = f_val
                    end
                end
            end
        end
    end

    # Apply initial obstacle absorption
    apply_obstacle_particles_3d!(pool, moon, grid, basis, mgr.n_active)
    apply_obstacle_fields_3d!(fields, moon, grid, basis)

    return (sim = sim, moon = moon, bcs = bcs)
end

function run_lunar_wake_3d(; n_steps::Int = 2, vtk_output::Bool = false, outdir::String = ".")
    println("="^70)
    println("Setting up 3D Lunar Wake Benchmark...")
    setup = setup_lunar_wake_3d()
    sim, moon, bcs = setup.sim, setup.moon, setup.bcs

    println("Active blocks: ", sim.mgr.n_active)
    println("Advancing simulation for $n_steps steps...")

    for s in 1:n_steps
        dt = step!(sim; dt = 0.005, obstacle = moon, bcs = bcs)
        n_max = maximum(sim.fields.n)
        n_min = minimum(sim.fields.n)
        println("  Step $s: t = $(round(sim.t, digits=4)), dt = $(round(dt, digits=5)), n ∈ [$(round(n_min, digits=3)), $(round(n_max, digits=3))]")
    end

    if vtk_output
        mkpath(outdir)
        println("Exporting VTK fields to '$(joinpath(outdir, "lunar_wake_3d.vtr"))'...")
        write_vtk_fields(joinpath(outdir, "lunar_wake_3d"), sim)
    end

    println("Lunar wake benchmark completed successfully!")
    println("="^70)
    return sim
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_lunar_wake_3d()
end
