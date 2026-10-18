"""
3D Global Mini-Magnetosphere Benchmark

Simulates the 3D interaction of a supersonic magnetized solar wind plasma with
an intrinsic planetary dipole magnetic field and an immersed planetary body obstacle.
Demonstrates:
- Magnetic field splitting (B_tot = B_0(x) + B_1(x, t))
- Directional inflow/outflow domain boundary conditions
- Immersed spherical obstacle with absorbing particle conditions
- Formation of magnetopause standoff boundary, bow shock, and magnetotail
"""

using VlasovDG
using KernelAbstractions
using StaticArrays

function setup_mini_magnetosphere_3d(;
    backend = CPU(),
    Nx::Int = 4,
    Ny::Int = 4,
    Nz::Int = 4,
    Nv::NTuple{3, Int} = (2, 2, 2),
    x_bounds::Tuple{Real, Real} = (-6.0, 6.0),
    y_bounds::Tuple{Real, Real} = (-4.0, 4.0),
    z_bounds::Tuple{Real, Real} = (-4.0, 4.0),
    vmax::Real = 3.0,
    u_sw::Real = 1.0,
    n_sw::Real = 1.0,
    T_sw::Real = 0.2,
    B_imf::NTuple{3, Real} = (0.0, 0.0, 0.2),
    dipole_moment::Real = 5.0,
    R_obstacle::Real = 1.0,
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

    # 2. Setup Background Dipole Magnetic Field (B0)
    dipole = DipoleField(
        center = SVector(0.0, 0.0, 0.0),
        moment = SVector(0.0, 0.0, dipole_moment),
        core_radius = 0.5 * R_obstacle
    )
    B0x = zeros(FT, 4, 4, 4, Nx, Ny, Nz)
    B0y = zeros(FT, 4, 4, 4, Nx, Ny, Nz)
    B0z = zeros(FT, 4, 4, 4, Nx, Ny, Nz)
    fill_background_field_3d!(B0x, B0y, B0z, dipole,
                              grid.xmin, grid.xmin + Nx * grid.dx, Nx,
                              grid.ymin, grid.ymin + Ny * grid.dy, Ny,
                              grid.zmin, grid.zmin + Nz * grid.dz, Nz,
                              basis)

    # 3. Setup Immersed Planetary Obstacle
    obstacle = SphericalObstacle(
        center = (0.0, 0.0, 0.0),
        radius = R_obstacle,
        particle_bc = :absorbing,
        field_bc = :dielectric
    )

    # 4. Setup Directional Domain Boundary Conditions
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

    # 5. Initialize Upstream Flow Everywhere as Initial Condition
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

    # Apply initial obstacle masking
    apply_obstacle_particles_3d!(pool, obstacle, grid, basis, mgr.n_active)
    apply_obstacle_fields_3d!(fields, obstacle, grid, basis)

    return (sim = sim, B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obstacle, bcs = bcs)
end

function run_mini_magnetosphere_3d(; n_steps::Int = 2, vtk_output::Bool = false, outdir::String = ".")
    println("="^70)
    println("Setting up 3D Mini-Magnetosphere Benchmark...")
    setup = setup_mini_magnetosphere_3d()
    sim = setup.sim
    B0x, B0y, B0z = setup.B0x, setup.B0y, setup.B0z
    obstacle, bcs = setup.obstacle, setup.bcs

    println("Active blocks: ", sim.mgr.n_active)
    println("Grid size: $(size(sim.fields.Bx, 4)) x $(size(sim.fields.Bx, 5)) x $(size(sim.fields.Bx, 6))")
    println("Advancing simulation for $n_steps steps...")

    dt_total = 0.0
    for s in 1:n_steps
        dt = step!(sim; dt = 0.005, B0x = B0x, B0y = B0y, B0z = B0z, obstacle = obstacle, bcs = bcs)
        dt_total += dt
        n_max = maximum(sim.fields.n)
        n_min = minimum(sim.fields.n)
        b_max = maximum(hypot.(sim.fields.Bx .+ B0x, sim.fields.By .+ B0y, sim.fields.Bz .+ B0z))
        println("  Step $s: t = $(round(sim.t, digits=4)), dt = $(round(dt, digits=5)), n ∈ [$(round(n_min, digits=3)), $(round(n_max, digits=3))], |B_tot|_max = $(round(b_max, digits=2))")
    end

    if vtk_output
        mkpath(outdir)
        println("Exporting VTK fields to '$(joinpath(outdir, "mini_magnetosphere_3d.vtr"))'...")
        write_vtk_fields(joinpath(outdir, "mini_magnetosphere_3d"), sim)
    end

    println("Mini-magnetosphere benchmark completed successfully!")
    println("="^70)
    return sim
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_mini_magnetosphere_3d()
end
