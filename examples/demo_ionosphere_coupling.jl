# ==============================================================================
# LingXiaoBoltz.jl Demonstration: 3D3V Magnetosphere–Ionosphere (M-I) Coupling
# ==============================================================================
#
# Showcases the self-consistent 3D3V thin-shell ionospheric inner boundary
# (`IonosphereCoupler`) coupled to a 3D dipole magnetosphere via `Simulation`
# and `step!`:
#
#   1. Conductance sweep (Σ_P ∈ {2, 10, 50}): demonstrates 1 / Σ_P scaling of
#      the cross-polar-cap potential (CPCP) and approach to the conducting limit.
#   2. Coupled 3D3V time evolution with dayside Solar EUV conductance, Hall
#      rotation, planetary corotation, and drifting-Maxwellian ionospheric
#      plasma BC (`particle_bc = :ionosphere`).
#
# Memory-light 3D3V configuration (`FT = Float32`, `FTF = Float64`, `P = 4`,
# `Pv = 2`, `:lowstorage_rk2`, `6×6×6` spatial cells, `2×2×2` velocity blocks).
#
# Run:   julia --project=. examples/demo_ionosphere_coupling.jl
# Smoke: LINGXIAODG_EXAMPLE_STEPS=2 julia --project=. examples/demo_ionosphere_coupling.jl

using LingXiaoBoltz
using KernelAbstractions
using LinearAlgebra
using Printf

include(joinpath(@__DIR__, "example_utils.jl"))

"""
    setup_mi_magnetosphere_3d(; Nx=6, Ny=6, Nz=6, Nv=(2,2,2),
                              r_ib=1.4, r_iono=0.9, r_fac=1.6,
                              dipole_moment=(0.0, 0.0, -5.0),
                              conductance=SolarEUVConductance(...),
                              omega_rot=0.05, particle_bc=:ionosphere,
                              n_ib=1.0, T_ib=0.3, n_theta=20, n_phi=40,
                              FT=Float32, FTF=Float64, P=4, Pv=2)

Configure a compact 3D3V dipole magnetosphere coupled to a 2D spherical
thin-shell ionosphere (`IonosphereCoupler`).
"""
function setup_mi_magnetosphere_3d(;
        Nx::Int = 6,
        Ny::Int = 6,
        Nz::Int = 6,
        Nv::NTuple{3, Int} = (2, 2, 2),
        x_bounds::Tuple{Real, Real} = (-4.5, 4.5),
        y_bounds::Tuple{Real, Real} = (-4.5, 4.5),
        z_bounds::Tuple{Real, Real} = (-4.5, 4.5),
        vmax::Real = 3.5,
        r_ib::Real = 1.2,
        r_iono::Real = 0.6,
        r_fac::Real = 2.0,
        dipole_moment::Tuple{Real, Real, Real} = (0.0, 0.0, -5.0),
        conductance::AbstractConductanceModel = SolarEUVConductance(;
            sigma_P_day = 8.0, sigma_H_day = 12.0,
            sigma_P_night = 2.0, sigma_H_night = 1.0,
            sun_dir = (-1.0, 0.0, 0.0),
        ),
        omega_rot::Real = 0.05,
        particle_bc::Symbol = :ionosphere,
        n_ib::Real = 1.0,
        T_ib::Real = 0.3,
        n_theta_hem::Int = 36,
        n_phi::Int = 48,
        n_sw::Real = 1.0,
        u_sw::Real = 1.0,
        T_sw::Real = 0.3,
        B_imf::Tuple{Real, Real, Real} = (0.0, 0.0, -0.2),
        FT::Type = Float32,
        FTF::Type = Float64,
        P::Int = 4,
        Pv::Int = 2,
        stepper::Symbol = :lowstorage_rk2
    )
    cfg = IonosphereConfig(;
        center = (0.0, 0.0, 0.0),
        r_ib = r_ib,
        r_iono = r_iono,
        r_fac = r_fac,
        dipole_moment = dipole_moment,
        n_theta_hem = n_theta_hem,
        n_phi = n_phi,
        conductance = conductance,
        omega_corot = omega_rot,
        particle_bc = particle_bc,
        n_ib = n_ib,
        T_ib = T_ib,
        u_max = 1.5,
        couple_every = 1,
    )
    coupler = IonosphereCoupler(cfg)

    sim = Simulation(
        CPU();
        dim = 3,
        Nx = Nx, Ny = Ny, Nz = Nz, Nv = Nv,
        x_bounds = x_bounds, y_bounds = y_bounds, z_bounds = z_bounds,
        v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax)),
        FT = FT, FTF = FTF, P = P, Pv = Pv,
        stepper = stepper,
        periodic_x = false, periodic_y = false, periodic_z = false,
        ionosphere = coupler
    )

    (; grid, basis, pool, mgr, fields) = sim

    # 1. Background 3D dipole magnetic field B0
    dipole = DipoleField(;
        center = (0.0, 0.0, 0.0),
        moment = dipole_moment,
        core_radius = 0.5 * r_ib,
        FT = FTF
    )
    B0x = zeros(FTF, P, P, P, Nx, Ny, Nz)
    B0y = zeros(FTF, P, P, P, Nx, Ny, Nz)
    B0z = zeros(FTF, P, P, P, Nx, Ny, Nz)
    fill_background_field_3d!(
        B0x, B0y, B0z, dipole,
        grid.xmin, grid.xmin + Nx * grid.dx, Nx,
        grid.ymin, grid.ymin + Ny * grid.dy, Ny,
        grid.zmin, grid.zmin + Nz * grid.dz, Nz,
        basis
    )

    # 2. Outer solar-wind inflow and open outflow boundaries
    bcs = DomainBoundaries3D(;
        x_min = InflowBoundary(; n0 = n_sw, u0 = (u_sw, 0.0, 0.0), T0 = T_sw, B1_ext = B_imf),
        x_max = OutflowBoundary(),
        y_min = OutflowBoundary(), y_max = OutflowBoundary(),
        z_min = OutflowBoundary(), z_max = OutflowBoundary()
    )

    # 3. Initial perturbation B1: southward IMF + Region 1 / Region 2 Birkeland current twist
    #    for +x solar wind (Noon = -x, Midnight = +x, Dawn = +y [06 MLT], Dusk = -y [18 MLT]):
    #      - Region 1 (L > L0, poleward): downward FAC into Dawn (+y), upward FAC out of Dusk (-y)
    #      - Region 2 (L < L0, equatorward): opposite-sense shielding FAC
    L0 = 4.5
    dL = 1.8
    A0 = 0.45
    ξ = basis.ξ
    for iz in 1:Nz, iy in 1:Ny, ix in 1:Nx, az in 1:P, ay in 1:P, ax in 1:P
        x = Float64(grid.xmin) + (ix - 1) * Float64(grid.dx) + 0.5 * (Float64(ξ[ax]) + 1.0) * Float64(grid.dx)
        y = Float64(grid.ymin) + (iy - 1) * Float64(grid.dy) + 0.5 * (Float64(ξ[ay]) + 1.0) * Float64(grid.dy)
        z = Float64(grid.zmin) + (iz - 1) * Float64(grid.dz) + 0.5 * (Float64(ξ[az]) + 1.0) * Float64(grid.dz)
        rho = hypot(x, y)
        r = hypot(rho, z)
        b1x = Float64(B_imf[1])
        b1y = Float64(B_imf[2])
        b1z = Float64(B_imf[3])
        if r > 0.35 * r_ib && rho > 1.0e-6
            sin_th = rho / r
            L = r / (sin_th * sin_th)
            # Smoothly taper inside r_ib to avoid core singularity
            w_r = 0.5 * (1.0 + tanh((r - 0.8 * r_ib) / (0.2 * r_ib)))
            sin_phi = y / rho
            cos_phi = x / rho
            cos_th = z / r
            g_val = -A0 * cos_th * exp(-((L - L0) / dL)^2) * sin_phi * w_r
            b_phi = g_val / rho
            # φ̂ = (-sin φ, cos φ, 0)
            b1x += -b_phi * sin_phi
            b1y += b_phi * cos_phi
        end
        fields.Bx[ax, ay, az, ix, iy, iz] = FTF(b1x)
        fields.By[ax, ay, az, ix, iy, iz] = FTF(b1y)
        fields.Bz[ax, ay, az, ix, iy, iz] = FTF(b1z)
        fields.psi[ax, ay, az, ix, iy, iz] = zero(FTF)
    end

    # 4. Uniform warm solar-wind ion distribution outside inner boundary
    basis_v = gll_basis(Val(Pv), FT)
    ξv, wv = basis_v.ξ, basis_v.w
    Jv = (grid.dv[1] * FT(0.5)) * (grid.dv[2] * FT(0.5)) * (grid.dv[3] * FT(0.5))
    inv_2T = inv(FT(2 * T_sw))
    gx = [exp(-(grid.vmin[1] + grid.dv[1] * (FT(iv - 1) + FT(0.5) * (ξv[β] + one(FT))) - FT(u_sw))^2 * inv_2T) for β in 1:Pv, iv in 1:Nv[1]]
    gy = [exp(-(grid.vmin[2] + grid.dv[2] * (FT(iv - 1) + FT(0.5) * (ξv[γ] + one(FT))))^2 * inv_2T) for γ in 1:Pv, iv in 1:Nv[2]]
    gz = [exp(-(grid.vmin[3] + grid.dv[3] * (FT(iv - 1) + FT(0.5) * (ξv[δ] + one(FT))))^2 * inv_2T) for δ in 1:Pv, iv in 1:Nv[3]]
    q_tot = zero(FT)
    for ivz in 1:Nv[3], ivy in 1:Nv[2], ivx in 1:Nv[1], δ in 1:Pv, γ in 1:Pv, β in 1:Pv
        q_tot += wv[β] * wv[γ] * wv[δ] * gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
    end
    scale = FT(n_sw) / (q_tot * Jv)
    coords = pool.block_coords
    for b in 1:mgr.n_active
        ivx, ivy, ivz = Int(coords[4, b]), Int(coords[5, b]), Int(coords[6, b])
        for az in 1:P, ay in 1:P, ax in 1:P, δ in 1:Pv, γ in 1:Pv, β in 1:Pv
            pool.f[β, γ, δ, ax, ay, az, b] = scale * gx[β, ivx] * gy[γ, ivy] * gz[δ, ivz]
        end
    end

    return (; sim, coupler, bcs, B0x, B0y, B0z)
end

function _m1_phase(Phi::AbstractMatrix)
    _, np = size(Phi)
    dph = 2 * pi / np
    c1 = 0.0; s1 = 0.0
    for j in 1:np
        p = (j - 1) * dph
        col = sum(@view Phi[:, j])
        c1 += col * cos(p)
        s1 += col * sin(p)
    end
    return atan(s1, c1)
end

"""
    run_demo_ionosphere_coupling(; n_steps = example_steps(6), dt = 0.005, verbose = true)

Run the 3D3V magnetosphere–ionosphere coupling demonstration:
1. Conductance sweep (`UniformConductance` with `Σ_P ∈ {2, 10, 50}`) verifying
   `1 / Σ_P` CPCP scaling and Hall rotation.
2. Coupled 3D3V time integration with `SolarEUVConductance`, planetary corotation,
   and `:ionosphere` drifting-Maxwellian inner-boundary particles.
"""
function run_demo_ionosphere_coupling(;
        n_steps::Int = example_steps(6),
        dt::Real = 0.005,
        verbose::Bool = true
    )
    verbose && print_header("3D3V Magnetosphere–Ionosphere (M-I) Coupling Demo")

    # Part 1: Conductance sweep on the same initial 3D magnetic state
    base = setup_mi_magnetosphere_3d(;
        conductance = UniformConductance(2.0, 0.0),
        omega_rot = 0.0
    )
    (; sim, bcs, B0x, B0y, B0z) = base
    (; grid, basis, fields) = sim

    sweep_results = NamedTuple[]
    if verbose
        println("\n[Part 1] Ionospheric Conductance Sweep (initial 3D FAC state)")
        println("  Model                         |  CPCP_N  |  CPCP_S  | max|E_IB| | m=1 phase (deg)")
        println("  " * "-"^76)
    end
    models = (
        ("Uniform (Σ_P=2,  Σ_H=0)", UniformConductance(2.0, 0.0)),
        ("Uniform (Σ_P=10, Σ_H=0)", UniformConductance(10.0, 0.0)),
        ("Uniform (Σ_P=50, Σ_H=0)", UniformConductance(50.0, 0.0)),
        ("Uniform (Σ_P=5,  Σ_H=10)", UniformConductance(5.0, 10.0)),
        ("SolarEUV (day 8/12, night 2/1)", SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 12.0, sigma_P_night = 2.0, sigma_H_night = 1.0, sun_dir = (-1.0, 0.0, 0.0))),
    )
    for (label, cond) in models
        c = IonosphereCoupler(IonosphereConfig(;
            r_ib = 1.2, r_iono = 0.6, r_fac = 2.0,
            dipole_moment = (0.0, 0.0, -5.0),
            n_theta_hem = 36, n_phi = 48,
            conductance = cond, omega_corot = 0.0,
        ))
        update_ionosphere!(c, fields, basis, grid; B0x = B0x, B0y = B0y, B0z = B0z, work = sim.work)
        cpcp = cross_polar_cap_potential(c)
        emax = maximum(norm, c.cache.E_ib)
        ph_deg = rad2deg(_m1_phase(c.solver.phi_solved[1:(c.solver.i_max_N), :]))
        push!(sweep_results, (; label, cpcp_north = cpcp.north, cpcp_south = cpcp.south, max_E_ib = emax, phase_deg = ph_deg))
        if verbose
            @printf(
                "  %-30s| %8.4f | %8.4f |  %8.4f | %+8.2f\n",
                label, cpcp.north, cpcp.south, emax, ph_deg
            )
        end
    end

    # Part 2: Coupled 3D3V time stepping with Solar EUV + corotation + :ionosphere particles
    setup = setup_mi_magnetosphere_3d()
    sim2, coupler = setup.sim, setup.coupler
    mem_mib = (Base.summarysize(sim2.pool) + Base.summarysize(sim2.fields) + Base.summarysize(sim2.work)) / (1024.0^2)

    if verbose
        @printf(
            "\n[Part 2] Coupled 3D3V Evolution (%d steps, dt = %.4f, RAM = %.2f MiB)\n",
            n_steps, dt, mem_mib
        )
        println("  Step |    t    |  CPCP_N  |  CPCP_S  | max|J_∥| | max|E_IB| | max|u_E|")
        println("  " * "-"^68)
    end

    cpcp_history = Float64[]
    t0 = time()
    for s in 1:n_steps
        step!(
            sim2;
            dt = dt,
            n_sub = 4,
            eta = 0.02,
            n_floor = 0.05,
            periodic = false,
            B0x = setup.B0x, B0y = setup.B0y, B0z = setup.B0z,
            boundary_cond = setup.bcs
        )
        cpcp = cross_polar_cap_potential(coupler)
        jmax = maximum(abs, coupler.solver.jr_outward)
        emax = maximum(norm, coupler.cache.E_ib)
        umax = maximum(norm, coupler.cache.u_ib)
        push!(cpcp_history, cpcp.north)
        if verbose
            @printf(
                "  %4d | %7.4f | %8.4f | %8.4f | %8.4f |  %8.4f | %8.4f\n",
                s, sim2.t, cpcp.north, cpcp.south, jmax, emax, umax
            )
        end
    end
    elapsed = time() - t0
    if verbose
        @printf(
            "\nCompleted %d coupled M-I steps in %.2f s (%.1f ms/step).\n",
            n_steps, elapsed, 1000.0 * elapsed / max(1, n_steps)
        )
    end

    return (;
        sim = sim2,
        coupler = coupler,
        sweep = sweep_results,
        cpcp_history = cpcp_history,
        mem_mib = mem_mib,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_demo_ionosphere_coupling()
end
