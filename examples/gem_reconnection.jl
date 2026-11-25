"""
Geospace Environmental Modeling (GEM) Magnetic Reconnection Benchmark

Sets up the canonical 2D3V kinetic-hybrid Harris current sheet with magnetic flux perturbation
(Birn et al., 2001):
- Domain: Lx = 25.6 d_i (periodic), Ly = 12.8 d_i (conducting walls with specular ion reflection)
- Harris sheet: B0 = 1.0, λ = 0.5 d_i, nc = 1.0, nb = 0.2, Ti/Te = 5 (Ti = 5/12, Te = 1/12)
- Exact two-component kinetic ion VDF (drifting Harris sheet + stationary background)
- Flux perturbation: ψ(x, y) = ψ0 cos(2π x / Lx) cos(π y / Ly), ψ0 = 0.1 B0 d_i
- Advances through `Simulation` / `step!` at the explicit Vlasov CFL step with automatic
  Faraday subcycling (`n_sub = :auto`), and tracks the analytical 2D reconnection rate
  E_R(t) = (B0 vA)⁻¹ dΔψ/dt alongside the Faraday electric-field rate -(Ez(X) - Ez(O))/(B0 vA).
"""

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions
using StaticArrays

function gem_boundary_conditions()
    return DomainBoundaries2D(
        x_min = PeriodicBoundary(),
        x_max = PeriodicBoundary(),
        y_min = ConductingWallBoundary(),
        y_max = ConductingWallBoundary()
    )
end

function setup_gem_reconnection(;
        backend = CPU(),
        P::Int = 3,
        Nx::Int = 16,
        Ny::Int = 24,
        Nv::NTuple{3, Int} = (4, 4, 4),
        Lx::Float64 = 25.6,
        Ly::Float64 = 12.8,
        vmax::Float64 = 4.0,
        B0::Float64 = 1.0,
        Bg::Float64 = 0.0,
        lambda::Float64 = 0.5,
        nc::Float64 = 1.0,
        nb::Float64 = 0.2,
        Ti::Float64 = 5.0 / 12.0,
        Te::Float64 = 1.0 / 12.0,
        psi0::Float64 = 0.1,
        eta::Float64 = 0.005,
        eta_h::Float64 = 0.001,
        stepper::Symbol = :lowstorage_rk2,
        cfl::Float64 = 0.4
    )
    iseven(Nx) || throw(ArgumentError("Nx must be even so the X-point lies at x = 0 (got $Nx)"))
    iseven(Ny) || throw(ArgumentError("Ny must be even so the current sheet center lies at y = 0 (got $Ny)"))

    FT = Float64
    x_bounds = (-Lx / 2, Lx / 2)
    y_bounds = (-Ly / 2, Ly / 2)
    v_bounds = ((-vmax, vmax), (-vmax, vmax), (-vmax, vmax))

    sim = Simulation(
        backend;
        dim = 2,
        P = P,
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
        periodic_y = false,
        Te = Te
    )

    (; grid, basis, pool, mgr, fields) = sim
    (; dx, dy) = grid
    (; ξ, w) = basis

    # 1. Initialize Magnetic Field (Harris Sheet + Birn et al. 2001 Flux Perturbation)
    for iy in 1:Ny, ix in 1:Nx, ay in 1:P, ax in 1:P
        x = grid.xmin + dx * ((ix - 1) + 0.5 * (ξ[ax] + 1.0))
        y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))

        Bx0 = B0 * tanh(y / lambda)
        Bz0 = Bg

        # Flux perturbation: psi(x, y) = psi0 * cos(2π x / Lx) * cos(π y / Ly)
        # B_pert = (∂psi/∂y, -∂psi/∂x, 0) => X-point at (0, 0), O-points at (±Lx/2, 0)
        dBx = -psi0 * (π / Ly) * cos(2π * x / Lx) * sin(π * y / Ly)
        dBy = psi0 * (2π / Lx) * sin(2π * x / Lx) * cos(π * y / Ly)

        fields.Bx[ax, ay, ix, iy] = Bx0 + dBx
        fields.By[ax, ay, ix, iy] = dBy
        fields.Bz[ax, ay, ix, iy] = Bz0
        fields.psi[ax, ay, ix, iy] = 0.0
    end

    # 2. Exact Two-Component Harris + Uniform Background Ion Distribution Function
    # Current-carrying Harris population drifts at constant uz_h = -2 Ti / (B0 λ),
    # balancing ∂_y P_{i,h} = n_h u_{z,h} B_{x0}; uniform background nb is stationary.
    uz_h = -(2.0 * Ti) / (B0 * lambda)
    vth2 = 2.0 * Ti

    # Normalize each Maxwellian on the discrete GLL velocity quadrature so initial moments are exact
    function quad_1d(d::Int, u0::Float64)
        q = 0.0
        for iv in 1:Nv[d], a in 1:P
            v = grid.vmin[d] + grid.dv[d] * ((iv - 1) + 0.5 * (ξ[a] + 1.0))
            q += w[a] * exp(-(v - u0)^2 / vth2)
        end
        return 0.5 * grid.dv[d] * q
    end
    norm_h = 1.0 / (quad_1d(1, 0.0) * quad_1d(2, 0.0) * quad_1d(3, uz_h))
    norm_b = 1.0 / (quad_1d(1, 0.0) * quad_1d(2, 0.0) * quad_1d(3, 0.0))

    coords_h = Array(pool.block_coords)
    f_h = zeros(FT, size(pool.f))

    for b in 1:mgr.n_active
        ix = coords_h[1, b]
        iy = coords_h[2, b]
        ivx = coords_h[3, b]
        ivy = coords_h[4, b]
        ivz = coords_h[5, b]

        for ay in 1:P, ax in 1:P
            y = grid.ymin + dy * ((iy - 1) + 0.5 * (ξ[ay] + 1.0))
            nh = nc / cosh(y / lambda)^2

            for δ in 1:P
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1.0))
                ez_h = exp(-(vz - uz_h)^2 / vth2)
                ez_b = exp(-vz^2 / vth2)
                for γ in 1:P
                    vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1.0))
                    ey = exp(-vy^2 / vth2)
                    for β in 1:P
                        vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1.0))
                        ex = exp(-vx^2 / vth2)
                        f_h[β, γ, δ, ax, ay, b] = nh * norm_h * ex * ey * ez_h + nb * norm_b * ex * ey * ez_b
                    end
                end
            end
        end
    end

    copyto!(pool.f, f_h)
    copyto!(pool.f0, f_h)

    # 3. Initial Moments & Self-Consistent Generalized Ohm Electric Field (periodic x, wall y)
    compute_moments_2d!(fields, pool, basis, grid, mgr.n_active)
    compute_ohm_electric_field_2d!(
        fields, basis, grid.dx_inv, grid.dy_inv;
        Te = Te, eta = eta, eta_h = eta_h, periodic = (true, false)
    )
    apply_domain_boundaries_2d_fields!(fields, gem_boundary_conditions())

    return sim
end

"""
    compute_gem_reconnection_diagnostics(sim; B0 = 1.0, nc = 1.0)

Compute analytical 2D magnetic reconnection observables from the current simulation state:
- `dpsi`: reconnected magnetic flux Δψ(t) = max_x ψ(x, 0, t) - min_x ψ(x, 0, t), where
  ψ(x, 0, t) = -∫_{-Lx/2}^{x} B_y(x', 0, t) dx' is integrated with exact GLL quadrature;
- `dpsi_int`: closed-form symmetric integral (1/2) ∫_{-Lx/2}^{Lx/2} |B_y(x, 0, t)| dx;
- `ER_Ez`: instantaneous analytical 2D Faraday reconnection rate -(Ez(X, t) - Ez(O, t)) / (B0 vA);
- `Ez_X`, `Ez_O`: out-of-plane electric field at X-point (0, 0) and O-point (±Lx/2, 0);
- `max_Bz`: peak out-of-plane Hall magnetic field amplitude.
"""
function compute_gem_reconnection_diagnostics(sim::Simulation; B0::Real = 1.0, nc::Real = 1.0)
    (; fields, basis, grid) = sim
    P = length(basis.ξ)
    Nx, Ny = size(fields.Bx, 3), size(fields.Bx, 4)
    iy_lo = Ny ÷ 2
    iy_hi = iy_lo + 1
    ix_lo = Nx ÷ 2
    ix_hi = ix_lo + 1

    # Exact GLL integration of -By(x, 0) along the current sheet midplane y = 0
    psi_mid = zeros(Float64, P, Nx)
    running = 0.0
    dpsi_int = 0.0
    for ix in 1:Nx
        for ax in 1:P
            s = 0.0
            for m in 1:P
                by_m = 0.5 * (Float64(fields.By[m, P, ix, iy_lo]) + Float64(fields.By[m, 1, ix, iy_hi]))
                s += Float64(basis.M_int[ax, m]) * (-by_m)
            end
            psi_mid[ax, ix] = running + 0.5 * Float64(grid.dx) * s
            by_a = 0.5 * (Float64(fields.By[ax, P, ix, iy_lo]) + Float64(fields.By[ax, 1, ix, iy_hi]))
            dpsi_int += Float64(basis.w[ax]) * abs(by_a)
        end
        running = psi_mid[P, ix]
    end
    idx_X = argmax(psi_mid)
    idx_O = argmin(psi_mid)
    dpsi = psi_mid[idx_X] - psi_mid[idx_O]
    dpsi_int *= 0.25 * Float64(grid.dx)

    # Envelope theorem + 2D Faraday's law: d/dt [max_x ψ - min_x ψ] = -(Ez(x_X) - Ez(x_O))
    ax_X, ix_X = Tuple(idx_X)
    ax_O, ix_O = Tuple(idx_O)
    Ez_X = 0.5 * (Float64(fields.Ez[ax_X, P, ix_X, iy_lo]) + Float64(fields.Ez[ax_X, 1, ix_X, iy_hi]))
    Ez_O = 0.5 * (Float64(fields.Ez[ax_O, P, ix_O, iy_lo]) + Float64(fields.Ez[ax_O, 1, ix_O, iy_hi]))

    vA = Float64(B0) / sqrt(Float64(nc))
    norm_E = Float64(B0) * vA
    ER_Ez = -(Ez_X - Ez_O) / norm_E
    max_Bz = Float64(maximum(abs, fields.Bz))

    return (; dpsi, dpsi_int, Ez_X, Ez_O, ER_Ez, max_Bz, B0 = Float64(B0), vA)
end

function _flux_rate_from_history(t_hist::Vector{Float64}, dpsi_hist::Vector{Float64}, norm_E::Float64)
    n = length(t_hist)
    rate = zeros(Float64, n)
    n < 2 && return rate
    rate[1] = (dpsi_hist[2] - dpsi_hist[1]) / ((t_hist[2] - t_hist[1]) * norm_E)
    for i in 2:(n - 1)
        rate[i] = (dpsi_hist[i + 1] - dpsi_hist[i - 1]) / ((t_hist[i + 1] - t_hist[i - 1]) * norm_E)
    end
    rate[n] = (dpsi_hist[n] - dpsi_hist[n - 1]) / ((t_hist[n] - t_hist[n - 1]) * norm_E)
    return rate
end

function run_gem_reconnection(;
        t_end::Real = 25.0,
        n_steps::Union{Nothing, Int} = nothing,
        diag_interval::Real = 0.25,
        vtk_interval::Union{Nothing, Int} = nothing,
        outdir::String = "gem_output",
        P::Int = 3,
        Nx::Int = 16,
        Ny::Int = 24,
        Nv::NTuple{3, Int} = (4, 4, 4),
        vmax::Float64 = 4.0,
        B0::Float64 = 1.0,
        lambda::Float64 = 0.5,
        nc::Float64 = 1.0,
        nb::Float64 = 0.2,
        Ti::Float64 = 5.0 / 12.0,
        Te::Float64 = 1.0 / 12.0,
        psi0::Float64 = 0.1,
        eta::Float64 = 0.005,
        eta_h::Float64 = 0.001,
        upwind_fields::Bool = true,
        upwind_alpha_w::Float64 = 0.5,
        cfl::Float64 = 0.4
    )
    backend = CPU()
    mkpath(outdir)
    println("=== Initializing GEM Magnetic Reconnection Benchmark ===")
    sim = setup_gem_reconnection(
        backend = backend, P = P, Nx = Nx, Ny = Ny, Nv = Nv,
        vmax = vmax, B0 = B0, lambda = lambda, nc = nc, nb = nb,
        Ti = Ti, Te = Te, psi0 = psi0, eta = eta, eta_h = eta_h, cfl = cfl
    )
    bcs = gem_boundary_conditions()
    dt0 = compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = cfl)
    println("Initial CFL step: dt = $(round(dt0, digits = 5)), CFL = $(round(cfl, digits = 2)), P = $P, grid = $(Nx)x$(Ny)x$(Nv)")

    vtk_files = String[]
    append!(vtk_files, write_vtk_fields(joinpath(outdir, "gem_fields_00000"), sim))
    write_vtk_vdf(joinpath(outdir, "gem_vdf_xline_00000"), sim, Nx ÷ 2, Ny ÷ 2)

    d0 = compute_gem_reconnection_diagnostics(sim; B0 = B0, nc = nc)
    t_hist = Float64[0.0]
    dpsi_hist = Float64[d0.dpsi]
    ER_Ez_hist = Float64[d0.ER_Ez]
    max_Bz_hist = Float64[d0.max_Bz]

    max_steps = n_steps !== nothing ? n_steps : (smoke_mode() ? example_steps(2) : typemax(Int))
    next_diag = Float64(diag_interval)
    next_print = 1.0

    while sim.t < Float64(t_end) - 1.0e-12 && sim.step < max_steps
        dt_cfl = compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = cfl)
        dt = min(dt_cfl, Float64(t_end) - sim.t)
        step!(
            sim;
            dt = dt,
            n_sub = :auto,
            Te = Te,
            eta = eta,
            eta_h = eta_h,
            upwind_fields = upwind_fields,
            upwind_alpha_w = upwind_alpha_w,
            apply_limiter = false,
            boundary_cond = bcs
        )

        if sim.t >= next_diag - 1.0e-9 || sim.t >= Float64(t_end) - 1.0e-9 || sim.step >= max_steps
            d = compute_gem_reconnection_diagnostics(sim; B0 = B0, nc = nc)
            push!(t_hist, sim.t)
            push!(dpsi_hist, d.dpsi)
            push!(ER_Ez_hist, d.ER_Ez)
            push!(max_Bz_hist, d.max_Bz)
            while next_diag <= sim.t + 1.0e-9
                next_diag += Float64(diag_interval)
            end
        end

        if sim.t >= next_print - 1.0e-9 || sim.t >= Float64(t_end) - 1.0e-9 || sim.step >= max_steps
            d = compute_gem_reconnection_diagnostics(sim; B0 = B0, nc = nc)
            println(
                "Step $(lpad(sim.step, 4)) | t = $(rpad(round(sim.t, digits = 3), 6)) | " *
                    "dt = $(round(dt, digits = 5)) | Δψ = $(round(d.dpsi, digits = 4)) | " *
                    "max|Bz| = $(round(d.max_Bz, digits = 4)) | ER(Ez) = $(round(d.ER_Ez, digits = 4))"
            )
            while next_print <= sim.t + 1.0e-9
                next_print += 1.0
            end
        end

        if vtk_interval !== nothing && sim.step % vtk_interval == 0
            step_str = lpad(sim.step, 5, '0')
            append!(vtk_files, write_vtk_fields(joinpath(outdir, "gem_fields_$step_str"), sim))
            write_vtk_vdf(joinpath(outdir, "gem_vdf_xline_$step_str"), sim, Nx ÷ 2, Ny ÷ 2)
        end
    end

    # Always write final state VTK
    final_str = lpad(sim.step, 5, '0')
    final_base = joinpath(outdir, "gem_fields_$final_str")
    if isempty(vtk_files) || !endswith(vtk_files[end], "gem_fields_$(final_str).vtr")
        append!(vtk_files, write_vtk_fields(final_base, sim))
        write_vtk_vdf(joinpath(outdir, "gem_vdf_xline_$final_str"), sim, Nx ÷ 2, Ny ÷ 2)
    end

    vA = Float64(B0) / sqrt(Float64(nc))
    ER_flux_hist = _flux_rate_from_history(t_hist, dpsi_hist, Float64(B0) * vA)

    println("=== GEM Reconnection Completed Successfully ===")
    return (;
        sim,
        t_hist,
        dpsi_hist,
        ER_flux_hist,
        ER_Ez_hist,
        max_Bz_hist,
        B0 = Float64(B0),
        vA,
        vtk_files,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_gem_reconnection()
end
