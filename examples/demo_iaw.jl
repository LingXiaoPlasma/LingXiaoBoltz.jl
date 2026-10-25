# VlasovDG.jl Demonstration: Ion Acoustic Wave in an Unmagnetised Hybrid Plasma
#
# Physics: a single-wavelength ion density perturbation in a uniform, unmagnetised
# (B = 0) Maxwellian proton plasma. With no magnetic field the motional and Hall
# terms vanish, so the only restoring force is the electron pressure gradient in
# the generalised Ohm law,
#
#     E = -(T_e / n) grad n,
#
# and the wave is a purely electrostatic ion acoustic wave. Its damping is
# collisionless (ion Landau damping), because the ions are kinetic.
#
# Parameters follow the FLEKS / Hybrid-VPIC deck: k d_i = 2*pi/16 = 0.393,
# c_s/v_thi = 1.73 (T_i = 1/3 in hybrid units, T_e = 1 gives c_s = 1),
# delta n / n0 = 0.02.
#
# Observables:
#  - delta n(x, t)/n0: the wave travels at c_s and decays;
#  - the L2 norm of the relative density perturbation and its exponential fit,
#    compared with the FLEKS reference gamma = -0.0932.
#
# The initial condition is the *eigenmode* (density and the matching drift
# delta u = c_s delta n), not a pure density bump: the latter excites two
# counter-propagating waves and makes the complex mode amplitude vanish every
# half period.

include(joinpath(@__DIR__, "example_utils.jl"))

using VlasovDG
using KernelAbstractions

"""
    setup_iaw_demo(; Nx=16, Nv=(20,8,8), Te=1.0, Ti=1/3, kd=2π/16, amp=0.02)

Configure the `Simulation` for the ion acoustic wave demo. `Ti = 1/3` gives
`c_s/v_thi = 1.73`, the FLEKS/Hybrid-VPIC ratio.
"""
function setup_iaw_demo(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (20, 8, 8),
        Te::Real = 1.0,
        Ti::Real = 1 / 3,
        kd::Real = 2π / 16,
        amp::Real = 0.02,
        FT::Type = Float64
    )
    L = 2π / kd
    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv,
        x_bounds = (0.0, L),
        v_bounds = ((-2.5, 2.5), (-2.0, 2.0), (-2.0, 2.0)),
        Bx = 0.0, Te = Te,
        P = 3, FT = FT, FTF = FT,
        periodic_x = true, periodic_v = false
    )

    (; grid, basis, pool, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    tt = Float64(Ti)
    cs = sqrt(Float64(Te))
    vol = grid.dv[1] * grid.dv[2] * grid.dv[3] / 8
    coords = Array(pool.block_coords)

    # Velocity-space normalisation, computed once on a single spatial element so
    # that ∫f d³v = n(x) exactly with the discrete quadrature.
    norm_v = 0.0
    for b in 1:mgr.n_active
        coords[1, b] == 1 || continue
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for δ in 1:P, γ in 1:P, β in 1:P
            vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
            vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
            vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
            norm_v += basis.w[β] * basis.w[γ] * basis.w[δ] *
                exp(-(vx^2 + vy^2 + vz^2) / (2 * tt))
        end
    end
    norm_v *= vol

    # f = n(x) g(v_x - u(x)) with n = 1 + amp cos(kx), u = c_s amp cos(kx):
    # the real part of the +k ion-acoustic eigenmode.
    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
            n_loc = 1 + amp * cos(kd * x)
            u_loc = cs * amp * cos(kd * x)
            for δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = n_loc / norm_v *
                    exp(-((vx - u_loc)^2 + vy^2 + vz^2) / (2 * tt))
            end
        end
    end

    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = Float64(Te), periodic = true
    )
    return sim
end

"Relative density-perturbation L2 norm, `sqrt(∫((n-<n>)/<n>)² dx / L)`."
function _rel_l2(n, basis, grid, Nx)
    P = length(basis.ξ)
    L = Nx * grid.dx
    mean_n, var_n = 0.0, 0.0
    for ix in 1:Nx, α in 1:P
        w = 0.5 * grid.dx * basis.w[α]
        mean_n += w * n[α, ix]
    end
    mean_n /= L
    for ix in 1:Nx, α in 1:P
        w = 0.5 * grid.dx * basis.w[α]
        var_n += w * ((n[α, ix] - mean_n) / mean_n)^2
    end
    return sqrt(var_n / L)
end

"Least-squares fit `log y = a + b t`; returns `(; rate = b, amplitude = exp(a))`."
function _logfit(t, y)
    m = length(t)
    tm = sum(t) / m
    ym = sum(log.(y)) / m
    sxx = sum((t .- tm) .^ 2)
    b = sum((t .- tm) .* (log.(y) .- ym)) / sxx
    return (; rate = b, amplitude = exp(ym - b * tm))
end

"""
    run_demo_iaw(; n_steps=2500, dt=0.02, frame_every=25, kwargs...)

Advance the IAW and return the space-time density perturbation, the L2-norm
history and its exponential fit.
"""
function run_demo_iaw(;
        n_steps::Integer = example_steps(2500),
        dt::Real = 0.02,
        frame_every::Integer = 25,
        fit_from::Real = 2.0,
        kwargs...
    )
    sim = setup_iaw_demo(; kwargs...)
    (; grid, basis, fields, pool, mgr) = sim
    ξ = basis.ξ
    P = length(ξ)
    Nx = size(fields.n, 2)

    xs = Float64[]
    for ix in 1:Nx, α in 1:P
        push!(xs, grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx)
    end

    times = Float64[0.0]
    l2 = Float64[_rel_l2(fields.n, basis, grid, Nx)]
    frames = Vector{Vector{Float64}}()
    frame_times = Float64[]
    push!(frames, [fields.n[α, ix] for ix in 1:Nx for α in 1:P])
    push!(frame_times, 0.0)

    for s in 1:n_steps
        step!(sim; dt = dt, apply_limiter = false)
        push!(times, s * dt)
        push!(l2, _rel_l2(fields.n, basis, grid, Nx))
        if s % frame_every == 0
            push!(frames, [fields.n[α, ix] for ix in 1:Nx for α in 1:P])
            push!(frame_times, s * dt)
        end
    end

    # Exponential fit over the linear window (skip the initial transient).
    idx = findall(t -> t >= fit_from, times)
    fit = length(idx) >= 4 ? _logfit(times[idx], l2[idx]) : (; rate = NaN, amplitude = NaN)

    print_timer(stdout, sim.timer)
    return (;
        sim = sim, x = xs,
        t = frame_times,
        dn = frames,               # dn[k] = n(x, t[k])
        times = times, l2 = l2,
        gamma_fit = fit.rate, A_fit = fit.amplitude,
        gamma_ref = -0.0932,       # FLEKS / Hybrid-VPIC reference
        kd = 2π / (Nx * grid.dx), cs = sqrt(Float64(get(sim.metadata, "Te", 0.0))),
        t_final = sim.t,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    println("Running Ion Acoustic Wave demonstration...")
    res = run_demo_iaw()
    println("Done! Propagated to t = $(round(res.t_final, digits = 2)).")
    if isnan(res.gamma_fit)
        println("  (run too short to fit the damping rate — smoke mode)")
    else
        println("  fitted damping  gamma = $(round(res.gamma_fit, digits = 4))")
        println("  FLEKS reference gamma = $(res.gamma_ref)")
    end
end
