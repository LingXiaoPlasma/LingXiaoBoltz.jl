# LingXiaoBoltz.jl Demonstration: Ion Acoustic Wave in an Unmagnetised Hybrid Plasma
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
#  - delta n(x, t)/n0: standing ion-acoustic oscillation that decays via ion
#    Landau damping;
#  - the L2 norm of the relative density perturbation and the exponential fit
#    to its standing-wave envelope peaks, compared with the analytical /
#    FLEKS / Hybrid-VPIC reference (omega_r = 0.5968, gamma = -0.0932).
#
# Matching the FLEKS `iaw` deck, the initial condition is a pure sinusoidal
# density perturbation with zero bulk velocity (n = 1 + amp * sin(k*x), u_x = 0),
# which decomposes into equal +k and -k counter-propagating ion-acoustic waves
# and forms a damped standing wave.

include(joinpath(@__DIR__, "example_utils.jl"))

using LingXiaoBoltz
using KernelAbstractions

"""
    setup_iaw_demo(; Nx=16, Nv=(32,4,4), P=4, Te=1.0, Ti=1/3, kd=2π/16, amp=0.02, standing=true)

Configure the `Simulation` for the ion acoustic wave demo. `Ti = 1/3` gives
`c_s/v_thi = √3 ≈ 1.732`, the FLEKS/Hybrid-VPIC ratio. When `standing = true`
(the default, matching FLEKS), a pure density perturbation `n = 1 + amp * sin(k*x)`
with `u_x = 0` is initialized on `[-L/2, L/2]`.
"""
function setup_iaw_demo(;
        Nx::Integer = 16,
        Nv::NTuple{3, Integer} = (32, 4, 4),
        P::Integer = 4,
        Te::Real = 1.0,
        Ti::Real = 1 / 3,
        kd::Real = 2π / 16,
        amp::Real = 0.02,
        standing::Bool = true,
        FT::Type = Float64
    )
    L = 2π / kd
    sim = Simulation(
        CPU();
        dim = 1, Nx = Nx, Nv = Nv,
        x_bounds = (-L / 2, L / 2),
        v_bounds = ((-3.0, 3.0), (-2.5, 2.5), (-2.5, 2.5)),
        Bx = 0.0, Te = Te,
        P = P, FT = FT, FTF = FT,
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

    # Standing-wave seed (FLEKS default): n = 1 + amp * sin(kx), u_x = 0.
    # Traveling-wave option (`standing = false`): shifted Maxwellian with u_x = c_s * δn.
    for b in 1:mgr.n_active
        ix = coords[1, b]
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:P
            x = grid.xmin + (ix - 1) * grid.dx + 0.5 * (ξ[α] + 1) * grid.dx
            n_loc = standing ? (1 + amp * sin(kd * x)) : (1 + amp * cos(kd * x))
            u_loc = standing ? 0.0 : cs * amp * cos(kd * x)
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

"Indices of local maxima of `y(t)` for `t >= fit_from` (standing-wave envelope peaks)."
function _envelope_peaks(t, y; fit_from::Real = 4.0)
    peaks = Int[]
    for i in 2:(length(y) - 1)
        t[i] >= fit_from || continue
        if y[i] > y[i - 1] && y[i] >= y[i + 1]
            push!(peaks, i)
        end
    end
    return peaks
end

"""
    run_demo_iaw(; n_steps=2500, dt=0.02, frame_every=25, fit_from=4.0, kwargs...)

Advance the IAW and return the space-time density perturbation, the L2-norm
history, the standing-wave envelope peaks, and the exponential fit.
"""
function run_demo_iaw(;
        n_steps::Integer = example_steps(2500),
        dt::Real = 0.02,
        frame_every::Integer = 25,
        fit_from::Real = 4.0,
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

    # Fit the standing-wave envelope peaks (skipping the initial transient).
    peaks = _envelope_peaks(times, l2; fit_from = fit_from)
    fit = length(peaks) >= 2 ? _logfit(times[peaks], l2[peaks]) : (; rate = NaN, amplitude = NaN)
    omega_fit = length(peaks) >= 2 ?
        π * (length(peaks) - 1) / (times[peaks[end]] - times[peaks[1]]) : NaN

    print_timer(stdout, sim.timer)
    return (;
        sim = sim, x = xs,
        t = frame_times,
        dn = frames,               # dn[k] = n(x, t[k])
        times = times, l2 = l2,
        peak_times = times[peaks], peak_l2 = l2[peaks],
        gamma_fit = fit.rate, A_fit = fit.amplitude,
        omega_fit = omega_fit,
        gamma_ref = -0.0932,       # Analytical / FLEKS / Hybrid-VPIC reference
        omega_ref = 0.5968,        # Analytical kinetic dispersion root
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
        println("  fitted frequency omega_r = $(round(res.omega_fit, digits = 4)) (theory: $(res.omega_ref))")
        println("  fitted damping   gamma   = $(round(res.gamma_fit, digits = 4)) (FLEKS/theory: $(res.gamma_ref))")
    end
end
