# ==============================================================================
# `resistive`, `bipolar`, and `zerocurrent` decks (Phase 16, Milestone 84).
#
# Physics:
#   1. `resistive`: sinusoidal transverse magnetic perturbation B_y(x, 0) = A cos(kx)
#      in a uniform plasma with resistivity η > 0 and B_x = 0 (so the Hall and
#      Alfvén terms vanish). Faraday + resistive Ohm give pure magnetic diffusion
#      ∂_t B_y = η ∂_x² B_y with exact decay rate γ = -η k² and ω = 0.
#   2. `bipolar`: sinusoidal ion density perturbation n(x) = 1 + a cos(kx) in an
#      unmagnetised (B = 0), zero-drift (u = 0) plasma with T_e > 0. The
#      generalised Ohm law reduces to the ambipolar electric field
#      E_x(x) = -(T_e / n(x)) ∂_x n(x) = (T_e a k sin(kx)) / (1 + a cos(kx)).
#   3. `zerocurrent`: uniform neutral Maxwellian plasma with B = 0 and u = 0;
#      must remain quiescent to round-off over multiple ion transit times.
# ==============================================================================

"""
    setup_resistive(; tier, kd=2π/10, eta=0.05, amp=1e-3, t_end=20.0, dt=0.02)

Build the `resistive` magnetic-diffusion deck. Returns `(sim, spec, gamma_ref)`.
"""
function setup_resistive(;
        tier::Symbol = physics_tier(),
        kd::Real = RESISTIVE_DECK.kd,
        eta::Real = RESISTIVE_DECK.eta,
        amp::Real = RESISTIVE_DECK.amp,
        Nx::Union{Nothing, Integer} = nothing,
        Nv::Union{Nothing, NTuple{3, Integer}} = nothing,
        t_end::Union{Nothing, Real} = nothing,
        dt::Real = 0.02
    )
    k = Float64(kd)
    L = 2π / k
    nxe = Nx === nothing ? (tier === :full ? 12 : 8) : Int(Nx)
    nv = Nv === nothing ? (tier === :full ? (8, 8, 8) : (6, 6, 6)) : Nv
    tend = t_end === nothing ? 20.0 : Float64(t_end)
    gamma_ref = -Float64(eta) * k^2

    spec = DeckSpec(
        name = :resistive, tier = tier, Nx = nxe, P = 3, Nv = nv,
        x_bounds = (0.0, L),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
        Bx = 0.0, Te = 0.0, T_par = 0.1, T_perp = 0.1,
        dt = dt, t_end = tend, eta = eta
    )
    sim = build_deck(spec)
    seed_transverse_B!(sim, k, amp; handedness = 1)
    fill_bimaxwellian!(sim; n0 = 1.0, T_par = 0.1, T_perp = 0.1)
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = 0.0, eta = Float64(eta), periodic = true
    )
    return sim, spec, gamma_ref
end

"""
    run_resistive(; kwargs...) -> NamedTuple

Run the `resistive` deck and fit the magnetic decay rate against `γ = -η k²`.
"""
function run_resistive(; kwargs...)
    sim, spec, gamma_ref = setup_resistive(; kwargs...)
    k = 2π / (spec.x_bounds[2] - spec.x_bounds[1])
    hist = run_deck(
        sim, spec;
        measure = (s, t) -> begin
            ap, _ = helicity(s.fields.By, s.fields.Bz, s.basis, s.grid, k)
            (; t = Float64(t), ap_re = real(ap), ap_im = imag(ap), ap = abs(ap))
        end
    )
    ts = [x.t for x in hist]
    aplus = complex.([x.ap_re for x in hist], [x.ap_im for x in hist])
    fit = fit_mode(ts, aplus; t1 = 1.0, t2 = spec.t_end)
    return (; sim, spec, gamma_ref, hist, k, fit)
end

"""
    run_bipolar_check(; kd=BIPOLAR_DECK.kd, Te=BIPOLAR_DECK.Te, amp=BIPOLAR_DECK.amp, Nx=12)

Evaluate the ambipolar electric field `E_x = -(T_e / n) ∂_x n` on a density-modulated
unmagnetised Maxwellian plasma (`B = 0, u = 0`) and return the relative L² error
against the analytic profile `E_x(x) = (T_e a k sin(kx)) / (1 + a cos(kx))`.
"""
function run_bipolar_check(;
        kd::Real = BIPOLAR_DECK.kd,
        Te::Real = BIPOLAR_DECK.Te,
        amp::Real = BIPOLAR_DECK.amp,
        Nx::Integer = 12
    )
    k = Float64(kd)
    L = 2π / k
    spec = DeckSpec(
        name = :bipolar, Nx = Nx, P = 3, Nv = (8, 6, 6),
        x_bounds = (0.0, L),
        v_bounds = ((-2.5, 2.5), (-2.0, 2.0), (-2.0, 2.0)),
        Bx = 0.0, Te = Te, T_par = 0.2, T_perp = 0.2
    )
    sim = build_deck(spec)
    fill_bimaxwellian!(sim; n0 = 1.0, T_par = 0.2, T_perp = 0.2)
    seed_density!(sim, k, amp)
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = Float64(Te), periodic = true
    )

    num_sq = 0.0
    ref_sq = 0.0
    ξ = sim.basis.ξ
    for ix in 1:size(sim.fields.Ex, 2), α in eachindex(ξ)
        x = sim.grid.xmin + (ix - 1) * sim.grid.dx + 0.5 * (ξ[α] + 1) * sim.grid.dx
        w = 0.5 * sim.grid.dx * sim.basis.w[α]
        ex_ref = Float64(Te) * Float64(amp) * k * sin(k * x) / (1.0 + Float64(amp) * cos(k * x))
        ex_num = sim.fields.Ex[α, ix]
        num_sq += w * (ex_num - ex_ref)^2
        ref_sq += w * ex_ref^2
    end
    rel_err = sqrt(num_sq / ref_sq)
    return (; sim, spec, rel_err)
end

"""
    run_zerocurrent(; Nx=ZEROCURRENT_DECK.Nx, Te=ZEROCURRENT_DECK.Te, Ti=ZEROCURRENT_DECK.Ti, t_end=ZEROCURRENT_DECK.t_end)

Advance an unperturbed neutral Maxwellian plasma (`B = 0, u = 0`) and return the
maximum field and drift magnitudes `(; sim, spec, B_max, E_max, u_max)`.
"""
function run_zerocurrent(;
        Nx::Integer = ZEROCURRENT_DECK.Nx,
        Te::Real = ZEROCURRENT_DECK.Te,
        Ti::Real = ZEROCURRENT_DECK.Ti,
        t_end::Real = ZEROCURRENT_DECK.t_end,
        dt::Real = 0.02
    )
    spec = DeckSpec(
        name = :zerocurrent, Nx = Nx, P = 3, Nv = (8, 8, 8),
        x_bounds = (0.0, 10.0),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
        Bx = 0.0, Te = Te, T_par = Ti, T_perp = Ti,
        dt = dt, t_end = t_end
    )
    sim = build_deck(spec)
    fill_bimaxwellian!(sim; n0 = 1.0, T_par = Ti, T_perp = Ti)
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(
        sim.fields, sim.basis, sim.grid.dx_inv;
        Te = Float64(Te), periodic = true
    )
    run_deck(sim, spec; measure = (s, t) -> (; t = Float64(t)))
    B_max = max(maximum(abs, sim.fields.By), maximum(abs, sim.fields.Bz))
    E_max = max(maximum(abs, sim.fields.Ex), maximum(abs, sim.fields.Ey), maximum(abs, sim.fields.Ez))
    u_max = max(maximum(abs, sim.fields.ux), maximum(abs, sim.fields.uy), maximum(abs, sim.fields.uz))
    return (; sim, spec, B_max, E_max, u_max)
end

