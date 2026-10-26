# ==============================================================================
# `pcai` deck — proton cyclotron anisotropy instability (Phase 16, Milestone 82).
#
# Physics: parallel-propagating electromagnetic ion-cyclotron mode driven by
# T_⊥/T_∥ > 1 in a uniform proton plasma with cold fluid electrons. Parameters
# follow the FLEKS deck (`tests/pcai`): β_∥ = 1, T_⊥/T_∥ = 3, k d_i = 2π/10.5,
# γ/Ω_ci = 0.162 (FLEKS / *Key Notes in Plasma Physics* §30.8.1). PlasmaBO at
# the translated SI parameters returns 0.580 + 0.162i, which is what the
# manifest freezes.
#
# FLEKS seeds this from particle noise (`frac = 0`); a DG-Vlasov code has none,
# so the mode is seeded explicitly at δB_⊥/B_0 = 1e-4 in the left-hand
# polarisation, and an isotropic control with the same seed measures the
# numerical growth floor.
# ==============================================================================

"""
    setup_pcai(; tier, kd=2π/10.5, beta_par=1, anisotropy=3, amp=1e-4,
                 handedness=+1, isotropic=false, ...)

Build the `pcai` deck. `isotropic = true` sets `T_⊥ = T_∥` (the "no instability"
control). Returns `(sim, spec)`.
"""
function setup_pcai(;
        tier::Symbol = physics_tier(),
        kd::Real = 2π / 10.5,
        beta_par::Real = 1.0,
        anisotropy::Real = 3.0,
        amp::Real = 1.0e-4,
        handedness::Int = 1,
        isotropic::Bool = false,
        Nx::Union{Nothing, Integer} = nothing,
        Nv::Union{Nothing, NTuple{3, Integer}} = nothing,
        t_end::Union{Nothing, Real} = nothing,
        dt::Real = 0.02
    )
    k = Float64(kd)
    L = 2π / k
    t_par = Float64(beta_par) / 2
    t_perp = isotropic ? t_par : t_par * Float64(anisotropy)
    nxe = Nx === nothing ? (tier === :full ? 8 : 4) : Int(Nx)
    nv = Nv === nothing ? (tier === :full ? (16, 12, 12) : (12, 10, 10)) : Nv
    tend = t_end === nothing ? (tier === :full ? 40.0 : 30.0) : Float64(t_end)

    spec = DeckSpec(
        name = isotropic ? :pcai_isotropic : :pcai, tier = tier, Nx = nxe, P = 3, Nv = nv,
        x_bounds = (0.0, L),
        v_bounds = ((-3.0, 3.0), (-5.0, 5.0), (-5.0, 5.0)),
        Bx = 1.0, Te = 0.0, T_par = t_par, T_perp = t_perp,
        dt = dt, t_end = tend
    )
    sim = build_deck(spec)
    # Seed the eigenmode, not just the magnetic field: the ideal-Alfvén relation
    # δu_⊥ = -δB_⊥ suppresses the stable whistler branch that a pure B seed
    # would also excite (which turns |δB_⊥| into a beat instead of an exponential).
    seed_transverse_B!(sim, k, amp; handedness = handedness)
    fill_bimaxwellian!(
        sim; n0 = 1.0, T_par = t_par, T_perp = t_perp,
        drift_fn = x -> (0.0, -amp * cos(k * x), -handedness * amp * sin(k * x))
    )
    compute_moments!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)
    compute_ohm_electric_field!(sim.fields, sim.basis, sim.grid.dx_inv; Te = 0.0, periodic = true)
    return sim, spec
end

"""
    measure_pcai(sim, t; k) -> NamedTuple

Sample both circular polarisations of the transverse field. The pressure
anisotropy is expensive (a full phase-space reduction), so it is measured at the
endpoints by the driver, not every step.
"""
function measure_pcai(sim, t; k)
    ap, am = helicity(sim.fields.By, sim.fields.Bz, sim.basis, sim.grid, k)
    return (
        t = Float64(t), ap = abs(ap), am = abs(am),
        ap_re = real(ap), ap_im = imag(ap),
        am_re = real(am), am_im = imag(am),
    )
end

"""
    run_pcai(; kwargs...) -> NamedTuple

Run the deck, returning `(; sim, spec, hist, k, diag0, diag1, budget0, budget1)`
where `diag*` are the endpoint `pressure_anisotropy` values.
"""
function run_pcai(; kwargs...)
    sim, spec = setup_pcai(; kwargs...)
    k = 2π / (spec.x_bounds[2] - spec.x_bounds[1])
    d0 = pressure_anisotropy(sim)
    b0 = energy_budget(sim)
    hist = run_deck(sim, spec; measure = (s, t) -> measure_pcai(s, t; k = k))
    d1 = pressure_anisotropy(sim)
    b1 = energy_budget(sim)
    return (; sim, spec, hist, k, diag0 = d0, diag1 = d1, budget0 = b0, budget1 = b1)
end

"""
    pcai_reference(; beta_par=1, anisotropy=3, kd=2π/10.5) -> NamedTuple

Frozen reference values. `gamma_over_omegaci = 0.162` is the FLEKS deck value
and reproduces the PlasmaBO root at the same parameters (validated in the M80
reference testset); `omega_over_omegaci = 0.580` is the same root's real part.
"""
function pcai_reference(; beta_par = 1.0, anisotropy = 3.0, kd = 2π / 10.5)
    return (;
        beta_par = Float64(beta_par),
        anisotropy = Float64(anisotropy),
        kd = Float64(kd),
        gamma_over_omegaci = 0.1621,
        omega_over_omegaci = 0.5805,
    )
end
