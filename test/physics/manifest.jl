# ==============================================================================
# Deck manifest (Phase 16, M80) — the single source of truth for the physics
# decks: parameters, frozen reference values and tolerances.
#
# `measured` fields are the numbers observed at the `ci` tier on the commit that
# introduced the deck. They are printed by the tests and published in
# `docs/src/physics_decks.md`; a change to them is a physics change and must be
# justified in the PR that moves them.
# ==============================================================================

"""
    IAW_DECK

Ion acoustic wave deck. `T_e/T_i = 12.5` puts the ion response at
`ζ = √(T_e/2T_i) = 2.5`: the mode is still oscillatory with a few-percent
Landau rate. `T_i_cold = 0.01` (`T_e/T_i = 100`) is the cold-ion limit, where
the frequency must approach the fluid value `k c_s`.
"""
const IAW_DECK = (
    name = "iaw",
    kd = 2π / 16,
    Te = 1.0,
    Ti = 0.08,            # T_e/T_i = 12.5, ζ = 2.5
    Ti_cold = 0.01,       # T_e/T_i = 100, fluid limit / damping floor
    amp = 0.02,
    measured = (
        omega_over_kcs_cold = 1.02,
        omega_over_kcs = 1.152,
        gamma_over_omega = -0.0088,
        mass_drift = 2.5e-9,
    ),
    tol = (
        omega_cold = 0.06,          # |ω/(k c_s) - 1| in the cold limit
        omega_shift = (1.04, 1.25), # ω(T_i)/ω(T_i→0), the kinetic upshift
        gamma_max = 0.05,           # |γ|/ω must stay a small damping rate
    ),
)

"""
    PCAI_DECK

Proton cyclotron anisotropy instability deck (FLEKS `tests/pcai` parameters).
`gamma_over_omegaci = 0.1621` and `omega_over_omegaci = 0.5805` are the
PlasmaBO roots at the translated SI parameters and reproduce the FLEKS value
0.162 quoted in that deck's README.
"""
const PCAI_DECK = (
    name = "pcai",
    kd = 2π / 10.5,
    beta_par = 1.0,
    anisotropy = 3.0,
    amp = 1.0e-4,
    reference = (; omega_over_omegaci = 0.5805, gamma_over_omegaci = 0.1621),
    measured = (; gamma_over_omegaci = 0.1547, amp_growth = 74.8),
    tol = (
        gamma_rel = 0.2,     # |γ_meas - γ_ref| / γ_ref
        r2_min = 0.99,        # exponential-window quality
        amp_growth_min = 20.0,
        helicity_max = 1.0e-3,
        energy_rel = 0.05,
        control_growth_max = 3.0,
    ),
)

"""
    WHISTLER_DECK

Right-hand parallel-propagating Hall-whistler dispersion deck (Phase 16, M83).
Tests the Hall term `(J × B)/n` across multiple `k d_i` values against the exact
cold-ion Hall-MHD dispersion root `ω(k, m_e)`, plus the finite electron-inertia
(`electron_model = :inertial`) frequency down-shift.
"""
const WHISTLER_DECK = (
    name = "whistler",
    kds_ci = (0.3, 0.45),
    kds_full = (0.15, 0.3, 0.45),
    beta = 0.02,
    amp = 1.0e-4,
    electron_mass_test = 0.5,
    tol = (
        omega_rel = 0.05,
        gamma_over_omega_max = 0.02,
        helicity_max = 0.05,
    ),
)

"""
    IAW_ADIABATIC_DECK

Adiabatic electron closure variant of the `iaw` deck (`P_e = T_e n^{γ_e}`,
`c_s = √(γ_e T_e)`), validating the √(5/3) sound-speed upshift relative to the
isothermal closure (Phase 16, M84).
"""
const IAW_ADIABATIC_DECK = (
    name = "iaw_adiabatic",
    kd = 2π / 16,
    Te = 1.0,
    Ti_cold = 0.01,
    gamma_e = 5 / 3,
    amp = 0.02,
    tol = (
        omega_cold = 0.06,
        ratio_rel = 0.05,
    ),
)

"""
    RESISTIVE_DECK

Resistive magnetic-diffusion deck (`∂_t B = η ∇²B`, `γ = -η k²`, `ω = 0`;
Phase 16, M84).
"""
const RESISTIVE_DECK = (
    name = "resistive",
    kd = 2π / 10.0,
    eta = 0.05,
    amp = 1.0e-3,
    tol = (
        gamma_rel = 0.05,
        omega_max = 1.0e-3,
    ),
)

"""
    BIPOLAR_DECK

Ambipolar / bipolar electric-field deck (`E_x = -(T_e/n) ∂_x n` for `B = 0, u = 0`;
Phase 16, M84).
"""
const BIPOLAR_DECK = (
    name = "bipolar",
    kd = 2π / 16,
    Te = 1.0,
    amp = 0.05,
    tol = (
        rel_err = 0.02,
    ),
)

"""
    ZEROCURRENT_DECK

Unperturbed neutral uniform-plasma equilibrium control (`B = 0`, `u = 0`;
Phase 16, M84).
"""
const ZEROCURRENT_DECK = (
    name = "zerocurrent",
    Nx = 4,
    Te = 0.5,
    Ti = 0.5,
    t_end = 2.0,
    tol = (
        B_max = 1.0e-12,
        E_max = 1.0e-11,
        u_max = 1.0e-11,
    ),
)
