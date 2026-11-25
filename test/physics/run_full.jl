# ==============================================================================
# Full-resolution runner for the linear physics decks.
#
#     julia --project=. test/physics/run_full.jl
#
# Runs every deck at the `full` tier and prints the measured values in the form
# published in `docs/src/physics_decks.md`. Not part of `Pkg.test()` (the CI
# suite runs the `ci` tier); the weekly `physics-full` CI job executes this file.
# ==============================================================================

ENV["LINGXIAODG_PHYSICS_TIER"] = get(ENV, "LINGXIAODG_PHYSICS_TIER", "full")

using LingXiaoBoltz
using KernelAbstractions
using LinearAlgebra

const PHYS_DIR = @__DIR__
include(joinpath(PHYS_DIR, "harness.jl"))
include(joinpath(PHYS_DIR, "manifest.jl"))
include(joinpath(PHYS_DIR, "reference.jl"))
include(joinpath(PHYS_DIR, "deck_iaw.jl"))
include(joinpath(PHYS_DIR, "deck_pcai.jl"))

println("tier = ", physics_tier())

# ---- iaw ---------------------------------------------------------------------
let
    ref = IAW_DECK
    rc = run_iaw(; Te = ref.Te, Ti = ref.Ti_cold)
    hc = rc.hist
    fc = fit_mode(
        [x.t for x in hc],
        [complex(x.n_amp * cos(x.n_phase), x.n_amp * sin(x.n_phase)) for x in hc];
        t1 = 6.0, t2 = rc.spec.t_end - 2.0
    )
    rk = run_iaw(; Te = ref.Te, Ti = ref.Ti)
    hk = rk.hist
    fk = fit_mode(
        [x.t for x in hk],
        [complex(x.n_amp * cos(x.n_phase), x.n_amp * sin(x.n_phase)) for x in hk];
        t1 = 6.0, t2 = rk.spec.t_end - 2.0
    )
    kcs = ref.kd * sqrt(ref.Te)
    println(
        deck_report(
            :iaw;
            omega_cold_over_kcs = fc.omega / kcs,
            omega_shift = fk.omega / fc.omega,
            gamma_over_omega = fk.gamma / fk.omega
        )
    )
end

# ---- pcai --------------------------------------------------------------------
let
    ref = PCAI_DECK
    res = run_pcai()
    h = res.hist
    f = fit_mode(
        [x.t for x in h], complex.([hypot(x.ap, x.am) for x in h], 0.0);
        t1 = 8.0, t2 = res.spec.t_end - 2.0
    )
    println(
        deck_report(
            :pcai;
            gamma_over_omegaci = f.gamma,
            reference = ref.reference.gamma_over_omegaci,
            r2 = f.r2_amp,
            growth = hypot(h[end].ap, h[end].am) / hypot(h[1].ap, h[1].am),
            helicity = h[end].am / h[end].ap,
            dTperp = res.diag1.T_perp - res.diag0.T_perp,
            dE_tot = res.budget1.E_tot / res.budget0.E_tot - 1
        )
    )

    res_iso = run_pcai(isotropic = true)
    hi = res_iso.hist
    println(
        deck_report(
            :pcai_iso;
            growth = hypot(hi[end].ap, hi[end].am) / hypot(hi[1].ap, hi[1].am)
        )
    )
end
