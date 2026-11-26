# ==============================================================================
# Reference bridge to PlasmaBO.jl.
#
# Decks are specified in LingXiaoBoltz hybrid units (`v_A = Ω_ci = d_i = m_i = 1`,
# `B_0 = n_0 = 1`); PlasmaBO takes SI densities, eV temperatures and Tesla. The
# conversion lives here and is itself tested: the PCAI testset asserts that the
# bridge reproduces FLEKS's published γ/Ω_ci = 0.162 at the FLEKS parameters.
#
# PlasmaBO's solver is magnetised (`B_0 = 0` is singular inside its Bessel
# expansion), so the unmagnetised `iaw` deck does not use it; that deck gates
# against the analytic fluid limit and the kinetic frequency upshift instead.
# ==============================================================================

using PlasmaBO: PlasmaBO, BOHH, BiMaxwellian, DispersionProblem, Electron, Plasma,
    Population, Wavevector, solve

const REF_MU0 = 4π * 1.0e-7
const REF_MP = 1.67262192369e-27
const REF_QE = 1.602176634e-19

"""
    reference_units(; n0=1e7, B0=1e-8) -> NamedTuple

SI scales of one hybrid unit: `(; vA, Oci, di, TeV)` where `TeV(T)` maps a
normalized temperature (units of `m_i v_A²`) to eV.
"""
function reference_units(; n0 = 1.0e7, B0 = 1.0e-8)
    vA = B0 / sqrt(REF_MU0 * n0 * REF_MP)
    Oci = REF_QE * B0 / REF_MP
    di = vA / Oci
    TeV = T -> T * REF_MP * vA^2 / REF_QE
    return (; vA = vA, Oci = Oci, di = di, TeV = TeV, n0 = n0, B0 = B0)
end

"""
    plasmabo_roots(species, B0, kz; units) -> Vector{ComplexF64}

PlasmaBO roots in hybrid units (`ω/Ω_ci`).
"""
function plasmabo_roots(species, B0, kz; units)
    plasma = Plasma(species...; B0 = [0.0, 0.0, B0])
    sol = solve(DispersionProblem(plasma, Wavevector(0.0, kz)), BOHH())
    return sol.omega ./ units.Oci
end

"""
    plasmabo_pcai(; kd=2π/10.5, beta_par=1, anisotropy=3, kz_sign=1) -> NamedTuple

The growing proton-cyclotron root of the `pcai` deck, in hybrid units.
Returns `(; omega, gamma, units)`.
"""
function plasmabo_pcai(; kd = 2π / 10.5, beta_par = 1.0, anisotropy = 3.0)
    u = reference_units()
    t_par = Float64(beta_par) / 2
    t_perp = t_par * Float64(anisotropy)
    k = Float64(kd) / u.di
    species = [
        Population(PlasmaBO.Proton, BiMaxwellian; n = u.n0, T_para = u.TeV(t_par), T_perp = u.TeV(t_perp)),
        Population(Electron, BiMaxwellian; n = u.n0, T = u.TeV(0.01)),
    ]
    roots = plasmabo_roots(species, u.B0, k; units = u)
    best = nothing
    for w in roots
        real(w) <= 0 && continue
        imag(w) > 0 || continue
        if best === nothing || imag(w) > imag(best)
            best = w
        end
    end
    best === nothing && error("plasmabo_pcai: no growing root at kd=$kd")
    return (; omega = real(best), gamma = imag(best), units = u)
end
