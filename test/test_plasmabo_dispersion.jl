using Test
using PlasmaBO: PlasmaBO, BOHH, BiMaxwellian, DispersionProblem, Electron, Plasma,
    Population, Wavevector, solve
using LingXiaoBoltz

@testset "Linear Kinetic Dispersion with PlasmaBO.jl" begin
    # Reference space plasma parameters
    n0 = 1.0e7          # 10 cm^-3 (m^-3)
    B0 = 1.0e-8         # 10 nT (T)
    T_eV = 10.0         # 10 eV thermal temperature

    p = Population(PlasmaBO.Proton, BiMaxwellian; n = n0, T = T_eV)
    e = Population(Electron, BiMaxwellian; n = n0, T = T_eV)

    mu0 = 4π * 1.0e-7
    mp = 1.67262192369e-27
    q_e = 1.602176634e-19

    v_A = B0 / sqrt(mu0 * n0 * mp)
    Omega_ci = q_e * B0 / mp
    d_i = v_A / Omega_ci

    # 1. Long-wavelength Alfvén mode (k * d_i << 1)
    k_low = 0.05 / d_i
    plasma = Plasma(p, e; B0 = [0.0, 0.0, B0])
    sol_low = solve(DispersionProblem(plasma, Wavevector(0.0, k_low)), BOHH()).omega

    # Filter weakly-damped positive-frequency roots
    alfven_roots = [r for r in sol_low if real(r) > 0 && abs(imag(r)) < 0.1 * real(r)]
    @test !isempty(alfven_roots)

    sort!(alfven_roots, by = r -> abs(real(r) - k_low * v_A))
    best_root = alfven_roots[1]

    omega_ideal = k_low * v_A
    omega_num = real(best_root)
    gamma_num = imag(best_root)

    # Matches ideal Alfvén phase speed within thermal/Hall corrections (< 5%)
    @test abs(omega_num - omega_ideal) / omega_ideal < 0.05
    # Weakly damped mode
    @test abs(gamma_num) / omega_num < 0.01

    # 2. Conversion to normalized LingXiaoBoltz hybrid units
    # In LingXiaoBoltz, Omega_ci = 1, v_A = 1, d_i = 1
    omega_norm = omega_num / Omega_ci
    k_norm = k_low * d_i
    v_phase_norm = omega_norm / k_norm

    @test isapprox(v_phase_norm, 1.0; atol = 0.05)
end
