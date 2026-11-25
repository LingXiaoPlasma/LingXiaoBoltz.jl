using Test
using LingXiaoBoltz

@testset "Normalization" begin
    units = HybridUnits() # Default solar wind values

    @test units.B0 ≈ 1.0e-9
    @test units.n0 ≈ 5.0e6
    @test units.vA ≈ units.B0 / sqrt(4π * 1.0e-7 * units.n0 * units.m_i)
    @test units.Omega_ci ≈ units.q_i * units.B0 / units.m_i
    @test units.di ≈ units.vA / units.Omega_ci

    # Roundtrip conversions
    v_si = 4.5e5 # 450 km/s solar wind
    v_norm = to_normalized_velocity(v_si, units)
    @test to_si_velocity(v_norm, units) ≈ v_si

    x_si = 1.0e6
    x_norm = to_normalized_length(x_si, units)
    @test to_si_length(x_norm, units) ≈ x_si

    t_si = 10.0
    t_norm = to_normalized_time(t_si, units)
    @test to_si_time(t_norm, units) ≈ t_si

    B_si = 5.0e-9
    B_norm = to_normalized_B(B_si, units)
    @test to_si_B(B_norm, units) ≈ B_si

    E_si = 1.0e-3
    E_norm = to_normalized_E(E_si, units)
    @test to_si_E(E_norm, units) ≈ E_si

    n_si = 1.0e7
    n_norm = to_normalized_density(n_si, units)
    @test to_si_density(n_norm, units) ≈ n_si
end
