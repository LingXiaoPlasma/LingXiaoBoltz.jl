using Test
using LingXiaoBoltz

@isdefined(include_example) || include(joinpath(@__DIR__, "test_utils.jl"))
const _ExLandau = include_example("demo_landau_damping.jl")
using ._ExLandau: setup_landau_damping

# Linear Landau damping at k = 0.5, theory γ = -0.1533. The limiter is off so that a step above
# the stability limit fails loudly instead of being clipped into a wrong rate.
@testset "Landau damping rate" begin
    sim = setup_landau_damping(; alpha = 1.0e-3, Nx = 12, Nv = (24, 1, 1))
    dt = compute_vlasov_dt(sim.grid, sim.fields, sim.basis; c_cfl = sim.cfl)
    w = sim.basis.w
    energy() = sum(w[a] * sim.fields.Ex[a, i]^2 for i in axes(sim.fields.Ex, 2), a in 1:4)
    t = [0.0]
    logW = [log(energy())]
    while sim.t < 20
        step!(sim; dt, apply_limiter = false)
        push!(t, sim.t)
        push!(logW, log(energy()))
    end
    peaks = [i for i in 2:(length(logW) - 1) if logW[i - 1] < logW[i] >= logW[i + 1] && t[i] > 2]
    rate = ([ones(length(peaks)) t[peaks]] \ logW[peaks])[2] / 2
    @test rate ≈ -0.1533 rtol = 0.03
end
