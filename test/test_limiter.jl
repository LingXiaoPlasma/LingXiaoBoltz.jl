using Test
using KernelAbstractions
using VlasovDG

@testset "Zhang-Shu Positivity Limiter" begin
    backend = CPU()
    basis = gll_basis4(Float64)
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = 1,
        Nv = (1, 1, 1),
        x_bounds = (0.0, 1.0),
        v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        FT = Float64,
        FTF = Float64
    )

    w = basis.w
    # 1. Smooth positive profile: limiter must not modify values
    pool.f .= 1.0
    for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
        pool.f[β, γ, δ, α, 1] = 1.0 + 0.1 * (basis.ξ[β] + basis.ξ[γ])
    end
    f_orig = copy(pool.f)
    zhang_shu_limiter!(pool, basis, 1)
    @test pool.f ≈ f_orig atol = 1.0e-14

    # 2. Gibbs undershoot: dip below zero with positive average
    # Create a profile where f dips to -0.5 at one node, but average is positive
    pool.f .= 1.0
    pool.f[1, 1, 1, 1, 1] = -0.5

    # Compute original integral over the element
    integral_before = sum(
        w[β] * w[γ] * w[δ] * w[α] * pool.f[β, γ, δ, α, 1]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
    )
    @test minimum(pool.f) < 0.0

    zhang_shu_limiter!(pool, basis, 1)

    # Nodal positivity
    @test minimum(pool.f) >= 0.0

    # Exact conservation of element integral
    integral_after = sum(
        w[β] * w[γ] * w[δ] * w[α] * pool.f[β, γ, δ, α, 1]
            for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
    )
    @test integral_after ≈ integral_before atol = 1.0e-14
end
