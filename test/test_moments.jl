using Test
using KernelAbstractions
using LingXiaoBoltz

@testset "Macroscopic Moment Reductions" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    # 2 spatial cells, 8x8x8 velocity blocks covering [-4, 4]³
    Nx = 2
    Nv = (8, 8, 8)
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, 2.0),
        v_bounds = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)),
        FT = FT,
        FTF = FT
    )

    n_exact = 1.0
    u_exact = (0.5, -0.3, 0.2)
    vth = 0.5
    vth2 = 2 * vth^2
    norm_const = n_exact / ((2π * vth^2)^1.5)

    coords = Array(pool.block_coords)
    ξ = basis.ξ

    for b in 1:mgr.n_active
        ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
        for α in 1:4, δ in 1:4, γ in 1:4, β in 1:4
            vx = grid.vmin[1] + grid.dv[1] * (FT(ivx - 1) + (ξ[β] + 1) * 0.5)
            vy = grid.vmin[2] + grid.dv[2] * (FT(ivy - 1) + (ξ[γ] + 1) * 0.5)
            vz = grid.vmin[3] + grid.dv[3] * (FT(ivz - 1) + (ξ[δ] + 1) * 0.5)

            dist2 = (vx - u_exact[1])^2 + (vy - u_exact[2])^2 + (vz - u_exact[3])^2
            pool.f[β, γ, δ, α, b] = norm_const * exp(-dist2 / vth2)
        end
    end

    compute_moments!(fields, pool, basis, grid, mgr.n_active)

    # Verify density n ≈ 1.0 across all spatial nodes (truncation error ~ 4e-4)
    @test all(isapprox.(fields.n, n_exact, atol = 1.0e-3))
    # Verify bulk velocity u ≈ (0.5, -0.3, 0.2)
    @test all(isapprox.(fields.ux, u_exact[1], atol = 1.0e-3))
    @test all(isapprox.(fields.uy, u_exact[2], atol = 1.0e-3))
    @test all(isapprox.(fields.uz, u_exact[3], atol = 1.0e-3))
end
