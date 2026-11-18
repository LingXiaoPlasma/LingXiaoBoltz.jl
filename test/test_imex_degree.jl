using Test
using KernelAbstractions
using LingXiaoDG
using LingXiaoDG.IMEX

# ==============================================================================
# Degree-parametrized IMEX operator partitioning (Phase 12, M48)
#
# The implicit/explicit split is a property of the *operator*, not of the basis:
#   F_exp (spatial advection) + F_imp (velocity acceleration) must equal the total
#   RHS to machine precision at every degree.  This is the strongest available check
#   that the IMEX path really follows P, because the identity holds exactly (the two
#   halves are complementary parts of one operator) rather than up to a discretisation
#   error that could hide a wrong node count.
#
# Covers 1D3V and 2D3V.  Verified at P = 3, 4, 5: the identity holds to 5e-14 at every
# degree in both dimensions.  The residual
# literal-4 node indices lived in the `f_arr`/`f_stage` brackets of the spatial and
# velocity upwind terms — note that they sat on the same lines as an already-converted
# `winv[length(basis.ξ)]`, which is why a pattern sweep alone could not prove the job
# done.  `coords[4, b]`, `neighbors[4, b]` and the ARK tableau entries are *not* node
# indices and are deliberately left at 4.
# ==============================================================================

@testset "IMEX operator partitioning is degree-independent" begin
    @testset "1D3V (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        basis = gll_basis(Val(P), Float64)
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 2,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64,
            FTF = Float64,
            Bx = 1.5,
            P = P
        )

        # The pool must be sized by the degree, not by the default four nodes.
        @test size(pool.f, 1) == P
        @test size(fields.By, 1) == P
        @test length(basis.ξ) == P

        fields.By .= 1.2
        fields.Bz .= -0.8
        fields.Ex .= 0.3
        fields.Ey .= -0.4
        fields.Ez .= 0.5

        coords = Array(pool.block_coords)
        for b in 1:mgr.n_active
            ivx, ivy, ivz = coords[2, b], coords[3, b], coords[4, b]
            for α in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * ((ivx - 1) + 0.5 * (basis.ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * ((ivy - 1) + 0.5 * (basis.ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * ((ivz - 1) + 0.5 * (basis.ξ[δ] + 1))
                pool.f[β, γ, δ, α, b] = exp(-(vx^2 + vy^2 + vz^2))
            end
        end

        rhs_tot = zeros(Float64, size(pool.f))
        vlasov_dg_rhs!(pool, fields, basis, grid, mgr.n_active)
        rhs_tot .= pool.rhs

        rhs_exp = zeros(Float64, size(pool.f))
        imex_spatial_advection_rhs_1d!(rhs_exp, pool.f, pool, grid, basis, mgr.n_active)

        rhs_imp = zeros(Float64, size(pool.f))
        imex_velocity_acceleration_rhs_1d!(
            rhs_imp, pool.f, fields, pool, grid, basis, mgr.n_active
        )

        diff = maximum(abs, (rhs_exp .+ rhs_imp) .- rhs_tot)
        @test diff < 5.0e-14
    end

    @testset "2D3V (P = $P)" for P in (3, 4, 5)
        backend = CPU()
        basis = gll_basis(Val(P), Float64)
        grid, pool, fields, mgr = create_dense_grid_2d3v(
            backend;
            Nx = 2,
            Ny = 2,
            Nv = (1, 1, 1),
            x_bounds = (0.0, 2.0),
            y_bounds = (0.0, 2.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = Float64,
            FTF = Float64,
            P = P
        )

        @test size(pool.f, 1) == P
        @test size(fields.Bx, 1) == P
        @test length(basis.ξ) == P

        fields.Bx .= 1.0
        fields.By .= -0.5
        fields.Bz .= 1.2
        fields.Ex .= 0.2
        fields.Ey .= -0.3
        fields.Ez .= 0.4

        for b in 1:mgr.n_active
            for ay in 1:P, ax in 1:P, δ in 1:P, γ in 1:P, β in 1:P
                vx = grid.vmin[1] + grid.dv[1] * (0.5 * (basis.ξ[β] + 1))
                vy = grid.vmin[2] + grid.dv[2] * (0.5 * (basis.ξ[γ] + 1))
                vz = grid.vmin[3] + grid.dv[3] * (0.5 * (basis.ξ[δ] + 1))
                pool.f[β, γ, δ, ax, ay, b] = exp(-(vx^2 + vy^2 + vz^2))
            end
        end

        rhs_tot = zeros(Float64, size(pool.f))
        vlasov_dg_rhs_2d!(pool, fields, basis, grid, mgr.n_active)
        rhs_tot .= pool.rhs

        rhs_exp = zeros(Float64, size(pool.f))
        imex_spatial_advection_rhs_2d!(rhs_exp, pool.f, pool, grid, basis, mgr.n_active)

        rhs_imp = zeros(Float64, size(pool.f))
        imex_velocity_acceleration_rhs_2d!(
            rhs_imp, pool.f, fields, pool, grid, basis, mgr.n_active
        )

        diff = maximum(abs, (rhs_exp .+ rhs_imp) .- rhs_tot)
        @test diff < 5.0e-14
    end
end

# The 2D implicit velocity stage sized its LU cache for 16 spatial nodes per block,
# correct only at P = 4: a 2D IMEX step at P = 5 failed with a BoundsError (found in
# Phase 14, M73).  Exercise the full 2D step at every degree.
@testset "2D3V IMEX hybrid step runs at P = $P" for P in (3, 4, 5)
    sim = Simulation(
        CPU(); dim = 2, Nx = 2, Ny = 2, Nv = 2, P = P,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    sim.pool.f .= 0.1
    sim.fields.By .= 0.3
    m0 = sum(sim.pool.f)
    imex_ark2_hybrid_step_2d!(sim.pool, sim.fields, sim.basis, sim.grid, sim.mgr; dt = 1.0e-3)
    @test all(isfinite, sim.pool.f)
    @test isapprox(sum(sim.pool.f), m0; rtol = 1.0e-2)
end
