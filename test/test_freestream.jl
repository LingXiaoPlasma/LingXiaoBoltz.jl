using Test
using KernelAbstractions
using VlasovDG

@testset "Free-Stream Preservation (f = const)" begin
    backend = CPU()
    for FT in (Float64, Float32)
        grid, pool, fields, mgr = create_dense_grid_1d3v(
            backend;
            Nx = 4,
            Nv = (2, 2, 2),
            x_bounds = (0.0, 4.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            FT = FT,
            FTF = FT,
            Bx = 1.5,
            periodic_x = true,
            periodic_v = true
        )
        basis = gll_basis4(FT)

        # Constant distribution function
        pool.f .= FT(2.5)

        # Inhomogeneous electromagnetic fields
        fields.Ex .= FT(0.3)
        fields.Ey .= FT(-0.7)
        fields.Ez .= FT(0.4)
        fields.By .= FT(0.8)
        fields.Bz .= FT(-1.2)

        vlasov_dg_rhs!(pool, fields, basis, grid, mgr.n_active)
        KernelAbstractions.synchronize(backend)

        tol = FT == Float64 ? 5.0e-14 : 1.0e-5
        max_rhs = maximum(abs, pool.rhs)
        @test max_rhs < tol
    end
end
