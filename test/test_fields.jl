using Test
using KernelAbstractions
using VlasovDG

@testset "1D DG-GLL Field Derivatives & Ohm Solver" begin
    backend = CPU()
    FT = Float64
    basis = gll_basis4(FT)

    Nx = 8
    L = 2π
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = (1, 1, 1),
        x_bounds = (0.0, L),
        v_bounds = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
        FT = FT,
        FTF = FT,
        Bx = 1.0,
        periodic_x = true
    )

    # Coordinates of each spatial node:
    dx = L / Nx
    ξ = basis.ξ
    x_nodes = zeros(4, Nx)
    for ix in 1:Nx, α in 1:4
        x_nodes[α, ix] = (ix - 1) * dx + (ξ[α] + 1) * 0.5 * dx
    end

    # 1. Test DG spatial derivative of sin(x): d/dx sin(x) = cos(x)
    k = 1.0
    u_sin = sin.(k .* x_nodes)
    du_num = similar(u_sin)
    spatial_derivative_gll!(du_num, u_sin, basis, grid.dx_inv; periodic = true)
    du_exact = k .* cos.(k .* x_nodes)

    # 4th order accurate GLL derivative with Nx=8 gives error ~ 0.0038 < 0.005
    @test all(isapprox.(du_num, du_exact, atol = 0.005))

    # 2. Test Generalized Ohm's Law
    # Set n = 1, u = 0, B = (1, sin(x), cos(x))
    fields.n .= 1.0
    fields.ux .= 0.0
    fields.uy .= 0.0
    fields.uz .= 0.0
    fields.By .= sin.(x_nodes)
    fields.Bz .= cos.(x_nodes)

    compute_ohm_electric_field!(fields, basis, grid.dx_inv; Te = 0.0, eta = 0.0, periodic = true)

    # Hall term with Bx = 1:
    # Ey = Jz Bx / n = (dBy/dx) * 1 ≈ cos(x)
    # Ez = -Jy Bx / n = (dBz/dx) * 1 ≈ -sin(x)
    @test all(isapprox.(fields.Ey, cos.(x_nodes), atol = 0.005))
    @test all(isapprox.(fields.Ez, -sin.(x_nodes), atol = 0.005))
end
