using Test
using KernelAbstractions
using LingXiaoBoltz

@testset "PhaseGrid1D3V & PhaseSpacePool1D3V" begin
    backend = CPU()
    Nx = 4
    Nv = (2, 3, 2)
    grid, pool, fields, mgr = create_dense_grid_1d3v(
        backend;
        Nx = Nx,
        Nv = Nv,
        x_bounds = (0.0, 10.0),
        v_bounds = ((-5.0, 5.0), (-6.0, 6.0), (-4.0, 4.0)),
        FT = Float32,
        FTF = Float64,
        periodic_x = true
    )

    total_blocks = Nx * Nv[1] * Nv[2] * Nv[3]
    @test mgr.n_active == total_blocks
    @test size(pool.f) == (4, 4, 4, 4, total_blocks)
    @test size(pool.block_coords) == (4, total_blocks)
    @test size(pool.neighbors) == (8, total_blocks)
    @test size(fields.By) == (4, Nx)

    # Check grid parameters
    @test grid.dx ≈ 10.0 / Nx
    @test grid.dx_inv ≈ inv(grid.dx)
    @test grid.dv[1] ≈ 10.0 / Nv[1]
    @test grid.dv[2] ≈ 12.0 / Nv[2]
    @test grid.dv[3] ≈ 8.0 / Nv[3]

    # Check neighbor connectivity (CPU arrays)
    coords = Array(pool.block_coords)
    nbrs = Array(pool.neighbors)

    xp_ok = true
    xm_ok = true
    vp_ok = true
    vm_ok = true
    for b in 1:total_blocks
        ix, ivx, ivy, ivz = coords[:, b]

        # In periodic x, neighbor must exist and be valid
        nb_xp = nbrs[1, b]
        xp_ok &= nb_xp > 0 && coords[1, nb_xp] == (ix == Nx ? 1 : ix + 1) &&
            coords[2:4, nb_xp] == coords[2:4, b]

        nb_xm = nbrs[2, b]
        xm_ok &= nb_xm > 0 && coords[1, nb_xm] == (ix == 1 ? Nx : ix - 1) &&
            coords[2:4, nb_xm] == coords[2:4, b]

        # Velocity boundaries
        if ivx == Nv[1]
            vp_ok &= nbrs[3, b] == 0
        else
            vp_ok &= coords[2, nbrs[3, b]] == ivx + 1
        end

        if ivx == 1
            vm_ok &= nbrs[4, b] == 0
        else
            vm_ok &= coords[2, nbrs[4, b]] == ivx - 1
        end
    end
    @test xp_ok
    @test xm_ok
    @test vp_ok
    @test vm_ok
end
