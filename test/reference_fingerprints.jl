using Test
using KernelAbstractions
using VlasovDG

# ==============================================================================
# Reference fingerprints (Phase 12, Milestone 49)
#
# A tiny, fast regression net for the default configuration (`P = 4`, isothermal
# electrons, periodic, no collisions, no MPI).  During Phase 11 every degree
# conversion was verified by comparing `sum(pool.f)` before and after the change;
# this file turns that ad-hoc check into a gate.
#
# The tolerances are `rtol = 1e-14`: any change to the discretisation, the RK
# coefficients or the field solver moves these sums far beyond round-off, while a
# pure refactor leaves them bitwise identical.
# ==============================================================================

@testset "Reference fingerprints (P = 4)" begin
    # 3D3V hybrid step, uniform initial state, three steps.
    sim = Simulation(
        CPU(); dim = 3, Nx = 3, Ny = 2, Nz = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 3.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    sim.pool.f .= 0.1
    for _ in 1:3
        step!(sim; dt = 1.0e-3)
    end
    @test isapprox(sum(sim.pool.f), 39321.599999999977; rtol = 1.0e-14)
    @test isapprox(sum(sim.fields.n), 4915.1999999999953; rtol = 1.0e-14)
    @test abs(sum(sim.fields.ux)) < 1.0e-12

    # 1D3V hybrid step, two steps on a uniform state.
    sim1 = Simulation(
        CPU(); dim = 1, Nx = 8, Nv = 4, x_bounds = (0.0, 1.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    sim1.pool.f .= 0.1
    for _ in 1:2
        step!(sim1; dt = 1.0e-3)
    end
    @test isapprox(sum(sim1.pool.f), 13068.17595121617; rtol = 1.0e-14)
    @test isapprox(sum(sim1.fields.n), 204.59560905446318; rtol = 1.0e-14)

    # 2D3V hybrid step, two steps on a uniform state.
    sim2 = Simulation(
        CPU(); dim = 2, Nx = 4, Ny = 4, Nv = 2,
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))
    )
    sim2.pool.f .= 0.1
    for _ in 1:2
        step!(sim2; dt = 1.0e-3)
    end
    @test isapprox(sum(sim2.pool.f), 13107.199999999983; rtol = 1.0e-14)
    @test isapprox(sum(sim2.fields.n), 1638.3999999999996; rtol = 1.0e-14)
end

# M52b slice: a partition covering the whole domain must reproduce the undecomposed
# grid and trajectory bitwise.  This is the degenerate case of the distributed path,
# so it guards the local-subdomain allocation before any multi-rank work lands.
@testset "Partitioned construction matches the undecomposed grid" begin
    kw = (; dim = 3, Nx = 3, Ny = 2, Nz = 2, Nv = (2, 2, 2),
        x_bounds = (0.0, 3.0), y_bounds = (0.0, 2.0), z_bounds = (0.0, 2.0),
        v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)))

    plain = Simulation(CPU(); kw...)
    part = create_domain_partition_3d(0, 1, 1, 1, 3, 2, 2)
    dist = Simulation(CPU(); kw..., partition = part)

    @test size(dist.pool.f) == size(plain.pool.f)
    @test dist.grid.xmin == plain.grid.xmin
    @test dist.grid.dx == plain.grid.dx

    for s in (plain, dist)
        s.pool.f .= 0.1
        for _ in 1:3
            step!(s; dt = 1.0e-3)
        end
    end
    @test dist.pool.f == plain.pool.f
    @test dist.fields.n == plain.fields.n
end
