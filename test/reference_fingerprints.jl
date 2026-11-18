using Test
using KernelAbstractions
using LingXiaoDG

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

# Phase 14 (M64-M68): a uniform state is a fixed point of the coupled step, so the
# fingerprints above cannot see a change to the field/particle coupling or a stencil
# race.  These use a smooth non-uniform state.  The pre-Phase-14 code gives values that
# differ by 1e-5 (sum f^2) to 3e-1 (sum Ex^2, 1D) relative.
# Smooth non-uniform hybrid state: drifting, density-modulated Maxwellian with a transverse
# magnetic perturbation.  Every coupling term (moments, Ohm, Hall, Faraday, Lorentz force)
# is O(1), so a change to the coupled time step moves the fingerprint.
function _fp_smooth!(sim)
    p, F, g, ξ = sim.pool, sim.fields, sim.grid, sim.basis.ξ
    P = length(ξ)
    dim = ndims(p.f) - 4
    c = Array(p.block_coords)
    lo = (g.xmin, dim >= 2 ? g.ymin : 0.0, dim >= 3 ? g.zmin : 0.0)
    h = (g.dx, dim >= 2 ? g.dy : 0.0, dim >= 3 ? g.dz : 0.0)
    node(d, i, a) = lo[d] + h[d] * ((i - 1) + (ξ[a] + 1) / 2)
    phase(si, sn) = sum(d -> node(d, si[d], sn[d]) / d, 1:dim)
    for b in axes(p.f, ndims(p.f)), sn in CartesianIndices(ntuple(_ -> P, dim)), vn in CartesianIndices((P, P, P))
        φ = phase(ntuple(d -> c[d, b], dim), Tuple(sn))
        v = ntuple(d -> g.vmin[d] + g.dv[d] * ((c[dim + d, b] - 1) + (ξ[vn[d]] + 1) / 2), 3)
        u = (0.0, -0.1 * cos(φ), -0.1 * sin(φ))
        p.f[Tuple(vn)..., Tuple(sn)..., b] = (1 + 0.1 * sin(φ)) * exp(-sum((v .- u) .^ 2))
    end
    for I in CartesianIndices(F.By)
        φ = phase(ntuple(d -> I[dim + d], dim), ntuple(d -> I[d], dim))
        F.By[I] = 0.1 * cos(φ)
        F.Bz[I] = 0.1 * sin(φ)
    end
    return sim
end

_fp_sims() = (
    Simulation(CPU(); dim = 1, Nx = 4, Nv = 2, x_bounds = (0.0, 2π), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))),
    Simulation(CPU(); dim = 2, Nx = 3, Ny = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
        v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))),
    Simulation(CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = 2, x_bounds = (0.0, 2π), y_bounds = (0.0, 2π),
        z_bounds = (0.0, 2π), v_bounds = ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0))),
)

@testset "Reference fingerprints, smooth non-uniform state (P = 4)" begin
    expected = (
        (214.95098108105736, 0.0806000538807232, 2.3952481326749373e-5),
        (1488.1069292187728, 0.47981055165004016, 4.107045486263287e-6),
        (7930.452592994313, 2.5575621228809715, 6.302798738750304e-5),
    )
    for (sim, (f2, by2, ex2)) in zip(_fp_sims(), expected)
        _fp_smooth!(sim)
        for _ in 1:3
            step!(sim; dt = 0.01)
        end
        @test isapprox(sum(abs2, sim.pool.f), f2; rtol = 1.0e-12)
        @test isapprox(sum(abs2, sim.fields.By), by2; rtol = 1.0e-12)
        @test isapprox(sum(abs2, sim.fields.Ex), ex2; rtol = 1.0e-12)
    end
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
