using Test
using KernelAbstractions
using VlasovDG

# ==============================================================================
# Degree-parametrized CFL alleviation (Phase 12, M48) — criterion only
#
# Written BEFORE the code is converted, following the lesson of the IMEX pass: a
# pattern sweep that returns no hits does not prove a file degree-clean; only a
# P != 4 run does.
#
# Criterion: `classify_velocity_shells` partitions velocity *blocks* into core and
# tail shells by block speed.  That is a block-level property, so the partition must
# be identical at every degree — the nodal count inside a block cannot change which
# block it is.  Any residual literal-4 loop inside the classifier shows up here as a
# P-dependent shell count.
#
# NOT covered by this file: the six `@kernel`/`@localmem (4,4,4,4)` pairs and
# `lagrange4(::SVector{4})`.  They still require a parse-time macro instantiation
# (`@_cfl_kernels P`, P in 2..5) and are the remaining half of M48.
# ==============================================================================

"""Block-level shell partition, independent of the fields the struct may carry."""
function shell_partition(grid, pool, mgr)
    s = classify_velocity_shells(grid, pool, mgr; r_core = 1.5)
    # VelocityShells(core_dev, tail_dev, length(core), length(tail), r_core)
    return (getfield(s, 3), getfield(s, 4))
end

@testset "CFL shell classification is degree-independent" begin
    @testset "1D3V" begin
        parts = Dict{Int, Tuple{Int, Int}}()
        for P in (3, 4, 5)
            backend = CPU()
            grid, pool, fields, mgr = create_dense_grid_1d3v(
                backend;
                Nx = 2,
                Nv = (4, 4, 4),
                x_bounds = (0.0, 2.0),
                v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)),
                FT = Float64,
                FTF = Float64,
                P = P
            )
            @test size(pool.f, 1) == P
            parts[P] = shell_partition(grid, pool, mgr)
            @test sum(parts[P]) == mgr.n_active
        end
        @test parts[3] == parts[4] == parts[5]
    end

    @testset "2D3V" begin
        parts = Dict{Int, Tuple{Int, Int}}()
        for P in (3, 4, 5)
            backend = CPU()
            grid, pool, fields, mgr = create_dense_grid_2d3v(
                backend;
                Nx = 2,
                Ny = 2,
                Nv = (4, 4, 4),
                x_bounds = (0.0, 2.0),
                y_bounds = (0.0, 2.0),
                v_bounds = ((-6.0, 6.0), (-6.0, 6.0), (-6.0, 6.0)),
                FT = Float64,
                FTF = Float64,
                P = P
            )
            @test size(pool.f, 1) == P
            parts[P] = shell_partition(grid, pool, mgr)
            @test sum(parts[P]) == mgr.n_active
        end
        @test parts[3] == parts[4] == parts[5]
    end
end
