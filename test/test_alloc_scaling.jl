using Test
using KernelAbstractions
using VlasovDG

# ==============================================================================
# Phase 12, Milestone 51 — allocation floor
#
# KernelAbstractions allocates a small amount per launch; that is accepted.  What
# must not happen is allocation proportional to the phase-space size.  The gate is
# therefore a *ratio* under 2x grid refinement, not an absolute zero.
#
# Measured on the Phase 11 code (P = 4, dt = 1e-4, after two warm-up calls):
#   1D ssprk3 9600 B, lowstorage 6736 B; 2D 10059/7088 B; 3D 10096/7088 B,
#   all with refinement ratio 1.00.  Degree dependence in 2D ssprk3:
#   7637 B (P=3), 10096 B (P=4), 12816 B (P=5), i.e. ~2.6 kB per degree step from
#   launch overhead, not from grid size.
# ==============================================================================

const ALLOC_ABS_BUDGET = 32 * 1024 + 6 * 1024 * (Threads.nthreads() - 1) # bytes/step (1-thread 32 KiB + Threads.@threads task overhead)
const ALLOC_REFINE_RATIO = 1.05         # refined grid must not cost more than 5 % extra

function _measure_step(sim; n = 3)
    run() = step!(sim; dt = 1.0e-4)
    run()
    run()
    GC.gc()
    return (@allocated for _ in 1:n
        run()
    end) / n
end

function _build(dim, N, P)
    if dim == 1
        return Simulation(
            CPU(); dim = 1, Nx = N, Nv = 4, x_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = P
        )
    elseif dim == 2
        return Simulation(
            CPU(); dim = 2, Nx = N, Ny = N, Nv = 2,
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = P
        )
    else
        return Simulation(
            CPU(); dim = 3, Nx = N, Ny = max(1, N ÷ 2), Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            v_bounds = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0)), P = P
        )
    end
end

@testset "Allocation floor: grid-independent" begin
    for dim in (1, 2, 3), stepper in (:ssprk3, :lowstorage_rk2)
        coarse = 0.0
        fine = 0.0
        for N in (2, 4)
            sim = _build(dim, N, 4)
            sim.stepper = stepper
            sim.pool.f .= 0.1
            N == 2 ? (coarse = _measure_step(sim)) : (fine = _measure_step(sim))
        end
        @testset "$dim D, $stepper" begin
            @test coarse <= ALLOC_ABS_BUDGET
            @test fine <= ALLOC_REFINE_RATIO * coarse
        end
    end
end

@testset "Allocation floor: bounded in P" begin
    # Launch overhead grows with the block size (P^3 velocity nodes per launch), which is
    # expected; it must stay linear in P, not quadratic (P^2 would indicate a per-element
    # allocation instead of a per-launch one).
    bytes = Float64[]
    for P in (3, 4, 5)
        sim = _build(2, 3, P)
        sim.pool.f .= 0.1
        push!(bytes, _measure_step(sim))
    end
    @test bytes[2] / bytes[1] <= 1.5     # 4/3 in P^3 terms, plus slack
    @test bytes[3] / bytes[2] <= 1.5     # 5/4 in P^3 terms, plus slack
    @test bytes[3] <= ALLOC_ABS_BUDGET
end
