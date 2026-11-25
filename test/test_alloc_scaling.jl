using Test
using KernelAbstractions
using LingXiaoBoltz

# ==============================================================================
# Strict zero-byte host allocation floor across grid size, stepper & P
#
# Native CPU loops via Polyester.@batch, FastBroadcast.@.., static dispatch over
# P in {2,3,4,5}, and full workspace reuse keep steady-state host `step!`
# allocations at 0 B independent of grid resolution and polynomial degree.
# ==============================================================================

function _measure_step(sim; n = 3)
    run() = step!(sim; dt = 1.0e-4)
    run()
    run()
    GC.gc()
    return @allocated for _ in 1:n
        run()
    end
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

@testset "Allocation floor: 0 B & grid-independent" begin
    for dim in (1, 2, 3), stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2)
        coarse = -1
        fine = -1
        for N in (2, 4)
            sim = _build(dim, N, 4)
            sim.stepper = stepper
            sim.pool.f .= 0.1
            N == 2 ? (coarse = _measure_step(sim)) : (fine = _measure_step(sim))
        end
        @testset "$dim D, $stepper" begin
            @test coarse == 0
            @test fine == 0
        end
    end
end

@testset "Allocation floor: 0 B across P = 2..5" begin
    bytes = Int[]
    for P in (2, 3, 4, 5)
        sim = _build(2, 3, P)
        sim.pool.f .= 0.1
        push!(bytes, _measure_step(sim))
    end
    @test all(==(0), bytes)
end
