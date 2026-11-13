using Test
using VlasovDG
using KernelAbstractions

# ---------------------------------------------------------------------------
# Zero-allocation hot path (M43).
#
# The steppers used to allocate a `similar`/`copy` of every field array once per
# stage; on a 4x4x(4,4,4) 2D3V grid that was ~820 KiB per `step!`.  All of those
# buffers now live in `Simulation.work::StepWorkspace`.
#
# Residual allocation comes from the KernelAbstractions backend itself: the CPU
# backend of KernelAbstractions 0.10 is PoCL, and every launch marshals its
# arguments through OpenCL (~0.1-2 KiB per launch).  An exact-zero assertion
# would therefore test the backend, not this package.  The gate asserts the two
# properties that are under our control:
#
#   1. a fixed per-step ceiling (a reintroduced field-sized buffer blows it), and
#   2. the per-step allocation is *independent of the grid size*, which is what a
#      `similar(fields.Bx)` regression looks like.
# ---------------------------------------------------------------------------

const STEP_ALLOC_BUDGET = 64 * 1024 + 6 * 1024 * (Threads.nthreads() - 1)      # bytes/step, KA + per-thread Task overhead
const HELPER_ALLOC_BUDGET = 8 * 1024 + 512 * (Threads.nthreads() - 1)      # bytes/call for the individual hot kernels

function warm_and_measure(f, args...; kwargs...)
    f(args...; kwargs...)
    f(args...; kwargs...)
    return @allocated f(args...; kwargs...)
end

@testset "Allocation-free step!" begin
    @testset "2D3V $stepper" for stepper in (:ssprk3, :lowstorage_rk2)
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), stepper = stepper
        )
        bytes = warm_and_measure(step!, sim; dt = 1.0e-4)
        @test bytes <= STEP_ALLOC_BUDGET
    end

    @testset "1D3V $stepper" for stepper in (:ssprk3, :lowstorage_rk2, :poisson_rk2)
        sim = Simulation(
            CPU(); dim = 1, Nx = 8, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), stepper = stepper
        )
        bytes = warm_and_measure(step!, sim; dt = 1.0e-4)
        @test bytes <= STEP_ALLOC_BUDGET
    end

    @testset "3D3V $stepper" for stepper in (:ssprk3, :lowstorage_rk2)
        sim = Simulation(
            CPU(); dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (2, 2, 2),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0), z_bounds = (0.0, 1.0),
            stepper = stepper
        )
        bytes = warm_and_measure(step!, sim; dt = 1.0e-5)
        @test bytes <= STEP_ALLOC_BUDGET
    end

    @testset "grid-size independence" begin
        small = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
        )
        big = Simulation(
            CPU(); dim = 2, Nx = 8, Ny = 8, Nv = (6, 6, 6),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
        )
        a_small = warm_and_measure(step!, small; dt = 1.0e-4)
        a_big = warm_and_measure(step!, big; dt = 1.0e-4)

        # 8x larger phase space; any field-sized temporary would show up as a
        # multi-hundred-kilobyte difference.
        @test a_big <= a_small + 1024
        @test a_big <= STEP_ALLOC_BUDGET
    end

    @testset "workspace is reused, not reallocated" begin
        sim = Simulation(
            CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
            x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
        )
        step!(sim; dt = 1.0e-4)
        d_dx = sim.work.d_dx
        b_old = sim.work.B_old
        step!(sim; dt = 1.0e-4)
        @test sim.work.d_dx === d_dx
        @test sim.work.B_old === b_old
    end
end

@testset "Allocation-free field and moment kernels" begin
    sim = Simulation(
        CPU(); dim = 2, Nx = 4, Ny = 4, Nv = (4, 4, 4),
        x_bounds = (0.0, 1.0), y_bounds = (0.0, 1.0)
    )
    step!(sim; dt = 1.0e-4)

    ohm() = compute_ohm_electric_field_2d!(
        sim.fields, sim.basis, sim.grid.dx_inv, sim.grid.dy_inv;
        Te = 0.5, work = sim.work
    )
    moments() = compute_moments_2d!(sim.fields, sim.pool, sim.basis, sim.grid, sim.mgr.n_active)

    @test warm_and_measure(ohm) <= HELPER_ALLOC_BUDGET
    @test warm_and_measure(moments) <= HELPER_ALLOC_BUDGET

    # The 1D Ohm law and the Faraday subcycle share the same workspace slots.
    sim1 = Simulation(CPU(); dim = 1, Nx = 8, Nv = (4, 4, 4), x_bounds = (0.0, 1.0))
    step!(sim1; dt = 1.0e-4)
    ohm1() = compute_ohm_electric_field!(
        sim1.fields, sim1.basis, sim1.grid.dx_inv; Te = 0.5, work = sim1.work
    )
    faraday1() = solve_fields_subcycled!(
        sim1.fields, sim1.basis, sim1.grid.dx_inv, 1.0e-4;
        n_sub = 2, Te = 0.5, work = sim1.work
    )
    @test warm_and_measure(ohm1) <= HELPER_ALLOC_BUDGET
    @test warm_and_measure(faraday1) <= HELPER_ALLOC_BUDGET
end
