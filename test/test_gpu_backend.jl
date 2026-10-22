using Test
using VlasovDG
using KernelAbstractions

# ==============================================================================
# CUDA backend equivalence (Phase 11, Milestone 42)
#
# Skipped unless CUDA.jl is installed *and* a functional device is present, so
# the CPU-only CI matrix stays green.
# ==============================================================================

function _cuda_available()
    Base.find_package("CUDA") === nothing && return false
    try
        @eval import CUDA
        return CUDA.functional()
    catch err
        @warn "CUDA.jl is present but could not be loaded; skipping device tests" exception = err
        return false
    end
end

cuda_available = _cuda_available()

@testset "CUDA Backend Services" begin
    if !cuda_available
        @test_skip "CUDA.jl unavailable or no functional device"
    else
            @test device_kind(CUDA.CUDABackend()) isa String
            ws = device_workspace(CUDA.CUDABackend(), Float64, 4, 4)
            @test ws isa CUDA.CuArray
            @test size(ws) == (4, 4)

            hb = pinned_buffer(CUDA.CUDABackend(), Float32, 8)
            @test length(hb) == 8

            src = CUDA.zeros(Float64, 4)
            dst = zeros(Float64, 4)
            stage_to_host!(dst, src)
            @test all(iszero, dst)

            # CPU versus device agreement for the 1D Vlasov RHS
            backend_cpu = CPU()
            backend_gpu = CUDA.CUDABackend()
            sim_c = Simulation(backend_cpu; dim = 1, Nx = 4, Nv = 3, FT = Float64, FTF = Float64, P = 4)
            sim_g = Simulation(backend_gpu; dim = 1, Nx = 4, Nv = 3, FT = Float64, FTF = Float64, P = 4)

            copyto!(sim_g.pool.f, Array(sim_c.pool.f))
            for name in (:n, :ux, :uy, :uz, :Ex, :Ey, :Ez, :By, :Bz)
                copyto!(getfield(sim_g.fields, name), Array(getfield(sim_c.fields, name)))
            end

            vlasov_dg_rhs!(sim_c.pool, sim_c.fields, sim_c.basis, sim_c.grid, sim_c.mgr.n_active)
            vlasov_dg_rhs!(sim_g.pool, sim_g.fields, sim_g.basis, sim_g.grid, sim_g.mgr.n_active)
            # Qualified: CUDA.jl 6 also exports `device_synchronize`, so the bare name is
            # ambiguous once both packages are loaded.
            VlasovDG.device_synchronize(backend_gpu)

            rhs_cpu = Array(sim_c.pool.rhs)
            rhs_gpu = Array(sim_g.pool.rhs)
            denom = max(maximum(abs.(rhs_cpu)), eps(Float64))
            @test maximum(abs.(rhs_gpu .- rhs_cpu)) / denom <= 1.0e-12
    end
end
