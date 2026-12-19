# Precompile workloads for LingXiaoBoltz.jl via PrecompileTools.jl
# Precompiles the high-level 1D3V/2D3V/3D3V Simulation construction and :ssprk3
# stepping pipelines (which use compile-time _SimMode specialization and explicit
# host/device dispatch, keeping unused steppers and GPU/KA kernels out of the CPU pkgimage).

using PrecompileTools: @setup_workload, @compile_workload
using KernelAbstractions: CPU

@setup_workload begin
    backend = CPU()
    FT = Float64

    @compile_workload begin
        for P in (2, 3, 4, 5)
            _ = gll_basis(Val(P), FT)
        end

        # 1D3V Simulation warmup (:ssprk3 default)
        sim1 = Simulation(backend; dim = 1, Nx = 2, Nv = (1, 1, 1))
        sim1.pool.f .= 1.0
        sim1.fields.By .= 0.5
        sim1.fields.Bz .= -0.5
        step!(sim1; dt = 0.01)

        # 2D3V Simulation warmup (:ssprk3 default)
        sim2 = Simulation(backend; dim = 2, Nx = 2, Ny = 2, Nv = (1, 1, 1))
        sim2.pool.f .= 1.0
        sim2.fields.Bx .= 1.0
        sim2.fields.By .= 0.5
        sim2.fields.Bz .= -0.5
        step!(sim2; dt = 0.01)

        # 3D3V Simulation warmup (:ssprk3 default)
        sim3 = Simulation(backend; dim = 3, Nx = 2, Ny = 2, Nz = 2, Nv = (1, 1, 1))
        sim3.pool.f .= 1.0
        step!(sim3; dt = 0.01)

        # Lightweight outer kwcall normalizer signatures for common Simulation(...) invocations
        precompile(Core.kwcall, (NamedTuple{(:dim, :Nx, :Nv), Tuple{Int, Int, Int}}, Type{Simulation}, CPU))
        precompile(Core.kwcall, (NamedTuple{(:dim, :Nx, :Ny, :Nv), Tuple{Int, Int, Int, Int}}, Type{Simulation}, CPU))
        precompile(Core.kwcall, (NamedTuple{(:dim, :Nx, :Ny, :Nz, :Nv), Tuple{Int, Int, Int, Int, Int}}, Type{Simulation}, CPU))
        precompile(Core.kwcall, (NamedTuple{(:dim, :Nx, :Nv, :P), Tuple{Int, Int, Int, Int}}, Type{Simulation}, CPU))
        precompile(Core.kwcall, (NamedTuple{(:dim, :Nx, :Ny, :Nv, :P), Tuple{Int, Int, Int, Int, Int}}, Type{Simulation}, CPU))
        precompile(Core.kwcall, (NamedTuple{(:dim, :Nx, :Ny, :Nz, :Nv, :P), Tuple{Int, Int, Int, Int, Int, Int}}, Type{Simulation}, CPU))
    end
end
