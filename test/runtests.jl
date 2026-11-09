using Test
using VlasovDG

@testset "VlasovDG.jl Test Suite" begin
    @testset "Normalization" begin
        include("test_normalization.jl")
    end

    @testset "Basis & Quadrature" begin
        include("test_basis.jl")
    end

    @testset "Grids & Memory Pool" begin
        include("test_grids.jl")
    end

    @testset "Zhang-Shu Limiter" begin
        include("test_limiter.jl")
    end

    @testset "Free-Stream Preservation" begin
        include("test_freestream.jl")
    end

    @testset "Solid-Body Gyration" begin
        include("test_gyration.jl")
    end

    @testset "Moment Reductions" begin
        include("test_moments.jl")
    end

    @testset "Field Solver & Ohm's Law" begin
        include("test_fields.jl")
    end

    @testset "Circularly Polarized Alfvén Wave" begin
        include("test_alfven_wave.jl")
    end

    @testset "Hybrid Shock Tube & Boundaries" begin
        include("test_shock_tube.jl")
    end

    @testset "Dynamic Block-Sparse Velocity Grid" begin
        include("test_sparse.jl")
    end

    @testset "IO & Simulation Checkpointing" begin
        include("test_io_simulation.jl")
    end

    @testset "Low-Storage 2-Register RK2" begin
        include("test_lowstorage_rk.jl")
    end

    @testset "Linear Kinetic Dispersion (PlasmaBO)" begin
        include("test_plasmabo_dispersion.jl")
    end

    @testset "Landau Damping Rate" begin
        include("test_landau_damping.jl")
    end

    @testset "2D3V Multi-Dimensional Architecture" begin
        include("test_2d3v.jl")
    end

    @testset "GEM Magnetic Reconnection" begin
        include("test_gem_reconnection.jl")
    end

    @testset "2D Collisionless Bow Shock" begin
        include("test_bow_shock.jl")
    end

    @testset "CFL Alleviation (LTS & Boris)" begin
        include("test_cfl_alleviation.jl")
    end

    @testset "Spatial AMR & Distributed Scaling" begin
        include("test_spatial_amr_scaling.jl")
    end

    @testset "Parity & Multi-Species" begin
        include("test_parity_multispecies.jl")
    end

    @testset "Coupled Spatial AMR & Mortar Fluxes" begin
        include("test_coupled_amr.jl")
    end

    @testset "Distributed MPI Halo Exchange Harness" begin
        include("test_mpi_distributed.jl")
    end

    @testset "Magnetic Field Splitting (B0 + B1)" begin
        include("test_field_splitting.jl")
    end

    @testset "Immersed Obstacles & Boundary Conditions" begin
        include("test_obstacles.jl")
    end

    @testset "Full 3D3V Phase-Space Architecture" begin
        include("test_3d3v.jl")
    end

    @testset "3D Global Mini-Magnetosphere & Obstacle Benchmarks" begin
        include("test_mini_magnetosphere.jl")
    end

    @testset "Scientific Visualization & VTK Ingestion" begin
        include("test_visualization.jl")
    end

    @testset "Exact Discrete Conservation Diagnostics" begin
        include("test_diagnostics.jl")
    end

    @testset "Conservative Kinetic Collision Operators" begin
        include("test_collisions.jl")
    end

    @testset "Cross-Species Coulomb Collisions" begin
        include("test_coulomb_collisions.jl")
    end

    @testset "Multidimensional (2D & 3D) Poisson Solvers" begin
        include("test_poisson_multidim.jl")
    end

    @testset "Curvilinear Coordinate Systems & Discrete GCL" begin
        include("test_curvilinear.jl")
    end

    @testset "Implicit-Explicit (IMEX) Time Steppers" begin
        include("test_imex.jl")
    end

    @testset "Precompilation Workflow & TTFX Optimization" begin
        include("test_precompile.jl")
    end

    @testset "2D Planetary Magnetosphere & Adaptive Stepping" begin
        include("test_magnetosphere_2d.jl")
    end

    @testset "Conducting Inner Boundary Conditions" begin
        include("test_conducting_boundaries.jl")
    end

    @testset "Degree-Parametric GLL Basis" begin
        include("test_basis_degree.jl")
    end

    @testset "Degree-Parametric Simulation" begin
        include("test_degree_simulation.jl")
    end

    @testset "h/p Convergence" begin
        include("test_convergence.jl")
    end

    @testset "CUDA Backend" begin
        include("test_gpu_backend.jl")
    end

    @testset "Allocation-Free Hot Path" begin
        include("test_allocations.jl")
    end

    @testset "Reference Fingerprints" begin
        include("reference_fingerprints.jl")
    end

    @testset "Allocation Floor (scaling)" begin
        include("test_alloc_scaling.jl")
    end

    @testset "Electron Closure" begin
        include("test_electron_closure.jl")
    end

    @testset "IMEX Degree Parametrization" begin
        include("test_imex_degree.jl")
    end

    @testset "CFL Degree Parametrization" begin
        include("test_cfl_degree.jl")
    end

    @testset "Obstacle Shapes" begin
        include("test_obstacle_shapes.jl")
    end

    @testset "Curvilinear Degree" begin
        include("test_curvilinear_degree.jl")
    end

    @testset "3D Domain Boundaries & Ghost States" begin
        include("test_3d_boundaries.jl")
    end

    @testset "Multi-Species 3D3V" begin
        include("test_multispecies_3d.jl")
    end

    @testset "MPI Ghost-Element Exchange" begin
        include("test_mpi_ghost.jl")
    end

    @testset "Stepper Integrity" begin
        include("test_stepper_integrity.jl")
    end

    @testset "Native CPU Kernels" begin
        include("test_cpu_kernels.jl")
    end

    @testset "Temporal Order of Hybrid Steppers" begin
        include("test_temporal_convergence.jl")
    end

    @testset "Physics Decks (Phase 16)" begin
        include("test_physics.jl")
    end

    @testset "Phase 17: 3D3V Memory Architecture & Block Sparsity" begin
        include("test_3d3v_memory_phase17.jl")
    end

    @testset "Phase 18: Trixi & SciML Split-by-Space Integration" begin
        include("test_phase18_trixi_sciml.jl")
    end

    @testset "Documentation Integrity" begin
        include("test_docs.jl")
    end

    @testset "Aqua QA" begin
        include("test_aqua.jl")
    end
end
