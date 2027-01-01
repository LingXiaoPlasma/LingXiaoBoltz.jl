using Test
using Exosphere: Exosphere
using FastInterpolations: FastInterpolations
using IonosphereElectrodynamics: IonosphereElectrodynamics
using JLD2: JLD2
using Krylov: Krylov
using ReadVTK: ReadVTK
using WriteVTK: WriteVTK
using LingXiaoTest: run_grouped_tests

const BOLTZ_TEST_GROUPS = [
    "Degree-Parametric, Multi-Species & Scaling" => [
        "test_basis_degree.jl",
        "test_degree_simulation.jl",
        "test_multispecies_3d.jl",
        "test_imex_degree.jl",
        "test_cfl_degree.jl",
        "test_curvilinear_degree.jl",
        "test_alloc_scaling.jl",
        "test_coulomb_collisions.jl",
        "test_io_simulation.jl",
        "test_imex.jl",
        "test_curvilinear.jl",
        "test_cfl_alleviation.jl",
    ],
    "Obstacles, Cut-Cells, Boundaries & Sparse" => [
        "test_obstacles.jl",
        "test_obstacle_shapes.jl",
        "test_conducting_boundaries.jl",
        "test_3d_boundaries.jl",
        "test_ion_sources.jl",
        "test_gpu_backend.jl",
        "test_bow_shock.jl",
        "test_magnetosphere_2d.jl",
        "test_sparse.jl",
        "test_field_splitting.jl",
        "test_lowstorage_rk.jl",
        "test_2d3v.jl",
        "test_freestream.jl",
    ],
    "Alloc, 3D Core, Mini-Mag & CPU/KA Parity" => [
        "test_allocations.jl",
        "test_limiter.jl",
        "test_mini_magnetosphere.jl",
        "test_3d3v.jl",
        "test_3d3v_memory.jl",
        "test_mpi_ghost.jl",
        "test_fields.jl",
        "test_stepper_integrity.jl",
        "test_cpu_kernels.jl",
        "test_precompile.jl",
    ],
    "Physics, Farley-Buneman, Diagnostics & QA" => [
        "test_farley_buneman.jl",
        "test_physics.jl",
        "test_plasmabo_dispersion.jl",
        "test_collisions.jl",
        "test_convergence.jl",
        "test_temporal_convergence.jl",
        "test_poisson_multidim.jl",
        "test_ionosphere_coupling.jl",
        "test_gem_reconnection.jl",
        "test_shock_tube.jl",
        "test_alfven_wave.jl",
        "test_landau_damping.jl",
        "test_gyration.jl",
        "test_electron_closure.jl",
        "test_parity_multispecies.jl",
        "test_normalization.jl",
        "test_basis.jl",
        "test_grids.jl",
        "test_moments.jl",
        "test_diagnostics.jl",
        "test_visualization.jl",
        "reference_fingerprints.jl",
        "test_docs.jl",
        "test_aqua.jl",
    ],
]

@testset "LingXiaoBoltz.jl Test Suite" begin
    run_grouped_tests(
        @__DIR__,
        BOLTZ_TEST_GROUPS;
        pkg_name = "LingXiaoBoltz",
        preload = ["test_utils.jl"],
        args = ARGS
    )
end
