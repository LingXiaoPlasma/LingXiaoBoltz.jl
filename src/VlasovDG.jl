module VlasovDG

include("core/TimerUtils.jl")

include("core/Normalization.jl")
using .Normalization
export HybridUnits, to_normalized_velocity, to_si_velocity,
    to_normalized_length, to_si_length,
    to_normalized_time, to_si_time,
    to_normalized_B, to_si_B,
    to_normalized_E, to_si_E,
    to_normalized_density, to_si_density

include("core/BasisGLL.jl")
using .BasisGLL
export GLLBasis, GLLBasis4, gll_basis, gll_basis4

include("core/Grids.jl")
using .Grids
const Grids2D = Grids
const Grids3D = Grids
export PhaseGrid, HybridFields, PhaseSpacePool,
    PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager,
    create_dense_grid_1d3v, allocate_fields_1d,
    PhaseGrid2D3V, HybridFields2D, PhaseSpacePool2D3V,
    create_dense_grid_2d3v, allocate_fields_2d,
    PhaseGrid3D3V, HybridFields3D, PhaseSpacePool3D3V,
    create_dense_grid_3d3v, allocate_fields_3d

include("core/Workspace.jl")
using .Workspace
export StepWorkspace, create_step_workspace, create_field_workspace, collision_workspace!,
    collision_cell_map!, cgl_workspace!

include("core/BackendServices.jl")
using .BackendServices
export device_workspace, pinned_buffer, stage_to_host!, device_synchronize, device_kind

# Native CPU element loops; imported by the kernel modules below for host arrays.
include("kernels/KernelsVlasovCPU.jl")

# Barrier-free device kernels for the field operators and the moment reduction (host arrays
# keep the field solvers' loops and the native CPU moments).
include("fields/FieldKernels.jl")

include("kernels/KernelsVlasov.jl")
using .KernelsVlasov
export vlasov_dg_rhs!, vlasov_dg_rhs_kernel!, vlasov_dg_stage_update!

include("kernels/KernelsVlasov2D.jl")
using .KernelsVlasov2D
export vlasov_dg_rhs_2d!, vlasov_dg_rhs_2d_kernel!,
    vlasov_dg_stage_update_2d!, vlasov_dg_stage_update_2d_kernel!

include("kernels/KernelsVlasov3D.jl")
using .KernelsVlasov3D
export vlasov_dg_rhs_3d!, vlasov_dg_rhs_3d_kernel!,
    vlasov_dg_stage_update_3d!, vlasov_dg_stage_update_3d_kernel!

include("kernels/KernelsLimiter.jl")
using .KernelsLimiter
export zhang_shu_limiter!, zhang_shu_limiter_kernel!,
    zhang_shu_limiter_2d!, zhang_shu_limiter_2d_kernel!,
    zhang_shu_limiter_3d!, zhang_shu_limiter_3d_kernel!,
    subcell_limiter!, subcell_limiter_2d!, subcell_limiter_3d!

include("kernels/KernelsMoments.jl")
using .KernelsMoments
const KernelsMoments2D = KernelsMoments
const KernelsMoments3D = KernelsMoments
export compute_moments!, compute_moments_2d!, compute_moments_3d!

include("fields/FieldSolver.jl")
using .FieldSolver
const FieldSolver2D = FieldSolver
const FieldSolver3D = FieldSolver
export solve_fields_subcycled!, compute_ohm_electric_field!, cgl_pressure_divergence_1d!,
    spatial_derivative_gll!, faraday_rhs!,
    solve_poisson_1d!,
    spatial_derivative_gll_2d_x!, spatial_derivative_gll_2d_y!,
    fill_current_density_2d!,
    compute_ohm_electric_field_2d!, cgl_pressure_divergence_2d!,
    faraday_glm_rhs_2d!, solve_fields_subcycled_2d!,
    spatial_derivative_gll_3d_x!, spatial_derivative_gll_3d_y!, spatial_derivative_gll_3d_z!,
    fill_current_density_3d!,
    compute_ohm_electric_field_3d!, cgl_pressure_divergence_3d!,
    faraday_glm_rhs_3d!, solve_fields_subcycled_3d!

include("fields/ElectronClosure.jl")
using .ElectronClosure
export initialize_electron_pressure!, refresh_adiabatic_pressure!,
    advance_electron_pressure_cgl!, cgl_pressure_available

include("fields/PoissonSolvers.jl")
using .PoissonSolvers
export PoissonSolver2D,
    PoissonSolver3D,
    solve_poisson_2d!,
    solve_poisson_3d!,
    ssp_rk2_lowstorage_poisson_step_2d!,
    ssp_rk2_lowstorage_poisson_step_3d!

include("physics/Boundaries.jl")
using .Boundaries
export BoundaryCondition1D, apply_boundary_conditions!,
    AbstractBoundaryCondition, PeriodicBoundary, OutflowBoundary,
    ConductingWallBoundary, InflowBoundary,
    DomainBoundaries2D, DomainBoundaries3D,
    apply_domain_boundaries_2d!, apply_domain_boundaries_2d_fields!,
    apply_domain_boundaries_3d!, apply_domain_boundaries_3d_fields!

include("fields/FieldSplitting.jl")
using .FieldSplitting
export AbstractBackgroundField, UniformBackgroundField, DipoleField, LineDipole2D,
    evaluate_background_field,
    fill_background_field_1d!, fill_background_field_2d!, fill_background_field_3d!

include("physics/Obstacles.jl")
using .Obstacles
export AbstractObstacle, SphericalObstacle, CylindricalObstacle, EllipsoidalObstacle,
    is_inside_obstacle, obstacle_distance, obstacle_normal,
    apply_obstacle_particles_2d!, apply_obstacle_fields_2d!,
    apply_obstacle_particles_3d!, apply_obstacle_fields_3d!

include("numerics/TimeIntegration.jl")
using .TimeIntegration
export ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, compute_vlasov_dt,
    ssp_rk2_lowstorage_vlasov_step!, ssp_rk2_lowstorage_hybrid_step!,
    ssp_rk2_lowstorage_poisson_step!,
    ssp_rk3_hybrid_step_2d!, ssp_rk2_lowstorage_hybrid_step_2d!,
    ssp_rk3_hybrid_step_3d!, ssp_rk2_lowstorage_hybrid_step_3d!

include("numerics/CFLAlleviation.jl")
using .CFLAlleviation
export VelocityShells, classify_velocity_shells,
    lts_vlasov_step_1d!, lts_hybrid_step_1d!,
    lts_vlasov_step_2d!, lts_hybrid_step_2d!,
    boris_rotation_step_1d!, boris_strang_step_1d!,
    boris_rotation_step_2d!, boris_strang_step_2d!,
    boris_rotation_step_3d!

include("parallel/BlockSparse.jl")
using .BlockSparse
export create_sparse_grid_1d3v,
    create_sparse_grid_2d3v,
    create_sparse_grid_3d3v,
    activate_halo_blocks!,
    prune_empty_blocks!,
    reorder_and_compact_blocks!,
    get_active_block_ratio,
    seed_maxwellian_blocks_2d!,
    seed_maxwellian_blocks_3d!

include("simulation/IO.jl")
using .IO
export save_checkpoint, load_checkpoint, write_vtk_fields, write_vtk_vdf,
    load_vtk_fields, load_vtk_vdf, VTKFieldData, VTKVDFData

include("numerics/SpatialAMR.jl")
using .SpatialAMR
export MortarProjection4, compute_mortar_projection,
    project_coarse_to_fine, restrict_fine_to_coarse,
    project_2d_coarse_to_fine, restrict_2d_fine_to_coarse,
    compute_mortar_face_flux,
    QuadtreeElement, QuadtreeGrid2D,
    create_quadtree_2d, refine_element!, coarsen_element!,
    evaluate_refinement_criteria, balance_quadtree!,
    AMRFields2D, allocate_amr_fields_2d,
    refine_amr_element!, coarsen_amr_element!,
    adapt_grid!, step_amr_fields!

include("simulation/Simulation.jl")
using .SimulationModule
export Simulation, step!, run_simulation!,
    AbstractCallback, VTKCallback, SummaryCallback,
    reset_timer!, print_timer

include("numerics/AdaptiveTimeStepping.jl")
using .AdaptiveTimeStepping
export PIDTimeStepController, compute_pid_dt, reset_controller!, step_adaptive!

include("simulation/Diagnostics.jl")
using .Diagnostics
export compute_total_mass, compute_total_momentum,
    compute_energy_partition, compute_total_energy,
    compute_casimir_invariants,
    ConservationCallback, CasimirCallback,
    print_conservation_summary,
    extract_vdf_slice_vx_vy, extract_vdf_slice_x_vx,
    compute_magnetosphere_standoff,
    compute_reconnection_rate,
    compute_hall_quadrupole,
    extract_field_interpolator_2d,
    resample_to_uniform_grid_2d,
    sample_trajectory_2d

include("physics/Collisions.jl")
using .Collisions
export DoughertyCollisionOperator,
    compute_dougherty_collisions!,
    dougherty_collision_step!,
    strang_collision_step_1d!,
    strang_collision_step_2d!,
    strang_collision_step_3d!,
    CoulombCollisionOperator,
    CoulombWorkspace,
    create_coulomb_workspace,
    compute_coulomb_collisions!,
    coulomb_collision_step!,
    measure_species_moments,
    verify_h_theorem,
    measure_temperature_relaxation

include("parallel/DistributedDomain.jl")
using .DistributedDomain
export DomainPartition2D, DomainPartition3D, HaloBuffer2D,
    create_domain_partition_2d, create_domain_partition_3d, allocate_halo_buffer_2d,
    pack_halo_buffers!, unpack_halo_buffers!, exchange_halos!,
    measure_phase_space_throughput,
    SimulatedMPIComm, SimulatedMPIRequest, simulated_waitall!,
    nonblocking_exchange_halos!, overlap_halo_exchange!,
    mpi_exchange_halos!, mpi_waitall!,
    GhostExchange, create_ghost_exchange, pack_ghost_elements!, unpack_ghost_elements!,
    DistributedHaloExchange, halo_exchange!, global_reduce

include("physics/MultiSpecies.jl")
using .MultiSpecies
export IonSpecies, Proton, Alpha, Oxygen,
    MultiSpeciesState, MultiSpeciesState1D, MultiSpeciesState2D, MultiSpeciesState3D,
    MultiSpeciesWorkspace, create_multispecies_workspace,
    compute_multispecies_moments_1d!, compute_multispecies_moments_2d!,
    compute_multispecies_moments_3d!,
    step_multispecies_1d!, step_multispecies_2d!, step_multispecies_3d!,
    strang_coulomb_step_1d!, strang_coulomb_step_2d!, strang_coulomb_step_3d!

include("numerics/Curvilinear.jl")
using .Curvilinear
export AbstractCurvilinearMapping2D,
    AbstractCurvilinearMapping3D,
    AnnularSectorMapping2D,
    ConformalSheathMapping2D,
    DipolarFluxTubeMapping2D,
    WavyMapping3D,
    SphericalShellMapping3D,
    CurvilinearMetric2D,
    CurvilinearMetric3D,
    compute_curvilinear_metric_2d,
    compute_curvilinear_metric_3d,
    verify_gcl_metric_invariants_2d,
    verify_gcl_metric_invariants_3d,
    curvilinear_spatial_advection_rhs_2d!,
    curvilinear_vlasov_x_advection_2d!,
    verify_freestream_curvilinear_2d

include("numerics/IMEX.jl")
using .IMEX
export ARKTableau,
    ars222,
    ars443,
    IMEXWorkspace,
    create_imex_workspace,
    imex_spatial_advection_rhs_1d!,
    imex_velocity_acceleration_rhs_1d!,
    imex_spatial_advection_rhs_2d!,
    imex_velocity_acceleration_rhs_2d!,
    solve_implicit_velocity_stage_1d!,
    solve_implicit_velocity_stage_2d!,
    imex_ark2_vlasov_step_1d!,
    imex_ark2_hybrid_step_1d!,
    imex_ark3_vlasov_step_1d!,
    imex_ark2_vlasov_step_2d!,
    imex_ark2_hybrid_step_2d!,
    verify_imex_super_cfl_stability_1d

include("simulation/PrecompileWorkload.jl")

end # module VlasovDG
