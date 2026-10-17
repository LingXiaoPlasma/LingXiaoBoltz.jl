module VlasovDG

include("Normalization.jl")
using .Normalization
export HybridUnits, to_normalized_velocity, to_si_velocity,
       to_normalized_length, to_si_length,
       to_normalized_time, to_si_time,
       to_normalized_B, to_si_B,
       to_normalized_E, to_si_E,
       to_normalized_density, to_si_density

include("BasisGLL.jl")
using .BasisGLL
export GLLBasis4, gll_basis4

include("Grids.jl")
using .Grids
export PhaseGrid1D3V, HybridFields1D, PhaseSpacePool1D3V, BlockManager,
       create_dense_grid_1d3v, allocate_fields_1d

include("KernelsVlasov.jl")
using .KernelsVlasov
export vlasov_dg_rhs!, vlasov_dg_rhs_kernel!, vlasov_dg_stage_update!

include("KernelsLimiter.jl")
using .KernelsLimiter
export zhang_shu_limiter!, zhang_shu_limiter_kernel!

include("KernelsMoments.jl")
using .KernelsMoments
export compute_moments!, compute_moments_kernel!

include("FieldSolver.jl")
using .FieldSolver
export solve_fields_subcycled!, compute_ohm_electric_field!,
       spatial_derivative_gll!, faraday_rhs!

include("Boundaries.jl")
using .Boundaries
export BoundaryCondition1D, apply_boundary_conditions!

include("TimeIntegration.jl")
using .TimeIntegration
export ssp_rk3_vlasov_step!, ssp_rk3_hybrid_step!, compute_vlasov_dt,
       ssp_rk2_lowstorage_vlasov_step!, ssp_rk2_lowstorage_hybrid_step!

include("Diagnostics.jl")
using .Diagnostics
export compute_total_energy, compute_total_mass,
       extract_vdf_slice_vx_vy, extract_vdf_slice_x_vx

include("BlockSparse.jl")
using .BlockSparse
export create_sparse_grid_1d3v,
       activate_halo_blocks!,
       prune_empty_blocks!,
       reorder_and_compact_blocks!,
       get_active_block_ratio

include("IO.jl")
using .IO
export save_checkpoint, load_checkpoint, write_vtk_fields, write_vtk_vdf

include("Simulation.jl")
using .SimulationModule
export Simulation, step!

end # module VlasovDG

