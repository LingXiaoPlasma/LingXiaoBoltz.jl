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
export vlasov_dg_rhs!, vlasov_dg_rhs_kernel!

include("KernelsLimiter.jl")
using .KernelsLimiter
export zhang_shu_limiter!, zhang_shu_limiter_kernel!

include("TimeIntegration.jl")
using .TimeIntegration
export ssp_rk3_vlasov_step!, compute_vlasov_dt

end # module VlasovDG
