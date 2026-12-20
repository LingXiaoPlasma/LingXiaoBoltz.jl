module LingXiaoBoltzKrylovExt

using Krylov: GmresWorkspace, gmres, gmres!
using LingXiaoBoltz.ExtensionHooks: ExtensionHooks

ExtensionHooks._krylov_gmres(op, rhs; kwargs...) = gmres(op, rhs; kwargs...)

function ExtensionHooks._krylov_gmres_workspace(
        n::Int, ::Type{VT}; memory::Int = 40,
    ) where {VT}
    return GmresWorkspace(n, n, VT; memory = memory)
end

ExtensionHooks._krylov_gmres!(gws::GmresWorkspace, op, rhs; kwargs...) =
    gmres!(gws, op, rhs; kwargs...)

ExtensionHooks._krylov_gmres_memory(gws::GmresWorkspace) = length(gws.V)

@noinline function _do_imex_gmres!(
        gws::GmresWorkspace, op, grhs, f_stage, blocks, sp, val_p, scatter_fn, atol, rtol, itmax::Int,
    )::Bool
    gmres!(gws, op, grhs; atol = atol, rtol = rtol, itmax = itmax)
    scatter_fn(f_stage, gws.x, blocks, sp, val_p)
    return Bool(gws.stats.solved)
end

function ExtensionHooks._krylov_imex_solve!(
        ws_dict::Dict{Int, Any}, n::Int, ::Type{FT}, memory::Int,
        op, grhs, f_stage, blocks, sp, val_p, scatter_fn, atol, rtol, itmax::Int,
    )::Bool where {FT}
    gws = get(ws_dict, n, nothing)
    if gws isa GmresWorkspace{FT, FT, Vector{FT}}
        return _do_imex_gmres!(gws, op, grhs, f_stage, blocks, sp, val_p, scatter_fn, atol, rtol, itmax)
    end
    gws_new = GmresWorkspace(n, n, Vector{FT}; memory = memory)
    ws_dict[n] = gws_new
    return _do_imex_gmres!(gws_new, op, grhs, f_stage, blocks, sp, val_p, scatter_fn, atol, rtol, itmax)
end

@noinline function _do_qn_gmres!(
        gws::GmresWorkspace{Float64, Float64, Vector{Float64}},
        op, rhs::Vector{Float64}, itmax::Int, label::String,
    )::Vector{Float64}
    gmres!(gws, op, rhs; atol = 0.0, rtol = 1.0e-12, itmax = itmax)
    gws.stats.solved || error(
        "$label GMRES failed to converge in $(gws.stats.niter) iterations " *
            "(status: $(gws.stats.status)); increase qn_itmax/itmax or check density and magnetic field regularity"
    )
    return gws.x
end

function ExtensionHooks._krylov_qn_solve!(
        solver, op, itmax::Int, label::String,
    )::Vector{Float64}
    gws = solver.gmres_ws
    rhs = solver.b_prec
    if gws isa GmresWorkspace{Float64, Float64, Vector{Float64}}
        return _do_qn_gmres!(gws, op, rhs, itmax, label)
    end
    gmres!(gws, op, rhs; atol = 0.0, rtol = 1.0e-12, itmax = itmax)
    gws.stats.solved || error(
        "$label GMRES failed to converge in $(gws.stats.niter) iterations " *
            "(status: $(gws.stats.status)); increase qn_itmax/itmax or check density and magnetic field regularity"
    )
    return gws.x
end

end # module LingXiaoBoltzKrylovExt
