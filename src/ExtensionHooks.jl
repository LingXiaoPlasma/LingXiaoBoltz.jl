module ExtensionHooks

# Extension hooks implemented by:
# - LingXiaoBoltzKrylovExt
# - LingXiaoBoltzFastInterpolationsExt
# - LingXiaoBoltzIonosphereExt

function _krylov_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoBoltz.$fn` requires `Krylov` (`using Krylov`) to load `LingXiaoBoltzKrylovExt`.",
        ),
    )
end

function _fi_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoBoltz.$fn` requires `FastInterpolations` (`using FastInterpolations`) to load `LingXiaoBoltzFastInterpolationsExt`.",
        ),
    )
end

_krylov_gmres(args...; kwargs...) = _krylov_ext_missing("gmres")
_krylov_gmres_workspace(args...; kwargs...) = _krylov_ext_missing("GmresWorkspace")
_krylov_gmres!(args...; kwargs...) = _krylov_ext_missing("gmres!")
_krylov_gmres_memory(args...) = _krylov_ext_missing("gmres_memory")
_krylov_imex_solve!(args...; kwargs...) = _krylov_ext_missing("imex_gmres")
_krylov_qn_solve!(args...; kwargs...) = _krylov_ext_missing("gmres!")

_fi_pchip_interp(args...; kwargs...) = _fi_ext_missing("pchip_interp")
_fi_linear_interp(args...; kwargs...) = _fi_ext_missing("linear_interp")
_fi_cubic_interp(args...; kwargs...) = _fi_ext_missing("cubic_interp")

@inline _wrap_ionosphere_cfg(x) = x

end # module ExtensionHooks
