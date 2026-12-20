module LingXiaoBoltzExosphereExt

using Exosphere: ExosphereProfile
using LingXiaoBoltz.BasisGLL: _sv_get
using LingXiaoBoltz.Grids: PhaseGrid1D3V, PhaseGrid2D3V, PhaseGrid3D3V
using LingXiaoBoltz.IonSources: IonSources

@inline IonSources._is_fast_rate_profile(::ExosphereProfile) = true

@inline function IonSources._dev_eval_rate(
        prof::ExosphereProfile, s::Int, cell::Int,
        grid::PhaseGrid1D3V, ξx, ::Int, ::Int, ::Val{1}, ::Val{Px}
    ) where {Px}
    x = Float64(grid.xmin) + Float64(grid.dx) * (cell - 1 + 0.5 * (Float64(_sv_get(ξx, s)) + 1.0))
    return max(Float64(prof(x)), 0.0)
end

@inline function IonSources._dev_eval_rate(
        prof::ExosphereProfile, s::Int, cell::Int,
        grid::PhaseGrid2D3V, ξx, Nx::Int, ::Int, ::Val{2}, ::Val{Px}
    ) where {Px}
    ix = (cell - 1) % Nx + 1
    iy = (cell - 1) ÷ Nx + 1
    ax = (s - 1) % Px + 1
    ay = (s - 1) ÷ Px + 1
    x = Float64(grid.xmin) + Float64(grid.dx) * (ix - 1 + 0.5 * (Float64(_sv_get(ξx, ax)) + 1.0))
    y = Float64(grid.ymin) + Float64(grid.dy) * (iy - 1 + 0.5 * (Float64(_sv_get(ξx, ay)) + 1.0))
    return max(Float64(prof(x, y)), 0.0)
end

@inline function IonSources._dev_eval_rate(
        prof::ExosphereProfile, s::Int, cell::Int,
        grid::PhaseGrid3D3V, ξx, Nx::Int, Ny::Int, ::Val{3}, ::Val{Px}
    ) where {Px}
    ix = (cell - 1) % Nx + 1
    iy = ((cell - 1) ÷ Nx) % Ny + 1
    iz = (cell - 1) ÷ (Nx * Ny) + 1
    ax = (s - 1) % Px + 1
    ay = ((s - 1) ÷ Px) % Px + 1
    az = (s - 1) ÷ (Px * Px) + 1
    x = Float64(grid.xmin) + Float64(grid.dx) * (ix - 1 + 0.5 * (Float64(_sv_get(ξx, ax)) + 1.0))
    y = Float64(grid.ymin) + Float64(grid.dy) * (iy - 1 + 0.5 * (Float64(_sv_get(ξx, ay)) + 1.0))
    z = Float64(grid.zmin) + Float64(grid.dz) * (iz - 1 + 0.5 * (Float64(_sv_get(ξx, az)) + 1.0))
    return max(Float64(prof(x, y, z)), 0.0)
end


end # module LingXiaoBoltzExosphereExt
