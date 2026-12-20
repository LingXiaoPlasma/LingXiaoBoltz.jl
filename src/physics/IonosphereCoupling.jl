module IonosphereCoupling

export IonosphereCoupler,
    update_ionosphere!,
    apply_ionosphere_fields_3d!,
    apply_ionosphere_particles_3d!,
    reset_ionosphere!,
    cross_polar_cap_potential

function _iono_ext_missing(fn::AbstractString)
    throw(
        ArgumentError(
            "`LingXiaoBoltz.$fn` requires `IonosphereElectrodynamics` (`using IonosphereElectrodynamics`) to load `LingXiaoBoltzIonosphereExt`.",
        ),
    )
end

"""
    IonosphereCoupler{FT, C, S}

3D3V magnetosphere–ionosphere (M-I) inner-boundary adapter for `LingXiaoBoltz` owning an
`IonosphereElectrodynamics.IonosphereSolver` and pre-computed GLL node lookup tables.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzIonosphereExt`.
"""
mutable struct IonosphereCoupler{FT <: AbstractFloat, C, S}
    solver::S
    r_ib::FT
    r_fac::FT
    r_core::FT
    u_max::FT
    damp_radial_B1::Bool
    particle_bc::Symbol
    n_ib::FT
    T_ib::FT
    couple_every::Int
    update_per_stage::Bool
    step_counter::Int
    initialized::Bool
    cache::Any
end

IonosphereCoupler(args...; kwargs...) = _iono_ext_missing("IonosphereCoupler")
"""
    update_ionosphere!(coupler, fields, grid, basis, t=0.0) -> IonosphereCoupler

Extract field-aligned currents from the 3D3V simulation, solve the 2D spherical ionospheric
potential equation, and update the mapped inner-boundary electric field and drift tables.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzIonosphereExt`.
"""
update_ionosphere!(args...; kwargs...) = _iono_ext_missing("update_ionosphere!")

"""
    apply_ionosphere_fields_3d!(fields, coupler, grid, basis, active_blocks)

Apply the mapped ionospheric electric field boundary condition inside `r < coupler.r_ib`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzIonosphereExt`.
"""
apply_ionosphere_fields_3d!(args...; kwargs...) = _iono_ext_missing("apply_ionosphere_fields_3d!")

"""
    apply_ionosphere_particles_3d!(pool, coupler, grid, basis, active_blocks)

Apply the ionospheric inner-boundary velocity-distribution condition inside `r < coupler.r_ib`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzIonosphereExt`.
"""
apply_ionosphere_particles_3d!(args...; kwargs...) = _iono_ext_missing("apply_ionosphere_particles_3d!")

"""
    reset_ionosphere!(coupler) -> IonosphereCoupler

Reset the ionospheric potential solver state inside `coupler`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzIonosphereExt`.
"""
reset_ionosphere!(args...; kwargs...) = _iono_ext_missing("reset_ionosphere!")

"""
    cross_polar_cap_potential(coupler)

Return the northern and southern hemisphere cross-polar-cap potentials from `coupler`.

Requires `using IonosphereElectrodynamics` to load `LingXiaoBoltzIonosphereExt`.
"""
cross_polar_cap_potential(args...; kwargs...) = _iono_ext_missing("cross_polar_cap_potential")

end # module IonosphereCoupling
