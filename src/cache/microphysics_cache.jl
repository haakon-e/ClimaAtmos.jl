#####
##### Precomputed quantities for precipitation processes
#####

import CloudMicrophysics.MicrophysicsNonEq as CMNe
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.Microphysics2M as CM2
import CloudMicrophysics.P3Scheme as CMP3
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

import Thermodynamics as TD
import ClimaCore.Operators as Operators
import ClimaCore.Fields as Fields

const Iₗ = TD.internal_energy_liquid
const Iᵢ = TD.internal_energy_ice
internal_energy_func(
    ::Union{
        MatrixFields.FieldName{(:q_lcl,)},
        MatrixFields.FieldName{(:q_rai,)},
        MatrixFields.FieldName{(:ρq_lcl,)},
        MatrixFields.FieldName{(:ρq_rai,)},
        MatrixFields.FieldName{(:c, :ρq_lcl)},
        MatrixFields.FieldName{(:c, :ρq_rai)},
    },
) = TD.internal_energy_liquid
internal_energy_func(
    ::Union{
        MatrixFields.FieldName{(:q_icl,)},
        MatrixFields.FieldName{(:q_ice,)},
        MatrixFields.FieldName{(:q_sno,)},
        MatrixFields.FieldName{(:ρq_icl,)},
        MatrixFields.FieldName{(:ρq_ice,)},
        MatrixFields.FieldName{(:ρq_sno,)},
        MatrixFields.FieldName{(:c, :ρq_icl)},
        MatrixFields.FieldName{(:c, :ρq_ice)},
        MatrixFields.FieldName{(:c, :ρq_sno)},
    },
) = TD.internal_energy_ice

"""
Kin(ᶜw_precip, ᶜu_air)

    - ᶜw_precip - teminal velocity of cloud consensate or precipitation
    - ᶜu_air - air velocity

Helper function to compute the kinetic energy of cloud condensate and
precipitation.
"""
function Kin(ᶜw_precip, ᶜu_air)
    return @. lazy(
        norm_sqr(
            Geometry.UVWVector(0, 0, -(ᶜw_precip)) + Geometry.UVWVector(ᶜu_air),
        ) / 2,
    )
end

# TODO - move to Utilities. Make sure it is used consistently
"""
    ϵ_numerics(FT)

Generic numerical-zero threshold.  Used for variance floors, σ guards,
and density-weighted mass checks — anywhere the exact value does not
matter as long as it is small but safely above underflow.
"""
ϵ_numerics(FT) = cbrt(floatmin(FT))

"""
    set_precipitation_velocities!(Y, p, microphysics_model, turbconv_model)

Updates the grid mean precipitation terminal velocity, cloud sedimentation velocity,
and their contribution to total water and energy advection.

For prognostic EDMF it also computes the sedimentation velocities in sub-domains
and ensures that the grid-scale flux is equal to the sum of sub-grid-scale fluxes.
"""
function set_precipitation_velocities!(Y, p, _, _)
    (; ᶜwₜqₜ, ᶜwₕhₜ) = p.precomputed
    @. ᶜwₜqₜ = Geometry.WVector(0)
    @. ᶜwₕhₜ = Geometry.WVector(0)
    return nothing
end

"""
    set_p3_logλ!(Y, p, microphysics_model, turbconv_model)

Refresh the cached P3 size-distribution slope(s) `logλ` from the current state
`Y`: `ᶜlogλ` for the grid-mean path, and `ᶜlogλ⁰` (environment) plus `ᶜlogλʲs`
(updrafts) for the prognostic-EDMF path. The slope is built from the regularised
`state_from_prognostic`, matching the state the bulk microphysics tendency path
constructs internally.
"""
set_p3_logλ!(Y, p, _, _) = nothing
function set_p3_logλ!(
    Y, p, ::NonEquilibriumMicrophysics2M, turbconv_model::PrognosticEDMFX,
)
    (; ᶜlogλ⁰, ᶜlogλʲs) = p.precomputed
    cm2p = CAP.microphysics_2m_params(p.params)
    p3_ice = cm2p.ice
    n = n_mass_flux_subdomains(turbconv_model)

    ᶜq_ice⁰ = ᶜspecific_env_value(@name(q_ice), Y, p)
    ᶜn_ice⁰ = ᶜspecific_env_value(@name(n_ice), Y, p)
    ᶜq_rim⁰ = ᶜspecific_env_value(@name(q_rim), Y, p)
    ᶜb_rim⁰ = ᶜspecific_env_value(@name(b_rim), Y, p)
    ᶜstate_p3⁰ = @. lazy(
        CMP3.state_from_prognostic(
            p3_ice.scheme,
            max(0, ᶜq_ice⁰), max(0, ᶜn_ice⁰),
            max(0, ᶜq_rim⁰), max(0, ᶜb_rim⁰),
        ),
    )
    @. ᶜlogλ⁰ = CMP3.get_distribution_logλ(ᶜstate_p3⁰)
    for j in 1:n
        ᶜYʲ = Y.c.sgsʲs.:($j)
        ᶜstate_p3ʲ = @. lazy(
            CMP3.state_from_prognostic(
                p3_ice.scheme,
                max(0, ᶜYʲ.q_ice), max(0, ᶜYʲ.n_ice),
                max(0, ᶜYʲ.q_rim), max(0, ᶜYʲ.b_rim),
            ),
        )
        @. ᶜlogλʲs.:($$j) = CMP3.get_distribution_logλ(ᶜstate_p3ʲ)
    end
    return nothing
end
function set_p3_logλ!(Y, p, ::NonEquilibriumMicrophysics2M, _)
    (; ᶜlogλ) = p.precomputed
    (; ρq_ice, ρn_ice, ρq_rim, ρb_rim) = Y.c
    cm2p = CAP.microphysics_2m_params(p.params)
    p3_ice = cm2p.ice
    ᶜstate_p3 = @. lazy(
        CMP3.state_from_prognostic(
            p3_ice.scheme,
            max(0, ρq_ice), max(0, ρn_ice), max(0, ρq_rim), max(0, ρb_rim),
        ),
    )
    @. ᶜlogλ = CMP3.get_distribution_logλ(ᶜstate_p3)
    return nothing
end

# ============================================================================
# P3 feature-configuration helpers (predicted liquid fraction, three-moment ice)
# ============================================================================

@inline _p3_shape_logλ(shape::CMP3.P3Shape) = shape.logλ

"""
    p3_total_ice_mass(Y, m)

Total P3 frozen ice mass concentration for the configuration: the unsuffixed
`ρq_ice` field for a single category, the sum of the per-category fields (as a
lazy broadcast) for `n_categories = 2`.
"""
p3_total_ice_mass(Y, ::NonEquilibriumMicrophysics2M{TM, MOM, LIQ, 1}) where {TM, MOM, LIQ} =
    Y.c.ρq_ice
p3_total_ice_mass(Y, ::NonEquilibriumMicrophysics2M{TM, MOM, LIQ, 2}) where {TM, MOM, LIQ} =
    @. lazy(Y.c.ρq_ice_1 + Y.c.ρq_ice_2)

"""
    p3_total_liq_on_ice_mass(Y, m)

Total P3 liquid-on-ice mass concentration for the configuration; a lazy zero
when the predicted-liquid treatment is off.
"""
p3_total_liq_on_ice_mass(
    Y, ::NonEquilibriumMicrophysics2M{TM, MOM, :none},
) where {TM, MOM} = @. lazy(zero(Y.c.ρ))
p3_total_liq_on_ice_mass(
    Y, ::NonEquilibriumMicrophysics2M{TM, MOM, :predicted, 1},
) where {TM, MOM} = Y.c.ρq_liq_on_ice
p3_total_liq_on_ice_mass(
    Y, ::NonEquilibriumMicrophysics2M{TM, MOM, :predicted, 2},
) where {TM, MOM} = @. lazy(Y.c.ρq_liq_on_ice_1 + Y.c.ρq_liq_on_ice_2)

# Build a per-cell `P3State` from the volumetric prognostic ice variables for
# the configuration, recovering `ρz_ice` from the advected `ρz_adv` under
# three-moment ice. Dispatches on the P3 scheme's moment and liquid treatments;
# the unused trailing slot (`ρq_liq_on_ice` when liquid is off, `ρz_adv` when
# two-moment) is ignored.
@inline _p3_state_from_volumetric(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq_on_ice, ρz_adv,
) where {FT, MOM <: CMP.TwoMoment, LIQ <: CMP.NoLiquidFraction} =
    CMP3.state_from_prognostic(scheme, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
@inline function _p3_state_from_volumetric(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq_on_ice, ρz_adv,
) where {FT, MOM <: CMP.ThreeMoment, LIQ <: CMP.NoLiquidFraction}
    ρz_ice = CMP3.reflectivity_from_advected(scheme.moments, ρz_adv, ρn_ice)
    return CMP3.state_from_prognostic(scheme, ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρz_ice)
end
@inline _p3_state_from_volumetric(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq_on_ice, ρz_adv,
) where {FT, MOM <: CMP.TwoMoment, LIQ <: CMP.PredictedLiquidFraction} =
    CMP3.state_from_prognostic(scheme, ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq_on_ice)
@inline function _p3_state_from_volumetric(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq_on_ice, ρz_adv,
) where {FT, MOM <: CMP.ThreeMoment, LIQ <: CMP.PredictedLiquidFraction}
    ρz_ice = CMP3.reflectivity_from_advected(scheme.moments, ρz_adv, ρn_ice)
    return CMP3.state_from_prognostic(
        scheme,
        ρq_ice,
        ρn_ice,
        ρq_rim,
        ρb_rim,
        ρq_liq_on_ice,
        ρz_ice,
    )
end

# Per-cell packed ice input `NamedTuple` and frozen `P3Shape` for one category,
# built from specific ice quantities and the air density `ρ`. The `z_ice` slot
# carries the specific sixth moment `ρz_ice / ρ`. Dispatches on the P3 scheme.
@inline function _p3_ice_input_and_shape(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρ, q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_adv,
) where {FT, MOM <: CMP.TwoMoment, LIQ <: CMP.NoLiquidFraction}
    state =
        CMP3.state_from_prognostic(scheme, ρ * q_ice, ρ * n_ice, ρ * q_rim, ρ * b_rim)
    return (; q_ice, n_ice, q_rim, b_rim), CMP3.get_distribution_shape(state)
end
@inline function _p3_ice_input_and_shape(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρ, q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_adv,
) where {FT, MOM <: CMP.ThreeMoment, LIQ <: CMP.NoLiquidFraction}
    ρz_ice =
        CMP3.reflectivity_from_advected(scheme.moments, ρ * z_adv, ρ * n_ice)
    state = CMP3.state_from_prognostic(
        scheme,
        ρ * q_ice,
        ρ * n_ice,
        ρ * q_rim,
        ρ * b_rim,
        ρz_ice,
    )
    return (; q_ice, n_ice, q_rim, b_rim, z_ice = ρz_ice / ρ),
    CMP3.get_distribution_shape(state)
end
@inline function _p3_ice_input_and_shape(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρ, q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_adv,
) where {FT, MOM <: CMP.TwoMoment, LIQ <: CMP.PredictedLiquidFraction}
    state = CMP3.state_from_prognostic(
        scheme,
        ρ * q_ice,
        ρ * n_ice,
        ρ * q_rim,
        ρ * b_rim,
        ρ * q_liq_on_ice,
    )
    return (; q_ice, n_ice, q_rim, b_rim, q_liq_on_ice), CMP3.get_distribution_shape(state)
end
@inline function _p3_ice_input_and_shape(
    scheme::CMP.ParametersP3{FT, MOM, LIQ},
    ρ, q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_adv,
) where {FT, MOM <: CMP.ThreeMoment, LIQ <: CMP.PredictedLiquidFraction}
    ρz_ice =
        CMP3.reflectivity_from_advected(scheme.moments, ρ * z_adv, ρ * n_ice)
    state = CMP3.state_from_prognostic(
        scheme,
        ρ * q_ice,
        ρ * n_ice,
        ρ * q_rim,
        ρ * b_rim,
        ρ * q_liq_on_ice,
        ρz_ice,
    )
    return (; q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_ice = ρz_ice / ρ),
    CMP3.get_distribution_shape(state)
end

# Per-cell single-category feature-configuration 2M+P3 bulk tendency: build the
# packed ice input and frozen shape, call the packed CM entry, and convert the
# true-moment reflectivity rate onto the advected variable under three-moment
# ice. The advected prognostic is ρz_adv = ρ·√(n·z_ice), so the reflectivity
# tendency slot `dz_ice_dt` holds the advected-variable rate on return.
@inline function _bmt_2mp3_packed_1cat(
    mode, cm2p, thp, ρ, T, q_tot, q_lcl, n_lcl, q_rai, n_rai,
    q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_adv, dt, nsub,
)
    scheme = cm2p.ice.scheme
    ice1, shape1 = _p3_ice_input_and_shape(
        scheme, ρ, q_ice, n_ice, q_rim, b_rim, q_liq_on_ice, z_adv,
    )
    out = BMT.bulk_microphysics_tendencies(
        mode, BMT.Microphysics2Moment(), cm2p, thp, ρ, T, q_tot,
        q_lcl, n_lcl, q_rai, n_rai, (ice1,), (shape1,), dt, nsub,
    )
    return _convert_z_tendency(scheme, out, ρ, n_ice, z_adv, dt)
end

# Fill the single-category feature-configuration 2M+P3 tendency field through
# `Fields.soa_broadcast!`. The density-weighted prognostics enter as scalar
# fields; the specific quantities are formed per point. `mode` is passed by
# argument so the kernel specializes on its concrete type.
function _soa_fill_2mp3_tendency_1cat!(
    out, mode, cm2p, thp, dt, nsub, predicts_liquid, three_moment,
    ρ, T, ρq_tot, ρq_lcl, ρn_lcl, ρq_rai, ρn_rai,
    ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq, ρz_adv,
)
    f =
        (
            ρᵢ, Tᵢ, ρq_totᵢ, ρq_lclᵢ, ρn_lclᵢ, ρq_raiᵢ, ρn_raiᵢ,
            ρq_iceᵢ, ρn_iceᵢ, ρq_rimᵢ, ρb_rimᵢ, ρq_liqᵢ, ρz_advᵢ,
        ) -> _bmt_2mp3_packed_1cat(
            mode, cm2p, thp, ρᵢ, Tᵢ, specific(ρq_totᵢ, ρᵢ),
            specific(ρq_lclᵢ, ρᵢ), specific(ρn_lclᵢ, ρᵢ),
            specific(ρq_raiᵢ, ρᵢ), specific(ρn_raiᵢ, ρᵢ),
            specific(ρq_iceᵢ, ρᵢ), specific(ρn_iceᵢ, ρᵢ),
            specific(ρq_rimᵢ, ρᵢ), specific(ρb_rimᵢ, ρᵢ),
            predicts_liquid ? specific(ρq_liqᵢ, ρᵢ) : zero(ρᵢ),
            three_moment ? specific(ρz_advᵢ, ρᵢ) : zero(ρᵢ),
            dt, nsub,
        )
    Fields.soa_broadcast!(
        f, out, ρ, T, ρq_tot, ρq_lcl, ρn_lcl, ρq_rai, ρn_rai,
        ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq, ρz_adv,
    )
    return nothing
end

# Two-category variant of the packed call: two per-cell ice inputs and frozen
# shapes; the returned tendency fields carry the `_1`/`_2` category suffixes.
@inline function _bmt_2mp3_packed_2cat(
    mode, cm2p, thp, ρ, T, q_tot, q_lcl, n_lcl, q_rai, n_rai,
    q_ice_1, n_ice_1, q_rim_1, b_rim_1, q_liq_1, z_adv_1,
    q_ice_2, n_ice_2, q_rim_2, b_rim_2, q_liq_2, z_adv_2,
    dt, nsub,
)
    scheme = cm2p.ice.scheme
    ice1, shape1 = _p3_ice_input_and_shape(
        scheme, ρ, q_ice_1, n_ice_1, q_rim_1, b_rim_1, q_liq_1, z_adv_1,
    )
    ice2, shape2 = _p3_ice_input_and_shape(
        scheme, ρ, q_ice_2, n_ice_2, q_rim_2, b_rim_2, q_liq_2, z_adv_2,
    )
    out = BMT.bulk_microphysics_tendencies(
        mode, BMT.Microphysics2Moment(), cm2p, thp, ρ, T, q_tot,
        q_lcl, n_lcl, q_rai, n_rai, (ice1, ice2), (shape1, shape2), dt, nsub,
    )
    return _convert_z_tendency_2cat(
        scheme, out, ρ, n_ice_1, z_adv_1, n_ice_2, z_adv_2, dt,
    )
end

# Two-moment ice carries no reflectivity field: pass the tendency through.
@inline _convert_z_tendency_2cat(
    ::CMP.ParametersP3{FT, MOM}, out, ρ, n_ice_1, z_adv_1, n_ice_2, z_adv_2, dt,
) where {FT, MOM <: CMP.TwoMoment} = out
# Three-moment ice: convert each category's true sixth-moment rate onto its
# advected variable (see `_convert_z_tendency`).
@inline function _convert_z_tendency_2cat(
    scheme::CMP.ParametersP3{FT, MOM}, out, ρ, n_ice_1, z_adv_1, n_ice_2, z_adv_2, dt,
) where {FT, MOM <: CMP.ThreeMoment}
    dz_1 = _dz_adv_dt(scheme, ρ, n_ice_1, z_adv_1, out.dn_ice_1_dt, out.dz_ice_1_dt, dt)
    dz_2 = _dz_adv_dt(scheme, ρ, n_ice_2, z_adv_2, out.dn_ice_2_dt, out.dz_ice_2_dt, dt)
    return merge(out, (; dz_ice_1_dt = dz_1, dz_ice_2_dt = dz_2))
end

# Rate of the advected reflectivity variable from the true-moment rates: the
# net change of `advected_reflectivity` of the moments over the step (see the
# three-moment host documentation). The current and updated moments are floored
# at zero for the square root: the prognostic number can undershoot zero by
# transport.
@inline function _dz_adv_dt(scheme, ρ, n_ice, z_adv, dn_dt, dz_dt, dt)
    ρz_ice =
        CMP3.reflectivity_from_advected(scheme.moments, ρ * z_adv, ρ * n_ice)
    z_ice = ρz_ice / ρ
    n0 = max(zero(n_ice), n_ice)
    n1 = max(zero(n_ice), n_ice + dn_dt * dt)
    z1 = max(zero(z_ice), z_ice + dz_dt * dt)
    return (CMP3.advected_reflectivity(n1, z1) - CMP3.advected_reflectivity(n0, z_ice)) / dt
end

# Two-moment ice carries no reflectivity field: pass the tendency through.
@inline _convert_z_tendency(
    ::CMP.ParametersP3{FT, MOM}, out, ρ, n_ice, z_adv, dt,
) where {FT, MOM <: CMP.TwoMoment} = out
# Three-moment ice: convert the true sixth-moment rate `dz_ice_dt` into the rate
# of the advected variable, so the additive host update lands on
# ρz_adv = ρ·√(n·z_ice) of the microphysics-updated moments (the outbound
# transform of [`advected_reflectivity`](@ref)).
@inline _convert_z_tendency(
    scheme::CMP.ParametersP3{FT, MOM}, out, ρ, n_ice, z_adv, dt,
) where {FT, MOM <: CMP.ThreeMoment} = merge(
    out,
    (; dz_ice_dt = _dz_adv_dt(scheme, ρ, n_ice, z_adv, out.dn_ice_dt, out.dz_ice_dt, dt)),
)

# Quadrature rule for the reflectivity-weighted velocity integral, at the order
# of the CM reflectivity quadrature study. Constructed once per float type:
# Gauss-Legendre construction is host-side only (FastGaussQuadrature), so the
# rule is built here and passed into the kernel.
const _P3_REFLECTIVITY_QUAD_F32 =
    CMP3.GaussLegendre(Float32, CMP3.REFLECTIVITY_QUADRATURE_ORDER)
const _P3_REFLECTIVITY_QUAD_F64 =
    CMP3.GaussLegendre(Float64, CMP3.REFLECTIVITY_QUADRATURE_ORDER)
_p3_reflectivity_quadrature(::Type{Float32}) = _P3_REFLECTIVITY_QUAD_F32
_p3_reflectivity_quadrature(::Type{Float64}) = _P3_REFLECTIVITY_QUAD_F64

# Fill the single-category feature-configuration P3 sedimentation velocities
# (`ᶜwnᵢ`, `ᶜwᵢ`, and `ᶜwz` for the advected reflectivity under three-moment
# ice) and the water/energy sedimentation fluxes. The liquid-on-ice mass
# sediments with the whole-particle mass-weighted velocity as liquid-phase
# condensate; the advected reflectivity carries no mass or energy.
function _set_p3_velocities_and_fluxes!(
    Y, p, m::NonEquilibriumMicrophysics2M{TM, MOM, LIQ, 1},
) where {TM, MOM, LIQ}
    (; ᶜwₗ, ᶜwᵣ, ᶜwᵢ, ᶜwnᵢ, ᶜlogλ, ᶜwₜqₜ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core
    (; ρ, ρq_lcl, ρq_rai, ρq_ice, ρn_ice, ρq_rim, ρb_rim) = Y.c
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    p3_ice = cm2p.ice
    scheme = p3_ice.scheme
    vp = p3_ice.terminal_velocity

    ᶜρq_liq = p3_predicts_liquid(m) ? Y.c.ρq_liq_on_ice : (@. lazy(zero(ρ)))
    ᶜρz_adv = p3_three_moment(m) ? Y.c.ρz_adv : (@. lazy(zero(ρ)))
    ᶜstate = @. lazy(
        _p3_state_from_volumetric(
            scheme, max(0, ρq_ice), max(0, ρn_ice), max(0, ρq_rim), max(0, ρb_rim),
            max(0, ᶜρq_liq), max(0, ᶜρz_adv),
        ),
    )
    ᶜshape = @. lazy(CMP3.get_distribution_shape(ᶜstate))
    @. ᶜlogλ = _p3_shape_logλ(ᶜshape)
    @. ᶜwnᵢ = CMP3.ice_terminal_velocity_number_weighted(
        vp,
        ρ,
        ᶜstate,
        ᶜshape;
        quad = p3_ice.quad,
    )
    @. ᶜwᵢ =
        CMP3.ice_terminal_velocity_mass_weighted(vp, ρ, ᶜstate, ᶜshape; quad = p3_ice.quad)
    if p3_three_moment(m)
        ᶜwz = p.precomputed.ᶜwz
        quad_z = _p3_reflectivity_quadrature(eltype(p.params))
        @. ᶜwz = CMP3.ice_terminal_velocity_reflectivity_weighted(
            vp, ρ, ᶜstate, ᶜshape; quad = quad_z,
        )
    end
    @. ᶜwₜqₜ =
        Geometry.WVector(ᶜwₗ * ρq_lcl + ᶜwᵢ * ρq_ice + ᶜwᵢ * ᶜρq_liq + ᶜwᵣ * ρq_rai) / ρ
    @. ᶜwₕhₜ =
        Geometry.WVector(
            ᶜwₗ * ρq_lcl * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
            ᶜwᵢ * ρq_ice * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
            ᶜwᵢ * ᶜρq_liq * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
            ᶜwᵣ * ρq_rai * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))),
        ) / ρ
    return nothing
end

# Two-category variant: per-category states, shapes, and weighted velocities
# (`ᶜwᵢ_j`, `ᶜwnᵢ_j`, and `ᶜwz_j` under three-moment ice); the water/energy
# fluxes accumulate over both categories. `ᶜlogλ` holds the category-1 slope.
function _set_p3_velocities_and_fluxes!(
    Y, p, m::NonEquilibriumMicrophysics2M{TM, MOM, LIQ, 2},
) where {TM, MOM, LIQ}
    (; ᶜwₗ, ᶜwᵣ, ᶜlogλ, ᶜwₜqₜ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core
    (; ρ, ρq_lcl, ρq_rai) = Y.c
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    p3_ice = cm2p.ice
    scheme = p3_ice.scheme
    vp = p3_ice.terminal_velocity

    @. ᶜwₜqₜ = Geometry.WVector(ᶜwₗ * ρq_lcl + ᶜwᵣ * ρq_rai) / ρ
    @. ᶜwₕhₜ =
        Geometry.WVector(
            ᶜwₗ * ρq_lcl * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
            ᶜwᵣ * ρq_rai * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))),
        ) / ρ
    for j in 1:2
        ᶜρq_ice = getproperty(Y.c, Symbol(:ρq_ice_, j))
        ᶜρn_ice = getproperty(Y.c, Symbol(:ρn_ice_, j))
        ᶜρq_rim = getproperty(Y.c, Symbol(:ρq_rim_, j))
        ᶜρb_rim = getproperty(Y.c, Symbol(:ρb_rim_, j))
        ᶜρq_liq =
            p3_predicts_liquid(m) ?
            getproperty(Y.c, Symbol(:ρq_liq_on_ice_, j)) : (@. lazy(zero(ρ)))
        ᶜρz_adv =
            p3_three_moment(m) ? getproperty(Y.c, Symbol(:ρz_adv_, j)) :
            (@. lazy(zero(ρ)))
        ᶜwᵢ_j = getproperty(p.precomputed, Symbol(:ᶜwᵢ_, j))
        ᶜwnᵢ_j = getproperty(p.precomputed, Symbol(:ᶜwnᵢ_, j))
        ᶜstate = @. lazy(
            _p3_state_from_volumetric(
                scheme, max(0, ᶜρq_ice), max(0, ᶜρn_ice), max(0, ᶜρq_rim),
                max(0, ᶜρb_rim), max(0, ᶜρq_liq), max(0, ᶜρz_adv),
            ),
        )
        ᶜshape = @. lazy(CMP3.get_distribution_shape(ᶜstate))
        if j == 1
            @. ᶜlogλ = _p3_shape_logλ(ᶜshape)
        end
        @. ᶜwnᵢ_j = CMP3.ice_terminal_velocity_number_weighted(
            vp, ρ, ᶜstate, ᶜshape; quad = p3_ice.quad,
        )
        @. ᶜwᵢ_j = CMP3.ice_terminal_velocity_mass_weighted(
            vp, ρ, ᶜstate, ᶜshape; quad = p3_ice.quad,
        )
        if p3_three_moment(m)
            ᶜwz_j = getproperty(p.precomputed, Symbol(:ᶜwz_, j))
            quad_z = _p3_reflectivity_quadrature(eltype(p.params))
            @. ᶜwz_j = CMP3.ice_terminal_velocity_reflectivity_weighted(
                vp, ρ, ᶜstate, ᶜshape; quad = quad_z,
            )
        end
        @. ᶜwₜqₜ += Geometry.WVector(ᶜwᵢ_j * ᶜρq_ice + ᶜwᵢ_j * ᶜρq_liq) / ρ
        @. ᶜwₕhₜ +=
            Geometry.WVector(
                ᶜwᵢ_j * ᶜρq_ice * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ_j, ᶜu))) +
                ᶜwᵢ_j * ᶜρq_liq * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ_j, ᶜu))),
            ) / ρ
    end
    return nothing
end

_set_p3_velocities_and_fluxes!(Y, p, m::NonEquilibriumMicrophysics2M) =
    error("the 2M+P3 sedimentation velocity fill is not implemented for n_categories > 2")

function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₜqₜ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core
    (; terminal_velocity_mode) = p.atmos
    cmc = CAP.microphysics_cloud_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar
    @. ᶜρwₕhₜ = 0

    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        terminal_velocity_mode,
        name,
        cmc,
        cmp,
        ρ,
        q,
    )

    microphysics_tracers = (
        (@name(q_lcl), @name(ᶜwₗ)),
        (@name(q_icl), @name(ᶜwᵢ)),
        (@name(q_rai), @name(ᶜwᵣ)),
        (@name(q_sno), @name(ᶜwₛ)),
    )
    MatrixFields.unrolled_foreach(microphysics_tracers) do (χ_name, w_name)
        MatrixFields.has_field(Y.c, get_ρχ_name(χ_name)) || return

        e_int_func = internal_energy_func(χ_name)

        ᶜρχ = MatrixFields.get_field(Y.c, get_ρχ_name(χ_name))
        ᶜw = MatrixFields.get_field(p.precomputed, w_name)
        @. ᶜw = terminal_velocity_function(χ_name, Y.c.ρ, max(zero(Y.c.ρ), ᶜρχ / Y.c.ρ))

        @. ᶜρwₕhₜ += ᶜw * ᶜρχ * (e_int_func(thp, ᶜT) + ᶜΦ + $(Kin(ᶜw, ᶜu)))
    end

    # compute their contributions to energy and total water advection
    @. ᶜwₕhₜ = Geometry.WVector(ᶜρwₕhₜ) / Y.c.ρ
    @. ᶜwₜqₜ =
        Geometry.WVector(
            ᶜwₗ * Y.c.ρq_lcl +
            ᶜwᵢ * Y.c.ρq_icl +
            ᶜwᵣ * Y.c.ρq_rai +
            ᶜwₛ * Y.c.ρq_sno,
        ) / Y.c.ρ
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜΦ) = p.core
    (; ᶜp) = p.precomputed
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₜqₜ, ᶜwₕhₜ) = p.precomputed
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs, ᶜTʲs, ᶜρʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    (; terminal_velocity_mode) = p.atmos

    cmc = CAP.microphysics_cloud_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    ᶜρ⁰ = @. lazy(
        TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
    )
    ᶜρa⁰ = @. lazy(ρa⁰(Y.c.ρ, Y.c.sgsʲs, turbconv_model))
    n = n_mass_flux_subdomains(turbconv_model)

    # scratch to compute env mass flux
    ᶜimplied_env_mass_flux = p.scratch.ᶜtemp_scalar
    # scratch to add positive masses of subdomains
    # TODO use Y.c.ρq instead of ᶜρχ for computing gs velocities by averaging velocities
    # over subdomains once negative subdomain mass issues are resolved
    # We use positive masses for mass-weighted averaging gs terminal velocity. This ensures
    # that the value remains between sgs terminal velocity values (important for stability).
    ᶜρχ = p.scratch.ᶜtemp_scalar_2
    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar_3
    @. ᶜρwₕhₜ = 0

    # Compute gs sedimentation velocity based on subdomain velocities
    # assuming grid-scale flux equals to the sum of sub-grid-scale fluxes.

    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        terminal_velocity_mode,
        name,
        cmc,
        cmp,
        ρ,
        q,
    )

    microphysics_tracers = (
        (@name(q_lcl), @name(ᶜwₗʲs.:(1)), @name(ᶜwₗ)),
        (@name(q_icl), @name(ᶜwᵢʲs.:(1)), @name(ᶜwᵢ)),
        (@name(q_rai), @name(ᶜwᵣʲs.:(1)), @name(ᶜwᵣ)),
        (@name(q_sno), @name(ᶜwₛʲs.:(1)), @name(ᶜwₛ)),
    )
    MatrixFields.unrolled_foreach(microphysics_tracers) do (χ_name, wʲ_name, w_name)
        MatrixFields.has_field(Y.c.sgsʲs.:(1), χ_name) || return

        e_int_func = internal_energy_func(χ_name)
        ᶜw = MatrixFields.get_field(p.precomputed, w_name)

        ᶜχ⁰ = ᶜspecific_env_value(χ_name, Y, p)
        ᶜρa⁰χ⁰ = @. lazy(max(zero(Y.c.ρ), ᶜρa⁰) * max(zero(Y.c.ρ), ᶜχ⁰))
        @. ᶜρχ = ᶜρa⁰χ⁰
        @. ᶜw = ᶜρa⁰χ⁰ * terminal_velocity_function(χ_name, ᶜρ⁰, ᶜχ⁰)
        @. ᶜimplied_env_mass_flux = 0
        # add updraft contributions
        for j in 1:n
            ᶜχʲ = MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name)
            ᶜwʲ = MatrixFields.get_field(p.precomputed, wʲ_name)

            ᶜρaʲχʲ = @. lazy(
                max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa) *
                max(zero(Y.c.ρ), ᶜχʲ),
            )
            @. ᶜρχ += ᶜρaʲχʲ
            @. ᶜwʲ = terminal_velocity_function(χ_name, ᶜρʲs.:($$j), max(zero(Y.c.ρ), ᶜχʲ))
            @. ᶜw += ᶜρaʲχʲ * ᶜwʲ
            @. ᶜimplied_env_mass_flux -=
                Y.c.sgsʲs.:($$j).ρa * ᶜχʲ * ᶜwʲ

            # Add contributions to energy and total water advection
            @. ᶜρwₕhₜ +=
                Y.c.sgsʲs.:($$j).ρa * ᶜwʲ * ᶜχʲ * (e_int_func(thp, ᶜTʲs.:($$j)) + ᶜΦ)
        end
        # average
        @. ᶜw = gs_terminal_velocity(
            microphysics_model,
            terminal_velocity_mode,
            χ_name,
            ᶜw,
            ᶜρχ,
        )
        @. ᶜimplied_env_mass_flux += MatrixFields.get_field(Y.c, get_ρχ_name(χ_name)) * ᶜw
        # contribution of env sedimentation to htot
        @. ᶜρwₕhₜ += ᶜimplied_env_mass_flux * (e_int_func(thp, ᶜT⁰) + ᶜΦ)
    end

    @. ᶜwₕhₜ = Geometry.WVector(ᶜρwₕhₜ) / Y.c.ρ
    @. ᶜwₜqₜ =
        Geometry.WVector(
            ᶜwₗ * Y.c.ρq_lcl +
            ᶜwᵢ * Y.c.ρq_icl +
            ᶜwᵣ * Y.c.ρq_rai +
            ᶜwₛ * Y.c.ρq_sno,
        ) / Y.c.ρ

    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwnᵢ, ᶜwᵣ, ᶜwₙₗ, ᶜwₙᵣ, ᶜwₜqₜ, ᶜwₕhₜ) = p.precomputed
    (; ᶜΦ) = p.core
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwnᵢʲs, ᶜwᵣʲs, ᶜwₙₗʲs, ᶜwₙᵣʲs, ᶜlogλʲs) = p.precomputed
    (; ᶜwnᵢ⁰, ᶜwᵢ⁰, ᶜlogλ⁰) = p.precomputed
    (; ᶜp, ᶜTʲs, ᶜρʲs, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    cmc = CAP.microphysics_cloud_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    FT = eltype(p.params)

    ᶜρ⁰ = @. lazy(
        TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
    )
    ᶜρa⁰ = @. lazy(ρa⁰(Y.c.ρ, Y.c.sgsʲs, turbconv_model))
    n = n_mass_flux_subdomains(turbconv_model)

    # scratch to compute env velocities
    ᶜw⁰ = p.scratch.ᶜtemp_scalar
    # scratch to add positive masses of subdomains
    # TODO use Y.c.ρq instead of ᶜρχ for computing gs velocities by averaging velocities
    # over subdomains once negative subdomain mass issues are resolved
    ᶜρχ = p.scratch.ᶜtemp_scalar_2
    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar_3

    # Compute grid-scale sedimentation velocity based on subdomain velocities
    # assuming grid-scale flux is equal to the  sum of sub-grid-scale fluxes.

    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), Y, p)
    ᶜn_lcl⁰ = ᶜspecific_env_value(@name(n_lcl), Y, p)
    ###
    ### Cloud liquid (number)
    ###
    @. ᶜw⁰ = getindex(
        CM2.cloud_terminal_velocity(
            cm2p.warm_rain.seifert_beheng.pdf_c,
            cmc.stokes,
            max(zero(Y.c.ρ), ᶜq_lcl⁰),
            ᶜρ⁰,
            max(zero(Y.c.ρ), ᶜn_lcl⁰),
        ),
        1,
    )
    @. ᶜwₙₗ = ᶜρa⁰ * ᶜn_lcl⁰ * ᶜw⁰
    @. ᶜρχ = max(zero(Y.c.ρ), ᶜρa⁰ * ᶜn_lcl⁰)
    for j in 1:n
        @. ᶜwₙₗʲs.:($$j) = getindex(
            CM2.cloud_terminal_velocity(
                cm2p.warm_rain.seifert_beheng.pdf_c,
                cmc.stokes,
                max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).q_lcl),
                ᶜρʲs.:($$j),
                max(zero(Y.c.ρ), ᶜρʲs.:($$j) * Y.c.sgsʲs.:($$j).n_lcl),
            ),
            1,
        )
        @. ᶜwₙₗ += Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).n_lcl * ᶜwₙₗʲs.:($$j)
        @. ᶜρχ += max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).n_lcl)
    end
    @. ᶜwₙₗ = ifelse(ᶜρχ > FT(0), ᶜwₙₗ / ᶜρχ, FT(0))

    ###
    ### Cloud liquid (mass)
    ###
    @. ᶜw⁰ = getindex(
        CM2.cloud_terminal_velocity(
            cm2p.warm_rain.seifert_beheng.pdf_c,
            cmc.stokes,
            max(zero(Y.c.ρ), ᶜq_lcl⁰),
            ᶜρ⁰,
            max(zero(Y.c.ρ), ᶜn_lcl⁰),
        ),
        2,
    )
    @. ᶜwₗ = ᶜρa⁰ * ᶜq_lcl⁰ * ᶜw⁰
    @. ᶜρχ = max(zero(Y.c.ρ), ᶜρa⁰ * ᶜq_lcl⁰)
    for j in 1:n
        @. ᶜwₗʲs.:($$j) = getindex(
            CM2.cloud_terminal_velocity(
                cm2p.warm_rain.seifert_beheng.pdf_c,
                cmc.stokes,
                max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).q_lcl),
                ᶜρʲs.:($$j),
                max(zero(Y.c.ρ), ᶜρʲs.:($$j) * Y.c.sgsʲs.:($$j).n_lcl),
            ),
            2,
        )
        @. ᶜwₗ += Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).q_lcl * ᶜwₗʲs.:($$j)
        @. ᶜρχ += max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).q_lcl)
    end
    @. ᶜwₗ = ifelse(ᶜρχ > FT(0), ᶜwₗ / ᶜρχ, FT(0))
    # contribution of env cloud liquid advection to htot advection
    @. ᶜρwₕhₜ = ᶜρa⁰ * ᶜq_lcl⁰ * ᶜw⁰ * (Iₗ(thp, ᶜT⁰) + ᶜΦ)

    ###
    ### Ice
    ###
    # Refresh the P3 slopes `ᶜlogλ⁰`/`ᶜlogλʲs` from the current `Y`, then build
    # each subdomain's / the environment's P3 state via the regularised
    # `state_from_prognostic` (clamps F_rim/ρ_rim, avoids 0/0 for unrimed ice).
    p3_ice = cm2p.ice
    set_p3_logλ!(Y, p, microphysics_model, turbconv_model)
    ᶜq_ice⁰ = ᶜspecific_env_value(@name(q_ice), Y, p)
    ᶜn_ice⁰ = ᶜspecific_env_value(@name(n_ice), Y, p)
    ᶜq_rim⁰ = ᶜspecific_env_value(@name(q_rim), Y, p)
    ᶜb_rim⁰ = ᶜspecific_env_value(@name(b_rim), Y, p)

    # Environment P3 state + velocities
    ᶜstate_p3⁰ = @. lazy(
        CMP3.state_from_prognostic(p3_ice.scheme,
            max(0, ᶜq_ice⁰), max(0, ᶜn_ice⁰),
            max(0, ᶜq_rim⁰), max(0, ᶜb_rim⁰),
        ),
    )
    args⁰ = (p3_ice.terminal_velocity, ᶜρ⁰, ᶜstate_p3⁰, ᶜlogλ⁰)
    @. ᶜwnᵢ⁰ = CMP3.ice_terminal_velocity_number_weighted(args⁰...; quad = p3_ice.quad)
    @. ᶜwᵢ⁰ = CMP3.ice_terminal_velocity_mass_weighted(args⁰...; quad = p3_ice.quad)

    # Per-subdomain P3 state + velocities
    for j in 1:n
        ᶜYʲ = Y.c.sgsʲs.:($j)
        ᶜstate_p3ʲ = @. lazy(
            CMP3.state_from_prognostic(
                p3_ice.scheme,
                max(0, ᶜYʲ.q_ice), max(0, ᶜYʲ.n_ice),
                max(0, ᶜYʲ.q_rim), max(0, ᶜYʲ.b_rim),
            ),
        )
        @. ᶜwᵢʲs.:($$j) = CMP3.ice_terminal_velocity_mass_weighted(
            p3_ice.terminal_velocity, ᶜρʲs.:($$j), ᶜstate_p3ʲ, ᶜlogλʲs.:($$j);
            quad = p3_ice.quad,
        )
        @. ᶜwnᵢʲs.:($$j) = CMP3.ice_terminal_velocity_number_weighted(
            p3_ice.terminal_velocity, ᶜρʲs.:($$j), ᶜstate_p3ʲ, ᶜlogλʲs.:($$j);
            quad = p3_ice.quad,
        )
    end

    # Grid-mean mass-weighted ice velocity = ρa·q_ice-weighted average
    @. ᶜwᵢ = ᶜρa⁰ * ᶜq_ice⁰ * ᶜwᵢ⁰
    @. ᶜρχ = max(zero(Y.c.ρ), ᶜρa⁰ * ᶜq_ice⁰)
    for j in 1:n
        @. ᶜwᵢ += Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).q_ice * ᶜwᵢʲs.:($$j)
        @. ᶜρχ += max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).q_ice)
    end
    @. ᶜwᵢ = ifelse(ᶜρχ > FT(0), ᶜwᵢ / ᶜρχ, FT(0))

    # Grid-mean number-weighted ice velocity = ρa·n_ice-weighted average
    @. ᶜwnᵢ = ᶜρa⁰ * ᶜn_ice⁰ * ᶜwnᵢ⁰
    @. ᶜρχ = max(zero(Y.c.ρ), ᶜρa⁰ * ᶜn_ice⁰)
    for j in 1:n
        @. ᶜwnᵢ += Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).n_ice * ᶜwnᵢʲs.:($$j)
        @. ᶜρχ += max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).n_ice)
    end
    @. ᶜwnᵢ = ifelse(ᶜρχ > FT(0), ᶜwnᵢ / ᶜρχ, FT(0))

    # contribution of env cloud ice advection to htot advection
    @. ᶜρwₕhₜ += ᶜρa⁰ * ᶜq_ice⁰ * ᶜwᵢ⁰ * (Iᵢ(thp, ᶜT⁰) + ᶜΦ)

    ###
    ### Rain (number)
    ###
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), Y, p)
    ᶜn_rai⁰ = ᶜspecific_env_value(@name(n_rai), Y, p)
    @. ᶜw⁰ = getindex(
        CM2.rain_terminal_velocity(
            cm2p.warm_rain.seifert_beheng,
            cmc.Ch2022.rain,
            max(zero(Y.c.ρ), ᶜq_rai⁰),
            ᶜρ⁰,
            max(zero(Y.c.ρ), ᶜn_rai⁰),
        ),
        1,
    )
    @. ᶜwₙᵣ = ᶜρa⁰ * ᶜn_rai⁰ * ᶜw⁰
    @. ᶜρχ = max(zero(Y.c.ρ), ᶜρa⁰ * ᶜn_rai⁰)
    for j in 1:n
        @. ᶜwₙᵣʲs.:($$j) = getindex(
            CM2.rain_terminal_velocity(
                cm2p.warm_rain.seifert_beheng,
                cmc.Ch2022.rain,
                max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).q_rai),
                ᶜρʲs.:($$j),
                max(zero(Y.c.ρ), ᶜρʲs.:($$j) * Y.c.sgsʲs.:($$j).n_rai),
            ),
            1,
        )
        @. ᶜwₙᵣ += Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).n_rai * ᶜwₙᵣʲs.:($$j)
        @. ᶜρχ += max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).n_rai)
    end
    @. ᶜwₙᵣ = ifelse(ᶜρχ > FT(0), ᶜwₙᵣ / ᶜρχ, FT(0))

    ###
    ### Rain (mass)
    ###
    @. ᶜw⁰ = getindex(
        CM2.rain_terminal_velocity(
            cm2p.warm_rain.seifert_beheng,
            cmc.Ch2022.rain,
            max(zero(Y.c.ρ), ᶜq_rai⁰),
            ᶜρ⁰,
            max(zero(Y.c.ρ), ᶜn_rai⁰),
        ),
        2,
    )
    @. ᶜwᵣ = ᶜρa⁰ * ᶜq_rai⁰ * ᶜw⁰
    @. ᶜρχ = max(zero(Y.c.ρ), ᶜρa⁰ * ᶜq_rai⁰)
    for j in 1:n
        @. ᶜwᵣʲs.:($$j) = getindex(
            CM2.rain_terminal_velocity(
                cm2p.warm_rain.seifert_beheng,
                cmc.Ch2022.rain,
                max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).q_rai),
                ᶜρʲs.:($$j),
                max(zero(Y.c.ρ), ᶜρʲs.:($$j) * Y.c.sgsʲs.:($$j).n_rai),
            ),
            2,
        )
        @. ᶜwᵣ += Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).q_rai * ᶜwᵣʲs.:($$j)
        @. ᶜρχ += max(zero(Y.c.ρ), Y.c.sgsʲs.:($$j).ρa * Y.c.sgsʲs.:($$j).q_rai)
    end
    @. ᶜwᵣ = ifelse(ᶜρχ > FT(0), ᶜwᵣ / ᶜρχ, FT(0))
    # contribution of env rain advection to qtot advection
    @. ᶜρwₕhₜ += ᶜρa⁰ * ᶜq_rai⁰ * ᶜw⁰ * (Iₗ(thp, ᶜT⁰) + ᶜΦ)

    # Add contributions to energy and total water advection
    # TODO do we need to add kinetic energy of subdomains?
    for j in 1:n
        @. ᶜρwₕhₜ +=
            Y.c.sgsʲs.:($$j).ρa *
            (
                ᶜwₗʲs.:($$j) * Y.c.sgsʲs.:($$j).q_lcl * (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ) +
                ᶜwᵣʲs.:($$j) * Y.c.sgsʲs.:($$j).q_rai * (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ) +
                ᶜwᵢʲs.:($$j) * Y.c.sgsʲs.:($$j).q_ice * (Iᵢ(thp, ᶜTʲs.:($$j)) + ᶜΦ)
            )
    end
    @. ᶜwₕhₜ = Geometry.WVector(ᶜρwₕhₜ) / Y.c.ρ

    @. ᶜwₜqₜ = WVec(ᶜwₗ * Y.c.ρq_lcl + ᶜwᵢ * Y.c.ρq_ice + ᶜwᵣ * Y.c.ρq_rai) / Y.c.ρ

    return nothing
end
function set_precipitation_velocities!(
    Y, p, microphysics_model::NonEquilibriumMicrophysics2M, turbconv_model,
)
    ## liquid quantities (2M warm rain)
    (; ᶜwₗ, ᶜwᵣ, ᶜwₙₗ, ᶜwₙᵣ, ᶜwₜqₜ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core

    (; ρ, ρq_lcl, ρn_lcl, ρq_rai, ρn_rai) = Y.c
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    cmc = CAP.microphysics_cloud_params(p.params)

    # Access 2M warm rain params from unified container
    sb = cm2p.warm_rain.seifert_beheng
    rtv = cmc.Ch2022.rain  # Rain terminal velocity from cloud_params

    # Number- and mass weighted rain terminal velocity [m/s]
    ᶜrai_w_terms = @. lazy(
        CM2.rain_terminal_velocity(
            sb, rtv,
            max(zero(ρ), specific(ρq_rai, ρ)),
            ρ, max(zero(ρ), ρn_rai),
        ),
    )
    @. ᶜwₙᵣ = getindex(ᶜrai_w_terms, 1)
    @. ᶜwᵣ = getindex(ᶜrai_w_terms, 2)
    # Number- and mass weighted cloud liquid terminal velocity [m/s]
    ᶜliq_w_terms = @. lazy(
        CM2.cloud_terminal_velocity(
            sb.pdf_c, cmc.stokes,
            max(zero(ρ), specific(ρq_lcl, ρ)),
            ρ, max(zero(ρ), ρn_lcl),
        ),
    )
    @. ᶜwₙₗ = getindex(ᶜliq_w_terms, 1)
    @. ᶜwₗ = getindex(ᶜliq_w_terms, 2)

    ## Ice quantities
    if p3_has_features(microphysics_model)
        # Feature configurations solve the full P3 shape per cell and use the
        # mixed-particle (liquid) and reflectivity-weighted (three-moment)
        # velocities; the water/energy fluxes are filled together.
        _set_p3_velocities_and_fluxes!(Y, p, microphysics_model)
    else
        (; ρq_ice, ρn_ice, ρq_rim, ρb_rim) = Y.c
        (; ᶜwᵢ) = p.precomputed

        # P3 ice params from unified container
        p3_ice = cm2p.ice

        # Refresh the P3 slope `ᶜlogλ` from the current `Y`, then build the P3
        # state via the regularised `state_from_prognostic`, which clamps
        # F_rim/ρ_rim and avoids the raw `ρq_rim/ρb_rim` 0/0 for unrimed ice
        # (`ρb_rim = 0`), whose NaN `ρ_rim` would otherwise poison `logλ` and
        # the velocities.
        (; ᶜlogλ, ᶜwnᵢ) = p.precomputed
        set_p3_logλ!(Y, p, microphysics_model, turbconv_model)
        ᶜstate_p3 = @. lazy(
            CMP3.state_from_prognostic(p3_ice.scheme,
                max(0, ρq_ice), max(0, ρn_ice), max(0, ρq_rim), max(0, ρb_rim),
            ),
        )
        args = (p3_ice.terminal_velocity, ρ, ᶜstate_p3, ᶜlogλ)
        @. ᶜwnᵢ = CMP3.ice_terminal_velocity_number_weighted(args...; quad = p3_ice.quad)
        @. ᶜwᵢ = CMP3.ice_terminal_velocity_mass_weighted(args...; quad = p3_ice.quad)

        # compute their contributions to energy and total water advection
        @. ᶜwₜqₜ = Geometry.WVector(ᶜwₗ * ρq_lcl + ᶜwᵢ * ρq_ice + ᶜwᵣ * ρq_rai) / ρ
        @. ᶜwₕhₜ =
            Geometry.WVector(
                ᶜwₗ * ρq_lcl * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
                ᶜwᵢ * ρq_ice * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
                ᶜwᵣ * ρq_rai * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))),
            ) / ρ
    end
    return nothing
end

"""
    update_implicit_microphysics_cache!(Y, p, microphysics_model, turbconv_model)

Refresh microphysics precomputed quantities that depend on the current Newton
iterate `Y`.  Called from `set_implicit_precomputed_quantities!` at every
Newton iteration of the implicit solve.

All schemes freeze the specific microphysics tendencies computed in the
explicit stage; only density-weighted source terms and surface fluxes are
refreshed here.

  - **0M**: recomputes `ρ × mp_tendency.dq_tot_dt` from the frozen
    `ᶜmp_tendency` (ρ × tendency).  For EDMF variants, the per-subdomain
    specific tendencies are re-aggregated with the current ρ / ρa.
  - **1M/2M**: refreshes only `set_precipitation_surface_fluxes!`.  The
    specific tendencies (mp_tendency) are frozen; density weighting is
    applied at tendency-evaluation time in `tendency.jl`.
  - **default**: no-op (microphysics not active or not implicit).
"""
update_implicit_microphysics_cache!(Y, p, _, _) = nothing

function update_implicit_microphysics_cache!(
    Y, p, mm::EquilibriumMicrophysics0M, _,
)
    (; ᶜmp_tendency, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    @. ᶜρ_dq_tot_dt = Y.c.ρ * ᶜmp_tendency.dq_tot_dt
    @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr

    set_precipitation_surface_fluxes!(Y, p, mm)
    return nothing
end

function update_implicit_microphysics_cache!(
    Y, p, mm::EquilibriumMicrophysics0M, tm::PrognosticEDMFX,
)
    (; ᶜmp_tendencyʲs, ᶜmp_tendency⁰) = p.precomputed
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    n = n_mass_flux_subdomains(tm)

    @. ᶜρ_dq_tot_dt = ᶜmp_tendency⁰.dq_tot_dt * ρa⁰(Y.c.ρ, Y.c.sgsʲs, tm)
    @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency⁰.e_tot_hlpr
    for j in 1:n
        ρdq_tot_dtʲ = @. lazy(Y.c.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt)
        @. ᶜρ_dq_tot_dt += ρdq_tot_dtʲ
        @. ᶜρ_de_tot_dt += ρdq_tot_dtʲ * ᶜmp_tendencyʲs.:($$j).e_tot_hlpr
    end
    set_precipitation_surface_fluxes!(Y, p, mm)
    return nothing
end

function update_implicit_microphysics_cache!(
    Y, p, mm::NonEquilibriumMicrophysics, _,
)
    set_precipitation_surface_fluxes!(Y, p, mm)
    return nothing
end

"""
    set_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)

Compute and cache the microphysics source terms (`ᶜmp_tendency`, Jacobian
coefficients, etc.) for the current state `Y`.

**Dispatch table** (microphysics_model × turbconv_model):

| Model    | Nothing / default      | PrognosticEDMFX  |
|:-------- |:---------------------- |:---------------- |
| DryModel | no-op                  | no-op (fallback) |
| 0M       | grid-mean (± SGS quad) | EDMF-weighted    |
| 1M       | grid-mean (± SGS quad) | EDMF-weighted    |
| 2M       | grid-mean              | EDMF-weighted    |

**Non-EDMF path** computes microphysics on the grid-mean state, with an optional sum over
SGS quadrature points (controlled by `p.atmos.sgs_quadrature`) to sample subgrid variability.

**EDMF path** computes tendencies separately for updrafts and the environment:

*Updrafts* use direct BMT evaluation (no SGS quadrature) because:

 1. Updrafts are coherent turbulent structures with more homogeneous thermodynamic properties
 2. Updraft area fraction is usually small (~1-10%), so SGS variance within updrafts has limited
    impact on the grid-mean tendency.

*Environment* uses SGS quadrature integration (when `sgs_quadrature` is configured) because
the environment dominates the grid-mean variance. The quadrature captures subgrid-scale
fluctuations in temperature and moisture, which is important for threshold processes like
condensation/evaporation at cloud edges.

The grid-mean source is then the area-weighted sum:
`ᶜS_ρq_tot = ᶜSqₜᵐ⁰ * ᶜρa⁰ + Σⱼ ᶜSqₜᵐʲ * ᶜρaʲ`
"""
set_microphysics_tendency_cache!(Y, p, _, _) = nothing

###
### 0 Moment Microphysics
###

function set_microphysics_tendency_cache!(Y, p, ::EquilibriumMicrophysics0M, _)
    (; dt) = p
    (; ᶜΦ) = p.core
    (; ᶜT, ᶜq_tot_nonneg, ᶜmp_tendency) = p.precomputed

    cm0 = CAP.microphysics_0m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    ### Grid-mean microphysics tendency with/without quadrature sampling.
    sgs_quad = p.atmos.sgs_quadrature
    if not_quadrature(sgs_quad)
        # Evaluate on the grid-mean.
        (; ᶜq_liq, ᶜq_ice) = p.precomputed
        @. ᶜmp_tendency = microphysics_tendencies_0m(
            cm0, thp, Y.c.ρ, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜΦ, dt,
        )
    else
        # Evaluate over quadrature points. Both dq_tot_dt and e_tot_hlpr
        # are SGS-averaged so that the energy helper is consistent with
        # the nonlinear dependence on condensate at each quadrature point.
        (; ᶜT′T′, ᶜq′q′) = p.precomputed
        corr_Tq = correlation_Tq(p.params)
        @. ᶜmp_tendency = microphysics_tendencies_0m(
            $(sgs_quad), cm0, thp, Y.c.ρ, ᶜT, ᶜq_tot_nonneg,
            ᶜT′T′, ᶜq′q′, corr_Tq, ᶜΦ, dt,
        )
    end

    # TODO - duplicated with tendency and implicit cache update
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed

    @. ᶜρ_dq_tot_dt = Y.c.ρ * ᶜmp_tendency.dq_tot_dt
    @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr
    return nothing
end

function set_microphysics_tendency_cache!(
    Y, p, ::EquilibriumMicrophysics0M, tm::PrognosticEDMFX,
)
    (; ᶜΦ) = p.core
    (; dt) = p
    (; ᶜp) = p.precomputed

    (; ᶜmp_tendencyʲs, ᶜmp_tendency⁰) = p.precomputed
    (; ᶜρʲs, ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cm0 = CAP.microphysics_0m_params(p.params)

    n = n_mass_flux_subdomains(tm)

    for j in 1:n
        # Point-wise evaluation of microphysics tendencies in the updraft
        @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_0m(
            cm0, thp, ᶜρʲs.:($$j), ᶜTʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
            ᶜq_liqʲs.:($$j), ᶜq_iceʲs.:($$j), ᶜΦ, dt,
        )
    end

    ### Environment contribution with/without quadrature sampling.
    ᶜρ⁰ = @. lazy(
        TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
    )
    sgs_quad = p.atmos.sgs_quadrature
    if not_quadrature(sgs_quad)
        # Evaluate on the grid-mean.
        @. ᶜmp_tendency⁰ = microphysics_tendencies_0m(
            cm0, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜΦ, dt,
        )
    else
        # Evaluate over quadrature points.
        (; ᶜT′T′, ᶜq′q′) = p.precomputed
        corr_Tq = correlation_Tq(p.params)
        @. ᶜmp_tendency⁰ = microphysics_tendencies_0m(
            $(sgs_quad), cm0, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰,
            ᶜT′T′, ᶜq′q′, corr_Tq, ᶜΦ, dt,
        )
    end

    # TODO - duplicated with tendency and implicit cache update
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed

    @. ᶜρ_dq_tot_dt = ᶜmp_tendency⁰.dq_tot_dt * ρa⁰(Y.c.ρ, Y.c.sgsʲs, tm)
    @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency⁰.e_tot_hlpr
    for j in 1:n
        @. ᶜρ_dq_tot_dt += ᶜmp_tendencyʲs.:($$j).dq_tot_dt * Y.c.sgsʲs.:($$j).ρa
        @. ᶜρ_de_tot_dt +=
            ᶜmp_tendencyʲs.:($$j).dq_tot_dt * Y.c.sgsʲs.:($$j).ρa *
            ᶜmp_tendencyʲs.:($$j).e_tot_hlpr
    end

    return nothing
end

###
### 1 Moment Microphysics
###

function set_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, _,
)
    (; dt) = p
    (; ᶜT, ᶜq_tot_nonneg, ᶜmp_tendency) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)

    # Get specific humidities
    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_icl = @. lazy(specific(Y.c.ρq_icl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜq_sno = @. lazy(specific(Y.c.ρq_sno, Y.c.ρ))

    # Grid mean or quadrature sum over the SGS fluctuations
    # (writes into pre-allocated ᶜmp_tendency to avoid NamedTuple allocation)
    sgs_quad = p.atmos.sgs_quadrature
    # Single host-side access of the abstract averaging-mode field; the broadcast
    # below specializes on the concrete mode (function barrier). `n_substeps` is
    # stored on the model, not the mode; the SGS-quadrature path uses `n_substeps_quad`.
    mode = mp1m.tendency_mode
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad
    if not_quadrature(sgs_quad)
        @. ᶜmp_tendency = microphysics_tendencies_1m(
            mode, Y.c.ρ, ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT, cmp, thp, dt, nsubs,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜsgs_moments) = p.precomputed
        corr_Tq = correlation_Tq(p.params)
        α = sgs_variance_fidelity(CAP.cloud_fraction_steepness_scale(p.params))
        @. ᶜmp_tendency = microphysics_tendencies_1m(
            mode, BMT.Microphysics1Moment(), sgs_quad, cmp, thp, Y.c.ρ, ᶜT,
            ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT′T′, ᶜq′q′, corr_Tq, ᶜsgs_moments.λ_lagrange, α,
            dt, nsubs_quad,
        )
    end

    return nothing
end

function set_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, tm::PrognosticEDMFX,
)
    (; dt) = p
    (; ᶜρʲs, ᶜTʲs, ᶜq_tot_nonnegʲs) = p.precomputed
    (; ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    (; ᶜmp_tendency⁰, ᶜmp_tendencyʲs) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)

    n = n_mass_flux_subdomains(tm)
    # Single host-side access of the abstract averaging-mode field; the broadcasts
    # below specialize on the concrete mode (function barrier). `n_substeps` is
    # stored on the model, not the mode; the SGS-quadrature path uses `n_substeps_quad`.
    mode = mp1m.tendency_mode
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad

    ### Updraft contribution
    for j in 1:n
        @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_1m(
            mode, ᶜρʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
            Y.c.sgsʲs.:($$j).q_lcl, Y.c.sgsʲs.:($$j).q_icl,
            Y.c.sgsʲs.:($$j).q_rai, Y.c.sgsʲs.:($$j).q_sno,
            ᶜTʲs.:($$j), cmp, thp, dt, nsubs,
        )
    end

    ### Environment contribution
    # Materialize the environment inputs into scratch fields so the SGS-quadrature
    # microphysics kernel below reads them instead of recomputing them inline at
    # every grid point. `air_density` and the `specific_env_value` reconstructions
    # (grid mean minus updrafts) are otherwise fused into that broadcast and inflate
    # its fixed, per-point cost; hoisting them into cheap separate kernels is
    # numerically identical and materially faster for this register-bound kernel.
    ᶜρ⁰ = p.scratch.ᶜtemp_scalar
    ᶜq_lcl⁰ = p.scratch.ᶜtemp_scalar_2
    ᶜq_icl⁰ = p.scratch.ᶜtemp_scalar_3
    ᶜq_rai⁰ = p.scratch.ᶜtemp_scalar_4
    ᶜq_sno⁰ = p.scratch.ᶜtemp_scalar_5
    @. ᶜρ⁰ = TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰)
    ᶜq_lcl⁰ .= ᶜspecific_env_value(@name(q_lcl), Y, p)
    ᶜq_icl⁰ .= ᶜspecific_env_value(@name(q_icl), Y, p)
    ᶜq_rai⁰ .= ᶜspecific_env_value(@name(q_rai), Y, p)
    ᶜq_sno⁰ .= ᶜspecific_env_value(@name(q_sno), Y, p)
    sgs_quad = p.atmos.sgs_quadrature
    if not_quadrature(sgs_quad)
        @. ᶜmp_tendency⁰ = microphysics_tendencies_1m(
            mode, ᶜρ⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            ᶜT⁰, cmp, thp, dt, nsubs,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜsgs_moments) = p.precomputed
        corr_Tq = correlation_Tq(p.params)
        α = sgs_variance_fidelity(CAP.cloud_fraction_steepness_scale(p.params))
        # The liquid fraction `λ` and the linearized SGS saturation-excess mean
        # `mu_S` are held fixed across the quadrature (they depend only on the mean
        # state), so compute them once here and pass them in, instead of recomputing
        # them inside every quadrature evaluation.
        ᶜλ⁰ = p.scratch.ᶜtemp_scalar_6
        ᶜmu_S⁰ = p.scratch.ᶜtemp_scalar_7
        @. ᶜλ⁰ = TD.liquid_fraction(thp, ᶜT⁰, max(0, ᶜq_lcl⁰), max(0, ᶜq_icl⁰))
        @. ᶜmu_S⁰ = ᶜq_tot_nonneg⁰ - TD.q_vap_saturation(thp, ᶜT⁰, ᶜρ⁰)
        @. ᶜmp_tendency⁰ = microphysics_tendencies_1m(
            mode, BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ᶜρ⁰, ᶜT⁰,
            ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            ᶜT′T′, ᶜq′q′, corr_Tq, ᶜsgs_moments.λ_lagrange, α,
            dt, nsubs_quad, ᶜλ⁰, ᶜmu_S⁰,
        )
    end

    return nothing
end

###
### 2-moment + P3 microphysics
###


function set_microphysics_tendency_cache!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M, tm::PrognosticEDMFX,
)
    # When the substep callback owns the fill, skip the per-stage fill so the
    # explicit microphysics forcing stays constant across the step's RK stages.
    p.atmos.microphysics_substep_callback && return nothing
    return _fill_2m_tendency_cache_edmf!(Y, p, mp2m, tm)
end
function _fill_2m_tendency_cache_edmf!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M, tm::PrognosticEDMFX,
)
    (; dt) = p
    # Substep-averaging mode (shared with the grid-mean fill), applied per subdomain.
    mode = mp2m.tendency_mode
    thp = CAP.thermodynamics_params(p.params)
    cm1p = CAP.microphysics_1m_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)
    acp = CAP.microphysics_cloud_params(p.params).activation
    pap = p.params.prescribed_aerosol_params

    n = n_mass_flux_subdomains(tm)

    (; ᶜρʲs, ᶜTʲs, ᶜuʲs, ᶜq_tot_nonnegʲs) = p.precomputed
    (; ᶜu⁰, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    (; ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜlogλʲs, ᶜlogλ⁰) = p.precomputed

    # Get prescribed aerosol concentrations
    seasalt_num = p.scratch.ᶜtemp_scalar_3
    seasalt_mean_radius = p.scratch.ᶜtemp_scalar_4
    sulfate_num = p.scratch.ᶜtemp_scalar_5
    if hasproperty(p, :tracers) &&
       hasproperty(p.tracers, :prescribed_aerosols_field)
        compute_prescribed_aerosol_properties!(
            seasalt_num, seasalt_mean_radius, sulfate_num,
            p.tracers.prescribed_aerosols_field, pap,
        )
    else
        @. seasalt_num = 0
        @. seasalt_mean_radius = 0
        @. sulfate_num = 0
    end

    ### Updraft contribution
    for j in 1:n
        # Microphysics
        ᶜ∂mp_∂tʲ = ᶜmp_tendencyʲs.:($j)
        ᶜYʲ = Y.c.sgsʲs.:($j)
        @. ᶜ∂mp_∂tʲ = BMT.bulk_microphysics_tendencies(
            mode, BMT.Microphysics2Moment(), cm2p, thp,
            ᶜρʲs.:($$j), ᶜTʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
            ᶜYʲ.q_lcl, ᶜYʲ.n_lcl, ᶜYʲ.q_rai, ᶜYʲ.n_rai,
            ᶜYʲ.q_ice, ᶜYʲ.n_ice, ᶜYʲ.q_rim, ᶜYʲ.b_rim,
            ᶜlogλʲs.:($$j), dt, mp2m.n_substeps,
        )
        # Aerosol activation
        ᶜwʲ = @. lazy(max(0, w_component(Geometry.WVector(ᶜuʲs.:($$j)))))
        @. ᶜ∂mp_∂tʲ.dn_lcl_dt += aerosol_activation_sources(
            acp, seasalt_num, seasalt_mean_radius, sulfate_num,
            ᶜq_tot_nonnegʲs.:($$j),
            ᶜYʲ.q_lcl + ᶜYʲ.q_rai,
            ᶜYʲ.q_ice,
            ᶜYʲ.n_lcl + ᶜYʲ.n_rai,
            ᶜρʲs.:($$j), ᶜwʲ, cm2p, thp, ᶜTʲs.:($$j), ᶜp, dt, (pap,),
        )
    end

    ### Environment contribution
    ᶜn_lcl⁰ = ᶜspecific_env_value(@name(n_lcl), Y, p)
    ᶜn_rai⁰ = ᶜspecific_env_value(@name(n_rai), Y, p)
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), Y, p)
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), Y, p)
    ᶜq_ice⁰ = ᶜspecific_env_value(@name(q_ice), Y, p)
    ᶜn_ice⁰ = ᶜspecific_env_value(@name(n_ice), Y, p)
    ᶜq_rim⁰ = ᶜspecific_env_value(@name(q_rim), Y, p)
    ᶜb_rim⁰ = ᶜspecific_env_value(@name(b_rim), Y, p)
    ᶜρ⁰ = @. lazy(
        TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
    )

    # Environment mean or quadrature sum over the SGS fluctuations
    # TODO - looks like only mean version is implemented now
    @. ᶜmp_tendency⁰ = BMT.bulk_microphysics_tendencies(
        mode, BMT.Microphysics2Moment(), cm2p, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰,
        ᶜq_lcl⁰, ᶜn_lcl⁰, ᶜq_rai⁰, ᶜn_rai⁰,
        ᶜq_ice⁰, ᶜn_ice⁰, ᶜq_rim⁰, ᶜb_rim⁰, ᶜlogλ⁰, dt, mp2m.n_substeps,
    )
    # The mode's substep limiter + positivity floor replaces the standalone
    # warm-rain coupled-sink limiter here.
    # Aerosol activation
    # TODO - make it part of BMT
    # TODO - should be included in limiting
    ᶜw⁰ = @. lazy(w_component(Geometry.WVector(ᶜu⁰)))
    @. ᶜmp_tendency⁰.dn_lcl_dt += aerosol_activation_sources(
        acp, seasalt_num, seasalt_mean_radius, sulfate_num, ᶜq_tot_nonneg⁰,
        ᶜq_lcl⁰ + ᶜq_rai⁰, ᶜq_ice⁰, ᶜn_lcl⁰ + ᶜn_rai⁰,
        ᶜρ⁰, ᶜw⁰, cm2p, thp, ᶜT⁰, ᶜp, dt, (pap,),
    )
    return nothing
end
function set_microphysics_tendency_cache!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M, _,
)
    # When the substep callback owns the fill, skip the per-stage fill so the
    # explicit microphysics forcing stays constant across the step's RK stages.
    p.atmos.microphysics_substep_callback && return nothing
    return _fill_2m_tendency_cache_gridmean!(Y, p, mp2m)
end
function _fill_2m_tendency_cache_gridmean!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M,
)
    (; dt) = p
    (; ᶜT, ᶜp, ᶜu, ᶜq_tot_nonneg, ᶜmp_tendency, ᶜlogλ) = p.precomputed
    # Single host-side access of the abstract averaging-mode field; the broadcast
    # below specializes on the concrete mode (function barrier). `n_substeps` is
    # stored on the model, not the mode.
    mode = mp2m.tendency_mode

    # get thermodynamics and microphysics params
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    acp = CAP.microphysics_cloud_params(p.params).activation
    pap = p.params.prescribed_aerosol_params

    # Get specific quantities (warm rain)
    ᶜq_tot = @. lazy(specific(Y.c.ρq_tot, Y.c.ρ))
    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜn_lcl = @. lazy(specific(Y.c.ρn_lcl, Y.c.ρ))
    ᶜn_rai = @. lazy(specific(Y.c.ρn_rai, Y.c.ρ))

    # Compute the CloudMicrophysics-averaged microphysics tendency. With
    # `n_substeps == 1` this reduces to a single BMT call plus the mode's limiter;
    # `n_substeps > 1` averages the bulk tendency over `dt/n_substeps` substeps
    # (logλ held fixed) and returns the dt-averaged result, which the IMEX loop
    # sees as a constant explicit forcing.
    if p3_n_categories(mp2m) == 1
        # Get specific quantities (P3 ice)
        ᶜq_ice = @. lazy(specific(Y.c.ρq_ice, Y.c.ρ))
        ᶜn_ice = @. lazy(specific(Y.c.ρn_ice, Y.c.ρ))
        ᶜq_rim = @. lazy(specific(Y.c.ρq_rim, Y.c.ρ))
        ᶜb_rim = @. lazy(specific(Y.c.ρb_rim, Y.c.ρ))
        if !p3_has_features(mp2m)
            # Default single-category dry two-moment path: the flat positional
            # entry packs the ice scalars and diagnoses the shape from `ᶜlogλ`
            # internally.
            @. ᶜmp_tendency = BMT.bulk_microphysics_tendencies(
                mode, BMT.Microphysics2Moment(), cm2p, thp, Y.c.ρ, ᶜT, ᶜq_tot,
                ᶜq_lcl, ᶜn_lcl, ᶜq_rai, ᶜn_rai, ᶜq_ice, ᶜn_ice, ᶜq_rim, ᶜb_rim, ᶜlogλ,
                dt, mp2m.n_substeps,
            )
        else
            # Feature configurations build the per-cell state, solve the shape
            # once, recover `ρz_ice` from the advected variable, and call the
            # packed entry.
            ᶜρ = Y.c.ρ
            predicts_liquid = p3_predicts_liquid(mp2m)
            three_moment = p3_three_moment(mp2m)
            ᶜρq_liq = predicts_liquid ? Y.c.ρq_liq_on_ice : ᶜρ
            ᶜρz_adv = three_moment ? Y.c.ρz_adv : ᶜρ
            _soa_fill_2mp3_tendency_1cat!(
                ᶜmp_tendency, mode, cm2p, thp, dt, mp2m.n_substeps,
                predicts_liquid, three_moment, ᶜρ, ᶜT, Y.c.ρq_tot, Y.c.ρq_lcl,
                Y.c.ρn_lcl, Y.c.ρq_rai, Y.c.ρn_rai, Y.c.ρq_ice, Y.c.ρn_ice,
                Y.c.ρq_rim, Y.c.ρb_rim, ᶜρq_liq, ᶜρz_adv,
            )
        end
    elseif p3_n_categories(mp2m) == 2
        ᶜρ = Y.c.ρ
        cat = ntuple(2) do j
            ᶜq_ice = @. lazy(specific($(getproperty(Y.c, Symbol(:ρq_ice_, j))), ᶜρ))
            ᶜn_ice = @. lazy(specific($(getproperty(Y.c, Symbol(:ρn_ice_, j))), ᶜρ))
            ᶜq_rim = @. lazy(specific($(getproperty(Y.c, Symbol(:ρq_rim_, j))), ᶜρ))
            ᶜb_rim = @. lazy(specific($(getproperty(Y.c, Symbol(:ρb_rim_, j))), ᶜρ))
            ᶜq_liq =
                p3_predicts_liquid(mp2m) ?
                (@. lazy(
                    specific($(getproperty(Y.c, Symbol(:ρq_liq_on_ice_, j))), ᶜρ),
                )) : (@. lazy(zero(ᶜρ)))
            ᶜz_adv =
                p3_three_moment(mp2m) ?
                (@. lazy(specific($(getproperty(Y.c, Symbol(:ρz_adv_, j))), ᶜρ))) :
                (@. lazy(zero(ᶜρ)))
            (ᶜq_ice, ᶜn_ice, ᶜq_rim, ᶜb_rim, ᶜq_liq, ᶜz_adv)
        end
        @. ᶜmp_tendency = _bmt_2mp3_packed_2cat(
            mode, cm2p, thp, ᶜρ, ᶜT, ᶜq_tot, ᶜq_lcl, ᶜn_lcl, ᶜq_rai, ᶜn_rai,
            cat[1][1], cat[1][2], cat[1][3], cat[1][4], cat[1][5], cat[1][6],
            cat[2][1], cat[2][2], cat[2][3], cat[2][4], cat[2][5], cat[2][6],
            dt, mp2m.n_substeps,
        )
    else
        error("the 2M+P3 tendency-cache fill is not implemented for n_categories > 2")
    end

    # Aerosol activation source for the droplet number, mirroring the EDMF
    # environment path with grid-mean inputs. The scratch fields are free here:
    # the grid-mean fill and the substep callback's `set_p3_logλ!` use none.
    # TODO - make it part of BMT
    # TODO - should be included in limiting
    seasalt_num = p.scratch.ᶜtemp_scalar_3
    seasalt_mean_radius = p.scratch.ᶜtemp_scalar_4
    sulfate_num = p.scratch.ᶜtemp_scalar_5
    if hasproperty(p, :tracers) &&
       hasproperty(p.tracers, :prescribed_aerosols_field)
        compute_prescribed_aerosol_properties!(
            seasalt_num, seasalt_mean_radius, sulfate_num,
            p.tracers.prescribed_aerosols_field, pap,
        )
    else
        @. seasalt_num = 0
        @. seasalt_mean_radius = 0
        @. sulfate_num = 0
    end
    ᶜw = @. lazy(w_component(Geometry.WVector(ᶜu)))
    @. ᶜmp_tendency.dn_lcl_dt += aerosol_activation_sources(
        acp, seasalt_num, seasalt_mean_radius, sulfate_num, ᶜq_tot_nonneg,
        ᶜq_lcl + ᶜq_rai, ᶜq_ice, ᶜn_lcl + ᶜn_rai,
        Y.c.ρ, ᶜw, cm2p, thp, ᶜT, ᶜp, dt, (pap,),
    )
    return nothing
end

"""
    set_precipitation_surface_fluxes!(Y, p, precipitation model)

Computes the flux of rain and snow at the surface. For the 0-moment microphysics
it is an integral of the source terms in the column. For 1-moment microphysics
it is the flux through the bottom cell face.
"""
set_precipitation_surface_fluxes!(Y, p, _) = nothing
function set_precipitation_surface_fluxes!(
    Y,
    p,
    microphysics_model::EquilibriumMicrophysics0M,
)
    (; ᶜT) = p.precomputed
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    (; surface_rain_flux, surface_frozen_precip_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed

    # update total column energy source for surface energy balance
    Operators.column_integral_definite!(
        col_integrated_precip_energy_tendency,
        ᶜρ_de_tot_dt,
    )
    # update surface precipitation fluxes in cache for coupler's use
    thermo_params = CAP.thermodynamics_params(p.params)
    T_freeze = TD.Parameters.T_freeze(thermo_params)
    FT = eltype(p.params)
    ᶜ3d_rain = @. lazy(ifelse(ᶜT >= T_freeze, ᶜρ_dq_tot_dt, FT(0)))
    ᶜ3d_snow = @. lazy(ifelse(ᶜT < T_freeze, ᶜρ_dq_tot_dt, FT(0)))
    Operators.column_integral_definite!(surface_rain_flux, ᶜ3d_rain)
    Operators.column_integral_definite!(surface_frozen_precip_flux, ᶜ3d_snow)
    return nothing
end
function set_precipitation_surface_fluxes!(Y, p, ::NonEquilibriumMicrophysics1M)
    (; surface_rain_flux, surface_frozen_precip_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed
    (; ᶜwᵣ, ᶜwₛ, ᶜwₗ, ᶜwᵢ, ᶜwₕhₜ) = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    sfc_J = Fields.level(ᶠJ, Fields.half)
    sfc_space = axes(sfc_J)

    # Jacobian-weighted extrapolation from interior to surface, consistent with
    # the reconstruction of density on cell faces, ᶠρ = ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ
    sfc_lev(x) =
        Fields.Field(Fields.field_values(Fields.level(x, 1)), sfc_space)
    int_J = sfc_lev(ᶜJ)
    int_ρ = sfc_lev(Y.c.ρ)
    sfc_ρ = @. lazy(int_ρ * int_J / sfc_J)

    # Constant extrapolation to surface, consistent with simple downwinding
    # Temporary scratch variables are used here until CC.field_values supports <lazy> fields
    ᶜq_rai = p.scratch.ᶜtemp_scalar
    ᶜq_sno = p.scratch.ᶜtemp_scalar_2
    ᶜq_lcl = p.scratch.ᶜtemp_scalar_3
    ᶜq_icl = p.scratch.ᶜtemp_scalar_4
    @. ᶜq_rai = specific(Y.c.ρq_rai, Y.c.ρ)
    @. ᶜq_sno = specific(Y.c.ρq_sno, Y.c.ρ)
    @. ᶜq_lcl = specific(Y.c.ρq_lcl, Y.c.ρ)
    @. ᶜq_icl = specific(Y.c.ρq_icl, Y.c.ρ)
    sfc_qᵣ =
        Fields.Field(Fields.field_values(Fields.level(ᶜq_rai, 1)), sfc_space)
    sfc_qₛ =
        Fields.Field(Fields.field_values(Fields.level(ᶜq_sno, 1)), sfc_space)
    sfc_qₗ =
        Fields.Field(Fields.field_values(Fields.level(ᶜq_lcl, 1)), sfc_space)
    sfc_qᵢ =
        Fields.Field(Fields.field_values(Fields.level(ᶜq_icl, 1)), sfc_space)
    sfc_wᵣ = Fields.Field(Fields.field_values(Fields.level(ᶜwᵣ, 1)), sfc_space)
    sfc_wₛ = Fields.Field(Fields.field_values(Fields.level(ᶜwₛ, 1)), sfc_space)
    sfc_wₗ = Fields.Field(Fields.field_values(Fields.level(ᶜwₗ, 1)), sfc_space)
    sfc_wᵢ = Fields.Field(Fields.field_values(Fields.level(ᶜwᵢ, 1)), sfc_space)
    sfc_wₕhₜ = Fields.Field(
        Fields.field_values(Fields.level(ᶜwₕhₜ.components.data.:1, 1)),
        sfc_space,
    )

    @. surface_rain_flux = sfc_ρ * (sfc_qᵣ * (-sfc_wᵣ) + sfc_qₗ * (-sfc_wₗ))
    @. surface_frozen_precip_flux = sfc_ρ * (sfc_qₛ * (-sfc_wₛ) + sfc_qᵢ * (-sfc_wᵢ))
    @. col_integrated_precip_energy_tendency = sfc_ρ * (-sfc_wₕhₜ)

    return nothing
end

function set_precipitation_surface_fluxes!(Y, p, m::NonEquilibriumMicrophysics2M)
    (; surface_rain_flux, surface_frozen_precip_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed
    (; ᶜwᵣ, ᶜwₗ, ᶜwₕhₜ) = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    sfc_J = Fields.level(ᶠJ, Fields.half)
    sfc_space = axes(sfc_J)

    # Jacobian-weighted extrapolation from interior to surface, consistent with
    # the reconstruction of density on cell faces, ᶠρ = ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ
    sfc_lev(x) = Fields.Field(Fields.field_values(Fields.level(x, 1)), sfc_space)
    int_J = sfc_lev(ᶜJ)
    int_ρ = sfc_lev(Y.c.ρ)
    sfc_ρ = @. lazy(int_ρ * int_J / sfc_J)

    # Constant extrapolation to surface, consistent with simple downwinding
    # Temporary scratch variables are used here until CC.field_values supports <lazy> fields
    sfc_field(x) = Fields.Field(Fields.field_values(Fields.level(x, 1)), sfc_space)
    ᶜq_rai = @. p.scratch.ᶜtemp_scalar = specific(Y.c.ρq_rai, Y.c.ρ)
    ᶜq_lcl = @. p.scratch.ᶜtemp_scalar_2 = specific(Y.c.ρq_lcl, Y.c.ρ)
    sfc_qᵣ, sfc_qₗ = sfc_field(ᶜq_rai), sfc_field(ᶜq_lcl)
    sfc_wᵣ, sfc_wₗ = sfc_field(ᶜwᵣ), sfc_field(ᶜwₗ)
    sfc_wₕhₜ = sfc_field(ᶜwₕhₜ.components.data.:1)

    @. surface_rain_flux = sfc_ρ * (sfc_qᵣ * (-sfc_wᵣ) + sfc_qₗ * (-sfc_wₗ))
    @. col_integrated_precip_energy_tendency = sfc_ρ * (-sfc_wₕhₜ)

    if !p3_has_features(m)
        ᶜq_ice = @. p.scratch.ᶜtemp_scalar_3 = specific(Y.c.ρq_ice, Y.c.ρ)
        sfc_qᵢ, sfc_wᵢ = sfc_field(ᶜq_ice), sfc_field(p.precomputed.ᶜwᵢ)
        @. surface_frozen_precip_flux = sfc_ρ * sfc_qᵢ * (-sfc_wᵢ)
    else
        # Frozen precipitation per ice category; the liquid on ice reaching the
        # surface joins the rain flux.
        @. surface_frozen_precip_flux = 0
        for j in 1:p3_n_categories(m)
            suffix = p3_n_categories(m) == 1 ? "" : "_$j"
            ᶜρq_ice = getproperty(Y.c, Symbol(:ρq_ice, suffix))
            ᶜwᵢ_j = getproperty(
                p.precomputed,
                p3_n_categories(m) == 1 ? :ᶜwᵢ : Symbol(:ᶜwᵢ_, j),
            )
            ᶜq_ice = @. p.scratch.ᶜtemp_scalar_3 = specific(ᶜρq_ice, Y.c.ρ)
            sfc_qᵢ, sfc_wᵢ = sfc_field(ᶜq_ice), sfc_field(ᶜwᵢ_j)
            @. surface_frozen_precip_flux += sfc_ρ * sfc_qᵢ * (-sfc_wᵢ)
            if p3_predicts_liquid(m)
                ᶜρq_liq = getproperty(Y.c, Symbol(:ρq_liq_on_ice, suffix))
                ᶜq_liq_on_ice = @. p.scratch.ᶜtemp_scalar_3 = specific(ᶜρq_liq, Y.c.ρ)
                sfc_qₗᵢ = sfc_field(ᶜq_liq_on_ice)
                @. surface_rain_flux += sfc_ρ * sfc_qₗᵢ * (-sfc_wᵢ)
            end
        end
    end

    return nothing
end
