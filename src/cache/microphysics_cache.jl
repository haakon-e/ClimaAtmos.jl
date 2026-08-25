#####
##### Precomputed quantities for precipitation processes
#####

import CloudMicrophysics.MicrophysicsNonEq as CMNe
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.Microphysics2M as CM2
import CloudMicrophysics.P3Scheme as CMP3
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

import Thermodynamics as TD
import ClimaCore.Operators as Operators
import ClimaCore.Fields as Fields

const Iₗ = TD.internal_energy_liquid
const Iᵢ = TD.internal_energy_ice

"""
    internal_energy_func(name::MatrixFields.FieldName)

Return the internal-energy function appropriate to the phase of the tracer
`name`: `TD.internal_energy_liquid` for cloud liquid and rain, and
`TD.internal_energy_ice` for cloud ice, P3 ice, and snow. Accepts the specific,
density-weighted, and `Y.c`-qualified spellings of each tracer name. Called from
`set_precipitation_velocities!`.
"""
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

Return a lazy broadcast of the specific kinetic energy of falling cloud
condensate or precipitation, combining the (downward) terminal velocity with
the air velocity.

# Arguments

  - `ᶜw_precip`: Terminal velocity of cloud condensate or precipitation [m/s].
  - `ᶜu_air`: Air velocity [m/s].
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

Return a generic numerical-zero threshold. Used for variance floors, σ guards,
and density-weighted mass checks, anywhere the exact value does not matter as
long as it is small but safely above underflow.
"""
ϵ_numerics(FT) = cbrt(floatmin(FT))

"""
    set_precipitation_velocities!(Y, p, microphysics_model, turbconv_model)

Update the grid-mean precipitation terminal velocities and cloud sedimentation
velocities, and their contributions to total water and energy advection.

Dispatches on `microphysics_model` (`NonEquilibriumMicrophysics1M`,
`NonEquilibriumMicrophysics2M`) and, for the 1M scheme, on
`turbconv_model::PrognosticEDMFX`; the default method zeroes the advection
contributions. Returns `nothing`.

Mutates in `p.precomputed`: the velocity fields available for the scheme (`ᶜwₗ`,
`ᶜwᵢ`, `ᶜwᵣ`, the snow velocity `ᶜwₛ` for the schemes that carry a snow
category, plus number-weighted `ᶜwₙₗ`/`ᶜwₙᵣ` for 2M and `ᶜwnᵢ`/`ᶜlogλ` for P3
ice) and the advection contributions `ᶜwₜqₜ` and `ᶜwₕhₜ`.

For `PrognosticEDMFX`, the per-subdomain velocities (`ᶜwₗʲs`, `ᶜwᵢʲs`, `ᶜwᵣʲs`,
`ᶜwₛʲs`, ...) are also computed, and the grid-mean velocities are mass-weighted
averages over the subdomains, so that the grid-scale flux equals the sum of the
sub-grid-scale fluxes.
"""
function set_precipitation_velocities!(Y, p, _, _)
    (; ᶜwₜqₜ, ᶜwₕhₜ) = p.precomputed
    @. ᶜwₜqₜ = Geometry.WVector(0)
    @. ᶜwₕhₜ = Geometry.WVector(0)
    return nothing
end

"""
    P3_LOGλ_ABSENT

The value written into the cached P3 slope `logλ` where the ice pair is absent,
so that the shape solve is never asked for the shape of a population that does
not exist.

No consumer reads it. Every consumer reaches `logλ` through
`size_distribution(state, logλ)`, whose `log_N₀ = get_logN₀(ρn_ice, μ, logλ)`
scales with `ρn_ice`, so at `ρn_ice = 0` the distribution is identically zero
and every rate built on it vanishes whatever `logλ` says. The two fall speeds
form a mean rather than an integral of the distribution, and are guarded on
presence in CloudMicrophysics.

The value is the lower bound of the shape solve's search bracket, which is what
the unmasked solver returned at an empty state, so masking is inert on empty
cells. It lies inside `[logλ_min, logλ_max]`, so a consumer that clamps stays
valid.
"""
const P3_LOGλ_ABSENT = 2

"""
    p3_ice_present(ρn_ice)

Whether the P3 ice pair is present in a cell, keyed on ice number.

A population is present when it has particles, not when it has mass: mass
without number is a degenerate state whose shape is not defined, and asking for
it is what the presence mask avoids.

The plain `> 0` test is correct here because the host fields are plain floats.
Inside a differentiated closure it would not be, because a `Dual` zero can carry
live partials; `Utilities.guarded_quotient` in CloudMicrophysics exists for that
case, which is why this predicate is spelled out separately rather than shared
with it.
"""
@inline p3_ice_present(ρn_ice) = ρn_ice > zero(ρn_ice)

"""
    set_p3_logλ!(Y, p, microphysics_model, turbconv_model)

Refresh the cached P3 size-distribution slope `logλ` from the current state `Y`.
Returns `nothing`; the default method is a no-op.

Writes `p.precomputed.ᶜlogλ` on the grid-mean path. The slope is built from the
regularized `CMP3.state_from_prognostic`, which is the state the bulk
microphysics tendency path constructs internally, and it is masked on
[`p3_ice_present`](@ref): cells without ice keep [`P3_LOGλ_ABSENT`](@ref)
instead of a solve for a population that does not exist.

The cached slope is a warm-start guess and a consistency record for the
velocity fill, never physics truth: nothing downstream may treat it as the
authoritative shape of the ice distribution, because the tendency evaluation
refreshes the shape from its own marched state and can return with a different
one.
"""
set_p3_logλ!(Y, p, _, _) = nothing
function set_p3_logλ!(Y, p, ::NonEquilibriumMicrophysics2M, _)
    (; ᶜlogλ) = p.precomputed
    (; ρq_ice, ρn_ice, ρq_rim, ρb_rim) = Y.c
    p3_ice = CAP.microphysics_2m_params(p.params).ice
    ᶜstate_p3 = @. lazy(
        CMP3.state_from_prognostic(
            p3_ice.scheme,
            max(0, ρq_ice), max(0, ρn_ice), max(0, ρq_rim), max(0, ρb_rim),
        ),
    )
    # The broadcast stays one kernel and the branch is uniform per cell, so the
    # mask costs no warp divergence. `eltype(ᶜlogλ)` is hoisted out and
    # interpolated with `$`: written inline, `@.` would dot it into
    # `eltype.(ᶜlogλ)`, reading the very field this assigns to.
    ᶜlogλ_absent = eltype(ᶜlogλ)(P3_LOGλ_ABSENT)
    @. ᶜlogλ = ifelse(
        p3_ice_present(max(0, ρn_ice)),
        CMP3.get_distribution_logλ(ᶜstate_p3),
        $ᶜlogλ_absent,
    )
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₜqₜ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core
    atmos = p.atmos
    params = p.params
    cmc = CAP.microphysics_cloud_params(params)
    cmp = CAP.microphysics_1m_params(params)
    thp = CAP.thermodynamics_params(params)

    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar
    @. ᶜρwₕhₜ = 0

    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        velocity_mode(atmos, name),
        name,
        params,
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
    atmos = p.atmos
    params = p.params

    cmc = CAP.microphysics_cloud_params(params)
    cmp = CAP.microphysics_1m_params(params)
    thp = CAP.thermodynamics_params(params)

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
        velocity_mode(atmos, name),
        name,
        params,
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
            velocity_mode(atmos, χ_name),
            χ_name,
            params,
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
function set_p3_logλ!(
    Y,
    p,
    ::NonEquilibriumMicrophysics2M,
    turbconv_model::PrognosticEDMFX,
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
            max(0, ᶜq_ice⁰),
            max(0, ᶜn_ice⁰),
            max(0, ᶜq_rim⁰),
            max(0, ᶜb_rim⁰),
        ),
    )
    # Masked on presence, so the shape solve is never called for an absent
    # population. `eltype(ᶜlogλ⁰)` is hoisted out and interpolated with `$`:
    # written inline, `@.` would dot every call and turn it into
    # `eltype.(ᶜlogλ⁰)`, reading the very field this assigns to.
    ᶜlogλ⁰_absent = eltype(ᶜlogλ⁰)(P3_LOGλ_ABSENT)
    @. ᶜlogλ⁰ = ifelse(
        p3_ice_present(max(0, ᶜn_ice⁰)),
        CMP3.get_distribution_logλ(ᶜstate_p3⁰),
        $ᶜlogλ⁰_absent,
    )
    for j in 1:n
        ᶜYʲ = Y.c.sgsʲs.:($j)
        ᶜstate_p3ʲ = @. lazy(
            CMP3.state_from_prognostic(
                p3_ice.scheme,
                max(0, ᶜYʲ.q_ice),
                max(0, ᶜYʲ.n_ice),
                max(0, ᶜYʲ.q_rim),
                max(0, ᶜYʲ.b_rim),
            ),
        )
        ᶜlogλʲ_absent = eltype(ᶜlogλʲs.:($j))(P3_LOGλ_ABSENT)
        @. ᶜlogλʲs.:($$j) = ifelse(
            p3_ice_present(max(0, ᶜYʲ.n_ice)),
            CMP3.get_distribution_logλ(ᶜstate_p3ʲ),
            $ᶜlogλʲ_absent,
        )
    end
    return nothing
end

"""
    _p3_ice_velocity_number_weighted(velocity_params, ρₐ, state, logλ, quad)
    _p3_ice_velocity_mass_weighted(velocity_params, ρₐ, state, logλ, quad)

Number-weighted and mass-weighted P3 ice terminal velocities [m/s], taking the
quadrature rule `quad` as a positional argument.

A keyword argument is unavailable inside a broadcast: broadcasting a keyword call
wraps the function in a closure over `Base.Pairs`, whose keyword names are a
`Tuple{Symbol}` and therefore not a bitstype, and ClimaCore's `copyto!` kernel
rejects a broadcast whose function is not a bitstype. `GaussLegendre` holds an
`Int` and two `SVector`s and is a bitstype, so passing it positionally is enough.
"""
@inline _p3_ice_velocity_number_weighted(
    velocity_params, ρₐ, state, logλ, quad,
) = CMP3.ice_terminal_velocity_number_weighted(
    velocity_params, ρₐ, state, logλ; quad,
)
@inline _p3_ice_velocity_mass_weighted(velocity_params, ρₐ, state, logλ, quad) =
    CMP3.ice_terminal_velocity_mass_weighted(
        velocity_params, ρₐ, state, logλ; quad,
    )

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
        floored_subdomain_air_density(
            thp,
            ᶜT⁰,
            ᶜp,
            ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰,
            ᶜq_ice⁰,
            Y.c.ρ,
        ),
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
    # assuming grid-scale flux is equal to the sum of sub-grid-scale fluxes.
    #
    # Every average below weights the subdomains by `clamped_subdomain_weight`,
    # the same non-negative weight in the numerator and in `ᶜρχ`, so the result
    # is a convex combination and is bounded between the smallest and the largest
    # subdomain velocity. That is the reason the one-moment method above states
    # for clamping its own weights, and it is why the guard on `ᶜρχ` suffices: a
    # signed numerator weight over a clamped denominator would leave a positive
    # denominator that does not bound the numerator, so the quotient could exceed
    # every subdomain velocity and invert its sign with the guard still passing.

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
    @. ᶜρχ = clamped_subdomain_weight(ᶜρa⁰, ᶜn_lcl⁰)
    @. ᶜwₙₗ = ᶜρχ * ᶜw⁰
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
        @. ᶜwₙₗ +=
            clamped_subdomain_weight(
                Y.c.sgsʲs.:($$j).ρa,
                Y.c.sgsʲs.:($$j).n_lcl,
            ) * ᶜwₙₗʲs.:($$j)
        @. ᶜρχ += clamped_subdomain_weight(
            Y.c.sgsʲs.:($$j).ρa,
            Y.c.sgsʲs.:($$j).n_lcl,
        )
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
    @. ᶜρχ = clamped_subdomain_weight(ᶜρa⁰, ᶜq_lcl⁰)
    @. ᶜwₗ = ᶜρχ * ᶜw⁰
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
        @. ᶜwₗ +=
            clamped_subdomain_weight(
                Y.c.sgsʲs.:($$j).ρa,
                Y.c.sgsʲs.:($$j).q_lcl,
            ) * ᶜwₗʲs.:($$j)
        @. ᶜρχ += clamped_subdomain_weight(
            Y.c.sgsʲs.:($$j).ρa,
            Y.c.sgsʲs.:($$j).q_lcl,
        )
    end
    @. ᶜwₗ = ifelse(ᶜρχ > FT(0), ᶜwₗ / ᶜρχ, FT(0))
    # contribution of env cloud liquid advection to htot advection
    @. ᶜρwₕhₜ = ᶜρa⁰ * ᶜq_lcl⁰ * ᶜw⁰ * (Iₗ(thp, ᶜT⁰) + ᶜΦ)

    ###
    ### Ice (P3)
    ###
    # Refresh the P3 slopes `ᶜlogλ⁰`/`ᶜlogλʲs` from the current `Y`, then build
    # each subdomain's and the environment's P3 state through the regularized
    # `state_from_prognostic`, which clamps F_rim and ρ_rim and avoids the raw
    # 0/0 ratios of unrimed ice.
    p3_ice = cm2p.ice
    set_p3_logλ!(Y, p, microphysics_model, turbconv_model)
    ᶜq_ice⁰ = ᶜspecific_env_value(@name(q_ice), Y, p)
    ᶜn_ice⁰ = ᶜspecific_env_value(@name(n_ice), Y, p)
    ᶜq_rim⁰ = ᶜspecific_env_value(@name(q_rim), Y, p)
    ᶜb_rim⁰ = ᶜspecific_env_value(@name(b_rim), Y, p)

    # Environment P3 state and velocities
    ᶜstate_p3⁰ = @. lazy(
        CMP3.state_from_prognostic(
            p3_ice.scheme,
            max(0, ᶜq_ice⁰),
            max(0, ᶜn_ice⁰),
            max(0, ᶜq_rim⁰),
            max(0, ᶜb_rim⁰),
        ),
    )
    args⁰ = (p3_ice.terminal_velocity, ᶜρ⁰, ᶜstate_p3⁰, ᶜlogλ⁰, p3_ice.quad)
    @. ᶜwnᵢ⁰ = _p3_ice_velocity_number_weighted(args⁰...)
    @. ᶜwᵢ⁰ = _p3_ice_velocity_mass_weighted(args⁰...)

    # Per-subdomain P3 state and velocities
    for j in 1:n
        ᶜYʲ = Y.c.sgsʲs.:($j)
        ᶜstate_p3ʲ = @. lazy(
            CMP3.state_from_prognostic(
                p3_ice.scheme,
                max(0, ᶜYʲ.q_ice),
                max(0, ᶜYʲ.n_ice),
                max(0, ᶜYʲ.q_rim),
                max(0, ᶜYʲ.b_rim),
            ),
        )
        @. ᶜwᵢʲs.:($$j) = _p3_ice_velocity_mass_weighted(
            p3_ice.terminal_velocity,
            ᶜρʲs.:($$j),
            ᶜstate_p3ʲ,
            ᶜlogλʲs.:($$j),
            p3_ice.quad,
        )
        @. ᶜwnᵢʲs.:($$j) = _p3_ice_velocity_number_weighted(
            p3_ice.terminal_velocity,
            ᶜρʲs.:($$j),
            ᶜstate_p3ʲ,
            ᶜlogλʲs.:($$j),
            p3_ice.quad,
        )
    end

    # Grid-mean mass-weighted ice velocity: the ρa·q_ice-weighted average
    @. ᶜρχ = clamped_subdomain_weight(ᶜρa⁰, ᶜq_ice⁰)
    @. ᶜwᵢ = ᶜρχ * ᶜwᵢ⁰
    for j in 1:n
        @. ᶜwᵢ +=
            clamped_subdomain_weight(
                Y.c.sgsʲs.:($$j).ρa,
                Y.c.sgsʲs.:($$j).q_ice,
            ) * ᶜwᵢʲs.:($$j)
        @. ᶜρχ += clamped_subdomain_weight(
            Y.c.sgsʲs.:($$j).ρa,
            Y.c.sgsʲs.:($$j).q_ice,
        )
    end
    @. ᶜwᵢ = ifelse(ᶜρχ > FT(0), ᶜwᵢ / ᶜρχ, FT(0))

    # Grid-mean number-weighted ice velocity: the ρa·n_ice-weighted average
    @. ᶜρχ = clamped_subdomain_weight(ᶜρa⁰, ᶜn_ice⁰)
    @. ᶜwnᵢ = ᶜρχ * ᶜwnᵢ⁰
    for j in 1:n
        @. ᶜwnᵢ +=
            clamped_subdomain_weight(
                Y.c.sgsʲs.:($$j).ρa,
                Y.c.sgsʲs.:($$j).n_ice,
            ) * ᶜwnᵢʲs.:($$j)
        @. ᶜρχ += clamped_subdomain_weight(
            Y.c.sgsʲs.:($$j).ρa,
            Y.c.sgsʲs.:($$j).n_ice,
        )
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
    @. ᶜρχ = clamped_subdomain_weight(ᶜρa⁰, ᶜn_rai⁰)
    @. ᶜwₙᵣ = ᶜρχ * ᶜw⁰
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
        @. ᶜwₙᵣ +=
            clamped_subdomain_weight(
                Y.c.sgsʲs.:($$j).ρa,
                Y.c.sgsʲs.:($$j).n_rai,
            ) * ᶜwₙᵣʲs.:($$j)
        @. ᶜρχ += clamped_subdomain_weight(
            Y.c.sgsʲs.:($$j).ρa,
            Y.c.sgsʲs.:($$j).n_rai,
        )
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
    @. ᶜρχ = clamped_subdomain_weight(ᶜρa⁰, ᶜq_rai⁰)
    @. ᶜwᵣ = ᶜρχ * ᶜw⁰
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
        @. ᶜwᵣ +=
            clamped_subdomain_weight(
                Y.c.sgsʲs.:($$j).ρa,
                Y.c.sgsʲs.:($$j).q_rai,
            ) * ᶜwᵣʲs.:($$j)
        @. ᶜρχ += clamped_subdomain_weight(
            Y.c.sgsʲs.:($$j).ρa,
            Y.c.sgsʲs.:($$j).q_rai,
        )
    end
    @. ᶜwᵣ = ifelse(ᶜρχ > FT(0), ᶜwᵣ / ᶜρχ, FT(0))
    # contribution of env rain advection to qtot advection
    @. ᶜρwₕhₜ += ᶜρa⁰ * ᶜq_rai⁰ * ᶜw⁰ * (Iₗ(thp, ᶜT⁰) + ᶜΦ)

    # Add contributions to energy and total water advection
    # TODO do we need to add kinetic energy of subdomains?
    for j in 1:n
        @. ᶜρwₕhₜ +=
            Y.c.sgsʲs.:($$j).ρa * (
                ᶜwₗʲs.:($$j) *
                Y.c.sgsʲs.:($$j).q_lcl *
                (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ) +
                ᶜwᵣʲs.:($$j) *
                Y.c.sgsʲs.:($$j).q_rai *
                (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ) +
                ᶜwᵢʲs.:($$j) *
                Y.c.sgsʲs.:($$j).q_ice *
                (Iᵢ(thp, ᶜTʲs.:($$j)) + ᶜΦ)
            )
    end
    @. ᶜwₕhₜ = Geometry.WVector(ᶜρwₕhₜ) / Y.c.ρ

    @. ᶜwₜqₜ =
        Geometry.WVector(
            ᶜwₗ * Y.c.ρq_lcl + ᶜwᵢ * Y.c.ρq_ice + ᶜwᵣ * Y.c.ρq_rai,
        ) / Y.c.ρ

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
    (; ρq_ice, ρn_ice, ρq_rim, ρb_rim) = Y.c
    (; ᶜwᵢ) = p.precomputed

    # P3 ice params from unified container
    p3_ice = cm2p.ice

    # Refresh the P3 slope `ᶜlogλ` from the current `Y`, then build the P3 state
    # through the regularized `state_from_prognostic`, which projects the rime
    # pair onto its admissible cone. Taking the raw ratios `ρq_rim / ρq_ice` and
    # `ρq_rim / ρb_rim` instead is 0/0 wherever the ice pair is absent, and the
    # resulting NaN rime density poisons both the slope and the fall speeds.
    (; ᶜlogλ, ᶜwnᵢ) = p.precomputed
    set_p3_logλ!(Y, p, microphysics_model, turbconv_model)
    ᶜstate_p3 = @. lazy(
        CMP3.state_from_prognostic(
            p3_ice.scheme,
            max(0, ρq_ice), max(0, ρn_ice), max(0, ρq_rim), max(0, ρb_rim),
        ),
    )
    # Number- and mass weighted ice terminal velocity [m/s]
    args = (p3_ice.terminal_velocity, ρ, ᶜstate_p3, ᶜlogλ, p3_ice.quad)
    @. ᶜwnᵢ = _p3_ice_velocity_number_weighted(args...)
    @. ᶜwᵢ = _p3_ice_velocity_mass_weighted(args...)

    # compute their contributions to energy and total water advection
    @. ᶜwₜqₜ = Geometry.WVector(ᶜwₗ * ρq_lcl + ᶜwᵢ * ρq_ice + ᶜwᵣ * ρq_rai) / ρ
    @. ᶜwₕhₜ =
        Geometry.WVector(
            ᶜwₗ * ρq_lcl * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
            ᶜwᵢ * ρq_ice * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
            ᶜwᵣ * ρq_rai * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))),
        ) / ρ
    return nothing
end

"""
    update_implicit_microphysics_cache!(Y, p, microphysics_model, turbconv_model)

Refresh the microphysics precomputed quantities that depend on the current Newton
iterate `Y`. Called from `set_implicit_precomputed_quantities!` at every Newton
iteration of the implicit solve, and only when
`p.atmos.microphysics_tendency_timestepping == Implicit()`. Returns `nothing`.

All schemes freeze the specific microphysics tendencies (`ᶜmp_tendency` and its
subdomain counterparts) computed in the explicit stage; only density-weighted
source terms and surface fluxes are refreshed here. The refreshed fields have
Dual-typed copies in `implicit_precomputed_quantities`, so autodiff can write
into them safely.

Dispatch on `microphysics_model` and `turbconv_model`:

  - `EquilibriumMicrophysics0M`: rewrites `ᶜρ_dq_tot_dt = ρ * ᶜmp_tendency.dq_tot_dt`
    and `ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr`, then updates the
    surface fluxes.
  - `EquilibriumMicrophysics0M` with `PrognosticEDMFX`: re-aggregates the frozen
    per-subdomain specific tendencies `ᶜmp_tendency⁰` and `ᶜmp_tendencyʲs` with the
    current `ρa⁰` and `Y.c.sgsʲs.:(j).ρa`, then updates the surface fluxes.
  - `NonEquilibriumMicrophysics` (1M, 2M, 2M+P3): calls
    `set_precipitation_surface_fluxes!` only. Density weighting of the specific
    tendencies is applied at tendency-evaluation time in `tendency.jl`.
  - Default: no-op (microphysics not active).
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
    Y,
    p,
    mm::NonEquilibriumMicrophysics1M,
    tm,
)
    # Recompute the sedimentation velocities from the current implicit-solver state.
    # This is expecially important for PrognosticEDMFX `ᶜwᵣʲs`.
    # Leaving updraft velocities at their explicit-stage values treats the
    # nonlinear part of the sedimentation flux explicitly.
    # No number of Newton iterations can correct a field that nothing updates.
    if p.atmos.terminal_velocity_liquid isa DiagnosticTerminalVelocity ||
       p.atmos.terminal_velocity_ice isa DiagnosticTerminalVelocity ||
       p.atmos.terminal_velocity_rain isa DiagnosticTerminalVelocity ||
       p.atmos.terminal_velocity_snow isa DiagnosticTerminalVelocity
        set_precipitation_velocities!(Y, p, mm, tm)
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

Compute and cache the specific microphysics tendencies for the current state `Y`.
Returns `nothing`.

Writes `p.precomputed.ᶜmp_tendency` on the non-EDMF path, and
`p.precomputed.ᶜmp_tendency⁰` together with `p.precomputed.ᶜmp_tendencyʲs` on the
`PrognosticEDMFX` path. For `EquilibriumMicrophysics0M`, the density-weighted
sources `ᶜρ_dq_tot_dt` and `ᶜρ_de_tot_dt` are also written here; for the other
schemes the density weighting is applied at tendency-evaluation time in
`tendency.jl`.

**Dispatch table** (`microphysics_model` × `turbconv_model`):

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

 1. Updrafts are coherent turbulent structures with more homogeneous thermodynamic properties.
 2. Updraft area fraction is usually small (~1-10%), so SGS variance within updrafts has limited
    impact on the grid-mean tendency.

*Environment* uses SGS quadrature integration (when `sgs_quadrature` is configured) because
the environment dominates the grid-mean variance. The quadrature captures subgrid-scale
fluctuations in temperature and moisture, which is important for threshold processes like
condensation/evaporation at cloud edges.

For `EquilibriumMicrophysics0M` under EDMF, the grid-mean source is the
area-weighted sum
`ᶜρ_dq_tot_dt = ᶜmp_tendency⁰.dq_tot_dt * ρa⁰ + Σⱼ ᶜmp_tendencyʲs.:(j).dq_tot_dt * ρaʲ`.

Reads the subdomain thermodynamic state (`ᶜρʲs`, `ᶜTʲs`, `ᶜq_tot_nonnegʲs`,
`ᶜT⁰`, ...) and, when quadrature is active, the SGS (co)variances `ᶜT′T′`,
`ᶜq′q′`, and `ᶜsgs_moments`. Uses `p.scratch` fields for the environment inputs.

See also `set_precipitation_velocities!` and `set_precipitation_surface_fluxes!`.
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
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad
    if not_quadrature(sgs_quad)
        @. ᶜmp_tendency = microphysics_tendencies_1m(
            Y.c.ρ, ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT, cmp, thp, dt, nsubs,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜsgs_moments) = p.precomputed
        corr_Tq = correlation_Tq(p.params)
        α = sgs_variance_fidelity(CAP.cloud_fraction_steepness_scale(p.params))
        @. ᶜmp_tendency = microphysics_tendencies_1m(
            BMT.Microphysics1Moment(), sgs_quad, cmp, thp, Y.c.ρ, ᶜT,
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
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad

    ### Updraft contribution
    for j in 1:n
        @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_1m(
            ᶜρʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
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
            ᶜρ⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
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
            BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ᶜρ⁰, ᶜT⁰,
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

"""
    _fill_2m_tendency_cache_edmf!(Y, p, mp2m, tm)

Fill the per-subdomain and environment two-moment microphysics tendency caches
`ᶜmp_tendencyʲs` and `ᶜmp_tendency⁰`. Returns `nothing`.

Each subdomain is evaluated through the model's averaging mode, the same one the
grid-mean fill uses, so substepping and the mode's saturation adjustment and
positivity floor apply in every subdomain rather than in the grid mean alone.
"""
function _fill_2m_tendency_cache_edmf!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M, tm::PrognosticEDMFX,
)
    (; dt) = p
    # Single host-side access of the abstract averaging-mode field; the
    # broadcasts below specialize on the concrete mode (function barrier).
    mode = mp2m.tendency_mode
    thp = CAP.thermodynamics_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)

    n = n_mass_flux_subdomains(tm)

    (; ᶜρʲs, ᶜTʲs, ᶜuʲs, ᶜq_tot_nonnegʲs) = p.precomputed
    (; ᶜu⁰, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    (; ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜlogλʲs, ᶜlogλ⁰) = p.precomputed

    ### Updraft contribution
    #
    # OPEN QUESTION: droplet activation runs inside the substep, once per
    # subdomain, on that subdomain's own state and its own vertical velocity.
    # Whether activation should instead evaluate on the grid-mean state in an
    # EDMF configuration is a physics question this code does not answer; it
    # keeps the per-subdomain evaluation the host-side source had.
    for j in 1:n
        ᶜ∂mp_∂tʲ = ᶜmp_tendencyʲs.:($j)
        ᶜYʲ = Y.c.sgsʲs.:($j)
        # `ᶜuʲs` is a covariant vector; droplet activation needs the physical
        # vertical velocity.
        ᶜwʲ = @. lazy(w_component(Geometry.WVector(ᶜuʲs.:($$j))))
        # Through the same selection the grid-mean fill uses: the march returns a
        # fixed-shape carrier with two fields this cache does not apply, and assigning
        # it whole into the cache's element type is a conversion that has no method.
        @. ᶜ∂mp_∂tʲ = _select_2mp3_tendency(
            BMT.bulk_microphysics_tendencies(
                mode, BMT.Microphysics2Moment(), cm2p, thp,
                ᶜρʲs.:($$j), ᶜTʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
                ᶜYʲ.q_lcl, ᶜYʲ.n_lcl, ᶜYʲ.q_rai, ᶜYʲ.n_rai,
                ᶜYʲ.q_ice, ᶜYʲ.n_ice, ᶜYʲ.q_rim, ᶜYʲ.b_rim,
                ᶜlogλʲs.:($$j), dt, mp2m.n_substeps, ᶜwʲ, ᶜp,
            ),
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
    ᶜw⁰ = @. lazy(w_component(Geometry.WVector(ᶜu⁰)))
    @. ᶜmp_tendency⁰ = _select_2mp3_tendency(
        BMT.bulk_microphysics_tendencies(
            mode, BMT.Microphysics2Moment(), cm2p, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰,
            ᶜq_lcl⁰, ᶜn_lcl⁰, ᶜq_rai⁰, ᶜn_rai⁰,
            ᶜq_ice⁰, ᶜn_ice⁰, ᶜq_rim⁰, ᶜb_rim⁰, ᶜlogλ⁰,
            dt, mp2m.n_substeps, ᶜw⁰, ᶜp,
        ),
    )
    return nothing
end
function set_microphysics_tendency_cache!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M, _,
)
    # When the substep callback owns the fill, skip the per-stage fill so the
    # explicit microphysics forcing stays constant across the step's RK
    # stages. See `microphysics_substep_callback!`.
    p.atmos.microphysics_substep_callback && return nothing
    return _fill_2m_tendency_cache_gridmean!(Y, p, mp2m)
end

"""
    _select_2mp3_tendency(carrier)

Select the eight applied prognostic tendencies from the fixed-shape carrier
`BMT.bulk_microphysics_tendencies` returns for the 2-moment + P3 substep march.

The carrier also has a `dn_lcl_activation_dt` field, always zero because
droplet activation is a per-process slot of the substep whose number source is
already inside `dn_lcl_dt`, and an `extras` field, empty until a later unit
fills it with the marched shape parameter and substep-averaged ice fall
speeds. Neither is a tendency this cache applies, so both are dropped here
rather than widening `p.precomputed.ᶜmp_tendency`'s element type to carry dead
or not-yet-used data; a later unit that fills `extras` reads it off the
carrier before this selection, not off the cache.
"""
@inline _select_2mp3_tendency(carrier) = (;
    dq_lcl_dt = carrier.dq_lcl_dt, dn_lcl_dt = carrier.dn_lcl_dt,
    dq_rai_dt = carrier.dq_rai_dt, dn_rai_dt = carrier.dn_rai_dt,
    dq_ice_dt = carrier.dq_ice_dt, dn_ice_dt = carrier.dn_ice_dt,
    dq_rim_dt = carrier.dq_rim_dt, db_rim_dt = carrier.db_rim_dt,
)

"""
    _fill_2m_tendency_cache_gridmean!(Y, p, mp2m::NonEquilibriumMicrophysics2M)

Fill the grid-mean 2-moment + P3 tendency cache `p.precomputed.ᶜmp_tendency`
from the CloudMicrophysics Rosenbrock substep march.

Calls `BMT.bulk_microphysics_tendencies` with `mp2m.tendency_mode` and
`mp2m.n_substeps`: with `n_substeps == 1` this is a single evaluation of the
mode's implicit solve; with `n_substeps > 1` the mode marches the coupled
warm-rain/P3 state implicitly over that many substeps of `dt` and returns the
step-averaged tendency. The march refreshes the ice-distribution shape from
its own state at every substep after the first; the cached `ᶜlogλ` passed in
here supplies only the entry-state guess (kept current between steps by
`set_p3_logλ!`), and the per-substep refresh is internal to the march and not
written back here.

The averaged tendency is then scaled by one coupled-sink factor per group of
species a process depletes together (cloud liquid mass/number, rain
mass/number, and the P3 ice quartet mass/number/rime-mass/rime-volume), so
that no group can be driven past the quantity it has available over `dt`.

Droplet activation is left entirely to the host-side
`aerosol_activation_sources` block below: `mp2m`'s parameters carry no aerosol
until a later unit configures kernel activation, so the march's own
activation slot (folded into `dn_lcl_dt`) is always zero and the host source
is the only one applied.
"""
function _fill_2m_tendency_cache_gridmean!(
    Y, p, mp2m::NonEquilibriumMicrophysics2M,
)
    (; dt) = p
    (; ᶜT, ᶜp, ᶜu, ᶜmp_tendency, ᶜlogλ, ᶜq_tot_nonneg) = p.precomputed
    mode = mp2m.tendency_mode

    # get thermodynamics and microphysics params
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    # Get specific quantities (warm rain)
    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜn_lcl = @. lazy(specific(Y.c.ρn_lcl, Y.c.ρ))
    ᶜn_rai = @. lazy(specific(Y.c.ρn_rai, Y.c.ρ))
    # Get specific quantities (P3 ice)
    ᶜq_ice = @. lazy(specific(Y.c.ρq_ice, Y.c.ρ))
    ᶜn_ice = @. lazy(specific(Y.c.ρn_ice, Y.c.ρ))
    ᶜq_rim = @. lazy(specific(Y.c.ρq_rim, Y.c.ρ))
    ᶜb_rim = @. lazy(specific(Y.c.ρb_rim, Y.c.ρ))

    # `ᶜu` is a covariant vector; the march's activation branch needs the
    # PHYSICAL vertical velocity.
    ᶜw = @. lazy(w_component(Geometry.WVector(ᶜu)))

    # Compute the CloudMicrophysics-averaged microphysics tendency.
    @. ᶜmp_tendency = _select_2mp3_tendency(
        BMT.bulk_microphysics_tendencies(
            mode, BMT.Microphysics2Moment(), cm2p, thp, Y.c.ρ, ᶜT,
            ᶜq_tot_nonneg, ᶜq_lcl, ᶜn_lcl, ᶜq_rai, ᶜn_rai,
            ᶜq_ice, ᶜn_ice, ᶜq_rim, ᶜb_rim, ᶜlogλ,
            dt, mp2m.n_substeps, ᶜw, ᶜp,
        ),
    )

    # Coupled-sink limiting: one factor per group so a sink cannot remove more
    # than its group's available quantity over `dt`, keeping paired moments
    # consistent. The P3 ice quartet is one group because rime mass and rime
    # volume are subsets of the total ice mass and number.
    ᶜf_liq = @. lazy(
        coupled_sink_limit_factor(
            ᶜmp_tendency.dq_lcl_dt, ᶜmp_tendency.dn_lcl_dt, ᶜq_lcl, ᶜn_lcl, dt,
        ),
    )
    ᶜf_rai = @. lazy(
        coupled_sink_limit_factor(
            ᶜmp_tendency.dq_rai_dt, ᶜmp_tendency.dn_rai_dt, ᶜq_rai, ᶜn_rai, dt,
        ),
    )
    ᶜf_ice = @. lazy(
        coupled_sink_limit_factor(
            ᶜmp_tendency.dq_ice_dt, ᶜmp_tendency.dn_ice_dt,
            ᶜmp_tendency.dq_rim_dt, ᶜmp_tendency.db_rim_dt,
            ᶜq_ice, ᶜn_ice, ᶜq_rim, ᶜb_rim, dt,
        ),
    )
    @. ᶜmp_tendency.dq_lcl_dt *= ᶜf_liq
    @. ᶜmp_tendency.dn_lcl_dt *= ᶜf_liq
    @. ᶜmp_tendency.dq_rai_dt *= ᶜf_rai
    @. ᶜmp_tendency.dn_rai_dt *= ᶜf_rai
    @. ᶜmp_tendency.dq_ice_dt *= ᶜf_ice
    @. ᶜmp_tendency.dn_ice_dt *= ᶜf_ice
    @. ᶜmp_tendency.dq_rim_dt *= ᶜf_ice
    @. ᶜmp_tendency.db_rim_dt *= ᶜf_ice

    # Aerosol activation based on ARG 2000. Requires prescribed aerosols.
    # TODO - should be part of BMT
    # TODO - also only acting on grid mean
    if hasproperty(p, :tracers) &&
       hasproperty(p.tracers, :prescribed_aerosols_field)

        # Get aerosol parameters and vertical velocity
        pap = p.params.prescribed_aerosol_params
        acp = CAP.microphysics_cloud_params(p.params).activation
        ᶜw = @. lazy(w_component(Geometry.WVector(ᶜu)))

        # Get prescribed aerosol concentrations
        seasalt_num = p.scratch.ᶜtemp_scalar
        seasalt_mean_radius = p.scratch.ᶜtemp_scalar_2
        sulfate_num = p.scratch.ᶜtemp_scalar_3
        compute_prescribed_aerosol_properties!(
            seasalt_num, seasalt_mean_radius, sulfate_num,
            p.tracers.prescribed_aerosols_field, pap,
        )
        # Compute aerosol activation
        @. ᶜmp_tendency.dn_lcl_dt +=
            aerosol_activation_sources(
                acp, seasalt_num, seasalt_mean_radius, sulfate_num,
                specific(Y.c.ρq_tot, Y.c.ρ),
                specific(Y.c.ρq_lcl + Y.c.ρq_rai, Y.c.ρ),
                specific(Y.c.ρq_ice, Y.c.ρ),
                specific(Y.c.ρn_lcl + Y.c.ρn_rai, Y.c.ρ),
                Y.c.ρ, ᶜw, cm2p, thp, ᶜT, ᶜp, dt, (pap,),
            )
    end
    return nothing
end

"""
    set_precipitation_surface_fluxes!(Y, p, microphysics_model)

Compute the surface fluxes of rain and snow and the column-integrated
precipitation energy tendency. Returns `nothing`.

Mutates `p.precomputed.surface_rain_flux` and `p.precomputed.surface_snow_flux`
[kg/m²/s], and `p.precomputed.col_integrated_precip_energy_tendency` [W/m²]. The
sign convention is upward-positive, so all three are negative when precipitation
reaches the surface.

`surface_snow_flux` carries every frozen species that reaches the surface, not
only the snow category: cloud ice and snow for the 1-moment scheme, and the
single P3 ice mass for the 2-moment scheme, which represents all frozen water.
Downstream
consumers, including the coupler, read it as the total frozen-precipitation
flux.

Dispatch on `microphysics_model`:

  - `EquilibriumMicrophysics0M`: the fluxes are column integrals of the
    density-weighted `q_tot` sink `ᶜρ_dq_tot_dt`, partitioned into rain and snow by
    the freezing temperature.
  - `NonEquilibriumMicrophysics1M` and `NonEquilibriumMicrophysics2M`: the fluxes
    are evaluated at the bottom cell face from the level-1 specific humidities and
    terminal velocities (`ᶜwᵣ`, `ᶜwₛ`, `ᶜwₗ`, `ᶜwᵢ`), with a Jacobian-weighted
    extrapolation of density to the surface. Uses `p.scratch` scalars.
  - Default: no-op.

Under the two-moment scheme only the P3 ice mass reaches a surface flux. TODO:
`ρn_ice`, `ρq_rim` and `ρb_rim` sediment out of the bottom cell with that mass,
but no surface flux carries them, so the ice number and rime budgets are not
closed at the lower boundary.

Must be called after `set_microphysics_tendency_cache!` (0M needs the column
`q_tot` sink) and after `set_precipitation_velocities!` (the non-equilibrium
schemes need the terminal velocities).
"""
set_precipitation_surface_fluxes!(Y, p, _) = nothing
function set_precipitation_surface_fluxes!(
    Y,
    p,
    microphysics_model::EquilibriumMicrophysics0M,
)
    (; ᶜT) = p.precomputed
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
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
    Operators.column_integral_definite!(surface_snow_flux, ᶜ3d_snow)
    return nothing
end
function set_precipitation_surface_fluxes!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
)
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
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
    @. surface_snow_flux = sfc_ρ * (sfc_qₛ * (-sfc_wₛ) + sfc_qᵢ * (-sfc_wᵢ))
    @. col_integrated_precip_energy_tendency = sfc_ρ * (-sfc_wₕhₜ)

    return nothing
end

function set_precipitation_surface_fluxes!(
    Y,
    p,
    ::NonEquilibriumMicrophysics2M,
)
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed
    (; ᶜwᵣ, ᶜwₗ, ᶜwᵢ, ᶜwₕhₜ) = p.precomputed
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
    ᶜq_lcl = p.scratch.ᶜtemp_scalar_2
    ᶜq_ice = p.scratch.ᶜtemp_scalar_3
    @. ᶜq_rai = specific(Y.c.ρq_rai, Y.c.ρ)
    @. ᶜq_lcl = specific(Y.c.ρq_lcl, Y.c.ρ)
    @. ᶜq_ice = specific(Y.c.ρq_ice, Y.c.ρ)
    sfc_qᵣ = sfc_lev(ᶜq_rai)
    sfc_qₗ = sfc_lev(ᶜq_lcl)
    sfc_qᵢ = sfc_lev(ᶜq_ice)
    sfc_wᵣ = sfc_lev(ᶜwᵣ)
    sfc_wₗ = sfc_lev(ᶜwₗ)
    sfc_wᵢ = sfc_lev(ᶜwᵢ)
    sfc_wₕhₜ = sfc_lev(ᶜwₕhₜ.components.data.:1)

    # P3 ice is the only frozen category, so it is the whole snow flux.
    @. surface_rain_flux = sfc_ρ * (sfc_qᵣ * (-sfc_wᵣ) + sfc_qₗ * (-sfc_wₗ))
    @. surface_snow_flux = sfc_ρ * sfc_qᵢ * (-sfc_wᵢ)
    @. col_integrated_precip_energy_tendency = sfc_ρ * (-sfc_wₕhₜ)

    # TODO: Figure out what to do for ρn_ice, ρq_rim, ρb_rim
    return nothing
end
