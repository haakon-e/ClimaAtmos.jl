using LinearAlgebra: ×, norm, dot

import .Parameters as CAP
using ClimaCore: Operators, Fields, Limiters, Geometry, Spaces

import ClimaComms
using ClimaCore.Geometry: ⊗

import Thermodynamics as TD
import CloudMicrophysics.P3Scheme as CMP3
import CloudMicrophysics.Utilities as CMUT

using ClimaCore.Utilities: half

"""
    constrain_state!(Y, p, t)

Apply physical constraints to the state `Y` in place.

Composes all state-only corrective updates that keep prognostic variables in a
physically admissible range:

  - `prescribe_flow!(Y, p, t, p.atmos.prescribed_flow)`: imposes the velocity,
    density, and energy of a 'kinematic driver'-like simulation.
  - `tracer_nonnegativity_constraint!(Y, p, t, p.atmos.water.tracer_nonnegativity_method)`:
    removes negative tracer masses.
  - `enforce_physical_constraints!(Y, p, t, p.atmos)`: grid-mean microphysics and
    EDMF updraft corrections (defined below).

Registered with `ClimaTimeSteppers` as the `update_constrain_state` hook and fired
at the cadence set by the `update_constrain_state_every` configuration option
(`"stage"`, `"step"`, or `"dss"`; see `update_constrain_state_signal_handler`).
The `dss!` and `set_precomputed_quantities!` calls are not part of this — the
timestepper runs them through its own `dss!` and `cache!` hooks. Returns `nothing`.
"""
NVTX.@annotate function constrain_state!(Y, p, t)
    prescribe_flow!(Y, p, t, p.atmos.prescribed_flow)
    tracer_nonnegativity_constraint!(Y, p, t, p.atmos.water.tracer_nonnegativity_method)
    enforce_physical_constraints!(Y, p, t, p.atmos)
    return nothing
end

"""
    dss!(Y, p, t)

Perform a weighted Direct Stiffness Summation (DSS) on the center (`Y.c`) and face
(`Y.f`) components of the state, in place.

DSS makes fields continuous across spectral-element boundaries by summing the
contributions to degrees of freedom shared between elements, exchanging data
between MPI ranks where needed. The ghost buffers `p.ghost_buffer.c` and
`p.ghost_buffer.f`, created with `ClimaCore.Spaces.create_dss_buffer`, hold the
communicated data. Nothing is done when `do_dss(axes(Y.c))` is `false`, as for a
single-column or finite-difference-only space.

`t` is unused; it is present because `ClimaTimeSteppers` calls this as its `dss!`
hook. Returns `nothing`.

See also `ClimaCore.Spaces.weighted_dss!`, the underlying `ClimaCore` function.
"""
NVTX.@annotate function dss!(Y, p, t)
    if do_dss(axes(Y.c))
        Spaces.weighted_dss!(Y.c => p.ghost_buffer.c, Y.f => p.ghost_buffer.f)
    end
    return nothing
end

"""
    tracer_nonnegativity_constraint!(Y, p, t, tracer_nonnegativity)

Remove negative water tracer masses from the state `Y` in place.

The fallback method is a no-op; the work is done for a
`TracerNonnegativityConstraint{constrain_qtot}`, which loops over `ρq_lcl`,
`ρq_rai`, `ρq_icl`, `ρq_sno`, and, only when the type parameter `constrain_qtot`
is `true`, `ρq_tot`. Two variants:

  - `TracerNonnegativityElementConstraint`: clips `ρq` to `[0, max(ρq)]` within each
    spectral element, using `p.numerics.tracer_nonnegativity_limiter` to redistribute
    the mass horizontally rather than create it.
  - `TracerNonnegativityVaporConstraint`: sets negative `ρq` to zero pointwise
    wherever `ρq_tot > 0`, i.e., takes the deficit out of the vapor.

When `ρq_tot` itself is clipped, the induced increment is passed to
`enforce_mass_energy_consistency!` so density and total energy stay consistent.
Reads `p.numerics` and `p.scratch`; `t` is unused. Called from `constrain_state!`.
"""
tracer_nonnegativity_constraint!(Y, p, t, _) = nothing
function tracer_nonnegativity_constraint!(Y, p, t,
    tracer_nonnegativity::TracerNonnegativityConstraint{constrain_qtot},
) where {constrain_qtot}
    (; tracer_nonnegativity_limiter) = p.numerics
    (; ᶜtemp_scalar, ᶜtemp_scalar_2) = p.scratch
    ᶜρ = Y.c.ρ
    ᶜρq_tot = Y.c.ρq_tot

    tracer_mass_names = (
        @name(ρq_lcl), @name(ρq_rai), @name(ρq_icl), @name(ρq_sno),
        @name(ρq_tot),
    )

    for name in tracer_mass_names
        MatrixFields.has_field(Y.c, name) || continue
        name == @name(ρq_tot) && !constrain_qtot && continue
        # Compute clipped version of ᶜρq
        ᶜρq = MatrixFields.get_field(Y.c, name)

        if tracer_nonnegativity isa TracerNonnegativityElementConstraint
            if (name == @name(ρq_tot)) && constrain_qtot
                ᶜtemp_scalar_2 .= ᶜρq
            end
            ᶜρq_lim = @. ᶜtemp_scalar = max(0, ᶜρq)
            Limiters.compute_bounds!(tracer_nonnegativity_limiter, ᶜρq_lim, ᶜρ)  # bounds are `extrema(ᶜρq_lim) = (0, max(ᶜρq))`
            Limiters.apply_limiter!(ᶜρq, ᶜρ, tracer_nonnegativity_limiter; warn = false)  # ᶜρq is clipped to bounds, effectively ensuring `0 ≤ ᶜρq`
            if (name == @name(ρq_tot)) && constrain_qtot
                @. ᶜtemp_scalar_2 = ᶜρq - ᶜtemp_scalar_2
                enforce_mass_energy_consistency!(Y, p, ᶜtemp_scalar_2)
            end
        elseif tracer_nonnegativity isa TracerNonnegativityVaporConstraint
            # If `ρq` is negative, set it to 0 (as long as `ρq_tot` is positive), otherwise keep it as is
            @. ᶜρq = ifelse(ᶜρq_tot > 0, max(0, ᶜρq), ᶜρq)
        end

    end

end

"""
    prescribe_flow!(Y, p, t, flow)

Overwrite the velocity, density, and total energy of the state `Y` with the
prescribed 'kinematic driver' flow, in place.

The fallback method is a no-op when `flow` is `nothing`. For a `PrescribedFlow`,
sets `Y.f.u₃` from `flow(z, t)`, clips `Y.c.ρq_tot` to be nonnegative (a negative
value would feed the loop negative `ρq_tot` → smaller `ρ` → more negative `q_tot`),
sets `Y.c.ρ` to the initial dry density plus `ρq_tot`, and resets `Y.c.ρe_tot` to
the total energy of the initial temperature profile at the current kinetic energy.
Both initial profiles come from the Shipway and Hill (2012) setup. Called from
`constrain_state!`. Returns `nothing`.
"""
prescribe_flow!(_, _, _, ::Nothing) = nothing
function prescribe_flow!(Y, p, t, flow::PrescribedFlow)
    (; ᶜΦ) = p.core
    ᶠlg = Fields.local_geometry_field(Y.f)
    z = Fields.coordinate_field(Y.f).z
    @. Y.f.u₃ = C3(Geometry.WVector(flow(z, t)), ᶠlg)

    params = p.params
    thermo_params = CAP.thermodynamics_params(params)
    setup = Setups.ShipwayHill2012(; thermo_params)
    function _shipway_ρ_dry(lg)
        ps = Setups.center_initial_condition(setup, lg, params)
        ρ = Setups.air_density(ps, params)
        return ρ * (1 - ps.q_tot)
    end
    _shipway_T(lg) = Setups.center_initial_condition(setup, lg, params).T
    ᶜρ_init_dry = Setups.initial_condition_field(_shipway_ρ_dry, axes(Y.c))
    ᶜT_init = Setups.initial_condition_field(_shipway_T, axes(Y.c))

    # Clamp ρq_tot to non-negative to prevent the feedback loop:
    # negative ρq_tot → lower ρ → more negative q_tot → blowup
    @. Y.c.ρq_tot = max(Y.c.ρq_tot, 0)
    @. Y.c.ρ = ᶜρ_init_dry + Y.c.ρq_tot
    ᶜq_tot = @. lazy(Y.c.ρq_tot / Y.c.ρ)
    ᶜe_kin = compute_kinetic(Y.c.uₕ, Y.f.u₃)
    # Fix energy to initial temperature
    @. Y.c.ρe_tot = Y.c.ρ * TD.total_energy(thermo_params, ᶜe_kin, ᶜΦ, ᶜT_init, ᶜq_tot)
    return nothing
end

"""
    condensate_rescale_ratio!(ᶜratio, ᶜρq_cond, ᶜρq_tot)

Write the common factor that brings a condensate mass sum within the available
total moisture into `ᶜratio`, and return it.

The factor is `min(1, ρq_tot / Σ ρq_cond)`, and zero where either the
condensate sum or `ρq_tot` is below `ϵ_numerics`, which removes condensate in
cells with no (or negative) total water.

Every grid-mean microphysics constraint method bounds its condensate with this
one expression; each supplies its own condensate sum, since which masses count
toward it depends on the scheme.
"""
function condensate_rescale_ratio!(ᶜratio, ᶜρq_cond, ᶜρq_tot)
    FT = eltype(ᶜratio)
    @. ᶜratio = ifelse(
        (ᶜρq_cond > ϵ_numerics(FT)) & (ᶜρq_tot > ϵ_numerics(FT)),
        min(FT(1), ᶜρq_tot / ᶜρq_cond),
        FT(0),
    )
    return ᶜratio
end

"""
    enforce_grid_mean_microphysics_constraints!(Y, p, t)

Clip the grid-mean condensate tracers to non-negative values and rescale them
so their sum cannot exceed the available total moisture.

`ρq_lcl`, `ρq_icl`, `ρq_rai`, and `ρq_sno` are first floored at zero, then all
four are multiplied by the `condensate_rescale_ratio!` factor.

Mutates `Y.c` and uses `p.scratch`; returns `nothing`. Called from
`enforce_physical_constraints!` for the 1M and 2M non-equilibrium
microphysics models.
"""
function enforce_grid_mean_microphysics_constraints!(Y, p, t)
    FT = eltype(p.params)
    ρq_cond = p.scratch.ᶜtemp_scalar
    ratio = p.scratch.ᶜtemp_scalar_2
    @. Y.c.ρq_lcl = max(FT(0), Y.c.ρq_lcl)
    @. Y.c.ρq_icl = max(FT(0), Y.c.ρq_icl)
    @. Y.c.ρq_rai = max(FT(0), Y.c.ρq_rai)
    @. Y.c.ρq_sno = max(FT(0), Y.c.ρq_sno)

    @. ρq_cond = Y.c.ρq_lcl + Y.c.ρq_icl + Y.c.ρq_rai + Y.c.ρq_sno
    condensate_rescale_ratio!(ratio, ρq_cond, Y.c.ρq_tot)
    @. Y.c.ρq_lcl *= ratio
    @. Y.c.ρq_icl *= ratio
    @. Y.c.ρq_rai *= ratio
    @. Y.c.ρq_sno *= ratio
    return nothing
end

"""
    enforce_grid_mean_p3_constraints!(Y, p, t)

Clip the grid-mean 2-moment warm rain plus P3 ice state to a physically
admissible one, in place.

The steps, in order:

 1. `min(0, ρq_ice)` is recorded in `p.precomputed.ᶜρq_ice_neg` before anything
    is clipped. The floor in step 2 runs before any output is written, so every
    record of `ρq_ice` is non-negative by construction and the ice mass the
    floor creates is otherwise unmeasurable; the `qiceclip` diagnostic exposes
    this field.
 2. `ρq_lcl`, `ρq_rai`, `ρn_lcl`, `ρn_rai`, and `ρq_ice` are floored at zero.
    `ρn_ice` is not floored here, because step 6 answers the question that a
    floor would answer badly: a floor to zero would assert a population of
    exactly zero beside a mass that is still there, which is the one state the
    scheme cannot represent.
 3. Rime is a sub-partition of the ice, so the rime mass is zeroed where there
    is no ice and floored at zero elsewhere.
 4. The rime pair `(ρq_rim, ρb_rim)` is projected onto the admissible density
    cone `ρ_rim_min ≤ ρq_rim / ρb_rim ≤ ρ_rim_max` with
    `CloudMicrophysics.Utilities.nearest_admissible_b`, which returns the rime
    volume unchanged when the pair is already admissible and otherwise the
    nearest admissible partner of the rime mass. This is the same projection
    the kernel applies when it reads the prognostic state and when it floors
    the pair inside a substep, so the host cannot hand the kernel a pair the
    kernel would have to repair. It also carries the rime volume to zero
    wherever step 3 zeroed the rime mass. Flooring the two moments
    independently would not do: it can leave positive mass paired with zero
    volume, or the reverse, an orphan whose implied rime density describes no
    state the mass and number moments still carry.
 5. The condensate masses are rescaled by the `condensate_rescale_ratio!`
    factor over `ρq_lcl + ρq_ice + ρq_rai`. The rime mass is not part of that
    sum, because the ice mass already counts it. Both rime moments are rescaled
    with the ice mass, which preserves the rime mass fraction, and, being a
    common factor on the pair, leaves the rime density and hence the
    admissibility established in step 4 exactly unchanged.
 6. The ice quartet is finally required to be ADMISSIBLE, by
    `CloudMicrophysics.P3Scheme.ice_moments_are_admissible`: the mass and the
    number are both positive and the mean particle mass they imply lies inside
    the physical range the scheme can represent. Where they are not, all four
    ice moments are set to zero. This runs last because step 5 moves the mass
    the test reads, so the bounds it is tested against move with it.

    A quartet whose number is absent, negative, or too small for its mass is
    not a population the scheme can represent, and the mass is the only moment
    with somewhere to go: at fixed `ρq_tot` the ice becomes vapour through the
    total-water identity and at fixed `ρe_tot` the sublimation enthalpy leaves
    the sensible heat, so the cell cools by the right amount without any
    bookkeeping here. Raising the number instead would invent a population, and
    the scheme refuses to do that in two places by name, the number adjustment
    called with `invent_from_zero = false` and the orphan-mass drain that
    removes such mass rather than giving it a carrier.

    The rime pair is never the trigger. A negative rime mass says the rime
    partition is wrong, not that the ice is absent, so steps 3 and 4 project it
    and the ice that carries it survives; on a 48 km record the difference is
    not small, the quartet test reaching cells that hold `0.008` percent of the
    domain ice against `0.125` percent for a rime-triggered rule.

    What this costs is measured rather than assumed. On the same record the
    test fires on `0.229` percent of ice-bearing cells and removes `0.0003`
    percent of the domain ice; the largest single cell it empties holds
    `1.6e-5` kg/kg, whose sublimation cools that cell by `0.045` K, and the
    ninety-ninth percentile of that cooling is zero to four decimals. It is
    also never asked to sublimate into air that cannot take the vapour: every
    cell it fires on in that record is subsaturated with respect to ice, which
    is what one expects of a cell whose ice has just sedimented out or been
    advected away.

Mutates `Y.c` and `p.precomputed.ᶜρq_ice_neg` and uses `p.scratch`; returns
`nothing`. Called from `enforce_physical_constraints!` for
`NonEquilibriumMicrophysics2MP3`.
"""
function enforce_grid_mean_p3_constraints!(Y, p, t)
    FT = eltype(p.params)
    p3_params = CAP.microphysics_2mp3_params(p.params).ice.scheme
    ρ_rim_min, ρ_rim_max = CMP3.rime_density_bounds(p3_params)
    ρq_cond = p.scratch.ᶜtemp_scalar
    ratio = p.scratch.ᶜtemp_scalar_2

    @. p.precomputed.ᶜρq_ice_neg = min(FT(0), Y.c.ρq_ice)

    @. Y.c.ρq_lcl = max(FT(0), Y.c.ρq_lcl)
    @. Y.c.ρq_rai = max(FT(0), Y.c.ρq_rai)
    @. Y.c.ρn_lcl = max(FT(0), Y.c.ρn_lcl)
    @. Y.c.ρn_rai = max(FT(0), Y.c.ρn_rai)
    @. Y.c.ρq_ice = max(FT(0), Y.c.ρq_ice)

    @. Y.c.ρq_rim = ifelse(
        (Y.c.ρq_ice > ϵ_numerics(FT)) & (Y.c.ρn_ice > ϵ_numerics(FT)),
        max(FT(0), Y.c.ρq_rim),
        FT(0),
    )
    @. Y.c.ρb_rim = CMUT.nearest_admissible_b(
        Y.c.ρq_rim,
        Y.c.ρb_rim,
        ρ_rim_min,
        ρ_rim_max,
    )

    @. ρq_cond = Y.c.ρq_lcl + Y.c.ρq_ice + Y.c.ρq_rai
    condensate_rescale_ratio!(ratio, ρq_cond, Y.c.ρq_tot)
    @. Y.c.ρq_lcl *= ratio
    @. Y.c.ρq_rai *= ratio
    @. Y.c.ρq_ice *= ratio
    @. Y.c.ρq_rim *= ratio
    @. Y.c.ρb_rim *= ratio

    # Step 6, last because the rescale above moves the mass the test reads. The mask is reused
    # as a multiplier on all four moments rather than branching per moment, so the whole step is
    # four multiplies and costs the same on every lane.
    @. ρq_cond = ifelse(
        CMP3.ice_moments_are_admissible(p3_params, Y.c.ρq_ice, Y.c.ρn_ice),
        FT(1),
        FT(0),
    )
    @. Y.c.ρq_ice *= ρq_cond
    @. Y.c.ρn_ice *= ρq_cond
    @. Y.c.ρq_rim *= ρq_cond
    @. Y.c.ρb_rim *= ρq_cond
    return nothing
end

"""
    enforce_edmf_updraft_constraints!(Y, p, t, turbconv_model)

Clip the prognostic PROPHET (`EDMFX` in code) updraft state to a physically
admissible range and relax degenerate updrafts toward the grid mean.

For each of the `n_prognostic_mass_flux_subdomains(turbconv_model)` updrafts:

  - `Y.c.sgsʲs.:(j).ρa` is clamped to `[0, ᶜρʲ]`, i.e. the area fraction to
    `[0, 1]`.
  - The covariant³ component of `Y.f.sgsʲs.:(j).u₃` is clamped to be
    non-negative (updrafts do not descend), and is set to zero where the
    face-interpolated `ρa` is below `ϵ_numerics`.
  - `mse` and `q_tot` are reset to their **grid-mean** values (`ᶜh_tot - ᶜK`
    and `specific(Y.c.ρq_tot, Y.c.ρ)`) where `ρa < ϵ_numerics`; otherwise
    `q_tot` is floored at zero and bounded by `ρq_tot / ρa`, which enforces the
    subdomain mass bound `ρaʲ q_totʲ ≤ ρ q_tot`.
  - Each auto-discovered SGS tracer (microphysics species and passive tracers)
    is treated like `q_tot`: grid-mean value where `ρa` is negligible, else
    floored at zero and bounded by `ρχ / ρa`. This block is a no-op for the 0M
    microphysics model, where the grid-mean `ρχ` fields do not exist.
  - The subdomain condensate species are finally rescaled by a common
    factor so that `q_lclʲ + q_iclʲ + q_raiʲ + q_snoʲ ≤ q_totʲ`, mirroring
    the grid-mean `enforce_grid_mean_microphysics_constraints!`.

No-op when `n_prognostic_mass_flux_subdomains(turbconv_model) == 0` (e.g.
`EDOnlyEDMFX`). Mutates `Y.c.sgsʲs` and `Y.f.sgsʲs`; returns `nothing`. Called
from `enforce_physical_constraints!`.

# Notes

The tracer branch reads and writes `Y.c.sgsʲs.:(1)` rather than subdomain `j`,
so with more than one updraft only the first is corrected.
"""
function enforce_edmf_updraft_constraints!(Y, p, t, turbconv_model)
    FT = eltype(p.params)
    n = n_prognostic_mass_flux_subdomains(turbconv_model)
    n == 0 && return nothing
    (; ᶜh_tot, ᶜK, ᶜρʲs) = p.precomputed
    for j in 1:n
        # clip updraft area fraction and vertical velocity to non-negative values
        @. Y.c.sgsʲs.:($$j).ρa = max(0, min(Y.c.sgsʲs.:($$j).ρa, ᶜρʲs.:($$j)))
        @. Y.f.sgsʲs.:($$j).u₃ =
            C3(max(Y.f.sgsʲs.:($$j).u₃.components.data.:1, 0))

        # clip updraft velocity to zero when face-averaged area fraction is negligible
        @. Y.f.sgsʲs.:($$j).u₃ = ifelse(
            ᶠinterp(Y.c.sgsʲs.:($$j).ρa) < ϵ_numerics(FT),
            C3(0),
            Y.f.sgsʲs.:($$j).u₃,
        )

        # relax updraft mse and q_tot toward the grid mean when ρa is negligible
        @. Y.c.sgsʲs.:($$j).mse = ifelse(
            Y.c.sgsʲs.:($$j).ρa < ϵ_numerics(FT),
            ᶜh_tot - ᶜK,
            Y.c.sgsʲs.:($$j).mse,
        )
        @. Y.c.sgsʲs.:($$j).q_tot = ifelse(
            Y.c.sgsʲs.:($$j).ρa < ϵ_numerics(FT),
            specific(Y.c.ρq_tot, Y.c.ρ),
            # ensure mass conservation: ρaχʲ < ρχ
            min(
                max(0, Y.c.sgsʲs.:($$j).q_tot),
                max(0, Y.c.ρq_tot) / Y.c.sgsʲs.:($$j).ρa,
            ),
        )

        # Auto-discovered SGS tracers: relax toward grid mean when ρa is
        # negligible; enforce mass conservation bound ρaχʲ < ρχ.
        for χ_name in sgs_tracer_names(Y)
            ρχ_name = get_ρχ_name(χ_name)
            MatrixFields.has_field(Y.c, ρχ_name) || continue
            ᶜχʲ = MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name)
            ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
            @. ᶜχʲ = ifelse(
                Y.c.sgsʲs.:($$j).ρa < ϵ_numerics(FT),
                specific(ᶜρχ, Y.c.ρ),
                # ensure mass conservation: ρaχʲ < ρχ
                min(max(0, ᶜχʲ), max(0, ᶜρχ) / Y.c.sgsʲs.:($$j).ρa),
            )
        end

        # Within-subdomain condensate rescaling: ensure
        # q_lclʲ+q_iclʲ+q_raiʲ+q_snoʲ ≤ q_totʲ. The GM ↔ SGS bound above
        # already clipped each χʲ ≥ 0, so we only need the ratio rescale.
        # Multiplying by ratio ≤ 1 preserves the ρaχʲ ≤ ρχ bound.
        if p.atmos.microphysics_model isa Union{NonEquilibriumMicrophysics1M,
            NonEquilibriumMicrophysics2M}
            q_cond = p.scratch.ᶜtemp_scalar
            ratio = p.scratch.ᶜtemp_scalar_2
            @. q_cond =
                Y.c.sgsʲs.:($$j).q_lcl + Y.c.sgsʲs.:($$j).q_icl +
                Y.c.sgsʲs.:($$j).q_rai + Y.c.sgsʲs.:($$j).q_sno
            @. ratio = ifelse(
                (q_cond > ϵ_numerics(FT)) &
                (Y.c.sgsʲs.:($$j).q_tot > ϵ_numerics(FT)),
                min(FT(1), Y.c.sgsʲs.:($$j).q_tot / q_cond),
                FT(0),
            )
            @. Y.c.sgsʲs.:($$j).q_lcl *= ratio
            @. Y.c.sgsʲs.:($$j).q_icl *= ratio
            @. Y.c.sgsʲs.:($$j).q_rai *= ratio
            @. Y.c.sgsʲs.:($$j).q_sno *= ratio
        end
    end
    return nothing
end

"""
    enforce_physical_constraints!(Y, p, t, atmos)

Enforce physical consistency of the state `Y` by dispatching to the constraint
helpers selected by the active microphysics and turbulence-convection models.

  - `enforce_grid_mean_microphysics_constraints!` runs for
    `NonEquilibriumMicrophysics1M` and `NonEquilibriumMicrophysics2M`.
  - `enforce_grid_mean_p3_constraints!` runs for
    `NonEquilibriumMicrophysics2MP3`, whose ice category carries a number and a
    rime pair that the two-species floor above does not describe.
  - `enforce_edmf_updraft_constraints!` runs for `AbstractEDMF` when
    the `edmfx_filter` configuration flag is enabled
    (`atmos.edmfx_model.filter isa Val{true}`); it is itself a no-op for models
    without prognostic mass-flux subdomains, such as `EDOnlyEDMFX`.

Mutates `Y`; returns `nothing`. Called from `constrain_state!` after each
timestepper stage.
"""
function enforce_physical_constraints!(Y, p, t, atmos::AtmosModel)
    # Grid-mean microphysics: non-negativity + condensate ≤ total moisture.
    if atmos.microphysics_model isa
       Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
        enforce_grid_mean_microphysics_constraints!(Y, p, t)
    elseif atmos.microphysics_model isa NonEquilibriumMicrophysics2MP3
        enforce_grid_mean_p3_constraints!(Y, p, t)
    end

    # EDMF updraft constraints: only active when the filter flag is enabled.
    # Each helper is a no-op for EDOnlyEDMFX (n_prognostic_mass_flux_subdomains == 0).
    if atmos.turbconv_model isa AbstractEDMF &&
       atmos.edmfx_model.filter isa Val{true}
        enforce_edmf_updraft_constraints!(Y, p, t, atmos.turbconv_model)
    end

    return nothing
end
