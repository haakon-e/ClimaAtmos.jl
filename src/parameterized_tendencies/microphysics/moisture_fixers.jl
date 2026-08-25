# ============================================================================
# Moisture Fixers for Microphysics
# ============================================================================
# Functions for correcting negative moisture values and ensuring physical
# consistency of water species.

import ClimaCore.MatrixFields as MF

"""
    tracer_nonnegativity_vapor_tendency(q, q_vap, dt)

Compute the tendency that restores a negative tracer to zero by borrowing from vapor.

A tracer driven negative by numerical error is restored over one timestep, at rate
`-q/dt`, but never faster than the vapor can supply. The vapor budget is shared by
passing `n = 5` to `limit`, so each mass tracer plus a margin can draw at most a
fifth of the available vapor per timestep even when all are corrected
simultaneously; no microphysics model carries more than four of them.

# Arguments

  - `q`: Tracer specific humidity, possibly negative [kg/kg].
  - `q_vap`: Vapor specific humidity available as the source [kg/kg].
  - `dt`: Model timestep [s].

# Returns

A non-negative tendency [kg/kg/s]: zero when `q ≥ 0`, otherwise `min(-q/dt, limit(q_vap, dt, 5))`.
"""
@inline function tracer_nonnegativity_vapor_tendency(q, q_vap, dt)
    # -min(0, q/dt) gives positive tendency when q < 0
    return min(-min(zero(q), q / dt), limit(q_vap, dt, 5))
end

# Default: no correction (dry model, equilibrium moisture, etc.)
tracer_nonnegativity_vapor_tendency!(Yₜ, Y, p, t, _) = nothing

"""
    tracer_nonnegativity_vapor_tendency!(Yₜ, Y, p, t, microphysics_model)

Add tendencies that restore negative water mass tracers, borrowing from vapor.

Each condensate mass tracer that has gone negative receives a positive tendency
restoring it to zero over `p.dt`, capped by the vapor available for sharing (see
`tracer_nonnegativity_vapor_tendency`). Which tracers those are depends on the
microphysics model, so the set is taken from `sedimenting_mass_names`, filtered
by presence in `Y.c` rather than hard-coded: the one-moment scheme carries
`ρq_lcl`, `ρq_icl`, `ρq_rai` and `ρq_sno`, whereas the two-moment scheme holds all
frozen water in the single P3 category `ρq_ice` and has no snow. Grid-mean vapor
is diagnosed as `q_tot` minus the sum over that same set. Number concentrations
are not corrected here, nor are the P3 rime quantities `ρq_rim` and `ρb_rim`,
which are sub-partitions of `ρq_ice` and carry no water of their own.

Only the `NonEquilibriumMicrophysics1M` and `NonEquilibriumMicrophysics2M` methods
do work; all other microphysics models fall back to a no-op. Even for 1M/2M the
function returns immediately unless `p.atmos.water.tracer_nonnegativity_method` is
a `TracerNonnegativityVaporTendency`.

`ρq_tot` is deliberately left untouched: vapor is diagnostic, so raising a tracer
at fixed total water removes exactly the same mass from vapor and total water is
conserved. The `limit` cap is what keeps the implied vapor sink from driving vapor
negative in turn.

# Arguments

  - `Yₜ`: Tendency state vector, mutated in place.
  - `Y`: Current state vector.
  - `p`: Cache; reads `p.atmos.water.tracer_nonnegativity_method` and `p.dt`.
  - `t`: Current simulation time [s].
  - `microphysics_model`: Microphysics model, dispatched on.

Mutates the tendency of every condensate mass the scheme carries; the return
value is unused.
"""
function tracer_nonnegativity_vapor_tendency!(Yₜ, Y, p, t,
    ::Union{
        NonEquilibriumMicrophysics1M,
        NonEquilibriumMicrophysics2M,
    },
)
    p.atmos.water.tracer_nonnegativity_method isa TracerNonnegativityVaporTendency || return

    # The condensate masses the active scheme carries, which are also the only
    # water the grid mean holds besides vapor: the one-moment `ρq_icl`/`ρq_sno`
    # pair, or the single P3 `ρq_ice` of the two-moment scheme, never both.
    moisture_species = sedimenting_mass_names(Y)

    # Compute vapor specific humidity: q_tot less every condensate mass present.
    q_tot = @. lazy(specific(Y.c.ρq_tot, Y.c.ρ))
    q_vap = MF.unrolled_reduce(moisture_species, q_tot) do q_remaining, ρq_name
        ᶜρq = MF.get_field(Y.c, ρq_name)
        @. lazy(q_remaining - specific(ᶜρq, Y.c.ρ))
    end

    MF.unrolled_foreach(moisture_species) do ρq_name
        ᶜρq = MF.get_field(Y.c, ρq_name)
        ᶜρqₜ = MF.get_field(Yₜ.c, ρq_name)
        ᶜq = @. lazy(specific(ᶜρq, Y.c.ρ))
        # Add positive tendency to restore negative tracers using mass from vapor
        @. ᶜρqₜ += Y.c.ρ * tracer_nonnegativity_vapor_tendency(ᶜq, q_vap, p.dt)
    end
end
