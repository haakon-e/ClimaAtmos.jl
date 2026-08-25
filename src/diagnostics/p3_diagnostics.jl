#=
This file is included in Diagnostics.jl

Diagnostics of the P3 ice state, available only for
`NonEquilibriumMicrophysics2MP3`.

They report what the grid-mean constraint step
(`enforce_grid_mean_p3_constraints!`) does, and deliberately does not do, to the
ice moments: the ice number is not floored in the state, and the ice mass is,
which makes the clipped mass invisible in every record written afterwards.
=#

###
# Ice number specific content (3d)
###
compute_ni(state, cache, time) =
    compute_ni(state, cache, time, cache.atmos.microphysics_model)
compute_ni(_, _, _, model) = error_diagnostic_variable("ni", model)

# The grid-mean ρn_ice is not floored at the constraint step, so a residual
# negative value from a transport transient reaches this diagnostic unclamped.
# It is a numerically transient population, actively relaxed toward zero by the
# scheme's own number adjustment, and every process that consumes the ice
# number reads it as absent rather than acting on its sign. Clamped here for
# display, so that the one path which renders the quantity does not
# misrepresent the state; the prognostic field is untouched.
compute_ni(state, _, _, ::NonEquilibriumMicrophysics2MP3) =
    @. lazy(max(0, specific(state.c.ρn_ice, state.c.ρ)))

add_diagnostic_variable!(short_name = "ni", units = "kg^-1",
    long_name = "Ice Number Specific Content",
    comments = """
    Number of P3 ice particles per unit mass of air (including water in all
    phases). Negative values of the prognostic ice number, which every process
    reads as an absent population, are reported as zero.
    """,
    compute = compute_ni,
)

###
# Ice mass removed by the non-negativity constraint (3d)
###
compute_qiceclip(state, cache, time) =
    compute_qiceclip(state, cache, time, cache.atmos.microphysics_model)
compute_qiceclip(_, _, _, model) = error_diagnostic_variable("qiceclip", model)

compute_qiceclip(state, cache, _, ::NonEquilibriumMicrophysics2MP3) =
    @. lazy(specific(cache.precomputed.ᶜρq_ice_neg, state.c.ρ))

add_diagnostic_variable!(short_name = "qiceclip", units = "kg kg^-1",
    long_name = "Ice Mass Clipped by the Grid-Mean Non-Negativity Constraint",
    comments = """
    min(0, q_ice) as it stood immediately before the constraint step floored
    it, and zero where q_ice was already non-negative. The floor runs before
    any output is written, so the mass it creates is not recoverable from any
    other record.
    """,
    compute = compute_qiceclip,
)
