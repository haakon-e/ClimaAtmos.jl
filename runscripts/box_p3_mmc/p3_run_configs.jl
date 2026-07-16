# Box A/B run-matrix model construction. Single source of truth for the P3
# feature selectors and Jacobian mode of each run, shared by the checkpoint
# extension utility (extend_checkpoint_p3.jl) and the restart driver
# (soak_restart_feature_p3.jl). Requires soak_common_p3.jl (defines `BMT`) to be
# included first.

# Build the microphysics model for a run-matrix entry.
function p3_run_model(run::AbstractString)
    if run == "B-m"
        return CA.NonEquilibriumMicrophysics2M(; tendency_mode = BMT.rosenbrock_manual())
    elseif run == "B-e"
        return CA.NonEquilibriumMicrophysics2M(; tendency_mode = BMT.rosenbrock_exact())
    elseif run == "F-3m"
        return CA.NonEquilibriumMicrophysics2M(;
            moments = :three_moment, tendency_mode = BMT.rosenbrock_manual(),
        )
    elseif run == "F-lq"
        return CA.NonEquilibriumMicrophysics2M(;
            liquid = :predicted, tendency_mode = BMT.rosenbrock_manual(),
        )
    elseif run == "F-j"
        return CA.NonEquilibriumMicrophysics2M(;
            moments = :three_moment, liquid = :predicted,
            tendency_mode = BMT.rosenbrock_exact(),
        )
    elseif run == "F-n2"
        return CA.NonEquilibriumMicrophysics2M(;
            n_categories = 2, tendency_mode = BMT.rosenbrock_manual(),
        )
    elseif run == "F-all"
        return CA.NonEquilibriumMicrophysics2M(;
            moments = :three_moment, liquid = :predicted, n_categories = 2,
            tendency_mode = BMT.rosenbrock_exact(),
        )
    else
        error("unknown run $run (expected B-m, B-e, F-3m, F-lq, F-j, F-n2, or F-all)")
    end
end

# Runs whose prognostic field set extends the baseline layout, so they restart
# from an extended checkpoint rather than the baseline checkpoint directly.
p3_run_needs_extension(run::AbstractString) =
    run in ("F-3m", "F-lq", "F-j", "F-n2", "F-all")
