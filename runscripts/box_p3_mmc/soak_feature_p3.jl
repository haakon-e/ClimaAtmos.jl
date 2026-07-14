# Cold-start smoke driver for the 2M+P3 MMC2025 feature configurations
# (three-moment ice, predicted liquid fraction, and their combination). Feature
# configurations carry extra prognostic fields (ρq_liq_on_ice, ρz_adv) that the
# default-config checkpoints do not hold, so they cannot restart from those
# checkpoints and cold-start from the RCEMIP-II profile with the convection seed
# instead. The run exercises the full feature wiring (per-cell state and shape
# solve, packed bulk-tendency entry, feature-aware sedimentation velocities,
# positivity, and tendency application) each step.
#
# Usage:
#   julia --project=.buildkite soak_feature_p3.jl <feature> <dt> <t_end> <checkpoint> [tag]
#     feature    = three_moment | liquid | ncat2 | joint | liquid_ncat2 | joint_all
#     dt         = e.g. "2secs"
#     t_end      = e.g. "20mins"
#     checkpoint = checkpoint frequency, e.g. "300secs"
#     tag        = optional output-dir suffix (default = feature)

include(joinpath(@__DIR__, "soak_common_p3.jl"))
using Printf

feature = ARGS[1]
dt = ARGS[2]
t_end = ARGS[3]
checkpoint = length(ARGS) >= 4 ? ARGS[4] : "300secs"
tag = length(ARGS) >= 5 ? ARGS[5] : feature

# Feature model with the Jacobian mode required by the host contracts:
# three-moment ice runs the manual Jacobian; predicted liquid fraction,
# multiple categories, and the joint closure run the exact (ForwardDiff)
# Jacobian.
mp_model = if feature == "three_moment"
    CA.NonEquilibriumMicrophysics2M(;
        moments = :three_moment, tendency_mode = BMT.rosenbrock_manual(),
    )
elseif feature == "liquid"
    CA.NonEquilibriumMicrophysics2M(;
        liquid = :predicted, tendency_mode = BMT.rosenbrock_exact(),
    )
elseif feature == "ncat2"
    CA.NonEquilibriumMicrophysics2M(;
        n_categories = 2, tendency_mode = BMT.rosenbrock_exact(),
    )
elseif feature == "joint"
    CA.NonEquilibriumMicrophysics2M(;
        moments = :three_moment, liquid = :predicted,
        tendency_mode = BMT.rosenbrock_exact(),
    )
elseif feature == "liquid_ncat2"
    CA.NonEquilibriumMicrophysics2M(;
        liquid = :predicted, n_categories = 2,
        tendency_mode = BMT.rosenbrock_exact(),
    )
elseif feature == "joint_all"
    CA.NonEquilibriumMicrophysics2M(;
        moments = :three_moment, liquid = :predicted, n_categories = 2,
        tendency_mode = BMT.rosenbrock_exact(),
    )
else
    error(
        "unknown feature $feature (expected three_moment, liquid, ncat2, joint, liquid_ncat2, or joint_all)",
    )
end

x_max = 96_000
x_elem = 16
dt_s = parse(Float64, replace(dt, "secs" => ""))

job_id = "feat_$(feature)_$(replace(dt, "secs" => "s"))" * (isempty(tag) ? "" : "_$(tag)")
output_dir = joinpath(@__DIR__, job_id)

ode_config = step1_imex()

@info "FEATURE-SMOKE build" feature dt t_end checkpoint x_max x_elem job_id output_dir
sim = build_step1_simulation(;
    mode = "p3", mp_model, ode_config, dt, job_id, output_dir,
    x_elem, x_max, t_end, checkpoint, check_nan_every = 1,
)
integ = sim.integrator
# Seed convection on the cold-start energy field; the cache is refreshed by the
# time stepper at the first stage.
seed_convection!(integ.u; x_max)

nfin = count(!isfinite, parent(integ.u.c))
@printf(">>> FEATURE-SMOKE cold start feature=%s dt=%.1f s t_end=%s nonfinite_c=%d\n",
    feature, dt_s, t_end, nfin)
flush(stdout)
nfin == 0 || error("seeded cold-start state has $nfin non-finite cell values")

@info "FEATURE-SMOKE start solve" feature t_end
res = CA.solve_atmos!(sim)
@info "FEATURE-SMOKE done" ret_code = res.ret_code walltime = res.walltime
println(">>> FEATURE-SMOKE FINISHED feature=$(feature) dt=$(dt) ret=$(res.ret_code)")
res.ret_code == :simulation_crashed && exit(1)
