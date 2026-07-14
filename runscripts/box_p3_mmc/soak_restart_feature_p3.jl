# Restart driver for the box A/B run matrix. Builds the 2M+P3 simulation for a
# run-matrix entry (baseline or feature configuration, with the run's Jacobian
# mode) and integrates from an HDF5 checkpoint to t_end. The baseline runs
# (B-m, B-e) restart from the baseline checkpoint; the feature runs (F-3m, F-lq,
# F-j, ...) restart from the checkpoint produced by extend_checkpoint_p3.jl.
# Identical dycore/physics to soak_moist_p3_restart.jl (check_nan_every = 1, fine
# checkpointing); the microphysics model is selected by the run token.
#
# Usage:
#   julia --project=.buildkite soak_restart_feature_p3.jl <run> <dt> <t_end> <checkpoint> <restart_file> [tag]
#     run          = B-m | B-e | F-3m | F-lq | F-j | F-n2 | F-all
#     dt           = e.g. "2secs"
#     t_end        = absolute end time, e.g. "20.5hours"
#     checkpoint   = checkpoint frequency, e.g. "120secs"
#     restart_file = path to the HDF5 checkpoint to restart from
#     tag          = optional output-dir suffix (default = run token)

include(joinpath(@__DIR__, "soak_common_p3.jl"))
include(joinpath(@__DIR__, "p3_run_configs.jl"))
using Printf

run = ARGS[1]
dt = ARGS[2]
t_end = ARGS[3]
checkpoint = length(ARGS) >= 4 ? ARGS[4] : "120secs"
restart_file = ARGS[5]
tag = length(ARGS) >= 6 ? ARGS[6] : run

isfile(restart_file) || error("restart_file not found: $restart_file")

mp_model = p3_run_model(run)

x_max = 96_000
x_elem = 16
dt_s = parse(Float64, replace(dt, "secs" => ""))

job_id = "box_ab_$(replace(run, "-" => ""))_$(replace(dt, "secs" => "s"))" *
         (isempty(tag) ? "" : "_$(tag)")
output_dir = joinpath(@__DIR__, job_id)

ode_config = step1_imex()

@info "BOX-AB-RESTART build" run dt t_end checkpoint restart_file job_id output_dir
sim = build_step1_simulation(;
    mode = "p3", mp_model, ode_config, dt, job_id, output_dir, x_elem, x_max,
    t_end, checkpoint, check_nan_every = 1, restart_file,
)
integ = sim.integrator
FT = eltype(integ.u)

nfin = count(!isfinite, parent(integ.u.c))
@printf(">>> BOX-AB RESTART LOADED run=%s restart_file=%s t0=%.1f s t_end=%s nonfinite_c=%d\n",
    run, restart_file, integ.t, t_end, nfin)
flush(stdout)
nfin == 0 || error("loaded restart state has $nfin non-finite cell values")

hs = Spaces.horizontal_space(axes(integ.u.c))
dxn = FT(Spaces.node_horizontal_length_scale(hs))
cref_approx = FT(347)
outer_cfl_approx = cref_approx * dt_s / dxn
@printf(
    ">>> CONFIG run=%s Δx_node=%.0f m dt=%.3f s outer_CFL(approx, c_ref=%.0f m/s)=%.2f checkpoint=%s check_nan_every=1\n",
    run, dxn, dt_s, cref_approx, outer_cfl_approx, checkpoint,
)
flush(stdout)

@info "BOX-AB-RESTART start solve" run t0 = integ.t t_end
res = CA.solve_atmos!(sim)
@info "BOX-AB-RESTART done" run ret_code = res.ret_code walltime = res.walltime
println(">>> BOX-AB RESTART FINISHED run=$(run) dt=$(dt) ret=$(res.ret_code)")
res.ret_code == :simulation_crashed && exit(1)
