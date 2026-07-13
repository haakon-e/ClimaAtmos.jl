# Reusable restart driver for the STEP 1 P3 box. Loads a prognostic state from an
# HDF5 checkpoint (restart_file) and integrates from the checkpoint time to t_end
# with the currently dev-linked fix code (CA + CloudMicrophysics + ClimaParams).
# Identical physics/config to soak_moist_p3_instr.jl (check_nan_every = 1, fine
# checkpointing), but skips the cold-start convection seed: the state comes from the
# checkpoint. Writes to a distinct output dir so source artifacts are preserved.
#
# The checkpoint path and the output tag are arguments; the CM/CA branch and dev-link
# are selected by the run environment (.buildkite/Manifest.toml), not this script, so
# the same driver serves every fix-variant restart from a common pre-onset state.
#
# Usage:
#   julia --project=.buildkite soak_moist_p3_restart.jl <mode> <dt> <t_end> <checkpoint> <restart_file> [tag]
#     mode         = p3 | 1m
#     dt           = e.g. "2secs"
#     t_end        = absolute end time, e.g. "26hours"
#     checkpoint   = checkpoint frequency, e.g. "120secs"
#     restart_file = path to the HDF5 checkpoint to restart from
#     tag          = optional output-dir suffix (default "restart")

include(joinpath(@__DIR__, "soak_common_p3.jl"))
using Printf

mode = ARGS[1]
dt = ARGS[2]
t_end = ARGS[3]
checkpoint = length(ARGS) >= 4 ? ARGS[4] : "120secs"
restart_file = ARGS[5]
tag = length(ARGS) >= 6 ? ARGS[6] : "restart"

isfile(restart_file) || error("restart_file not found: $restart_file")

x_max = 96_000
x_elem = 16
dt_s = parse(Float64, replace(dt, "secs" => ""))

job_id = "step1_$(mode)_$(replace(dt, "secs" => "s"))" * (isempty(tag) ? "" : "_$(tag)")
output_dir = joinpath(@__DIR__, job_id)

ode_config = step1_imex()

@info "STEP1-RESTART build" mode dt t_end checkpoint restart_file x_max x_elem job_id output_dir
sim = build_step1_simulation(;
    mode, ode_config, dt, job_id, output_dir, x_elem, x_max, t_end,
    checkpoint, check_nan_every = 1, restart_file,
)
integ = sim.integrator
p = integ.p
FT = eltype(integ.u)

nfin = count(!isfinite, parent(integ.u.c))
@printf(">>> RESTART LOADED restart_file=%s  t0=%.1f s  t_end=%s  nonfinite_c=%d\n",
    restart_file, integ.t, t_end, nfin)
flush(stdout)
nfin == 0 || error("loaded restart state has $nfin non-finite cell values")

hs = Spaces.horizontal_space(axes(integ.u.c))
dxn = FT(Spaces.node_horizontal_length_scale(hs))
cref_approx = FT(347)
outer_cfl_approx = cref_approx * dt_s / dxn
@printf(
    ">>> CONFIG mode=%s Δx_node=%.0f m  dt=%.3f s  outer_CFL(approx, c_ref=%.0f m/s)=%.2f  checkpoint=%s  check_nan_every=1\n",
    mode, dxn, dt_s, cref_approx, outer_cfl_approx, checkpoint,
)
flush(stdout)

@info "STEP1-RESTART start solve" t0 = integ.t t_end
res = CA.solve_atmos!(sim)
@info "STEP1-RESTART done" ret_code = res.ret_code walltime = res.walltime
println(">>> STEP1 RESTART FINISHED mode=$(mode) dt=$(dt) ret=$(res.ret_code)")
res.ret_code == :simulation_crashed && exit(1)
