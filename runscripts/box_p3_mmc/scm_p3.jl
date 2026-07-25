# Single-column RCEMIP-II 2M+P3 onset-crash reproduction harness (diagnostic).
#
# Seeds a single ColumnGrid column from one column of a box pre-onset checkpoint
# (same vertical mesh, microphysics model, parameters), then steps the full
# ARS343/Newton(1)/ManualSparseJacobian solve with the run's tendency mode and
# check_nan_every = 1, to test whether the first-ice-onset crash reproduces
# column-locally without horizontal transport or DSS.
#
# Usage:
#   julia --project=.buildkite scm_p3.jl <run> <checkpoint> <t_end_secs> [i j h]
#     run          = B-m | B-e | F-lq (or any p3_run_configs token)
#     checkpoint   = box HDF5 checkpoint to seed the column from
#     t_end_secs   = seconds to integrate from the seed (e.g. 600)
#     i j h        = optional explicit box column node/element indices;
#                    default selects the strongest-updraft column.

include(joinpath(@__DIR__, "scm_common_p3.jl"))
include(joinpath(@__DIR__, "p3_run_configs.jl"))
using Printf
import ClimaCore.Fields as Fields
import ClimaCore.Geometry as Geometry
import ClimaCore.InputOutput as InputOutput
import ClimaTimeSteppers as CTS

run = ARGS[1]
ckpt = ARGS[2]
t_end_s = parse(Float64, ARGS[3])
isfile(ckpt) || error("checkpoint not found: $ckpt")

FT = Float32
dt_s = 2.0

# Load the box pre-onset state.
ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
reader = InputOutput.HDF5Reader(ckpt, ctx)
Yb = InputOutput.read_field(reader, "Y")
close(reader)
nfinb = count(!isfinite, parent(Yb.c)) + count(!isfinite, parent(Yb.f))
@printf(">>> loaded box checkpoint: nonfinite=%d\n", nfinb)
nfinb == 0 || error("box checkpoint has $nfinb non-finite values (crashed state?)")

# Select the seed column: explicit indices if given, else the column with the
# most cloud ice (the onset site); fall back to the strongest updraft when no
# column carries ice yet.
function best_column(field2d)
    Ni, Nj, Nh = size(field2d, 2), size(field2d, 3), size(field2d, 5)
    best = (-Inf, 1, 1, 1)
    for h in 1:Nh, j in 1:Nj, i in 1:Ni
        v = maximum(@view field2d[:, i, j, 1, h])
        v > best[1] && (best = (v, i, j, h))
    end
    return best
end

function onset_column(Yb)
    qi = parent(Yb.c.ρq_ice)
    vqi, i, j, h = best_column(qi)
    vqi > 0 && return (i, j, h, "max ρq_ice=$(vqi)")
    w = parent(@. abs(Geometry.WVector(Yb.f.u₃).components.data.:1))
    _, iw, jw, hw = best_column(w)
    return (iw, jw, hw, "no ice; max|w|")
end

ci, cj, ch, sel =
    length(ARGS) >= 6 ?
    (parse(Int, ARGS[4]), parse(Int, ARGS[5]), parse(Int, ARGS[6]), "explicit") :
    onset_column(Yb)
@printf(">>> column selection: %s\n", sel)
coords = Fields.coordinate_field(axes(Yb.c))
X = parent(coords.x); Yy = parent(coords.y)
@printf(">>> SCM seed run=%s ckpt=%s column (i=%d,j=%d,h=%d) x=%.0f y=%.0f\n",
    run, basename(ckpt), ci, cj, ch, X[1, ci, cj, 1, ch], Yy[1, ci, cj, 1, ch])

# Build the single-column simulation with the run's microphysics model.
mp_model = p3_run_model(run)
job_id = "scm_$(replace(run, "-" => ""))"
sim = build_scm_simulation(;
    mp_model, ode_config = step1_imex(), dt = "2secs", job_id,
    t_end = "$(Int(round(t_end_s)))secs",
    output_dir = joinpath(@__DIR__, job_id * "_out"), check_nan_every = 1,
)
integ = sim.integrator

# Seed the column state from the box column, then zero horizontal momentum:
# the box `uₕ` Covariant12 components encode physical velocity through the box
# horizontal metric and have no single-column analog, so carrying them over
# corrupts the kinetic-energy term in `e_int = ρe_tot/ρ - K - Φ`. The vertical
# `u₃` and all scalars share the identical `z_mesh` metric and transfer directly.
seed_column_state!(integ.u, Yb, ci, cj, ch)
parent(integ.u.c.uₕ) .= 0
nfin0 = count(!isfinite, parent(integ.u.c)) + count(!isfinite, parent(integ.u.f))
@printf(">>> seeded: nonfinite=%d  minρ=%.4f minρe=%.1f max|w|=%.2f\n",
    nfin0, minimum(parent(integ.u.c.ρ)), minimum(parent(integ.u.c.ρe_tot)),
    maximum(abs, parent(@. Geometry.WVector(integ.u.f.u₃))))
nfin0 == 0 || error("seeded state has $nfin0 non-finite values")

# Manual step loop, catching a thrown error (e.g. exner DomainError / negative
# pressure) or a detected non-finite state.
nsteps = ceil(Int, t_end_s / dt_s)
maxqi() = maximum(parent(integ.u.c.ρq_ice))
@printf(">>> START steps=%d dt=%.1f t_end=%.0f s | init max ρq_ice=%.3e\n",
    nsteps, dt_s, t_end_s, maxqi())
flush(stdout)

tsec(x) = Float64(float(x))

# Filtered stacktrace: frames in ClimaAtmos/CloudMicrophysics source only.
function crash_report(err)
    bt = catch_backtrace()
    lines = split(sprint(showerror, err, bt), '\n')
    hdr = first(lines)
    frames = filter(
        l -> occursin("/src/", l) || occursin("CloudMicrophysics", l),
        lines,
    )
    return hdr, first(frames, 8)
end

crashed = false
nstep_done = 0
t_wall = @elapsed for s in 1:nsteps
    try
        CTS.step!(integ)
    catch err
        hdr, frames = crash_report(err)
        @printf(">>> CRASH (threw) step=%d t=%.1f s | %s\n", s, tsec(integ.t), hdr)
        foreach(f -> println("    ", strip(f)), frames)
        global crashed = true
        break
    end
    global nstep_done = s
    nnan = count(!isfinite, parent(integ.u.c)) + count(!isfinite, parent(integ.u.f))
    if nnan > 0
        @printf(">>> CRASH (non-finite) step=%d t=%.1f s | nonfinite=%d\n",
            s, tsec(integ.t), nnan)
        global crashed = true
        break
    end
    (s <= 60 || s % 10 == 0) &&
        (@printf("  s%-4d t=%.1f max ρq_ice=%.3e minρe=%.1f\n",
            s, tsec(integ.t), maxqi(), minimum(parent(integ.u.c.ρe_tot))); flush(stdout))
end

@printf(">>> WALLTIME run=%s solve=%.1f s for %d steps (%.3f s/step)\n",
    run, t_wall, nstep_done, t_wall / max(1, nstep_done))

if crashed
    println(">>> SCM RESULT run=$(run): CRASHED at onset (see CRASH line above)")
    exit(1)
else
    @printf(">>> SCM RESULT run=%s: SURVIVED to t=%.1f s | final max ρq_ice=%.3e\n",
        run, tsec(integ.t), maxqi())
end
