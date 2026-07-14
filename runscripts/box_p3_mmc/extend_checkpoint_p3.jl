# Checkpoint-extension utility for the box A/B feature runs.
#
# Feature configurations (three-moment ice, predicted liquid fraction, and their
# combination and multi-category variants) carry prognostic fields the baseline
# 2M+P3 checkpoint does not hold, so they cannot restart from the baseline
# checkpoint directly. This utility builds the target feature-configuration
# simulation, fills every field it shares with the baseline layout from the
# baseline checkpoint, and initializes the new fields:
#   - ρq_liq_on_ice(_j) = 0 (sub-freezing pre-onset window).
#   - ρz_adv(_j) from the slope-law-consistent 2M shape: per cell with ice,
#     solve the 2M shape (logλ + slope-law μ), set the volumetric sixth moment
#     ρz_ice = ρn_ice·Γ(μ+7)/Γ(μ+1)/λ⁶, and store the advected variable
#     ρz_adv = √(ρn_ice·ρz_ice). Zero where no ice. This makes the three-moment
#     initial condition the exact 2M diagnostic shape, so the A/B measures the
#     divergence as the free μ takes over.
#   - Under n_categories = 2: category 1 = the baseline ice, category 2 empty.
# The extended state is written as a ClimaCore restart checkpoint (time and
# atmos-model-hash attributes matching the save-state path) and verified to load
# finite in the target simulation.
#
# Usage:
#   julia --project=.buildkite extend_checkpoint_p3.jl <run> <baseline_ckpt> <out_ckpt>
#     run           = F-3m | F-lq | F-j | F-n2 | F-all
#     baseline_ckpt = path to the baseline 2M+P3 checkpoint
#     out_ckpt      = path to write the extended checkpoint

include(joinpath(@__DIR__, "soak_common_p3.jl"))
include(joinpath(@__DIR__, "p3_run_configs.jl"))
using Printf
# CloudMicrophysics is a transitive dependency of ClimaAtmos, not a direct
# dependency of the run project, so reach its P3 scheme through the host.
const InputOutput = CC.InputOutput
const CMP3 = CA.CMP3

const ICE_MOMENT_BASES = ("ρq_ice", "ρn_ice", "ρq_rim", "ρb_rim")

# log of the gamma ratio Γ(μ+7)/Γ(μ+1) = ∏_{k=1}^{6} (μ+k), in log form so the
# sixth moment stays finite in Float32 across the size range.
@inline _logΓ7over1(μ) =
    log(μ + 1) + log(μ + 2) + log(μ + 3) + log(μ + 4) + log(μ + 5) + log(μ + 6)

# Split a prognostic field name into its base and category index: `ρq_ice_1` ->
# ("ρq_ice", 1); the single-category `ρz_adv` -> ("ρz_adv", 0).
function _split_category(k::Symbol)
    s = String(k)
    m = match(r"^(.*)_(\d+)$", s)
    return m === nothing ? (s, 0) : (String(m.captures[1]), parse(Int, m.captures[2]))
end
_suffix(cat::Int) = cat == 0 ? "" : "_$cat"

# Slope-law-consistent volumetric advected reflectivity ρz_adv from the 2M shape.
# Zero where no ice.
function _diagnose_ρz_adv(scheme2m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    FT = typeof(ρq_ice)
    (ρn_ice > 0 && ρq_ice > 0) || return zero(FT)
    state = CMP3.state_from_prognostic(scheme2m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    logλ = CMP3.get_distribution_logλ(state)
    μ = CMP3.get_μ(scheme2m.moments.slope, logλ)
    ρz_ice = exp(log(ρn_ice) + _logΓ7over1(μ) - 6 * logλ)
    return CMP3.advected_reflectivity(ρn_ice, ρz_ice)
end

# Round-trip deviation |μ_3M - μ_slope-law| for one cell: the slope-law μ, the
# advected variable, and the μ the three-moment shape solve recovers through the
# advected-variable round trip. NaN where no ice (excluded from the statistics).
function _mu_roundtrip_dev(scheme2m, scheme3m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    FT = typeof(ρq_ice)
    (ρn_ice > 0 && ρq_ice > 0) || return FT(NaN)
    state2 = CMP3.state_from_prognostic(scheme2m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    logλ = CMP3.get_distribution_logλ(state2)
    μ_star = CMP3.get_μ(scheme2m.moments.slope, logλ)
    ρz_adv = _diagnose_ρz_adv(scheme2m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    ρz_ice = CMP3.reflectivity_from_advected(ρz_adv, ρn_ice, scheme3m.moments.n_presence)
    state3 = CMP3.state_from_prognostic(
        scheme3m, ρq_ice, ρn_ice, ρq_rim, ρb_rim, zero(ρq_ice), ρz_ice,
    )
    μ_rt = CMP3.get_distribution_shape(state3).μ
    return abs(μ_rt - μ_star)
end

# Fill target field `k` in `Yt.c` from the baseline `Yb.c` or the extension rule.
# `scheme2m`/`scheme3m` are the two- and three-moment P3 schemes. Assumes the ice
# moment fields are already filled when a reflectivity field is reached.
function _fill_c_field!(Yt, Yb, k, base_names, scheme2m, scheme3m)
    dst = getproperty(Yt.c, k)
    base, cat = _split_category(k)
    if k in base_names
        parent(dst) .= parent(getproperty(Yb.c, k))
    elseif base in ICE_MOMENT_BASES && cat == 1 && Symbol(base) in base_names
        parent(dst) .= parent(getproperty(Yb.c, Symbol(base)))
    elseif base in ICE_MOMENT_BASES && cat >= 2
        parent(dst) .= 0
    elseif base == "ρq_liq_on_ice"
        parent(dst) .= 0
    elseif base == "ρz_adv"
        if cat >= 2
            parent(dst) .= 0
        else
            sfx = _suffix(cat)
            qi = getproperty(Yt.c, Symbol("ρq_ice", sfx))
            ni = getproperty(Yt.c, Symbol("ρn_ice", sfx))
            qr = getproperty(Yt.c, Symbol("ρq_rim", sfx))
            br = getproperty(Yt.c, Symbol("ρb_rim", sfx))
            @. dst = _diagnose_ρz_adv($(scheme2m), qi, ni, qr, br)
        end
    else
        error("unhandled target field $k")
    end
    return nothing
end

# Build the target simulation, fill it from the baseline checkpoint, initialize
# the new fields, write the extended checkpoint, and verify it loads finite.
# Returns the round-trip μ deviation statistics.
function extend_checkpoint(run::AbstractString, baseline_file::AbstractString, out_file::AbstractString)
    isfile(baseline_file) || error("baseline checkpoint not found: $baseline_file")
    mp_model = p3_run_model(run)

    build_dir = joinpath(@__DIR__, "extend_build_$run")
    sim = build_step1_simulation(;
        mode = "p3", mp_model, ode_config = step1_imex(), dt = "2secs",
        job_id = "extend_$run", output_dir = build_dir, x_elem = 16, x_max = 96_000,
        t_end = "16hours", checkpoint = "1days", check_nan_every = 1,
    )
    p = sim.integrator.p
    Yt = sim.integrator.u
    FT = eltype(Yt)
    context = ClimaComms.context(Yt.c)

    reader = InputOutput.HDF5Reader(baseline_file, context)
    Yb = InputOutput.read_field(reader, "Y")
    t_base = InputOutput.HDF5.read_attribute(reader.file, "time")
    Base.close(reader)

    scheme3m = CA.Parameters.microphysics_2m_params(p.params).ice.scheme
    toml_dict = CA.CP.create_toml_dict(FT; override_file = TOML_OVERRIDE)
    scheme2m = CA.microphys_2m_parameters(toml_dict).ice.scheme

    base_names = propertynames(Yb.c)
    target_names = propertynames(Yt.c)
    # Ice moments first, then the reflectivity fields (which read them).
    for k in target_names
        b, _ = _split_category(k)
        b == "ρz_adv" && continue
        _fill_c_field!(Yt, Yb, k, base_names, scheme2m, scheme3m)
    end
    for k in target_names
        b, _ = _split_category(k)
        b == "ρz_adv" || continue
        _fill_c_field!(Yt, Yb, k, base_names, scheme2m, scheme3m)
    end
    for k in propertynames(Yt.f)
        parent(getproperty(Yt.f, k)) .= parent(getproperty(Yb.f, k))
    end

    # Round-trip deviation on the diagnosed reflectivity (single- or category-1).
    dev_stats = (; n_ice = 0, max = FT(0), mean = FT(0))
    if :ρz_adv in target_names || :ρz_adv_1 in target_names
        sfx = :ρz_adv in target_names ? "" : "_1"
        qi = getproperty(Yt.c, Symbol("ρq_ice", sfx))
        ni = getproperty(Yt.c, Symbol("ρn_ice", sfx))
        qr = getproperty(Yt.c, Symbol("ρq_rim", sfx))
        br = getproperty(Yt.c, Symbol("ρb_rim", sfx))
        dev = similar(qi)
        @. dev = _mu_roundtrip_dev($(scheme2m), $(scheme3m), qi, ni, qr, br)
        vals = filter(isfinite, vec(parent(dev)))
        if !isempty(vals)
            dev_stats = (;
                n_ice = length(vals),
                max = maximum(vals),
                mean = FT(sum(vals) / length(vals)),
            )
        end
    end

    nfin_pre = count(!isfinite, parent(Yt.c)) + count(!isfinite, parent(Yt.f))
    nfin_pre == 0 || error("filled state has $nfin_pre non-finite values before write")

    mkpath(dirname(out_file))
    writer = InputOutput.HDF5Writer(out_file, context)
    InputOutput.HDF5.write_attribute(writer.file, "time", FT(t_base))
    InputOutput.HDF5.write_attribute(writer.file, "atmos_model_hash", hash(p.atmos))
    InputOutput.write!(writer, Yt, "Y")
    Base.close(writer)

    verify = InputOutput.HDF5Reader(out_file, context)
    Yv = InputOutput.read_field(verify, "Y")
    nfin = count(!isfinite, parent(Yv.c)) + count(!isfinite, parent(Yv.f))
    Base.close(verify)

    @printf(
        ">>> EXTEND run=%s t_base=%.1f s fields=%d->%d ice_cells=%d dev_max=%.3e dev_mean=%.3e nonfinite_c=%d out=%s\n",
        run, FT(t_base), length(base_names), length(target_names),
        dev_stats.n_ice, dev_stats.max, dev_stats.mean, nfin, out_file,
    )
    flush(stdout)
    nfin == 0 || error("extended checkpoint loaded with $nfin non-finite values")
    return dev_stats
end

if abspath(PROGRAM_FILE) == @__FILE__
    run = ARGS[1]
    baseline_file = ARGS[2]
    out_file = ARGS[3]
    @info "EXTEND-CHECKPOINT build" run baseline_file out_file
    extend_checkpoint(run, baseline_file, out_file)
    println(">>> EXTEND FINISHED run=$run")
end
