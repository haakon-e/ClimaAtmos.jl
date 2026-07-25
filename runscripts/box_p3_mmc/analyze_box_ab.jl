# Box A/B round-1 analysis (scratch tool). Reads a run's 120 s checkpoints and
# hourly diagnostics to produce the campaign metrics: survival/finiteness, water
# paths / precip / max-w time series, three-moment μ statistics against the 2M
# slope-law value, and the predicted-liquid-fraction distribution. Lightweight:
# checkpoints are read through ClimaCore.InputOutput and the P3 scheme is built
# from the run's TOML, so no full simulation is constructed.
#
# Usage (interactive):
#   julia --project=.buildkite
#   include("analyze_box_ab.jl"); s = analyze_run("<run>", "<output_dir>")

include(joinpath(@__DIR__, "soak_common_p3.jl"))
include(joinpath(@__DIR__, "p3_run_configs.jl"))
using Printf
using Statistics
const InputOutput = CC.InputOutput
const CMP3 = CA.CMP3

# The P3 schemes for a run: the run's own scheme and the two-moment reference
# scheme carrying the slope law (for the μ comparison).
function _run_schemes(run)
    FT = Float32
    toml_dict = CA.CP.create_toml_dict(FT; override_file = TOML_OVERRIDE)
    m = p3_run_model(run)
    opts = (;
        moments = CA.p3_moments(m), liquid = CA.p3_liquid(m),
        n_categories = CA.p3_n_categories(m),
    )
    scheme = CA.microphys_2m_parameters(toml_dict; opts...).ice.scheme
    scheme2m = CA.microphys_2m_parameters(toml_dict).ice.scheme
    return scheme, scheme2m
end

const _CTX = CA.get_comms_context(Dict("device" => "auto"))

# Sorted (time, path) list of checkpoints in an output directory.
function _checkpoints(outdir)
    dir =
        isdir(joinpath(outdir, "output_active")) ? joinpath(outdir, "output_active") :
        outdir
    files = filter(f -> occursin(r"^day\d+\.\d+\.hdf5$", f), readdir(dir))
    paths = [joinpath(dir, f) for f in files]
    times = Float64[]
    for p in paths
        r = InputOutput.HDF5Reader(p, _CTX)
        push!(times, InputOutput.HDF5.read_attribute(r.file, "time"))
        Base.close(r)
    end
    order = sortperm(times)
    return times[order], paths[order]
end

# Domain-mean column water paths [kg/m²] for one checkpoint state. `sum(field)`
# is the ClimaCore volume integral ∫ρq dV; dividing by the horizontal domain
# area gives the domain-mean vertically-integrated path.
const _BOX_HORIZONTAL_AREA = 96_000.0^2
function _state_metrics(Y)
    colmean(field) = sum(field) / _BOX_HORIZONTAL_AREA
    q_ice_field =
        :ρq_ice in propertynames(Y.c) ? Y.c.ρq_ice : (Y.c.ρq_ice_1 .+ Y.c.ρq_ice_2)
    return (;
        iwp = colmean(q_ice_field),
        lwp = colmean(Y.c.ρq_lcl),
        rwp = colmean(Y.c.ρq_rai),
    )
end

# Per-cell three-moment μ and the slope-law μ for the same moments; NaN off ice.
function _mu_fields(run, Y)
    scheme, scheme2m = _run_schemes(run)
    sfx = :ρz_adv in propertynames(Y.c) ? "" : "_1"
    qi = getproperty(Y.c, Symbol("ρq_ice", sfx))
    ni = getproperty(Y.c, Symbol("ρn_ice", sfx))
    qr = getproperty(Y.c, Symbol("ρq_rim", sfx))
    br = getproperty(Y.c, Symbol("ρb_rim", sfx))
    za = getproperty(Y.c, Symbol("ρz_adv", sfx))
    μ_3m = similar(qi)
    μ_sl = similar(qi)
    @. μ_3m = _mu_three_moment($(scheme), qi, ni, qr, br, za)
    @. μ_sl = _mu_slope_law($(scheme2m), qi, ni, qr, br)
    return μ_3m, μ_sl
end

@inline function _mu_three_moment(scheme, ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρz_adv)
    FT = typeof(ρq_ice)
    (ρn_ice > 0 && ρq_ice > 0) || return FT(NaN)
    ρz_ice = CMP3.reflectivity_from_advected(ρz_adv, ρn_ice, scheme.moments.n_presence)
    state = CMP3.state_from_prognostic(
        scheme,
        ρq_ice,
        ρn_ice,
        ρq_rim,
        ρb_rim,
        zero(ρq_ice),
        ρz_ice,
    )
    return CMP3.get_distribution_shape(state).μ
end

@inline function _mu_slope_law(scheme2m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    FT = typeof(ρq_ice)
    (ρn_ice > 0 && ρq_ice > 0) || return FT(NaN)
    state = CMP3.state_from_prognostic(scheme2m, ρq_ice, ρn_ice, ρq_rim, ρb_rim)
    return CMP3.get_μ(scheme2m.moments.slope, CMP3.get_distribution_logλ(state))
end

# Per-cell liquid mass fraction ρq_liq/(ρq_ice + ρq_liq); NaN off ice. The raw
# ratio (the model additionally regularises and clamps to F_melt); at the ~0
# values of the sub-freezing window the two coincide.
function _fliq_field(run, Y)
    sfx = :ρq_liq_on_ice in propertynames(Y.c) ? "" : "_1"
    qi = getproperty(Y.c, Symbol("ρq_ice", sfx))
    ql = getproperty(Y.c, Symbol("ρq_liq_on_ice", sfx))
    F = similar(qi)
    @. F = _fliq(qi, ql)
    return F
end
@inline function _fliq(ρq_ice, ρq_liq)
    FT = typeof(ρq_ice)
    ρq_ice > 0 || return FT(NaN)
    return ρq_liq / (ρq_ice + ρq_liq)
end

function _finite_stats(field)
    v = filter(isfinite, vec(parent(field)))
    isempty(v) && return (; n = 0, mean = NaN, min = NaN, max = NaN, std = NaN)
    return (;
        n = length(v),
        mean = mean(v),
        min = minimum(v),
        max = maximum(v),
        std = std(v),
    )
end

function analyze_run(run, outdir)
    times, paths = _checkpoints(outdir)
    isempty(paths) && error("no checkpoints in $outdir")
    ctx = ClimaComms.SingletonCommsContext()
    ts = NamedTuple[]
    nonfinite_last = 0
    for (t, p) in zip(times, paths)
        r = InputOutput.HDF5Reader(p, ctx)
        Y = InputOutput.read_field(r, "Y")
        Base.close(r)
        push!(ts, (; t, _state_metrics(Y)...))
    end
    # μ / F_liq on the final checkpoint.
    rlast = InputOutput.HDF5Reader(paths[end], ctx)
    Ylast = InputOutput.read_field(rlast, "Y")
    Base.close(rlast)
    nonfinite_last = count(!isfinite, parent(Ylast.c)) + count(!isfinite, parent(Ylast.f))
    μ_stats = fliq_stats = μ_slope_stats = nothing
    if occursin("3m", run) || run in ("F-3m", "F-j", "F-all")
        μ_3m, μ_sl = _mu_fields(run, Ylast)
        μ_stats = _finite_stats(μ_3m)
        μ_slope_stats = _finite_stats(μ_sl)
        dev = similar(μ_3m)
        @. dev = abs(μ_3m - μ_sl)
        μ_dev_stats = _finite_stats(dev)
    else
        μ_dev_stats = nothing
    end
    if run in ("F-lq", "F-j", "F-all")
        fliq_stats = _finite_stats(_fliq_field(run, Ylast))
    end
    @printf(
        ">>> ANALYZE run=%s ckpts=%d t=[%.0f..%.0f]s nonfinite_last=%d\n",
        run, length(paths), times[1], times[end], nonfinite_last,
    )
    return (;
        run, times = getindex.(ts, :t), timeseries = ts,
        nonfinite_last, μ_stats, μ_slope_stats, μ_dev_stats, fliq_stats,
    )
end
