# Synthetic-cell round-trip test for the checkpoint-extension reflectivity
# diagnosis (scratch tool). The 16h pre-onset checkpoint holds no ice, so the
# in-situ round-trip statistic in extend_checkpoint_p3.jl is vacuous; this
# script exercises the same diagnosis on a grid of synthetic prognostic ice
# states spanning the physical range and reports the deviation between the
# slope-law μ and the μ the three-moment shape solve recovers from the
# diagnosed ρz_adv.
#
# Usage: julia --project=.buildkite roundtrip_mu_test.jl

include(joinpath(@__DIR__, "extend_checkpoint_p3.jl"))
using Printf

function roundtrip_study()
    FT = Float32
    toml_dict = CA.CP.create_toml_dict(FT; override_file = TOML_OVERRIDE)
    scheme2m = CA.microphys_2m_parameters(toml_dict).ice.scheme
    scheme3m =
        CA.microphys_2m_parameters(toml_dict; moments = :three_moment).ice.scheme

    q_ice_vals = FT[1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 5e-3]
    n_ice_vals = FT[1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]
    f_rim_vals = FT[0, 0.3, 0.6, 0.9]
    ρ_rim_vals = FT[100, 400, 900]

    (; zn_lo, zn_hi) = scheme3m.moments
    devs = Float64[]
    devs_in = Float64[]   # diagnosed Z/N inside the admissible window
    devs_out = Float64[]  # diagnosed Z/N clamped by the window
    mus = Float64[]
    worst = (dev = -Inf, q = FT(0), n = FT(0), fr = FT(0), rr = FT(0), μ = FT(0))
    worst_in = worst
    for q in q_ice_vals, n in n_ice_vals, fr in f_rim_vals, rr in ρ_rim_vals
        q_rim = fr * q
        b_rim = q_rim / rr
        dev = _mu_roundtrip_dev(scheme2m, scheme3m, q, n, q_rim, b_rim)
        isfinite(dev) || continue
        st = CMP3.state_from_prognostic(scheme2m, q, n, q_rim, b_rim)
        μ = CMP3.get_μ(scheme2m.moments.slope, CMP3.get_distribution_logλ(st))
        ρz_adv = _diagnose_ρz_adv(scheme2m, q, n, q_rim, b_rim)
        zdn = CMP3.reflectivity_from_advected(ρz_adv, n, scheme3m.moments.n_presence) / n
        inside = zn_lo <= zdn <= zn_hi
        push!(devs, dev)
        push!(inside ? devs_in : devs_out, dev)
        push!(mus, μ)
        dev > worst.dev && (worst = (; dev, q, n, fr, rr, μ))
        inside && dev > worst_in.dev && (worst_in = (; dev, q, n, fr, rr, μ))
    end
    report(tag, v) =
        isempty(v) ? @printf(">>> ROUNDTRIP %s cells=0\n", tag) :
        @printf(
            ">>> ROUNDTRIP %s cells=%d dev_max=%.3e dev_mean=%.3e dev_median=%.3e\n",
            tag, length(v), maximum(v), sum(v) / length(v), sort(v)[div(end, 2) + 1],
        )
    report("ALL     ", devs)
    report("INWINDOW", devs_in)
    report("CLAMPED ", devs_out)
    @printf(">>> ROUNDTRIP outliers (dev > 0.01): %d of %d\n",
        count(>(0.01), devs), length(devs))
    # Per-cell dump of the outliers: the 2M solve products and the 3M recovery.
    println(">>> OUTLIER q_ice n_ice F_rim ρ_rim | logλ_2m μ_slope | Z/N | μ_rt dev")
    for q in q_ice_vals, n in n_ice_vals, fr in f_rim_vals, rr in ρ_rim_vals
        q_rim = fr * q
        b_rim = q_rim / rr
        dev = _mu_roundtrip_dev(scheme2m, scheme3m, q, n, q_rim, b_rim)
        (isfinite(dev) && dev > 0.01) || continue
        st = CMP3.state_from_prognostic(scheme2m, q, n, q_rim, b_rim)
        logλ = CMP3.get_distribution_logλ(st)
        μs = CMP3.get_μ(scheme2m.moments.slope, logλ)
        ρz_adv = _diagnose_ρz_adv(scheme2m, q, n, q_rim, b_rim)
        ρz_ice = CMP3.reflectivity_from_advected(ρz_adv, n, scheme3m.moments.n_presence)
        st3 = CMP3.state_from_prognostic(scheme3m, q, n, q_rim, b_rim, zero(q), ρz_ice)
        μrt = CMP3.get_distribution_shape(st3).μ
        @printf(">>> OUTLIER %.1e %.1e %.1f %.0f | %.3f %.4f | %.3e | %.4f %.3e\n",
            q, n, fr, rr, logλ, μs, ρz_ice / n, μrt, dev)
    end
    @printf(">>> ROUNDTRIP μ_slope range=[%.3f, %.3f] zn_window=[%.3e, %.3e]\n",
        minimum(mus), maximum(mus), zn_lo, zn_hi)
    @printf(
        ">>> ROUNDTRIP worst overall dev=%.3e at q_ice=%.1e n_ice=%.1e F_rim=%.1f ρ_rim=%.0f μ_slope=%.4f\n",
        worst.dev, worst.q, worst.n, worst.fr, worst.rr, worst.μ,
    )
    @printf(
        ">>> ROUNDTRIP worst in-window dev=%.3e at q_ice=%.1e n_ice=%.1e F_rim=%.1f ρ_rim=%.0f μ_slope=%.4f\n",
        worst_in.dev, worst_in.q, worst_in.n, worst_in.fr, worst_in.rr, worst_in.μ,
    )
    return devs
end

if abspath(PROGRAM_FILE) == @__FILE__
    roundtrip_study()
    println(">>> ROUNDTRIP FINISHED")
end
