# Shared builder for the STEP 1 (safe-dycore) box graduation of 2M+P3 microphysics onto
# the acoustics-agent RCEMIP-II box substrate. Adapted from the acoustics session's
# soak_common.jl (`.../afd5e09d-1e43-4867-ba24-ac8859bde3a0/scratchpad/gpuev/soak_common.jl`),
# with the microphysics model parameterized between `NonEquilibriumMicrophysics1M` (the
# substrate's own 1M twin) and `NonEquilibriumMicrophysics2M` in `rosenbrock_manual` mode
# (always-P3). No acoustic substepping: this is the plain ARS343 dycore ("Actrl") point.
# Runs on `he/fix-edmf-surface-area-rename` alone, dev-linked to CloudMicrophysics
# `he/rosenbrock-manual-tier3` (PR #744) through `.buildkite/Manifest.toml`.

redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))

import ClimaAtmos as CA
import ClimaCore as CC
import ClimaCore.Fields as Fields
import ClimaCore.Spaces as Spaces
import ClimaComms
import ClimaTimeSteppers as CTS
import Random
Random.seed!(1234)
ClimaComms.@import_required_backends
const BMT = CA.BMT

const TOML_OVERRIDE = CA.CP.merge_toml_files([
    joinpath(pkgdir(CA), "toml", "rcemipii_box.toml"),
    joinpath(pkgdir(CA), "toml", "rcemipii_scm_2M_P3_extras.toml"),
])

# RCEMIP-II stretched vertical mesh (boundary-layer faces + uniform free atmosphere).
function rcemipii_z_mesh(::Type{FT}) where {FT}
    z_max = 33_000
    z_elem = 74
    boundary_layer =
        FT[0, 37, 112, 194, 288, 395, 520, 667, 843, 1062, 1331, 1664, 2055, 2505]
    n_bl = length(boundary_layer) - 1
    free_atmosphere = range(3000, FT(z_max), length = z_elem - n_bl)
    CT = CC.Geometry.ZPoint{FT}
    faces = CT.([boundary_layer; free_atmosphere])
    z_domain =
        CC.Domains.IntervalDomain(CT(0), CT(z_max); boundary_names = (:bottom, :top))
    return CC.Meshes.IntervalMesh(z_domain, faces)
end

# Hourly quasi-equilibrium diagnostics, matching the acoustics 1M harness so the P3 box
# drops into the same comparison bed as the 1M record (dycore-instability-p3-side.md,
# 2026-07-11 ~06:20 entry).
function soak_diagnostics()
    return [
        Dict("short_name" => ["ke", "wa", "hus", "clw", "cli"], "period" => "1hours"),
        Dict("short_name" => ["prw", "clwvi", "clivi", "pr"], "period" => "1hours"),
    ]
end

microphysics_model(mode::AbstractString) =
    mode == "p3" ?
    CA.NonEquilibriumMicrophysics2M(; tendency_mode = BMT.rosenbrock_manual()) :
    mode == "1m" ? CA.NonEquilibriumMicrophysics1M() :
    error("unknown microphysics mode $mode (expected \"p3\" or \"1m\")")

function build_step1_simulation(;
    mode,
    ode_config,
    dt,
    job_id,
    output_dir,
    x_elem = 16,
    x_max = 96_000,
    t_end,
    checkpoint = "1days",
    check_nan_every = 1024,
    restart_file = nothing,
    mp_model = nothing,
    FT = Float32,
)
    context = CA.get_comms_context(Dict("device" => "auto"))
    y_max = x_max
    y_elem = x_elem

    toml_dict = CA.CP.create_toml_dict(FT; override_file = TOML_OVERRIDE)
    # The default microphysics model is built from `mode`; feature smokes pass a
    # pre-built `mp_model`. A feature-on 2M+P3 model is threaded to the parameter
    # constructor so the P3 scheme carries the moment/liquid/category selectors;
    # the default and 1M paths build parameters without a model (unchanged).
    mp = isnothing(mp_model) ? microphysics_model(mode) : mp_model
    needs_model =
        mp isa CA.NonEquilibriumMicrophysics2M && CA.p3_has_features(mp)
    params =
        needs_model ?
        CA.ClimaAtmosParameters(toml_dict; microphysics_model = mp) :
        CA.ClimaAtmosParameters(toml_dict)

    setup = CA.Setups.RCEMIPIIProfile_300()
    insolation = CA.RCEMIPIIInsolation()
    temperature = CA.Setups.surface_temperature_model(setup)

    model = CA.AtmosModel(;
        microphysics_model = mp,
        cloud_model = CA.GridScaleCloud(),
        microphysics_tendency_timestepping = CA.Explicit(),
        tracer_nonnegativity_method = CA.TracerNonnegativityVaporConstraint{false}(),
        radiation_mode = CA.RRTMGPInterface.AllSkyRadiationWithClearSkyDiagnostics(),
        insolation,
        smagorinsky_lilly = CA.SmagorinskyLilly(; axes = :UV_W),
        rayleigh_sponge = CA.RayleighSponge{FT}(; zd = 30_000),
        temperature,
        flux_scheme = CA.SurfaceConditions.DefaultMoninObukhov()(params),
        surface_albedo = CA.ConstantAlbedo{FT}(; α = params.idealized_ocean_albedo),
        numerics = CA.AtmosNumerics(; hyperdiff = nothing),
    )

    z_mesh = rcemipii_z_mesh(FT)
    grid = CA.BoxGrid(FT; context, x_elem, x_max, y_elem, y_max, z_mesh)

    aerosol_names =
        ["SO4", "CB1", "OC1", "DST01", "SSLT01", "SSLT02", "SSLT03", "SSLT04", "SSLT05"]

    return CA.AtmosSimulation{FT}(;
        job_id,
        model,
        params,
        context,
        grid,
        setup,
        dt,
        t_end,
        ode_config,
        restart_file,
        output_dir,
        output_dir_style = "RemovePreexisting",
        aerosol_names,
        callback_kwargs = (; dt_rad = "1hours", check_nan_every),
        diagnostics = CA.DiagnosticsConfig(;
            default = false,
            additional = soak_diagnostics(),
        ),
        jacobian = CA.ManualSparseJacobian(; approximate_solve_iters = 2),
        checkpoint_frequency = checkpoint,
        log_to_file = true,
    )
end

# Plain ARS343 inner IMEX, one Newton iteration: the substrate's "Actrl" safe-dycore point.
function step1_imex()
    nm = CTS.NewtonsMethod(;
        max_iters = 1,
        update_j = CTS.UpdateEvery(CTS.NewNewtonIteration),
    )
    return CTS.IMEXAlgorithm(CTS.ARS343(), nm)
end

# Central Gaussian ρe_tot bubble to initiate convection (the substrate's GPU-validated seed).
function seed_convection!(Y; x_max, L = 2000)
    FT = eltype(parent(Y.c.ρe_tot))
    coords = Fields.coordinate_field(axes(Y.c))
    amp = FT(0.01) * maximum(abs, parent(Y.c.ρe_tot))
    xc = yc = FT(x_max / 2)
    LL = FT(L)
    @. Y.c.ρe_tot += amp * exp(-(((coords.x - xc)^2 + (coords.y - yc)^2) / LL^2))
    return Y
end
