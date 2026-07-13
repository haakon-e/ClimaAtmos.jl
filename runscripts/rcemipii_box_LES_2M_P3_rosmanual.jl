"""
Three-dimensional RCEMIP-II box LES with 2-moment warm rain + P3 ice
microphysics, using the hand-built Rosenbrock averaging mode
(`BMT.rosenbrock_manual()`).

The horizontal closure is `SmagorinskyLilly(axes = :UV_W)` on a 96 km × 96 km
periodic box; diffusion is explicit. Cold start from the RCEMIP-II 300 K profile.
"""

redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))

import ClimaAtmos as CA
import ClimaCore as CC
import ClimaComms
import ClimaTimeSteppers as CTS
# `rosenbrock_manual` lives in CloudMicrophysics.BulkMicrophysicsTendencies,
# reachable through ClimaAtmos as `CA.BMT` (CloudMicrophysics is an indirect
# dependency of the `.buildkite` project, so a direct import is unavailable).
const BMT = CA.BMT
ClimaComms.@import_required_backends
context = CA.get_comms_context(Dict("device" => "auto"))

### -------------------- ###
### Variable model setup ###
### -------------------- ###
job_id = "rcemipii_box_LES_2M_P3"
output_dir = nothing
FT = Float32

dt = "5secs"
t_end = "10days"

### -------------------- ###

override_file = CA.CP.merge_toml_files([
    joinpath(pkgdir(CA), "toml", "rcemipii_box.toml"),
    joinpath(pkgdir(CA), "toml", "rcemipii_scm_2M_P3_extras.toml"),
])
toml_dict = CA.CP.create_toml_dict(FT; override_file)
params = CA.ClimaAtmosParameters(toml_dict)

## RCEMIP-II forcing and initial state
insolation = CA.RCEMIPIIInsolation()
radiation_mode = CA.RRTMGPInterface.AllSkyRadiationWithClearSkyDiagnostics()
initial_condition = CA.Setups.RCEMIPIIProfile_300()

## Prescribed-SST Monin-Obukhov surface (PrescribedSST + DefaultMoninObukhov),
## with the RCEMIP-II box SST distribution.
flux_scheme = CA.SurfaceConditions.DefaultMoninObukhov()(params)
surface_temperature = CA.Setups.surface_temperature_model(initial_condition)
boundary_overrides = CA.SurfaceConditions.SurfaceBoundaryOverrides()
surface_albedo = CA.ConstantAlbedo{FT}(; α = params.idealized_ocean_albedo)

model = CA.AtmosModel(;
    microphysics_model = CA.NonEquilibriumMicrophysics2M(;
        tendency_mode = BMT.rosenbrock_manual(),
    ),
    cloud_model = CA.GridScaleCloud(),
    microphysics_tendency_timestepping = CA.Explicit(),
    tracer_nonnegativity_method = CA.TracerNonnegativityVaporConstraint{false}(),

    radiation_mode,
    insolation,

    smagorinsky_lilly = CA.SmagorinskyLilly(; axes = :UV_W),
    rayleigh_sponge = CA.RayleighSponge{FT}(; zd = 30_000),

    flux_scheme,
    temperature = surface_temperature,
    boundary_overrides,
    surface_albedo,

    numerics = CA.AtmosNumerics(; hyperdiff = nothing),
)

function rcemipii_z_mesh(::Type{FT}) where {FT}
    z_max = 33_000
    z_elem = 74
    boundary_layer =
        FT[0, 37, 112, 194, 288, 395, 520, 667, 843, 1062, 1331, 1664, 2055, 2505]
    n_bl = length(boundary_layer) - 1
    free_atmosphere = range(3000, FT(z_max), length = z_elem - n_bl)
    CT = CC.Geometry.ZPoint{FT}
    faces = CT.([boundary_layer; free_atmosphere])
    z_domain = CC.Domains.IntervalDomain(CT(0), CT(z_max); boundary_names = (:bottom, :top))
    return CC.Meshes.IntervalMesh(z_domain, faces)
end
z_mesh = rcemipii_z_mesh(FT)
grid = CA.BoxGrid(FT;
    context,
    x_elem = 4, x_max = FT(96_000), periodic_x = true,
    y_elem = 4, y_max = FT(96_000), periodic_y = true,
    z_mesh,
    bubble = false,
)

newtons_method =
    CTS.NewtonsMethod(; max_iters = 1, update_j = CTS.UpdateEvery(CTS.NewNewtonIteration))
ode_config = CTS.IMEXAlgorithm(CTS.ARS343(), newtons_method)

## Prescribed aerosols drive 2M droplet activation (Abdul-Razzak-Ghan).
aerosol_names =
    ["SO4", "CB1", "OC1", "DST01", "SSLT01", "SSLT02", "SSLT03", "SSLT04", "SSLT05"]

DIAG_PERIOD = "1hours"
diagnostics = [
    Dict(
        "short_name" => [
            "wa", "ua", "va", "ta", "thetaa", "ha",
            "hus", "hur", "cl", "clw", "cli",
            "pr", "ke", "rhoa", "pfull",
            "Dh_smag", "strainh_smag", "Dv_smag", "strainv_smag",
        ],
        "period" => DIAG_PERIOD,
    ),
    Dict(
        "short_name" => ["husra", "cdnc", "ncra", "ni", "qrim", "frim", "rhorim"],
        "period" => DIAG_PERIOD,
    ),
    # `clivi` is the ice water path for 2M+P3; `iwp` is omitted because its
    # diagnostic reads the 1M-only `ρq_icl` field.
    Dict(
        "short_name" => ["lwp", "rwp", "clivi", "clwvi"],
        "period" => DIAG_PERIOD,
    ),
]

simulation = CA.AtmosSimulation{FT}(; job_id,
    model, params, context, grid,
    setup = initial_condition,
    restart_file = nothing,
    dt, t_end,
    ode_config,
    output_dir,
    aerosol_names,
    diagnostics = CA.DiagnosticsConfig(;
        default = false,
        additional = diagnostics,
        output_at_levels = true,
    ),
    jacobian = CA.ManualSparseJacobian(approximate_solve_iters = 2),
    checkpoint_frequency = "1days",
    log_to_file = true,
)

sol_res = CA.solve_atmos!(simulation)
(; sol) = sol_res

CA.error_if_crashed(sol_res.ret_code)
CA.verify_callbacks(sol.t)

if ClimaComms.iamroot(context)
    try
        include(joinpath(pkgdir(CA), "post_processing", "ci_plots.jl"))
        make_plots(Val(:les_box), simulation.output_dir)
    catch err
        @warn "ci plots failed (non-fatal)" exception = err
    end
end
