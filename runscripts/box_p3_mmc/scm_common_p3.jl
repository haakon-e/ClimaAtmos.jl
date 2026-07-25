# Single-column (SCM) builder for the RCEMIP-II 2M+P3 diagnostic harness.
#
# Reuses the box dycore/physics/parameters (soak_common_p3.jl) but replaces the
# BoxGrid with a ColumnGrid on the identical RCEMIP-II vertical mesh, a uniform
# SST, and no horizontal SGS closure (Smagorinsky is a horizontal LES filter with
# no single-column analog). The column is CPU-only.
#
# A single column initialized from the RCEMIP-II sounding does not self-generate
# the deep-convective cold, ice-supersaturated cloud top that triggers first-ice
# onset (no convective moisture transport aloft). To test whether the onset crash
# is column-local, the column state is instead seeded from one column of a box
# pre-onset checkpoint via `seed_column_state!`.

include(joinpath(@__DIR__, "soak_common_p3.jl"))

import ClimaCore.Fields as Fields

# Build a single-column RCEMIP-II 2M+P3 simulation matching the box dycore and
# physics: ARS343 IMEX, Newton(1), ManualSparseJacobian, dt, and the box
# parameter set. Grid is a ColumnGrid on `rcemipii_z_mesh`.
function build_scm_simulation(;
    mp_model,
    ode_config,
    dt,
    job_id,
    output_dir,
    t_end,
    checkpoint = "999999secs",
    check_nan_every = 1,
    FT = Float32,
)
    context = CA.get_comms_context(Dict("device" => "CPUSingleThreaded"))

    toml_dict = CA.CP.create_toml_dict(FT; override_file = TOML_OVERRIDE)
    needs_model =
        mp_model isa CA.NonEquilibriumMicrophysics2M && CA.p3_has_features(mp_model)
    params =
        needs_model ?
        CA.ClimaAtmosParameters(toml_dict; microphysics_model = mp_model) :
        CA.ClimaAtmosParameters(toml_dict)

    setup = CA.Setups.RCEMIPIIProfile_300()
    insolation = CA.RCEMIPIIInsolation()
    temperature =
        CA.SurfaceConditions.AnalyticTemperature(Returns(FT(setup.temperature)))

    model = CA.AtmosModel(;
        microphysics_model = mp_model,
        cloud_model = CA.GridScaleCloud(),
        microphysics_tendency_timestepping = CA.Explicit(),
        tracer_nonnegativity_method = CA.TracerNonnegativityVaporConstraint{false}(),
        radiation_mode = CA.RRTMGPInterface.AllSkyRadiationWithClearSkyDiagnostics(),
        insolation,
        smagorinsky_lilly = nothing,
        rayleigh_sponge = CA.RayleighSponge{FT}(; zd = 30_000),
        temperature,
        flux_scheme = CA.SurfaceConditions.DefaultMoninObukhov()(params),
        surface_albedo = CA.ConstantAlbedo{FT}(; α = params.idealized_ocean_albedo),
        numerics = CA.AtmosNumerics(; hyperdiff = nothing),
    )

    z_mesh = rcemipii_z_mesh(FT)
    grid = CA.ColumnGrid(FT; context, z_max = 33_000, z_mesh)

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
        output_dir,
        output_dir_style = "RemovePreexisting",
        aerosol_names,
        callback_kwargs = (; dt_rad = "1hours", check_nan_every),
        diagnostics = CA.DiagnosticsConfig(; default = false),
        jacobian = CA.ManualSparseJacobian(; approximate_solve_iters = 2),
        checkpoint_frequency = checkpoint,
        log_to_file = false,
    )
end

# Copy the vertical profiles of box column `(i, j, h)` into the single-column
# prognostic state `Yc`. The column and box share the vertical mesh, microphysics
# model, and parameters, so their per-column FieldVector layouts are identical.
function seed_column_state!(Yc, Yb, i, j, h)
    for name in propertynames(Yc)
        dst = getproperty(Yc, name)
        src = getproperty(Yb, name)
        col = Fields.column(src, i, j, h)
        pd = parent(dst)
        pc = parent(col)
        @assert length(pd) == length(pc) "column/box layout mismatch for $name: $(size(pd)) vs $(size(pc))"
        copyto!(vec(pd), vec(pc))
    end
    return Yc
end
