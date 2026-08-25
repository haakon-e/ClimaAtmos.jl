using ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA

@testset "Hyperdiffusion config" begin
    @info "CAM_SE (Special case of Hyperdiffusion)"

    # Test that CAM_SE uses the correct hardcoded coefficients
    # These match the values from https://agupubs.onlinelibrary.wiley.com/doi/epdf/10.1029/2017MS001257
    config = CA.AtmosConfig(
        Dict(
            "hyperdiff" => "CAM_SE",
            "vorticity_hyperdiffusion_coefficient" => 0.1857,
            "hyperdiffusion_prandtl_number" => 0.2,
            "divergence_damping_factor" => 5.0,
        ),
        job_id = "test_hyperdiff_cam_se_args",
    )

    parsed_args = config.parsed_args
    FT = eltype(config)
    hyperdiff_model = CA.get_hyperdiffusion_model(parsed_args, FT)

    # Test that CAM_SE returns the correct coefficient values
    cam_se_ν₄_vort = FT(0.150 * 1.238)
    cam_se_prandtl = FT(0.2)
    cam_se_ν₄_dd = FT(5)
    @test hyperdiff_model isa CA.Hyperdiffusion
    @test hyperdiff_model.ν₄_vorticity_coeff == cam_se_ν₄_vort
    @test hyperdiff_model.prandtl_number == cam_se_prandtl
    @test hyperdiff_model.divergence_damping_factor == cam_se_ν₄_dd

    @info "Test CAM_SE coefficient validation"
    # Test that CAM_SE throws an error when user tries to set different coefficients
    config_wrong = CA.AtmosConfig(
        Dict(
            "hyperdiff" => "CAM_SE",
            "vorticity_hyperdiffusion_coefficient" => 0.18571, # deliberately wrong value
            "hyperdiffusion_prandtl_number" => 0.2,
            "divergence_damping_factor" => 5.0,
        ),
        job_id = "test_hyperdiff_cam_se_wrong_args",
    )
    @test_throws AssertionError CA.get_simulation(config_wrong)

    @info "Test unrecognized Hyperdiffusion scheme"
    config_unknown = CA.AtmosConfig(
        Dict("hyperdiff" => "UnknownHyperdiffusion"),
        job_id = "test_unknown_hyperdiff",
    )
    parsed_args_unknown = config_unknown.parsed_args
    FT = eltype(config_unknown)
    @test_throws ErrorException CA.get_hyperdiffusion_model(
        parsed_args_unknown,
        FT,
    )
end

@testset "Ice effective radius config" begin
    default = CA.AtmosConfig(Dict(); job_id = "test_ice_reff_default")
    radiation_mode = CA.get_radiation_mode(default.parsed_args, eltype(default))
    @test CA.get_ice_effective_radius_form(default.parsed_args, radiation_mode) isa
          CA.ConstantIceEffectiveRadius

    psd_args = Dict(
        "ice_effective_radius" => "psd",
        "microphysics_model" => "2M",
        "rad" => "allskywithclear",
    )
    psd = CA.AtmosConfig(psd_args; job_id = "test_ice_reff_psd")
    psd_mode = CA.get_radiation_mode(psd.parsed_args, eltype(psd))
    @test CA.get_ice_effective_radius_form(psd.parsed_args, psd_mode) isa
          CA.PSDIceEffectiveRadius

    # No P3 ice size distribution exists without P3 ice, or where radiation does not
    # read the prognostic ice state.
    for (key, value) in (
        ("microphysics_model", "dry"),
        ("idealized_clouds", true),
        ("ice_effective_radius", "nonsense"),
    )
        bad = CA.AtmosConfig(
            merge(psd_args, Dict(key => value));
            job_id = "test_ice_reff_bad_$(key)",
        )
        @test_throws ErrorException CA.get_ice_effective_radius_form(
            bad.parsed_args,
            CA.get_radiation_mode(bad.parsed_args, eltype(bad)),
        )
    end
end

@testset "Liquid effective radius config" begin
    default = CA.AtmosConfig(Dict(); job_id = "test_liq_reff_default")
    radiation_mode = CA.get_radiation_mode(default.parsed_args, eltype(default))
    @test CA.get_liquid_effective_radius_form(
        default.parsed_args,
        radiation_mode,
    ) isa CA.PrescribedNumberLiquidEffectiveRadius

    prog_args = Dict(
        "liquid_effective_radius" => "prognostic",
        "microphysics_model" => "2M",
        "rad" => "allskywithclear",
    )
    prog = CA.AtmosConfig(prog_args; job_id = "test_liq_reff_prognostic")
    prog_mode = CA.get_radiation_mode(prog.parsed_args, eltype(prog))
    @test CA.get_liquid_effective_radius_form(prog.parsed_args, prog_mode) isa
          CA.PrognosticNumberLiquidEffectiveRadius

    # The two families are parallel, not a hierarchy, so a form cannot be passed to the
    # wrong fill.
    @test !(
        CA.PrognosticNumberLiquidEffectiveRadius <: CA.AbstractIceEffectiveRadius
    )
    @test !(CA.PSDIceEffectiveRadius <: CA.AbstractLiquidEffectiveRadius)

    for (key, value) in (
        ("microphysics_model", "dry"),
        ("idealized_clouds", true),
        ("liquid_effective_radius", "nonsense"),
    )
        bad = CA.AtmosConfig(
            merge(prog_args, Dict(key => value));
            job_id = "test_liq_reff_bad_$(key)",
        )
        @test_throws ErrorException CA.get_liquid_effective_radius_form(
            bad.parsed_args,
            CA.get_radiation_mode(bad.parsed_args, eltype(bad)),
        )
    end
end
