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

@testset "Microphysics tendency timestepping" begin
    pa(model, implicit) =
        CA.AtmosConfig(
            Dict(
                "microphysics_model" => model,
                "implicit_microphysics" => implicit,
            ),
            job_id = "test_mp_timestepping_$(model)_$(implicit)",
        ).parsed_args

    # ExplicitStepHeld is the default for two-moment (P3) microphysics, whose
    # tendency is a substep-averaged per-step forcing.
    model_2m = CA.get_microphysics_model(pa("2M", false))
    @test CA.get_microphysics_tendency_timestepping(pa("2M", false), model_2m) ==
          CA.ExplicitStepHeld()

    # Every other microphysics model keeps Explicit().
    for model_name in ("dry", "0M", "1M")
        model = CA.get_microphysics_model(pa(model_name, false))
        @test CA.get_microphysics_tendency_timestepping(
            pa(model_name, false),
            model,
        ) == CA.Explicit()
    end

    # implicit_microphysics = true is honored for a model that supports it.
    model_1m = CA.get_microphysics_model(pa("1M", true))
    @test CA.get_microphysics_tendency_timestepping(pa("1M", true), model_1m) ==
          CA.Implicit()

    # implicit_microphysics = true is rejected for two-moment (P3) microphysics.
    @test_throws ErrorException CA.get_microphysics_tendency_timestepping(
        pa("2M", true),
        model_2m,
    )

    # Both explicit modes are applied through the remaining tendency.
    @test CA.applies_microphysics_tendency_explicitly(CA.Explicit())
    @test CA.applies_microphysics_tendency_explicitly(CA.ExplicitStepHeld())
    @test !CA.applies_microphysics_tendency_explicitly(CA.Implicit())
end
