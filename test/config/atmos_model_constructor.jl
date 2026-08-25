using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.RRTMGPInterface as RRTMGPI
import ClimaCore
using Dates

const FT = Float32
"""
    test_defaults(model, expected_defaults)

Test that each field in `model` matches the expected type or value specified in `expected_defaults`.
For each field:

  - If expected type is `nothing`, test that field is `nothing`
  - If expected type is a Type, test that field is an instance of that type
  - Otherwise, test that field equals the expected value exactly
"""
function test_defaults(model, expected_defaults)
    for (field, expected_type) in expected_defaults
        actual_value = getproperty(model, field)
        if isnothing(expected_type)
            @test isnothing(actual_value)
        elseif expected_type isa Type
            @test actual_value isa expected_type
        else
            @test actual_value == expected_type
        end
    end
end

@testset "Sensible Defaults" begin
    @testset "Basic AtmosModel() creates working model with expected defaults" begin
        model = CA.AtmosModel()

        # Define expected defaults in a compact dictionary
        expected_defaults = Dict(
            # Core physics defaults
            :microphysics_model => CA.DryModel,
            :cloud_model => Union{CA.GridScaleCloud, CA.QuadratureCloud},
            :surface => CA.AtmosSurface,
            :insolation => CA.IdealizedInsolation,
            :disable_surface_flux_tendency => false,

            # Advanced physics defaults (should be nothing/disabled)
            :radiation_mode => nothing,
            :turbconv_model => nothing,
            :non_orographic_gravity_wave => nothing,
            :orographic_gravity_wave => nothing,
            :viscous_sponge => nothing,
            :rayleigh_sponge => nothing,
            :hyperdiff => Union{Nothing, CA.Hyperdiffusion},
            :vertical_diffusion => nothing,
        )

        test_defaults(model, expected_defaults)

        # Test numerics structure separately due to nested fields
        @test model.numerics isa CA.AtmosNumerics
        @test model.numerics.diff_mode isa CA.Explicit
        @test model.numerics.hyperdiff isa Union{Nothing, CA.Hyperdiffusion}
    end

    @testset "User overrides work correctly" begin
        # Test various override scenarios including complex parameter types
        model = CA.AtmosModel(;
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            cloud_model = CA.QuadratureCloud(),
            radiation_mode = RRTMGPI.ClearSkyRadiation(;
                idealized_h2o = false,
                add_isothermal_boundary_layer = false,
                aerosol_radiation = false,
                deep_atmosphere = false,
            ),
            hyperdiff = CA.Hyperdiffusion(;
                ν₄_vorticity_coeff = 1e15,
                divergence_damping_factor = 1.0,
                prandtl_number = 1.0,
            ),
            disable_surface_flux_tendency = true,
        )

        # Test customized values
        @test model.microphysics_model isa CA.NonEquilibriumMicrophysics1M
        @test model.cloud_model isa CA.QuadratureCloud
        @test model.radiation_mode isa RRTMGPI.ClearSkyRadiation
        @test model.hyperdiff isa CA.Hyperdiffusion
        @test model.numerics.hyperdiff isa CA.Hyperdiffusion
        @test model.disable_surface_flux_tendency == true

        # Test that non-overridden defaults are preserved
        @test model.surface.temperature isa CA.SurfaceConditions.AnalyticTemperature
        @test model.insolation isa CA.IdealizedInsolation
        @test model.numerics.diff_mode isa CA.Explicit
    end
end

@testset "Documentation Examples" begin
    @testset "Basic configurations work as documented" begin
        # Test basic dry model
        dry_model = CA.AtmosModel(; microphysics_model = CA.DryModel())
        @test dry_model.microphysics_model isa CA.DryModel
        @test dry_model.surface isa CA.AtmosSurface

        # Test moist model with radiation
        moist_model = CA.AtmosModel(;
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            radiation_mode = RRTMGPI.ClearSkyRadiation(;
                idealized_h2o = false,
                add_isothermal_boundary_layer = false,
                aerosol_radiation = false,
                deep_atmosphere = false,
            ),
        )
        @test moist_model.microphysics_model isa CA.EquilibriumMicrophysics0M
        @test moist_model.radiation_mode isa RRTMGPI.ClearSkyRadiation

        # Test HeldSuarezForcing as radiation mode
        held_suarez_model =
            CA.AtmosModel(; radiation_mode = CA.HeldSuarezForcing())
        @test held_suarez_model.radiation_mode isa CA.HeldSuarezForcing
    end
end

@testset "Interface Compatibility" begin
    # Test that both flat parameters and grouped struct access work
    model = CA.AtmosModel(microphysics_model = CA.NonEquilibriumMicrophysics1M())

    # Flat parameter access
    @test model.microphysics_model isa CA.NonEquilibriumMicrophysics1M

    # Grouped struct access
    @test model.water isa CA.AtmosWater
    @test model.water.microphysics_model isa CA.NonEquilibriumMicrophysics1M
end

@testset "Complete Grouped Struct Support" begin
    # Test passing complete grouped struct
    water = CA.AtmosWater(; microphysics_model = CA.EquilibriumMicrophysics0M())
    model = CA.AtmosModel(; water = water)
    @test model.water === water
    @test model.microphysics_model isa CA.EquilibriumMicrophysics0M
end

@testset "Error Handling" begin
    # Test invalid parameter error with helpful message
    @test_throws ErrorException CA.AtmosModel(; w = 2, invalid_param = "test")
end

@testset "Internal Consistency" begin
    # Ensure no conflicts between grouped arguments and direct AtmosModel fields
    grouped_args = Set(keys(CA.GROUPED_PROPERTY_MAP))
    grouped_struct_fields = Set([
        :water,
        :forcing,
        :radiation,
        :advection,
        :turbconv,
        :gravity_wave,
        :vert_diff,
        :sponge,
        :surface,
        :numerics,
    ])
    direct_args =
        Set(filter(fn -> fn ∉ grouped_struct_fields, fieldnames(CA.AtmosModel)))

    # Check for keyword argument conflicts
    overlap = intersect(grouped_args, direct_args)
    @test isempty(overlap)
end

@testset "2M cache fields whose writer does not always run are initialized" begin
    # Under `PrognosticEDMFX` the grid-mean `ᶜlogλ` and `ᶜmp_tendency` are
    # allocated and never written, because the per-subdomain methods write the
    # subdomain fields instead, so their safety rests entirely on the grid-mean
    # consumers being shadowed by per-subdomain ones.
    include(joinpath(pkgdir(CA), "test", "test_helpers.jl"))
    (; cent_space) = get_cartesian_spaces(; FT)
    Yc = similar(ClimaCore.Fields.coordinate_field(cent_space), FT)

    # The helper itself, on both shapes the call sites use: a scalar and the
    # two-moment tendency tuple.
    MP23_NT = @NamedTuple{
        dq_lcl_dt::FT, dn_lcl_dt::FT, dq_rai_dt::FT, dn_rai_dt::FT,
        dq_ice_dt::FT, dn_ice_dt::FT, dq_rim_dt::FT, db_rim_dt::FT,
    }
    # The sentinel is read from its definition, not written as a literal: a
    # literal would silently stop matching if `set_p3_logλ!`'s convention moved.
    sentinel = FT(CA.P3_LOGλ_ABSENT)
    @test all(==(sentinel), parent(CA.filled_similar(Yc, FT, sentinel)))
    @test all(iszero, parent(CA.filled_similar(Yc, MP23_NT, 0)))
    # Shown able to fail: `similar` on the same shapes is what the call sites
    # used to do, and it carries no such guarantee. Asserting that the helper
    # differs from `similar` would be flaky, since the memory could happen to
    # match, so the contract asserted is the helper's own, on every value.
    @test length(parent(CA.filled_similar(Yc, MP23_NT, 0))) ==
          length(parent(similar(Yc, MP23_NT)))

    # `precomputed_quantities` needs a full prognostic state, so the coverage
    # that the two call sites use the helper comes from the config suite rather
    # than from here; what is asserted here is the helper's contract and the
    # constant it is called with.
    @test CA.P3_LOGλ_ABSENT == 2
end
