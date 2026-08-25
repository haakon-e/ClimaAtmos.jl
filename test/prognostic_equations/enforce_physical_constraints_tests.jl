using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields

include("../test_helpers.jl")

function create_physical_constraints_config(job_id = "physical_constraints_test")
    config_dict = Dict(
        "config" => "column",
        "initial_condition" => "DecayingProfile",
        "turbconv" => "prognostic_edmfx",
        "edmfx_filter" => true,
        "microphysics_model" => "1M",
        "output_default_diagnostics" => false,
    )
    return CA.AtmosConfig(config_dict; job_id)
end

function introduce_constant!(field, value)
    FT = eltype(field)
    parent(field) .= FT(value)
    return nothing
end

function all_geq_zero(field)
    return minimum(parent(field)) >= zero(eltype(field))
end

# 2M + P3 fixture. The scheme is blocked by an `@assert` in
# `precomputed_quantities`, so its grid-mean constraints are exercised directly
# on a synthetic state and the minimal cache they read, rather than through a
# configuration.
function p3_constraint_fixture(FT = Float32)
    (; cent_space) = get_cartesian_spaces(; FT)
    coords = Fields.coordinate_field(cent_space)
    Y = (;
        c = similar(
            coords,
            @NamedTuple{
                ρ::FT, ρe_tot::FT, ρq_tot::FT,
                ρq_lcl::FT, ρn_lcl::FT, ρq_rai::FT, ρn_rai::FT,
                ρq_ice::FT, ρn_ice::FT, ρq_rim::FT, ρb_rim::FT,
            }
        ),
    )
    p = (;
        params = CA.ClimaAtmosParameters(FT),
        atmos = (;
            microphysics_model = CA.NonEquilibriumMicrophysics2MP3(),
        ),
        scratch = (;
            ᶜtemp_scalar = similar(coords, FT),
            ᶜtemp_scalar_2 = similar(coords, FT),
        ),
        precomputed = (; ᶜρq_ice_neg = similar(coords, FT)),
    )
    # A state with ice present, rime at an admissible density, and total water
    # in ample supply, so that every constraint below is inert until the test
    # perturbs one moment.
    ρ_rim_min, ρ_rim_max = CA.CMP3.rime_density_bounds(
        CA.Parameters.microphysics_2mp3_params(p.params).ice.scheme,
    )
    ρ_rim_mid = (ρ_rim_min + ρ_rim_max) / 2
    introduce_constant!(Y.c.ρ, 1)
    introduce_constant!(Y.c.ρe_tot, 0)
    introduce_constant!(Y.c.ρq_tot, 1e-2)
    introduce_constant!(Y.c.ρq_lcl, 1e-6)
    introduce_constant!(Y.c.ρn_lcl, 1e8)
    introduce_constant!(Y.c.ρq_rai, 1e-6)
    introduce_constant!(Y.c.ρn_rai, 1e4)
    introduce_constant!(Y.c.ρq_ice, 1e-6)
    introduce_constant!(Y.c.ρn_ice, 1e4)
    introduce_constant!(Y.c.ρq_rim, 5e-7)
    introduce_constant!(Y.c.ρb_rim, 5e-7 / ρ_rim_mid)
    return (; Y, p, ρ_rim_min, ρ_rim_max)
end

# The bulk rime density of every cell, for the cells that carry rime.
rime_densities(Y) = parent(Y.c.ρq_rim) ./ parent(Y.c.ρb_rim)

@testset "Enforce Physical Constraints" begin

    @testset "Non-equilibrium microphysics condensate non-negativity" begin
        config = create_physical_constraints_config("physical_constraints_nonnegativity")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)

        introduce_constant!(Y.c.ρq_lcl, -1e-7)
        introduce_constant!(Y.c.ρq_icl, 2e-7)
        introduce_constant!(Y.c.ρq_rai, -3e-7)
        introduce_constant!(Y.c.ρq_sno, 4e-7)

        @test minimum(parent(Y.c.ρq_lcl)) < FT(0)
        @test minimum(parent(Y.c.ρq_rai)) < FT(0)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        @test all_geq_zero(Y.c.ρq_lcl)
        @test all_geq_zero(Y.c.ρq_icl)
        @test all_geq_zero(Y.c.ρq_rai)
        @test all_geq_zero(Y.c.ρq_sno)
    end

    @testset "Condensate mass does not exceed total moisture" begin
        config = create_physical_constraints_config("physical_constraints_condensate_bound")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)

        introduce_constant!(Y.c.ρq_tot, 1e-3)

        introduce_constant!(Y.c.ρq_lcl, 8e-4)
        introduce_constant!(Y.c.ρq_icl, 8e-4)
        introduce_constant!(Y.c.ρq_rai, 8e-4)
        introduce_constant!(Y.c.ρq_sno, 8e-4)

        ρq_cond_before =
            Y.c.ρq_lcl .+
            Y.c.ρq_icl .+
            Y.c.ρq_rai .+
            Y.c.ρq_sno

        @test maximum(parent(ρq_cond_before .- Y.c.ρq_tot)) > FT(0)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        ρq_cond_after =
            Y.c.ρq_lcl .+
            Y.c.ρq_icl .+
            Y.c.ρq_rai .+
            Y.c.ρq_sno

        @test maximum(parent(ρq_cond_after .- Y.c.ρq_tot)) <= 10 * eps(FT)
        @test all_geq_zero(Y.c.ρq_lcl)
        @test all_geq_zero(Y.c.ρq_icl)
        @test all_geq_zero(Y.c.ρq_rai)
        @test all_geq_zero(Y.c.ρq_sno)
    end

    @testset "Condensate is removed when total moisture is non-positive" begin
        config = create_physical_constraints_config("physical_constraints_negative_qtot")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)

        introduce_constant!(Y.c.ρq_tot, -1e-6)

        introduce_constant!(Y.c.ρq_lcl, 1e-4)
        introduce_constant!(Y.c.ρq_icl, 1e-4)
        introduce_constant!(Y.c.ρq_rai, 1e-4)
        introduce_constant!(Y.c.ρq_sno, 1e-4)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        @test maximum(abs.(parent(Y.c.ρq_lcl))) <= 10 * eps(FT)
        @test maximum(abs.(parent(Y.c.ρq_icl))) <= 10 * eps(FT)
        @test maximum(abs.(parent(Y.c.ρq_rai))) <= 10 * eps(FT)
        @test maximum(abs.(parent(Y.c.ρq_sno))) <= 10 * eps(FT)
    end

    @testset "EDMF area fraction is clipped to physical bounds" begin
        config = create_physical_constraints_config("physical_constraints_area_bounds")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)
        n = CA.n_mass_flux_subdomains(p.atmos.turbconv_model)

        CA.set_precomputed_quantities!(Y, p, FT(0))

        for j in 1:n
            introduce_constant!(Y.c.sgsʲs.:($j).ρa, -1e-12)

            CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

            @test minimum(parent(Y.c.sgsʲs.:($j).ρa)) >= FT(0)
        end
    end

    @testset "EDMF filter mixes small-area updraft state with environment" begin
        config = create_physical_constraints_config("physical_constraints_edmf_filter")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)
        j = 1

        CA.set_precomputed_quantities!(Y, p, FT(0))
        (; ᶜh_tot, ᶜK) = p.precomputed

        introduce_constant!(Y.c.sgsʲs.:($j).ρa, 0)
        introduce_constant!(Y.c.sgsʲs.:($j).mse, 999)
        introduce_constant!(Y.c.sgsʲs.:($j).q_tot, 999)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        @test maximum(abs.(parent(Y.c.sgsʲs.:($j).mse .- (ᶜh_tot .- ᶜK)))) <=
              100 * eps(FT)

        @test maximum(
            abs.(
                parent(
                    Y.c.sgsʲs.:($j).q_tot .-
                    CA.specific.(Y.c.ρq_tot, Y.c.ρ),
                ),
            ),
        ) <= 100 * eps(FT)
    end

    @testset "EDMF updraft velocity is clipped to non-negative values" begin
        config = create_physical_constraints_config("physical_constraints_velocity")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)
        j = 1

        parent(Y.f.sgsʲs.:($j).u₃.components.data.:1) .= -FT(1)

        @test minimum(parent(Y.f.sgsʲs.:($j).u₃.components.data.:1)) < FT(0)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        @test minimum(parent(Y.f.sgsʲs.:($j).u₃.components.data.:1)) >= FT(0)
    end

    @testset "EDMF updraft velocity is zero when area fraction is negligible" begin
        config =
            create_physical_constraints_config("physical_constraints_velocity_small_area")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)
        j = 1

        introduce_constant!(Y.c.sgsʲs.:($j).ρa, 0)
        parent(Y.f.sgsʲs.:($j).u₃.components.data.:1) .= FT(1)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        @test maximum(abs.(parent(Y.f.sgsʲs.:($j).u₃.components.data.:1))) <=
              10 * eps(FT)
    end

    @testset "EDMF q_tot satisfies subdomain mass bound" begin
        config = create_physical_constraints_config("physical_constraints_subdomain_qtot")
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)
        j = 1

        introduce_constant!(Y.c.sgsʲs.:($j).ρa, 0.1)
        introduce_constant!(Y.c.ρq_tot, 1e-3)
        introduce_constant!(Y.c.sgsʲs.:($j).q_tot, 1)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        bound_violation =
            Y.c.sgsʲs.:($j).ρa .* Y.c.sgsʲs.:($j).q_tot .- Y.c.ρq_tot

        @test maximum(parent(bound_violation)) <= 10 * eps(FT)
        @test minimum(parent(Y.c.sgsʲs.:($j).q_tot)) >= FT(0)
    end

    @testset "P3: the ice mass is floored and the clipped mass is recorded" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        introduce_constant!(Y.c.ρq_ice, -2e-7)

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test all_geq_zero(Y.c.ρq_ice)
        @test all(parent(p.precomputed.ᶜρq_ice_neg) .≈ FT(-2e-7))
    end

    @testset "P3: an ice mass with no number evacuates the whole quartet" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        # Transport can destroy the number while leaving the mass, and the pair
        # is then not a population the scheme can represent. The mass is the
        # only moment with somewhere to go, so it goes: `ρq_tot` is untouched,
        # which puts it in the vapour.
        introduce_constant!(Y.c.ρn_ice, -1e3)
        ρq_tot_before = copy(parent(Y.c.ρq_tot))

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test all(parent(Y.c.ρq_ice) .== FT(0))
        @test all(parent(Y.c.ρn_ice) .== FT(0))
        @test all(parent(Y.c.ρq_rim) .== FT(0))
        @test all(parent(Y.c.ρb_rim) .== FT(0))
        # The water is conserved: the host moves it between reservoirs and does
        # not remove it from the column.
        @test parent(Y.c.ρq_tot) == ρq_tot_before
    end

    @testset "P3: an ice number with no mass evacuates too" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        # The mirror corner, and far the more common of the two on a real
        # record. There is no mass to lose, so nothing is lost.
        introduce_constant!(Y.c.ρq_ice, 0)
        introduce_constant!(Y.c.ρq_rim, 0)
        introduce_constant!(Y.c.ρb_rim, 0)

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test all(parent(Y.c.ρn_ice) .== FT(0))
    end

    @testset "P3: a mean particle mass outside the physical range evacuates" begin
        FT = Float32
        p3 = CA.Parameters.microphysics_2mp3_params(
            p3_constraint_fixture(FT).p.params,
        ).ice.scheme
        x_min = CA.CMP3.ice_mean_particle_mass_min(p3)
        x_max = CA.CMP3.ice_mean_particle_mass_max(FT)
        # Above the regularisation target and below the nucleation mass are
        # each inadmissible, and a state sitting exactly on either bound is
        # not: a freshly nucleated population sits on the lower one, where the
        # test has to be inert.
        for (n_ice, evacuated) in (
            (FT(1e-6) / (2 * x_max), true),
            (FT(1e-6) / x_max, false),
            (FT(1e-6) / (x_min / 2), true),
            (FT(1e-6) / x_min, false),
        )
            (; Y, p) = p3_constraint_fixture(FT)
            introduce_constant!(Y.c.ρn_ice, n_ice)
            CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))
            @test all(parent(Y.c.ρq_ice) .== FT(0)) == evacuated
            @test all(parent(Y.c.ρn_ice) .== FT(0)) == evacuated
        end
    end

    @testset "P3: an admissible quartet is untouched by the gate" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        before = map(copy, (parent(Y.c.ρq_ice), parent(Y.c.ρn_ice),
                            parent(Y.c.ρq_rim), parent(Y.c.ρb_rim)))

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        # Bit for bit, which is the property that keeps the gate from being a
        # trajectory change in the cells that carry the ice.
        @test (parent(Y.c.ρq_ice), parent(Y.c.ρn_ice),
               parent(Y.c.ρq_rim), parent(Y.c.ρb_rim)) == before
    end

    @testset "P3: the gate is idempotent" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        introduce_constant!(Y.c.ρn_ice, -1e3)

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))
        once = map(copy, (parent(Y.c.ρq_ice), parent(Y.c.ρn_ice),
                          parent(Y.c.ρq_rim), parent(Y.c.ρb_rim)))
        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test (parent(Y.c.ρq_ice), parent(Y.c.ρn_ice),
               parent(Y.c.ρq_rim), parent(Y.c.ρb_rim)) == once
    end

    @testset "P3: rime is removed where there is no ice" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        introduce_constant!(Y.c.ρq_ice, 0)
        introduce_constant!(Y.c.ρn_ice, 0)

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test all(parent(Y.c.ρq_rim) .== FT(0))
        # The projection carries the rime volume to zero with the rime mass, so
        # no volume is left without mass to fill it.
        @test all(parent(Y.c.ρb_rim) .== FT(0))
    end

    @testset "P3: an admissible rime pair is left alone" begin
        FT = Float32
        (; Y, p) = p3_constraint_fixture(FT)
        ρq_rim_before = copy(parent(Y.c.ρq_rim))
        ρb_rim_before = copy(parent(Y.c.ρb_rim))

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test parent(Y.c.ρq_rim) == ρq_rim_before
        @test parent(Y.c.ρb_rim) == ρb_rim_before
    end

    @testset "P3: an inadmissible rime pair is projected onto the cone" begin
        FT = Float32
        (; Y, p, ρ_rim_min, ρ_rim_max) = p3_constraint_fixture(FT)
        # A rime mass with no rime volume: an orphan whose implied density is
        # not a number at all. Flooring the two moments independently leaves it
        # untouched; the joint projection does not.
        introduce_constant!(Y.c.ρb_rim, 0)

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        @test all(parent(Y.c.ρb_rim) .> FT(0))
        @test all(ρ_rim_min .<= rime_densities(Y) .<= ρ_rim_max)
        # The projection moves the volume, not the mass.
        @test all(parent(Y.c.ρq_rim) .≈ FT(5e-7))
    end

    @testset "P3: the condensate rescale preserves the rime density" begin
        FT = Float32
        (; Y, p, ρ_rim_min, ρ_rim_max) = p3_constraint_fixture(FT)
        # Total water below the condensate sum, so the common rescale factor is
        # strictly less than one.
        introduce_constant!(Y.c.ρq_tot, 1e-6)
        ρ_rim_before = copy(rime_densities(Y))

        CA.enforce_grid_mean_p3_constraints!(Y, p, FT(0))

        ρq_cond = parent(Y.c.ρq_lcl) .+ parent(Y.c.ρq_ice) .+ parent(Y.c.ρq_rai)
        @test maximum(ρq_cond .- parent(Y.c.ρq_tot)) <= 10 * eps(FT)
        @test maximum(parent(Y.c.ρq_ice)) < FT(1e-6)
        # A common factor on the pair leaves the quotient, and therefore the
        # admissibility established by the projection, exactly unchanged.
        @test rime_densities(Y) ≈ ρ_rim_before
        @test all(ρ_rim_min .<= rime_densities(Y) .<= ρ_rim_max)
    end

    @testset "No EDMF + 0M: enforce_physical_constraints! is a no-op" begin
        # Verifies that when neither 1M/2M microphysics nor EDMF is active,
        # calling enforce_physical_constraints! does not modify Y.
        config_dict = Dict(
            "config" => "column",
            "initial_condition" => "DecayingProfile",
            "microphysics_model" => "0M",
            "output_default_diagnostics" => false,
        )
        config = CA.AtmosConfig(
            config_dict;
            job_id = "physical_constraints_noop",
        )
        (; Y, p) = generate_test_simulation(config)

        FT = eltype(Y)
        ref_Y = deepcopy(Y)

        CA.enforce_physical_constraints!(Y, p, FT(0), p.atmos)

        @test Y == ref_Y
    end
end
