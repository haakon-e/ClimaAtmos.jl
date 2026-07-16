#=
Unit tests for the 2M+P3 feature configuration surface: model-option validation,
parameter threading to CloudMicrophysics, the per-configuration prognostic-field
declaration, and the bulk-tendency field-name generator.
=#

using Test
import ClimaAtmos as CA
# CloudMicrophysics and ClimaParams are indirect dependencies of the run
# environment; reach them through the ClimaAtmos re-export bindings.
const CP = CA.CP
const CMP = CA.CM.Parameters
const BMT = CA.BMT

const NE2M = CA.NonEquilibriumMicrophysics2M

@testset "2M+P3 feature configuration surface" begin
    @testset "model-option validation" begin
        # default is dry, two-moment, single category
        m = NE2M()
        @test CA.p3_moments(m) === :two_moment
        @test CA.p3_liquid(m) === :none
        @test CA.p3_n_categories(m) == 1
        @test !CA.p3_has_features(m)

        @test CA.p3_moments(NE2M(; moments = :three_moment)) === :three_moment
        @test CA.p3_three_moment(NE2M(; moments = :three_moment))
        @test CA.p3_predicts_liquid(
            NE2M(;
                liquid = :predicted, tendency_mode = BMT.rosenbrock_exact(),
            ),
        )

        # invalid selector values throw
        @test_throws ArgumentError NE2M(; moments = :four_moment)
        @test_throws ArgumentError NE2M(; liquid = :diagnostic)
        @test_throws ArgumentError NE2M(; n_categories = 0)
        @test_throws ArgumentError NE2M(; n_categories = 5)

        # multi-category and joint three-moment predicted liquid require the
        # exact Jacobian
        @test_throws ArgumentError NE2M(;
            n_categories = 2, tendency_mode = BMT.rosenbrock_manual(),
        )
        @test_throws ArgumentError NE2M(;
            moments = :three_moment, liquid = :predicted,
            tendency_mode = BMT.rosenbrock_manual(),
        )
        # single-category two-moment predicted liquid runs the manual Jacobian
        @test CA.p3_predicts_liquid(
            NE2M(;
                liquid = :predicted, tendency_mode = BMT.rosenbrock_manual(),
            ),
        )
        # three-moment ice runs the manual Jacobian
        @test CA.p3_moments(
            NE2M(;
                moments = :three_moment, tendency_mode = BMT.rosenbrock_manual(),
            ),
        ) === :three_moment
        # exact Jacobian is accepted for every feature configuration
        @test CA.p3_n_categories(
            NE2M(;
                moments = :three_moment, liquid = :predicted, n_categories = 2,
                tendency_mode = BMT.rosenbrock_exact(),
            ),
        ) == 2
    end

    @testset "parameter threading to CloudMicrophysics" begin
        for FT in (Float32, Float64)
            toml = CP.create_toml_dict(FT)
            opts = CA.microphysics_2m_options(
                NE2M(;
                    moments = :three_moment, liquid = :predicted,
                    tendency_mode = BMT.rosenbrock_exact(),
                ),
            )
            mp = CA.microphys_2m_parameters(toml; opts...)
            @test mp.ice.scheme.moments isa CMP.ThreeMoment
            @test mp.ice.scheme.liquid isa CMP.PredictedLiquidFraction
            @test CMP.n_categories(mp.ice) == 1

            # default configuration keeps the dry two-moment single-category scheme
            mp0 = CA.microphys_2m_parameters(toml; CA.microphysics_2m_options(NE2M())...)
            @test mp0.ice.scheme.moments isa CMP.TwoMoment
            @test mp0.ice.scheme.liquid isa CMP.NoLiquidFraction
            @test CMP.n_categories(mp0.ice) == 1

            mp2 = CA.microphys_2m_parameters(
                toml;
                CA.microphysics_2m_options(
                    NE2M(;
                        n_categories = 2, tendency_mode = BMT.rosenbrock_exact(),
                    ),
                )...,
            )
            @test CMP.n_categories(mp2.ice) == 2
        end
    end

    @testset "tendency field-name generator" begin
        base = (:dq_lcl_dt, :dn_lcl_dt, :dq_rai_dt, :dn_rai_dt)
        act = (:dn_lcl_activation_dt,)
        @test CA.p3_tendency_field_names(NE2M()) ==
              (base..., :dq_ice_dt, :dn_ice_dt, :dq_rim_dt, :db_rim_dt, act...)
        @test CA.p3_tendency_field_names(NE2M(; moments = :three_moment)) == (
            base..., :dq_ice_dt, :dn_ice_dt, :dq_rim_dt, :db_rim_dt, :dz_ice_dt, act...,
        )
        @test CA.p3_tendency_field_names(
            NE2M(;
                liquid = :predicted, tendency_mode = BMT.rosenbrock_exact(),
            ),
        ) == (
            base..., :dq_ice_dt, :dn_ice_dt, :dq_rim_dt, :db_rim_dt,
            :dq_liq_on_ice_dt, act...,
        )
        # joint single category: liquid before reflectivity
        @test CA.p3_tendency_field_names(
            NE2M(;
                moments = :three_moment, liquid = :predicted,
                tendency_mode = BMT.rosenbrock_exact(),
            ),
        ) == (
            base..., :dq_ice_dt, :dn_ice_dt, :dq_rim_dt, :db_rim_dt,
            :dq_liq_on_ice_dt, :dz_ice_dt, act...,
        )
        # two categories: per-category suffixes
        names2 = CA.p3_tendency_field_names(
            NE2M(;
                n_categories = 2, tendency_mode = BMT.rosenbrock_exact(),
            ),
        )
        @test :dq_ice_1_dt in names2 && :dq_ice_2_dt in names2
        @test :db_rim_2_dt in names2
    end

    @testset "per-configuration prognostic fields" begin
        FT = Float64
        ρ = FT(1)
        ps = CA.Setups.physical_state(; T = FT(280), p = FT(1e5))

        function cold_keys(m)
            mv = CA.Setups.moisture_variables(ρ, ps, m)
            pv = CA.Setups.precip_variables(ρ, ps, m)
            return (keys(mv)..., keys(pv)...)
        end

        k_default = cold_keys(NE2M())
        @test :ρq_ice in k_default
        @test :ρn_ice in k_default && :ρq_rim in k_default && :ρb_rim in k_default
        @test !(:ρq_liq_on_ice in k_default)
        @test !(:ρz_adv in k_default)

        k_liq = cold_keys(NE2M(;
            liquid = :predicted, tendency_mode = BMT.rosenbrock_exact(),
        ))
        @test :ρq_liq_on_ice in k_liq
        @test !(:ρz_adv in k_liq)

        k_3m = cold_keys(NE2M(; moments = :three_moment))
        @test :ρz_adv in k_3m
        @test !(:ρq_liq_on_ice in k_3m)

        k_2cat = cold_keys(NE2M(;
            n_categories = 2, tendency_mode = BMT.rosenbrock_exact(),
        ))
        @test :ρq_ice_1 in k_2cat && :ρq_ice_2 in k_2cat
        @test :ρn_ice_2 in k_2cat && :ρb_rim_2 in k_2cat
        @test !(:ρq_ice in k_2cat)  # unsuffixed name dropped for N > 1
    end
end
