#=
Hyperdiffusion unit tests for ClimaAtmos.jl

TODO: Implement tests for:
- Scalar hyperdiffusion (∇⁴ operator)
- Vorticity hyperdiffusion
- Divergence damping
- Coefficient scaling with resolution
- Stability at high wavenumbers

See src/prognostic_equations/hyperdiffusion.jl for the implementation.
=#

using Test
using ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaCore.MatrixFields: @name

include("../test_helpers.jl")

@testset "Hyperdiffusion" begin
    @testset "One hyperdiffusion treatment per water tracer" begin
        # `apply_tracer_hyperdiffusion_tendency!` splits the grid-scale
        # tracers into three disjoint sets: `ρq_tot`, which is hyperdiffused
        # through the `q_tot_eff` flux; the moments of the condensate
        # categories, which take a share of that flux; and the precipitating
        # species, which are not hyperdiffused at all. Everything else falls
        # through to the passive ∇⁴ tendency, and the fallthrough skips
        # exactly `microphysics_tracer_names`. A water tracer that is in
        # neither of the first three sets would therefore be hyperdiffused
        # twice or not at all, silently.
        (; cent_space) = get_cartesian_spaces()
        FT = Float32
        coords = Fields.coordinate_field(cent_space)
        Y = (;
            c = similar(
                coords,
                @NamedTuple{
                    ρ::FT, ρe_tot::FT, ρq_tot::FT,
                    ρq_lcl::FT, ρn_lcl::FT, ρq_rai::FT, ρn_rai::FT,
                    ρq_ice::FT, ρn_ice::FT, ρq_rim::FT, ρb_rim::FT,
                    ρq_gas_A::FT,
                }
            ),
        )

        distributed_names = mapreduce(
            group -> (first(group), last(group)...),
            (a, b) -> (a..., b...),
            CA.condensate_moment_groups(Y);
            init = (),
        )
        not_hyperdiffused_names =
            (@name(ρq_rai), @name(ρq_sno), @name(ρn_rai))

        for name in distributed_names
            @test name in CA.microphysics_tracer_names(Y)
            @test !(name in not_hyperdiffused_names)
        end
        for name in CA.microphysics_tracer_names(Y)
            @test name == @name(ρq_tot) ||
                  name in distributed_names ||
                  name in not_hyperdiffused_names
        end
        # The passive tracer keeps its own ∇⁴ tendency.
        @test !(@name(ρq_gas_A) in CA.microphysics_tracer_names(Y))
    end

    @testset "Placeholder - scalar hyperdiffusion" begin
        @test_skip "Scalar hyperdiffusion tests not yet implemented"
    end

    @testset "Placeholder - vorticity hyperdiffusion" begin
        @test_skip "Vorticity hyperdiffusion tests not yet implemented"
    end

    @testset "Placeholder - divergence damping" begin
        @test_skip "Divergence damping tests not yet implemented"
    end
end
