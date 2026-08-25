#=
Variable manipulations unit tests for ClimaAtmos.jl

Tests for functions in src/utils/variable_manipulations.jl that handle
density-weighted variables, SGS/EDMFX calculations, and tracer operations.
=#

using Test
import ClimaAtmos as CA
import ClimaCore
import ClimaCore: Fields, Spaces, Geometry
import ClimaCore.MatrixFields: @name
import ClimaParams as CP
using ClimaComms

# Thermodynamics is not a direct dependency of the test environment; reach it
# through ClimaAtmos, which imports it as `TD` at module scope.
const TD = CA.TD

include("test_helpers.jl")

# Mock TurbconvModel for testing regularization parameters
struct MockTurbconvModel{T}
    a_half::T
end

@testset "sgs_weight_function" begin
    # Test smooth weight function properties
    # w(0) should be 0, w(1) should be 1
    @test CA.sgs_weight_function(0.0, 0.5) ≈ 0.0 atol = 1e-10
    @test CA.sgs_weight_function(1.0, 0.5) ≈ 1.0 atol = 1e-10

    # w(a_half) should be 0.5
    @test CA.sgs_weight_function(0.5, 0.5) ≈ 0.5 atol = 1e-6
    @test CA.sgs_weight_function(0.3, 0.3) ≈ 0.5 atol = 1e-6

    # Should be monotonically increasing
    a_values = 0.0:0.1:1.0
    w_values = [CA.sgs_weight_function(a, 0.5) for a in a_values]
    @test all(diff(w_values) .>= 0)

    # Test with different a_half values
    @test 0 < CA.sgs_weight_function(0.2, 0.1) < 1
    @test 0 < CA.sgs_weight_function(0.8, 0.9) < 1
end

@testset "specific (regularized division)" begin
    # 2-argument version (Grid Mean)
    @test CA.specific(10.0, 2.0) ≈ 5.0
    @test CA.specific(0.0, 1.0) ≈ 0.0
    @test isfinite(CA.specific(1e-20, 1e-20))

    # 5-argument version (Regularized SGS)
    # specific(ρaχ, ρa, ρχ_fallback, ρ_fallback, turbconv_model)

    tc_model = MockTurbconvModel(0.5)

    # Case 1: Large area fraction a = ρa/ρ = 0.8/1.0 = 0.8 > a_half (0.5)
    # Weight should be > 0.5, result dominated by SGS value (8/0.8 = 10)
    ρaχ = 8.0
    ρa = 0.8
    ρχ_fallback = 5.0
    ρ_fallback = 1.0
    val = CA.specific(ρaχ, ρa, ρχ_fallback, ρ_fallback, tc_model)
    @test val ≈ ρaχ / ρa rtol = 0.1 # Should be close to SGS value

    # Case 2: Small area fraction a = 0.1 < a_half (0.5)
    # Weight should be < 0.5, result blended with fallback (5/1 = 5)
    ρaχ = 1.0
    ρa = 0.1
    val_small = CA.specific(ρaχ, ρa, ρχ_fallback, ρ_fallback, tc_model)
    # Should be blended between 10 (SGS) and 5 (GridMean)
    # 5.0 comes from specific(ρχ_fallback, ρ_fallback)
    @test CA.specific(ρχ_fallback, ρ_fallback) < val_small < ρaχ / ρa

    # Case 3: Zero area - should return fallback exactly due to check
    @test CA.specific(1.0, 0.0, 5.0, 1.0, tc_model) == 5.0
end

@testset "Name utilities" begin
    # Test is_ρ_weighted_name
    @test CA.is_ρ_weighted_name(@name(ρq_tot))
    @test CA.is_ρ_weighted_name(@name(ρe_tot))
    @test !CA.is_ρ_weighted_name(@name(q_tot))
    @test !CA.is_ρ_weighted_name(@name(T))
    @test CA.is_ρ_weighted_name(@name(ρ)) # Returns true by implementation (starts with ρ)

    # Test specific_tracer_name: ρX -> X
    @test CA.specific_tracer_name(@name(ρq_tot)) == @name(q_tot)
    @test CA.specific_tracer_name(@name(ρe_tot)) == @name(e_tot)

    # Test get_ρχ_name: X -> ρX
    @test CA.get_ρχ_name(@name(q_tot)) == @name(ρq_tot)
    @test CA.get_ρχ_name(@name(h_tot)) == @name(ρh_tot)

    # Test get_χʲ_name_from_ρχ_name: ρX -> sgsʲs.:(1).X
    # Note: Requires MatrixFields internal knowledge
    # ρq_tot -> sgsʲs.:(1).q_tot
    χʲ_name = CA.get_χʲ_name_from_ρχ_name(@name(ρq_tot))
    @test string(χʲ_name) == "@name(sgsʲs.:(1).q_tot)"
end

@testset "Field operations" begin
    # Setup test spaces and fields
    (; cent_space) = get_cartesian_spaces()
    FT = Float32

    # Create mock state Y with tracers
    # Create the field using map over coordinates to ensure correct structure
    coords = Fields.coordinate_field(cent_space)
    Y_c = similar(coords, NamedTuple{(:ρ, :ρq_tot, :ρe_tot), Tuple{FT, FT, FT}})
    Y_c.ρ .= 1.0
    Y_c.ρq_tot .= 2.0
    Y_c.ρe_tot .= 5.0

    Y = (; c = Y_c)

    # Test gs_tracer_names
    # Should find ρq_tot but exclude ρ and ρe_tot (as per implementation)
    names = CA.gs_tracer_names(Y)
    @test @name(ρq_tot) in names
    @test !(@name(ρ) in names)
    @test !(@name(ρe_tot) in names)

    # Test specific_gs_tracer_names
    spec_names = CA.specific_gs_tracer_names(Y)
    @test @name(q_tot) in spec_names

    # Test basic access works (sanity check)
    @test Y.c.ρ isa Fields.Field
    @test parent(Y.c.ρ) isa AbstractArray

    # Test ᶜgs_tracers
    tracers_lazy = CA.ᶜgs_tracers(Y)
    tracers = Base.materialize(tracers_lazy)

    # Check that we extracted the correct field (ρq_tot should have value 2.0)
    @test all(parent(tracers.ρq_tot) .≈ 2.0)

    # Test ᶜspecific_gs_tracers (lazy evaluation)

    spec_tracers_lazy = CA.ᶜspecific_gs_tracers(Y)
    spec_tracers = Base.materialize(spec_tracers_lazy)

    # Check values
    # q_tot = ρq_tot / ρ = 2 / 1 = 2
    @test all(parent(spec_tracers.q_tot) .≈ 2.0)
end

@testset "ᶜenv_value & helpers" begin
    # Make promote_type_mul work with Numbers for testing
    # variable_manipulations.jl only defines it for AxisTensor
    CA.promote_type_mul(::Number, ::Number) = Float64

    # Test draft_sum and ᶜenv_value (decomposition)
    FT = Float64

    # Simple struct for draft state
    struct MockDraft
        ρa::FT
        val::FT
    end

    # Create drafts: 2 drafts with ρa=0.1
    drafts = (MockDraft(0.1, 5.0), MockDraft(0.1, 3.0))
    gs = (; sgsʲs = drafts)

    # draft_sum
    sum_val = CA.draft_sum(d -> d.val, drafts)
    @test sum_val == 8.0 # 5 + 3

    # env_value: GridMean(10) - Sum(8) = 2
    grid_scale_val = 10.0
    env_val = CA.env_value(grid_scale_val, d -> d.val, drafts)
    @test env_val == 2.0

    # Test u₃⁰ (Vertical velocity decomposition)
    # GridMean ρw = 10, ρ = 1
    # Drafts: ρa1=0.1, w1=10 -> mom1 = 1; ρa2=0.1, w2=20 -> mom2 = 2
    # Env momentum = 10 - (1+2) = 7
    # Env area = 1 - (0.1+0.1) = 0.8
    # Env velocity = 7 / 0.8 = 8.75

    ρ = 1.0
    w_mean = 10.0
    ρaʲs = (0.1, 0.1)
    wʲs = (10.0, 20.0)
    tc_model = MockTurbconvModel(0.5)

    u3_env = CA.u₃⁰(ρaʲs, wʲs, ρ, w_mean, tc_model)
    # Verify composition:
    # Env Momentum = Grid(10) - Drafts(3) = 7.0
    # Env Area Density = Grid(1) - Drafts(0.2) = 0.8
    # Fallback = Grid(10) / Grid(1)
    expected_u3 = CA.specific(7.0, 0.8, 10.0, 1.0, tc_model)
    @test u3_env ≈ expected_u3
end

@testset "Mathematical helpers" begin
    # Test mapreduce_with_init
    vals = [1, 2, 3]
    @test CA.mapreduce_with_init(x -> x, +, vals) == 6

    # Test unrolled_dotproduct
    t1 = (1.0, 2.0, 3.0)
    t2 = (2.0, 1.0, 4.0)
    # 2 + 2 + 12 = 16
    @test CA.unrolled_dotproduct(t1, t2) == 16.0

end

@testset "clamped_subdomain_weight" begin
    # Non-negative on every sign combination, with both factors clamped separately.
    @test CA.clamped_subdomain_weight(2.0, 3.0) == 6.0
    @test CA.clamped_subdomain_weight(-2.0, 3.0) == 0.0
    @test CA.clamped_subdomain_weight(2.0, -3.0) == 0.0
    @test CA.clamped_subdomain_weight(-2.0, -3.0) == 0.0
    # Clamping the product instead would admit two nonphysical values as a
    # positive weight, which is what makes clamping the factors separately the
    # stricter of the two forms.
    @test max(0.0, (-2.0) * (-3.0)) == 6.0

    @test CA.clamped_subdomain_weight(2.0f0, 3.0f0) === 6.0f0
    @test CA.clamped_subdomain_weight(-2.0f0, 3.0f0) === 0.0f0
end

# A subdomain-weighted mean of per-subdomain velocities is bounded between the
# smallest and the largest of them only when the numerator and the denominator
# use the same non-negative weight. `set_precipitation_velocities!` builds
# exactly this mean for each sedimenting species; the two functions below are the
# convex and the signed-numerator weighting, so the testset carries its own
# negative control rather than asserting a bound without showing what violates it.
function convex_average(ρas, χs, vs)
    num = zero(eltype(vs))
    den = zero(eltype(vs))
    for k in eachindex(vs)
        w = CA.clamped_subdomain_weight(ρas[k], χs[k])
        num += w * vs[k]
        den += w
    end
    return den > 0 ? num / den : zero(eltype(vs))
end

function signed_numerator_average(ρas, χs, vs)
    num = zero(eltype(vs))
    den = zero(eltype(vs))
    for k in eachindex(vs)
        w = ρas[k] * χs[k]
        num += w * vs[k]
        den += max(zero(w), w)
    end
    return den > 0 ? num / den : zero(eltype(vs))
end

@testset "subdomain-weighted velocity is bounded by the subdomain velocities" begin
    # Every subdomain present and physical: the two forms agree, and both are bounded.
    ρas, χs, vs = (0.6, 0.4), (1e-3, 2e-3), (0.5, 1.5)
    @test convex_average(ρas, χs, vs) ≈ signed_numerator_average(ρas, χs, vs)
    @test minimum(vs) <= convex_average(ρas, χs, vs) <= maximum(vs)

    # A negative `ρa` against a positive `χ`: the velocity is finite and positive
    # while the weight is negative, so nothing cancels. The signed numerator
    # leaves the subdomain range entirely and inverts the sign; the convex form
    # stays inside it.
    ρas, χs, vs = (-1e-3, 1e-8), (1.0, 1.0), (0.005, 0.005)
    @test minimum(vs) <= convex_average(ρas, χs, vs) <= maximum(vs)
    @test signed_numerator_average(ρas, χs, vs) < -100
    @test signed_numerator_average(ρas, χs, vs) < minimum(vs)

    # Equal and opposite weights: the signed numerator cancels to exactly zero
    # and reports no sedimentation at all for a cell whose condensate is falling,
    # which a positive-denominator guard cannot see.
    ρas, χs, vs = (-1.0, 1.0), (1.0, 1.0), (0.005, 0.005)
    @test signed_numerator_average(ρas, χs, vs) == 0.0
    @test convex_average(ρas, χs, vs) == 0.005

    # No subdomain carries a positive weight: both forms return exactly zero,
    # which is correct, because there is no population to sediment.
    ρas, χs, vs = (-1.0, -2.0), (1.0, 3.0), (0.005, 0.007)
    @test convex_average(ρas, χs, vs) == 0.0

    # A subnormal denominator at Float32, which the `denominator > 0` guard
    # admits. Here the convex form is safe but not accurate, and the distinction
    # is worth asserting: the shared weight is subnormal, so the numerator
    # `w * v` underflows to zero and the average returns exactly zero for a cell
    # whose condensate is falling. The convex weighting bounds the result and
    # does not close this defect; the guard's threshold would, and
    # `gs_terminal_velocity`'s one-moment counterpart uses `ϵ_numerics` where
    # this uses `> 0`. That threshold change is deliberately not made here, and
    # this assertion is what will fail, informatively, when it is.
    ρas = (-1.0f0, 1.0f-30)
    χs = (1.0f0, 1.0f-15)
    vs = (0.005f0, 0.005f0)
    @test 0 < CA.clamped_subdomain_weight(ρas[2], χs[2]) < floatmin(Float32)
    @test convex_average(ρas, χs, vs) == 0
    @test !(minimum(vs) <= signed_numerator_average(ρas, χs, vs) <= maximum(vs))

    # The invariant over arbitrarily signed states, which is the general
    # statement the cases above illustrate: the convex form never leaves the
    # subdomain range, whatever the weights do.
    signed_states = (
        ((0.3, -0.2), (1e-4, 1e-4)),
        ((-0.3, 0.2), (1e-4, -1e-4)),
        ((1e-12, 0.9), (5e-3, 1e-9)),
        ((-1e-9, -1e-9), (-1.0, 2.0)),
        ((0.5, 0.5), (0.0, 1e-3)),
    )
    for (ρas, χs) in signed_states
        vs = (0.25, 2.5)
        w = convex_average(ρas, χs, vs)
        @test w == 0 || minimum(vs) <= w <= maximum(vs)
    end
end

@testset "Subdomain air density floor" begin
    # The floor exists because a sliver subdomain drives its own air density
    # negative while temperature and pressure stay healthy. The first block is
    # the in-file negative control: it evaluates the unfloored density and
    # asserts that the pathology is real. Without it this testset would only
    # prove that a symbol exists, which is not the property the floor is for.
    for FT in (Float32, Float64)
        thermo_params =
            TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(FT))

        p = FT(101325)          # healthy pressure
        T = FT(300)             # healthy temperature
        ρ_grid = FT(1.16)       # a representative grid-mean density

        # Negative control: the unfloored density at an inflated subdomain state.
        # A vanishing area fraction inflates specific total water and condensate
        # above one. Here q_vap = q_tot - q_liq - q_ice = 0, so Rₘ = R_d (1 - q_tot) < 0.
        q_tot_bad, q_liq_bad, q_ice_bad = FT(2), FT(2), FT(0)
        ρ_unfloored =
            TD.air_density(thermo_params, T, p, q_tot_bad, q_liq_bad, q_ice_bad)
        @test ρ_unfloored < 0          # the hazard is real, not hypothetical
        @test isfinite(ρ_unfloored)    # and silent: finite and in range
        # This one control covers both subdomain sites: the updraft and the
        # environment call the same helper on the same expression. What proves
        # that they both route through it is the wiring testset below.

        # The floor turns that state into a usable density.
        ρ_floored = CA.floored_subdomain_air_density(
            thermo_params, T, p, q_tot_bad, q_liq_bad, q_ice_bad, ρ_grid,
        )
        @test ρ_floored == ρ_grid / 2
        @test ρ_floored > 0

        # And it is inert on physical subdomain states. A subdomain differs from
        # the grid mean only through its temperature and composition; across a
        # generous range of both the floor must never bind, or it would be
        # silently rewriting ordinary states rather than catching degenerate ones.
        for T_sub in FT.((250, 275, 300, 320)),
            q_tot in FT.((0, 0.005, 0.02, 0.04))

            q_liq = q_tot / 2
            ρ_bare = TD.air_density(thermo_params, T_sub, p, q_tot, q_liq, FT(0))
            ρ_kept = CA.floored_subdomain_air_density(
                thermo_params, T_sub, p, q_tot, q_liq, FT(0), ρ_grid,
            )
            @test ρ_bare > ρ_grid / 2   # the physical state is far above the floor
            @test ρ_kept == ρ_bare      # so the helper returns it unchanged
        end

        # Where the floor starts to bind, measured rather than asserted. The
        # docstring claims it is only reachable at roughly twice the grid-mean
        # temperature; pin both sides, so the claim is a property of the code
        # rather than of the prose.
        ρ_hot = CA.floored_subdomain_air_density(
            thermo_params, FT(500), p, FT(0), FT(0), FT(0), ρ_grid,
        )
        @test ρ_hot > ρ_grid / 2      # 500 K: still the physical density
        ρ_absurd = CA.floored_subdomain_air_density(
            thermo_params, FT(700), p, FT(0), FT(0), FT(0), ρ_grid,
        )
        @test ρ_absurd == ρ_grid / 2  # 700 K: the floor has taken over

        # The host floor is the tighter one, so the package floors never engage
        # behind it. Two packages floor a density downstream of here at 1e-4:
        # CloudMicrophysics at its tendency entry, and Chen's velocity
        # coefficients. Both exist because a non-positive density reaches a
        # fractional power. With the host floor in place neither is reachable
        # from this path, since ρ/2 is orders above 1e-4 for any atmospheric ρ.
        @test ρ_grid / 2 > FT(1e-4)
        @test ρ_floored > FT(1e-4)
        @test ρ_absurd > FT(1e-4)
    end
end

@testset "Subdomain density floor: the sites are wired to the helper" begin
    # The testset above proves the helper's property. It says nothing about
    # whether the environment assignment actually calls the helper, and that is
    # a real gap: a refactor could inline the expression at the call site, leave
    # every assertion above green, and silently drop the environment floor.
    #
    # Asserted from lowered code rather than source text. Lowered code carries no
    # comments, which is what makes this a code assertion instead of a grep that
    # a mention in a comment would satisfy.
    #
    # The negative half enforces a deliberate asymmetry. The one-moment sibling
    # computes the same expression and is intentionally not floored, because its
    # sedimentation velocities are constant and never reach the fractional power
    # the floor protects. Asserting the absence means anyone completing the
    # pattern fails here and reads this.
    uses_helper =
        m -> occursin(
            "floored_subdomain_air_density",
            string(Base.uncompressed_ast(m)),
        )
    ms = collect(methods(CA.set_precipitation_velocities!))
    sig = m -> string(m.sig)
    m2 = filter(
        m ->
            occursin("NonEquilibriumMicrophysics2M", sig(m)) &&
                occursin("PrognosticEDMFX", sig(m)),
        ms,
    )
    m1 = filter(
        m ->
            occursin("NonEquilibriumMicrophysics1M", sig(m)) &&
                occursin("PrognosticEDMFX", sig(m)),
        ms,
    )
    # Exactly one of each, so a changed method set fails loudly here instead of
    # making the two assertions below vacuous by matching nothing.
    @test length(m2) == 1
    @test length(m1) == 1
    @test uses_helper(only(m2))    # the two-moment environment density is floored
    @test !uses_helper(only(m1))   # the one-moment one deliberately is not
end
