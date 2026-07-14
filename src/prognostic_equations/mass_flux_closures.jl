#####
##### Mass flux closures for EDMFX
#####

import StaticArrays as SA
import Thermodynamics.Parameters as TDP
import ClimaCore.Geometry as Geometry
import ClimaCore.Fields as Fields

"""
    buoyancy(ρ_ref, ρ, gradᵥ_Φ)

    Compute the buoyancy acceleration vector.

    Arguments:
    - `ρ_ref`: Reference density [kg/m^3].
    - `ρ`: Density [kg/m^3].
    - `gradᵥ_Φ`: Covariant3Vector — gradient of geopotential (i.e., gravitational acceleration) [m/s²]

    Returns:
    - Buoyancy acceleration as a Covariant3Vector [m/s²]
"""
function buoyancy(ρ_ref, ρ, gradᵥ_Φ)
    result = (ρ_ref - ρ) / ρ * gradᵥ_Φ
    return result
end

"""
    vertical_buoyancy_acceleration(ρ_ref, ρ, gradᵥ_Φ, local_geometry)
    vertical_buoyancy_acceleration(ρ_diff, gradᵥ_Φ, local_geometry)

    Compute the signed vertical component of the buoyancy acceleration vector in physical units.

    Calculates the buoyancy acceleration vector due to a density anomaly and then
    projects it onto the local vertical direction using the model's covariant geometry.

    Arguments:
    - `ρ_ref`: Reference density [kg/m³]
    - `ρ`: Density [kg/m³]
    - `gradᵥ_Φ`: Covariant3Vector — gradient of geopotential (i.e., gravitational acceleration) [m/s²]
    - `local_geometry`: Local geometry object for projecting onto vertical direction
    - `ρ_diff`: Normalized density difference `(ρ - ρ_ref) / ρ` [-].

    Returns:
    - Scalar acceleration in the vertical direction [m/s²], positive when buoyancy acts upward
"""
function vertical_buoyancy_acceleration(ρ_ref, ρ, gradᵥ_Φ, local_geometry)
    # Compute the full buoyancy acceleration vector (Covariant3Vector)
    buoy_vector = buoyancy(ρ_ref, ρ, gradᵥ_Φ)
    # Project onto vertical axis and return signed scalar value
    return projected_vector_data(C3, buoy_vector, local_geometry)
end
function vertical_buoyancy_acceleration(ρ_diff, gradᵥ_Φ, local_geometry)
    # Compute the full buoyancy acceleration vector (Covariant3Vector)
    buoy_vector = -1 * ρ_diff * gradᵥ_Φ
    # Project onto vertical axis and return signed scalar value
    return projected_vector_data(C3, buoy_vector, local_geometry)
end


"""
    draft_area(ρa, ρ)

    Calculates draft area fraction given ρa and ρ.

    Arguments:
    - `ρa`: The product of air density `ρ` and area fraction `a`
    - `ρ`: The air density

    Returns:
    - The draft area fraction
"""
function draft_area(ρa, ρ)
    return ρa / ρ
end

"""
Return the virtual mass term of the pressure closure for updrafts [m/s2 * m]

Inputs (everything defined on cell faces):

  - params - set with model parameters
  - ᶠbuoyʲ - covariant3 or contravariant3 updraft buoyancy
"""
function ᶠupdraft_nh_pressure_buoyancy(params, ᶠbuoyʲ)
    turbconv_params = CAP.turbconv_params(params)
    # factor multiplier for pressure buoyancy terms (effective buoyancy is (1-α_b))
    α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params)
    return α_b * ᶠbuoyʲ
end

"""
Return the drag term of the pressure closure for updrafts [m/s2 * m].
This is a simplified version where the length scale is fixed at scale height.
This is only used in diagnostic EDMF.

Inputs (everything defined on cell faces):

  - params - set with model parameters
  - ᶠlg - local geometry (needed to compute the norm inside a local function)
  - ᶠu3ʲ, ᶠu3⁰ - covariant3 or contravariant3 velocity for updraft and environment.
    covariant3 velocity is used in prognostic edmf, and contravariant3
    velocity is used in diagnostic edmf.
"""
function ᶠupdraft_nh_pressure_drag(params, ᶠlg, ᶠu3ʲ, ᶠu3⁰)
    turbconv_params = CAP.turbconv_params(params)
    α_d = CAP.pressure_normalmode_drag_coeff(turbconv_params)
    H_up_min = CAP.min_updraft_top(turbconv_params)
    scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)
    # We also used to have advection term here: α_a * w_up * div_w_up
    return α_d * (ᶠu3ʲ - ᶠu3⁰) * CC.Geometry._norm(ᶠu3ʲ - ᶠu3⁰, ᶠlg) /
           max(scale_height, H_up_min)
end

"""
    surface_mass_flux_coefficient(buoyancy_flux, z_i, ustar, a_s_max, c_u)

Effective surface area fraction of the convective mass flux entering the
EDMF updraft,

    a_s = a_s_max · w*³ / (w*³ + c_u · u*³),

where `w*³ = max(z_i · ⟨w'b'⟩_s, 0)` (`w*` is the Deardorff convective
velocity scale), `u*` is the friction velocity, and `c_u` is an
O(1) tuning coefficient setting the relative weight of shear vs.
buoyancy production in the blend (TOML key:
`EDMF_sfc_mass_flux_ustar_coeff`). The factor `w*³/(w*³+c_u·u*³)`
interpolates smoothly between free convection (`a_s → a_s_max`) and
shear-only conditions (`a_s → 0`). `a_s_max` is the asymptotic plume
area fraction in the free-convection limit. Used both to set the
surface mass flux magnitude (via [`surface_mass_flux`](@ref)) and to
specify the percentile range from which the high-tail buoyant scalar
values are sampled at the surface.
"""
@inline function surface_mass_flux_coefficient(
    buoyancy_flux,
    z_i,
    ustar,
    a_s_max,
    c_u,
)
    FT = typeof(ustar)
    w3 = max(z_i * buoyancy_flux, FT(0))
    return a_s_max * w3 / max(eps(FT), w3 + c_u * ustar^3)
end

"""
    surface_mass_flux(buoyancy_flux, ρ, z_i, ustar, a_s_max, c_u)

Surface EDMF updraft mass flux [kg/m²/s] entering the first cell:

    F_surf = a_s · ρ · w*,

with `a_s` given by [`surface_mass_flux_coefficient`](@ref) and
`w* = cbrt(max(z_i · ⟨w'b'⟩_s, 0))`. Returns zero in stable boundary
layers (`⟨w'b'⟩_s ≤ 0`).
"""
@inline function surface_mass_flux(buoyancy_flux, ρ, z_i, ustar, a_s_max, c_u)
    FT = typeof(ρ)
    w_star = cbrt(max(z_i * buoyancy_flux, FT(0)))
    a_s = surface_mass_flux_coefficient(buoyancy_flux, z_i, ustar, a_s_max, c_u)
    return a_s * ρ * w_star
end

edmfx_vertical_diffusion_tendency!(Yₜ, Y, p, t, turbconv_model) = nothing

function edmfx_vertical_diffusion_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    if p.atmos.edmfx_model.vertical_diffusion isa Val{true}
        (; params) = p
        (; ᶜρʲs) = p.precomputed
        FT = eltype(p.params)
        turbconv_params = CAP.turbconv_params(params)
        n = n_mass_flux_subdomains(turbconv_model)
        ᶜdivᵥ_mse = Operators.DivergenceF2C(
            top = Operators.SetValue(C3(0)),
            bottom = Operators.SetValue(C3(0)),
        )
        ᶜdivᵥ_q_tot = Operators.DivergenceF2C(
            top = Operators.SetValue(C3(0)),
            bottom = Operators.SetValue(C3(0)),
        )

        (; ᶜlinear_buoygrad, ᶜstrain_rate_norm) = p.precomputed
        ᶜtke = @. lazy(specific(Y.c.ρtke, Y.c.ρ))
        # scratch to prevent GPU Kernel parameter memory error
        ᶜmixing_length_field = p.scratch.ᶜtemp_scalar
        ᶜmixing_length_field .= ᶜmixing_length(Y, p)
        ᶜK_u = @. lazy(eddy_viscosity(turbconv_params, ᶜtke, ᶜmixing_length_field))
        ᶜprandtl_nvec = @. lazy(
            turbulent_prandtl_number(params, ᶜlinear_buoygrad, ᶜstrain_rate_norm),
        )
        ᶜK_h = @. lazy(eddy_diffusivity(ᶜK_u, ᶜprandtl_nvec))

        for j in 1:n
            ᶜρʲ = ᶜρʲs.:($j)
            ᶜmseʲ = Y.c.sgsʲs.:($j).mse
            ᶜq_totʲ = Y.c.sgsʲs.:($j).q_tot
            # Note: For this and other diffusive tendencies, we should use ρaʲ instead of ρʲ,
            # but it causes stability issues when ρaʲ is small
            @. Yₜ.c.sgsʲs.:($$j).mse -=
                ᶜdivᵥ_mse(-(ᶠinterp(ᶜρʲ) * ᶠinterp(ᶜK_h) * ᶠgradᵥ(ᶜmseʲ))) / ᶜρʲ
            @. Yₜ.c.sgsʲs.:($$j).q_tot -=
                ᶜdivᵥ_q_tot(-(ᶠinterp(ᶜρʲ) * ᶠinterp(ᶜK_h) * ᶠgradᵥ(ᶜq_totʲ))) / ᶜρʲ
        end

        if !isempty(sgs_tracer_names(Y))
            α_vert_diff_microphysics = CAP.α_vert_diff_tracer(params)
            ᶜρʲ = ᶜρʲs.:(1)
            ᶜdivᵥ_q = Operators.DivergenceF2C(
                top = Operators.SetValue(C3(FT(0))),
                bottom = Operators.SetValue(C3(FT(0))),
            )
            # Sedimenting microphysics species are diffused with
            # α_vert_diff_tracer * K_h, passive tracers with the unscaled K_h,
            # matching the grid-mean tracer diffusion and the implicit
            # Jacobian (update_sgs_diffusion_jacobian!).
            for χ_name in sgs_tracer_names(Y)
                α =
                    χ_name in sgs_sedimenting_tracer_candidates ?
                    α_vert_diff_microphysics :
                    one(α_vert_diff_microphysics)
                ᶜχʲ = MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name)
                ᶜχʲₜ = MatrixFields.get_field(Yₜ.c.sgsʲs.:(1), χ_name)
                @. ᶜχʲₜ -=
                    ᶜdivᵥ_q(
                        -(ᶠinterp(ᶜρʲ) * ᶠinterp(ᶜK_h) * α * ᶠgradᵥ(ᶜχʲ)),
                    ) / ᶜρʲ
            end
        end
    end
end

# Private helper: clips grid-mean condensate tracers, number concentrations, and
# rime moments to non-negative values, then rescales the condensate mass so it
# cannot exceed the available total moisture. For 2M+P3, the rime mass and rime
# volume are sub-partitions of the ice mass and are rescaled with it, preserving
# the rime mass fraction and rime density.
function enforce_grid_mean_microphysics_constraints!(Y, p, t)
    FT = eltype(p.params)
    m = p.atmos.microphysics_model
    ρq_cond = p.scratch.ᶜtemp_scalar
    ratio = p.scratch.ᶜtemp_scalar_2
    @. Y.c.ρq_lcl = max(FT(0), Y.c.ρq_lcl)
    @. Y.c.ρq_rai = max(FT(0), Y.c.ρq_rai)
    if m isa NonEquilibriumMicrophysics2M
        @. Y.c.ρn_lcl = max(FT(0), Y.c.ρn_lcl)
        @. Y.c.ρn_rai = max(FT(0), Y.c.ρn_rai)
        for j in 1:p3_n_categories(m)
            _enforce_p3_category_constraints!(Y, m, j)
        end
        # The condensate sum keeps the fixed summation order of the
        # single-category layouts.
        if p3_n_categories(m) == 1
            if p3_predicts_liquid(m)
                @. ρq_cond = Y.c.ρq_lcl + Y.c.ρq_ice + Y.c.ρq_liq_on_ice + Y.c.ρq_rai
            else
                @. ρq_cond = Y.c.ρq_lcl + Y.c.ρq_ice + Y.c.ρq_rai
            end
        else
            @. ρq_cond = Y.c.ρq_lcl + Y.c.ρq_rai
            for j in 1:p3_n_categories(m)
                ᶜρq_ice = getproperty(Y.c, Symbol(:ρq_ice_, j))
                @. ρq_cond += ᶜρq_ice
                if p3_predicts_liquid(m)
                    ᶜρq_liq = getproperty(Y.c, Symbol(:ρq_liq_on_ice_, j))
                    @. ρq_cond += ᶜρq_liq
                end
            end
        end
    else  # NonEquilibriumMicrophysics1M
        @. Y.c.ρq_icl = max(FT(0), Y.c.ρq_icl)
        @. Y.c.ρq_sno = max(FT(0), Y.c.ρq_sno)
        @. ρq_cond = Y.c.ρq_lcl + Y.c.ρq_icl + Y.c.ρq_rai + Y.c.ρq_sno
    end
    @. ratio = ifelse(
        (ρq_cond > ϵ_numerics(FT)) & (Y.c.ρq_tot > ϵ_numerics(FT)),
        min(FT(1), Y.c.ρq_tot / ρq_cond),
        FT(0),
    )
    @. Y.c.ρq_lcl *= ratio
    @. Y.c.ρq_rai *= ratio
    if m isa NonEquilibriumMicrophysics2M
        for j in 1:p3_n_categories(m)
            _rescale_p3_category_masses!(Y, ratio, m, j)
        end
    else  # NonEquilibriumMicrophysics1M
        @. Y.c.ρq_icl *= ratio
        @. Y.c.ρq_sno *= ratio
    end
    return nothing
end

# Grid-mean floors for one P3 ice category. The single-category layout uses the
# unsuffixed names. Liquid on ice is a cold-moment species floored here, but it
# is a liquid-phase condensate and joins the total-condensate rescale; the
# advected reflectivity is not a mass and stays out of the rescale.
function _enforce_p3_category_constraints!(Y, m::NonEquilibriumMicrophysics2M, j)
    FT = eltype(Y.c.ρ)
    suffix = p3_n_categories(m) == 1 ? "" : "_$j"
    ᶜρq_ice = getproperty(Y.c, Symbol(:ρq_ice, suffix))
    ᶜρn_ice = getproperty(Y.c, Symbol(:ρn_ice, suffix))
    ᶜρq_rim = getproperty(Y.c, Symbol(:ρq_rim, suffix))
    ᶜρb_rim = getproperty(Y.c, Symbol(:ρb_rim, suffix))
    @. ᶜρq_ice = max(FT(0), ᶜρq_ice)
    @. ᶜρn_ice = max(FT(0), ᶜρn_ice)
    @. ᶜρq_rim = max(FT(0), ᶜρq_rim)
    @. ᶜρb_rim = max(FT(0), ᶜρb_rim)
    # Rime is a sub-partition of the ice: bound the rime mass by the ice mass,
    # and zero both rime moments where there is no ice mass or number.
    @. ᶜρq_rim = ifelse(
        (ᶜρq_ice > ϵ_numerics(FT)) & (ᶜρn_ice > ϵ_numerics(FT)),
        min(ᶜρq_rim, ᶜρq_ice),
        FT(0),
    )
    @. ᶜρb_rim = ifelse(
        (ᶜρq_ice > ϵ_numerics(FT)) & (ᶜρn_ice > ϵ_numerics(FT)),
        ᶜρb_rim,
        FT(0),
    )
    if p3_predicts_liquid(m)
        ᶜρq_liq = getproperty(Y.c, Symbol(:ρq_liq_on_ice, suffix))
        @. ᶜρq_liq = max(FT(0), ᶜρq_liq)
    end
    if p3_three_moment(m)
        ᶜρz_adv = getproperty(Y.c, Symbol(:ρz_adv, suffix))
        @. ᶜρz_adv = max(FT(0), ᶜρz_adv)
    end
    return nothing
end

# Apply the total-condensate rescale factor to one P3 ice category's masses.
function _rescale_p3_category_masses!(Y, ratio, m::NonEquilibriumMicrophysics2M, j)
    suffix = p3_n_categories(m) == 1 ? "" : "_$j"
    ᶜρq_ice = getproperty(Y.c, Symbol(:ρq_ice, suffix))
    ᶜρq_rim = getproperty(Y.c, Symbol(:ρq_rim, suffix))
    ᶜρb_rim = getproperty(Y.c, Symbol(:ρb_rim, suffix))
    @. ᶜρq_ice *= ratio
    @. ᶜρq_rim *= ratio
    @. ᶜρb_rim *= ratio
    if p3_predicts_liquid(m)
        ᶜρq_liq = getproperty(Y.c, Symbol(:ρq_liq_on_ice, suffix))
        @. ᶜρq_liq *= ratio
    end
    return nothing
end

"""
    merge_p3_categories!(Y, p, m)

Collapse converged P3 ice categories through the host-callable
`CMP3.merge_categories` sweep: per cell, build each category's state and shape
from the prognostic variables and write back the merged ice mass, number, rime
moments, and (under three-moment ice) the advected reflectivity of the merged
moments. The liquid-on-ice mass is not part of the merge sweep; residual liquid
on an emptied category drains to rain through the liquid-fraction process path.
"""
function merge_p3_categories!(
    Y, p, m::NonEquilibriumMicrophysics2M{TM, MOM, LIQ, 2},
) where {TM, MOM, LIQ}
    (; ᶜp3_merged) = p.precomputed
    cm2p = CAP.microphysics_2m_params(p.params)
    icp = cm2p.ice.inter_category
    scheme = cm2p.ice.scheme
    ρ = Y.c.ρ
    cat = ntuple(2) do j
        ρq_ice = getproperty(Y.c, Symbol(:ρq_ice_, j))
        ρn_ice = getproperty(Y.c, Symbol(:ρn_ice_, j))
        ρq_rim = getproperty(Y.c, Symbol(:ρq_rim_, j))
        ρb_rim = getproperty(Y.c, Symbol(:ρb_rim_, j))
        ρq_liq =
            p3_predicts_liquid(m) ?
            getproperty(Y.c, Symbol(:ρq_liq_on_ice_, j)) : (@. lazy(zero(ρ)))
        ρz_adv =
            p3_three_moment(m) ? getproperty(Y.c, Symbol(:ρz_adv_, j)) :
            (@. lazy(zero(ρ)))
        (ρq_ice, ρn_ice, ρq_rim, ρb_rim, ρq_liq, ρz_adv)
    end
    @. ᶜp3_merged = _p3_merge_cell(
        icp, scheme,
        cat[1][1], cat[1][2], cat[1][3], cat[1][4], cat[1][5], cat[1][6],
        cat[2][1], cat[2][2], cat[2][3], cat[2][4], cat[2][5], cat[2][6],
    )
    for j in 1:2
        vj = Val(j)
        @. $(cat[j][1]) = _p3_merged_val(ᶜp3_merged, $vj, $(Val(:ρq_ice)))
        @. $(cat[j][2]) = _p3_merged_val(ᶜp3_merged, $vj, $(Val(:ρn_ice)))
        @. $(cat[j][3]) = _p3_merged_val(ᶜp3_merged, $vj, $(Val(:ρq_rim)))
        @. $(cat[j][4]) = _p3_merged_val(ᶜp3_merged, $vj, $(Val(:ρb_rim)))
        if p3_three_moment(m)
            @. $(cat[j][6]) = CMP3.advected_reflectivity(
                _p3_merged_val(ᶜp3_merged, $vj, $(Val(:ρn_ice))),
                _p3_merged_val(ᶜp3_merged, $vj, $(Val(:ρz_ice))),
            )
        end
    end
    return nothing
end

@inline _p3_merged_val(t, ::Val{j}, ::Val{f}) where {j, f} = getproperty(t[j], f)

merge_p3_categories!(Y, p, m::NonEquilibriumMicrophysics2M) =
    error("2M+P3 n_categories > 2 category merge is not yet wired")

# Per-cell merge sweep for two categories: build the per-category states and
# shapes and delegate to `CMP3.merge_categories`.
@inline function _p3_merge_cell(
    icp, scheme,
    ρq_ice_1, ρn_ice_1, ρq_rim_1, ρb_rim_1, ρq_liq_1, ρz_adv_1,
    ρq_ice_2, ρn_ice_2, ρq_rim_2, ρb_rim_2, ρq_liq_2, ρz_adv_2,
)
    s1 = _p3_state_from_volumetric(
        scheme, max(0, ρq_ice_1), max(0, ρn_ice_1), max(0, ρq_rim_1),
        max(0, ρb_rim_1), max(0, ρq_liq_1), max(0, ρz_adv_1),
    )
    s2 = _p3_state_from_volumetric(
        scheme, max(0, ρq_ice_2), max(0, ρn_ice_2), max(0, ρq_rim_2),
        max(0, ρb_rim_2), max(0, ρq_liq_2), max(0, ρz_adv_2),
    )
    shapes = (CMP3.get_distribution_shape(s1), CMP3.get_distribution_shape(s2))
    return CMP3.merge_categories((s1, s2), shapes, icp)
end

# Private helper: clips prognostic updraft area fraction and vertical velocity,
# relaxes updraft mse/q_tot toward the grid mean when ρa is negligible, and
# relaxes updraft microphysics tracers (q_lcl, q_icl, q_rai, q_sno, n_lcl, n_rai)
# toward the grid mean while enforcing the subdomain mass conservation bound ρaχʲ < ρχ.
# The microphysics tracer block is a no-op for 0M (has_field returns false).
# No-op when n_prognostic_mass_flux_subdomains == 0 (EDOnlyEDMFX, etc.).
function enforce_edmf_updraft_constraints!(Y, p, t, turbconv_model)
    FT = eltype(p.params)
    n = n_prognostic_mass_flux_subdomains(turbconv_model)
    n == 0 && return nothing
    (; ᶜh_tot, ᶜK, ᶜρʲs) = p.precomputed
    for j in 1:n
        # clip updraft area fraction and vertical velocity to non-negative values
        @. Y.c.sgsʲs.:($$j).ρa = max(0, min(Y.c.sgsʲs.:($$j).ρa, ᶜρʲs.:($$j)))
        @. Y.f.sgsʲs.:($$j).u₃ =
            C3(max(Y.f.sgsʲs.:($$j).u₃.components.data.:1, 0))

        # clip updraft velocity to zero when face-averaged area fraction is negligible
        @. Y.f.sgsʲs.:($$j).u₃ = ifelse(
            ᶠinterp(Y.c.sgsʲs.:($$j).ρa) < ϵ_numerics(FT),
            C3(0),
            Y.f.sgsʲs.:($$j).u₃,
        )

        # relax updraft mse and q_tot toward the grid mean when ρa is negligible
        @. Y.c.sgsʲs.:($$j).mse = ifelse(
            Y.c.sgsʲs.:($$j).ρa < ϵ_numerics(FT),
            ᶜh_tot - ᶜK,
            Y.c.sgsʲs.:($$j).mse,
        )
        @. Y.c.sgsʲs.:($$j).q_tot = ifelse(
            Y.c.sgsʲs.:($$j).ρa < ϵ_numerics(FT),
            specific(Y.c.ρq_tot, Y.c.ρ),
            # ensure mass conservation: ρaχʲ < ρχ
            min(
                max(0, Y.c.sgsʲs.:($$j).q_tot),
                max(0, Y.c.ρq_tot) / Y.c.sgsʲs.:($$j).ρa,
            ),
        )

        # Auto-discovered SGS tracers: relax toward grid mean when ρa is
        # negligible; enforce mass conservation bound ρaχʲ < ρχ.
        for χ_name in sgs_tracer_names(Y)
            ρχ_name = get_ρχ_name(χ_name)
            MatrixFields.has_field(Y.c, ρχ_name) || continue
            ᶜχʲ = MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name)
            ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
            @. ᶜχʲ = ifelse(
                Y.c.sgsʲs.:($$j).ρa < ϵ_numerics(FT),
                specific(ᶜρχ, Y.c.ρ),
                # ensure mass conservation: ρaχʲ < ρχ
                min(max(0, ᶜχʲ), max(0, ᶜρχ) / Y.c.sgsʲs.:($$j).ρa),
            )
        end
    end
    return nothing
end

"""
    enforce_physical_constraints!(Y, p, t, atmos)

Enforce physical consistency of the model state by calling the appropriate
constraint helpers based on the active microphysics and turbulence-convection
models.
"""
function enforce_physical_constraints!(Y, p, t, atmos::AtmosModel)
    # Grid-mean microphysics: non-negativity + condensate ≤ total moisture.
    if atmos.microphysics_model isa
       Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
        enforce_grid_mean_microphysics_constraints!(Y, p, t)
    end

    # Post-sedimentation P3 category-merge sweep (n_categories > 1). This hook
    # runs through `constrain_state!` after each state update, so the state
    # already includes the sedimentation tendencies of the completed stage.
    if atmos.microphysics_model isa NonEquilibriumMicrophysics2M &&
       p3_n_categories(atmos.microphysics_model) > 1
        merge_p3_categories!(Y, p, atmos.microphysics_model)
    end

    # EDMF updraft constraints: only active when the filter flag is enabled.
    # Each helper is a no-op for EDOnlyEDMFX (n_prognostic_mass_flux_subdomains == 0).
    if atmos.turbconv_model isa AbstractEDMF &&
       atmos.edmfx_model.filter isa Val{true}
        enforce_edmf_updraft_constraints!(Y, p, t, atmos.turbconv_model)
    end

    return nothing
end
