"""
    InertiaGravityWaveProfile()

A Skamarock-Klemp (1994) inertia-gravity-wave setup. A smooth potential
temperature perturbation

    θ'(x, z) = Δθ sin(π z / H) / (1 + ((x - x_c) / a)^2)

is added to a constant Brunt-Väisälä-frequency hydrostatic background (the
`background_p_and_T` profile, N = 0.01 s⁻¹) carrying a uniform horizontal wind.
The perturbation is small enough to stay in the linear regime, so it disperses
as gravity waves without steepening. This makes it a smooth, non-saturating
target for temporal order-of-accuracy studies.

Parameters follow the standard channel test: Δθ = 0.1 K, half-width a = 5 km,
center x_c = 100 km, channel height H = 10 km.

## Example

```julia
setup = InertiaGravityWaveProfile()
```
"""
struct InertiaGravityWaveProfile end

function center_initial_condition(::InertiaGravityWaveProfile, local_geometry, params)
    FT = eltype(params)
    cp_d = CAP.cp_d(params)
    R_d = CAP.R_d(params)
    p_0 = CAP.p_ref_theta(params)

    (; x, z) = local_geometry.coordinates
    (p, T) = background_p_and_T(params, z)

    Δθ = FT(0.1)
    a = FT(5000)
    x_c = FT(100000)
    H = FT(10000)

    π_exn = (p / p_0)^(R_d / cp_d)
    θ_p = Δθ * sinpi(z / H) / (1 + ((x - x_c) / a)^2)
    T_p = π_exn * θ_p

    return physical_state(; T = T + T_p, p, u = background_u(FT))
end
