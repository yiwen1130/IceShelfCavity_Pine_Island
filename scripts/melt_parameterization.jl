# =====================================================================================
#  Ice–ocean melt parameterization — max(shear, convective, plume), resolution-independent.
#
#  Follows Wild et al. (v2.2) / Zhao et al. 2024 (GRL): the melt rate is the MAXIMUM of a
#  shear-driven three-equation estimate and a buoyancy-driven (convective) estimate — "which
#  process dominates the turbulent transfer of heat and salt at the boundary layer."
#
#    • SHEAR:      classic 3-equation thermodynamics with γ = Γ·u★ and a friction velocity
#                  u★ from the near-ice velocity. To make this RESOLUTION-INDEPENDENT we do
#                  not use √(Cd)·|U₁| directly (|U₁| is the value at the first cell, which
#                  moves with Δz); instead we use the log-law friction velocity
#                        u★_shear = κ |U₁| / ln(z₁/z₀),
#                  which is the (grid-invariant) wall-stress property of the log layer and
#                  recovers √(Cd)·U at a fixed reference height z_ref (Cd = 0.0022 there).
#    • CONVECTIVE: the buoyancy-driven, velocity-INDEPENDENT Kerr & McConnochie scaling
#                        ṁ_conv = c_B · sgn(ΔT) · |ΔT|^{4/3},
#                  expressed here as an equivalent friction velocity u★_conv ∝ |ΔT|^{1/3} so
#                  the same 3-equation solver produces it. This is what keeps melt realistic
#                  when the plume is slow (e.g. during spin-up) — it does not vanish at U→0.
#
#  The three are combined as u★ = max(u★_shear, u★_conv, u★_plume); momentum drag (the τ BCs in the
#  driver) is SEPARATE and still uses the roughness drag.
#
#  Constants are the Wild et al. / Davis et al. (2023, Thwaites East Ice Shelf) set; they give
#  Pine-Island-ballpark melt (≈ 3–50 m/yr across the cavity, higher on the deep warm steep
#  grounding line). --melt_Cd sets the shear drag (default 0.0022).
#
#  SCOPE / next refinement: the convective term here uses the base (vertical-wall) c_B; making
#  it explicitly basal-slope-dependent (McConnochie & Kerr) is the earmarked improvement.
# =====================================================================================

using Oceananigans.Units

#+++ Physical constants (Wild et al. v2.2 / Davis et al. 2023, Thwaites East)
const cᵖʷ = 3974.0      # seawater specific heat        [J kg⁻¹ K⁻¹]
const Lᶠ  = 3.35e5      # latent heat of fusion         [J kg⁻¹]
const ρʷ  = 1027.25     # reference seawater density     [kg m⁻³]
const ρⁱ  = 916.0       # ice density                    [kg m⁻³]

# Linear liquidus  T_f = λ₁·S + λ₂ + λ₃·z   (z negative downward)
const λ₁  = -5.73e-2    # salinity coefficient           [°C psu⁻¹]
const λ₂  =  8.32e-2    # offset                         [°C]
const λ₃  =  7.61e-4    # depth coefficient              [°C m⁻¹]

# Turbulent transfer coefficients (Stanton numbers), γ = Γ·u★
const Γᵀ  =  0.0235     # thermal
const Γˢ  =  6.7e-4     # haline

const c_B    = 2.85e-7  # convective (Kerr) melt constant [m s⁻¹] ; ṁ_conv = c_B·sgn(ΔT)·|ΔT|^{4/3}
const κᵛᵏ    = 0.4      # von Kármán constant (log-law friction velocity)
const z_ref  = 1.0      # reference height [m] at which the shear drag Cd applies
const u★min  = 1.0e-5   # tiny floor on u★ [m s⁻¹] (numerical safety only)
#---

#+++ Basal-slope factor for the convective branch (McConnochie & Kerr sloping-wall convection:
#    steep faces shed meltwater and convect vigorously; near-horizontal bases pool it, suppressing
#    convection). `sfac` multiplies the convective friction velocity; it is precomputed per x on
#    the CPU by the driver via `slope_factor(sinθ, sinθ_ref)` and looked up in the kernel, so the
#    kernel stays cheap and GPU-safe. Normalised to ≈1 at the reference slope; clamped to avoid
#    extremes. Calibrated so steep (~16°) slopes reach ~70 m/yr for warm PIG thermal driving.
const SLOPE_FMIN = 0.3
const SLOPE_FMAX = 3.0
@inline slope_factor(sinθ, sinθ_ref) = clamp(cbrt(max(sinθ, 1e-4) / sinθ_ref), SLOPE_FMIN, SLOPE_FMAX)
#---

#+++ Core solver
"""
    solve_melt(speed, T, S, z, Cd, z1, sfac, u★_plume = 0, T_pl = T, S_pl = S)

Three-equation melt at one ice-base point with u★ = max(shear, convective, plume). Shear and
convective use the model cell's T, S; when the PLUME branch wins, the melt uses the plume's own
T_pl, S_pl (from integrate_plume!). Returns (ṁ, T_b, S_b, γᵀ, γˢ, Tm, Sm), where Tm, Sm are the
T, S actually used.
"""
@inline function solve_melt(speed, T, S, z, Cd, z1, sfac, u★_plume = zero(speed), T_pl = T, S_pl = S)
    z₀ = z_ref * exp(-κᵛᵏ / sqrt(Cd))
    u★_shear = Cd > 0 ? κᵛᵏ * speed / log(max(z1, 1.001z₀) / z₀) : zero(speed)

    ΔT = T - (λ₁ * S + λ₂ + λ₃ * z)                         # thermal driving of the model cell
    u★_conv = sfac * (ρⁱ * Lᶠ * c_B / (ρʷ * cᵖʷ * Γᵀ)) * cbrt(abs(ΔT))

    u★_res     = max(u★_shear, u★_conv, u★min)              # branches that see the model cell
    plume_wins = u★_plume > u★_res
    u★ = ifelse(plume_wins, u★_plume, u★_res)
    Tm = ifelse(plume_wins, T_pl, T)                         # plume melts with its own water
    Sm = ifelse(plume_wins, S_pl, S)

    γᵀ = Γᵀ * u★
    γˢ = Γˢ * u★
    c₀ = λ₂ + λ₃ * z
    r  = cᵖʷ * γᵀ / Lᶠ
    A  = r * λ₁
    B  = -(γˢ + r * (Tm - c₀))
    C  = γˢ * Sm
    Δ   = sqrt(max(B^2 - 4A * C, zero(B)))
    S_b = clamp((-B - Δ) / (2A), zero(Sm), Sm)
    T_b = λ₁ * S_b + c₀
    ṁ   = ρʷ * cᵖʷ * γᵀ * (Tm - T_b) / (ρⁱ * Lᶠ)
    return ṁ, T_b, S_b, γᵀ, γˢ, Tm, Sm
end
#---


#+++ Buoyant meltwater plume (Jenkins 1991; Lazeroms et al. 2018, Eqs. 2a–2d)
#    Solved along the flow line on the CPU; gives U_plume(x) → u★_plume = √Cd·U_plume.
const E₀_plume = 3.6e-2      # entrainment coefficient (Lazeroms et al. 2018, Table 1)
const g_plume  = 9.80665     # must match the model's gravitational acceleration
const αᵀ_plume = 7.0e-5      # shared with the model EOS (≈ TEOS-10 for our T, S, depth range)
const βˢ_plume = 7.8e-4      # shared with the model EOS
# Heat/salt transfer is constrained by observations only as the product C_d^½·Γᵀ = 0.0011
# (Jenkins et al. 2010; Lazeroms et al. 2018 Table 1). The plume's transfer u★ keeps this
# product fixed; its momentum DRAG (Eq. 2b) uses a separate coefficient, --plume_Cd.
const CdΓᵀ_obs = 1.1e-3
@inline plume_ustar_transfer(U) = (CdΓᵀ_obs / Γᵀ) * U        # = √0.0022 · U with Γᵀ = 0.0235

# Two-equation Stanton number C_d^½Γ_TS (Jenkins 2011, Table 1); used ONLY to build the
# similarity starting state (Hewitt 2020; Bradley et al. 2022). The solver itself stays 3-equation.
const St_start = 5.9e-4

# NOTE: duplicate of the three-equation algebra in solve_melt (lines 87–97) — keep in sync.
# Three-equation interface (Eqs. 5a–5c with c_i = 0, S_i = 0) for a GIVEN u★.
# Same algebra as solve_melt. Returns the meltwater VOLUME flux ṁʷ [m/s]
# (= ρⁱ/ρʷ × ice melt rate), T_b, S_b, γᵀ, γˢ.
@inline function interface_fluxes(u★, T, S, z)
    γᵀ = Γᵀ * u★
    γˢ = Γˢ * u★
    c₀ = λ₂ + λ₃ * z
    r  = cᵖʷ * γᵀ / Lᶠ
    A  = r * λ₁
    B  = -(γˢ + r * (T - c₀))
    C  = γˢ * S
    Δ   = sqrt(max(B^2 - 4A * C, zero(B)))
    S_b = clamp((-B - Δ) / (2A), zero(S), S)
    T_b = λ₁ * S_b + c₀
    return r * (T - T_b), T_b, S_b, γᵀ, γˢ
end

# Right-hand sides of (2a)–(2d) for y = (Q, M, H, Σ) = (DU, DU², DUT, DUS)
function plume_rhs(y, z, sinα, Tₐ, Sₐ, Cd_drag)
    Q, M, H, Σ = y
    U = M / Q;  D = Q / U;  T = H / Q;  S = Σ / Q
    ṁʷ, T_b, S_b, γᵀ, γˢ = interface_fluxes(plume_ustar_transfer(U), T, S, z)      # (5a)–(5c)
    ė  = E₀_plume * U * max(sinα, 0.0)                                   # (3)
    g′ = g_plume * (βˢ_plume * (Sₐ - S) - αᵀ_plume * (Tₐ - T))           # (4)
    return (ė + ṁʷ,                                                      # (2a) mass
            D * g′ * sinα - Cd_drag * U^2,                                    # (2b) momentum
            ė * Tₐ + ṁʷ * T_b - γᵀ * (T - T_b),                          # (2c) heat
            ė * Sₐ + ṁʷ * S_b - γˢ * (S - S_b))                          # (2d) salt
end

# Subglacial discharge at the grounding line (Jenkins 2011; Hewitt 2020, line source):
# fresh water (S = 0) at its own freezing point, speed from the line-plume balance
#     U₀ = [Q₀ g′_sg sinα / (E₀ sinα + Cd)]^(1/3),   D₀ = Q₀ / U₀,
# returned as the flux state y = (DU, DU², DUT, DUS) = (Q₀, Q₀U₀, Q₀T₀, 0).
function discharge_start(Q₀, zpath, dx, Tₐ, Sₐ, Cd_drag)
    dz   = zpath[2] - zpath[1]
    sinα = max(dz / hypot(dx, dz), 1e-3)                 # guard a flat first segment
    T₀   = λ₂ + λ₃ * zpath[1]                            # freezing point of fresh water (S = 0) at the GL
    g′   = g_plume * (βˢ_plume * Sₐ - αᵀ_plume * (Tₐ - T₀))   # buoyancy of discharge vs ambient
    U₀q  = cbrt(Q₀ * g′ * sinα / (E₀_plume * sinα + Cd_drag))
    return (Q₀, Q₀ * U₀q, Q₀ * T₀, zero(Q₀))
end

# Melt-driven similarity solution near a grounding line (no discharge, constant slope, uniform
# ambient; Hewitt 2020 supp. Eq. 21; Bradley et al. 2022 §2b), evaluated a distance X₀ from
# the plume's origin:
#     D = (2/3) E X,   U = u₁ √X,   T − T_f = E/(E+St)·ΔT_a,   g′ constant,
# with E = E₀ sinα and u₁² = 2E g′ sinα / (4E + 3Cd).
# Returns the flux state y = (DU, DU², DUT, DUS), or `nothing` if there is no buoyant
# melt-driven solution here (cold ambient or adverse slope) — the caller then uses the seed.
function similarity_start(X₀, sinα, z, Tₐ, Sₐ, Cd_drag)
    sinα = max(sinα, 1e-3)                                    # guard flat segments
    E    = E₀_plume * sinα
    T_fa = λ₁ * Sₐ + λ₂ + λ₃ * z                              # ambient freezing point
    ΔTa  = Tₐ - T_fa
    ΔTa > 0 || return nothing                                 # no thermal driving → no melt plume
    ΔT₀  = E / (E + St_start) * ΔTa                           # plume thermal driving
    g′ᵢ  = g_plume * (βˢ_plume * Sₐ - αᵀ_plume * (ΔTa + Lᶠ / cᵖʷ))   # effective meltwater buoyancy
    𝓜    = St_start * cᵖʷ / Lᶠ                                # melt coefficient
    g′₀  = 𝓜 * ΔT₀ / E * g′ᵢ                                  # plume buoyancy (constant)
    g′₀ > 0 || return nothing
    u₁   = sqrt(2E * g′₀ * sinα / (4E + 3Cd_drag))
    D₀s  = (2 / 3) * E * X₀
    U₀s  = u₁ * sqrt(X₀)
    T₀s  = T_fa + ΔT₀
    S₀s  = Sₐ - (g′₀ / g_plume + αᵀ_plume * (Tₐ - T₀s)) / βˢ_plume
    Q    = D₀s * U₀s
    return (Q, Q * U₀s, Q * T₀s, Q * S₀s)
end

"""
    integrate_plume!(U, D, zpath, dx, Tₐ, Sₐ, Cd; nsub, D₀, U₀, Umin)

March (2a)–(2d) from the grounding line (index 1) to the front with RK2 (`nsub` sub-steps per
column). `zpath` = plume path depth per column, `Tₐ, Sₐ` = ambient per column. Writes the plume
speed `U` and thickness `D`; returns the number of restarts (plume stalled ⇒ restarted locally).
"""
function integrate_plume!(U, D, zpath, dx, Tₐ, Sₐ, Cd_drag; nsub = 20, hmax = 5.0, D₀ = 0.1, U₀ = 0.01, Umin = 1e-3,
                          Q₀ = 0.0, similarity = false, X₀ = 100.0, Tout = nothing, Sout = nothing)
    Nx = length(zpath)
    function store!(i, y)                     # save U, D (and plume T, S if arrays were given)
    U[i] = y[2] / y[1];  D[i] = y[1]^2 / y[2]
    Tout === nothing || (Tout[i] = y[3] / y[1])
    Sout === nothing || (Sout[i] = y[4] / y[1])
    end
    seed(i) = (D₀ * U₀, D₀ * U₀^2, D₀ * U₀ * Tₐ[i], D₀ * U₀ * Sₐ[i])
    # Start (and restart) state at column i: similarity solution with the local slope and
    # ambient if requested and valid, otherwise the seed.
    function start(i)
        similarity || return seed(i)
        j  = min(i, Nx - 1)
        dz = zpath[j+1] - zpath[j]
        ys = similarity_start(X₀, dz / hypot(dx, dz), zpath[i], Tₐ[i], Sₐ[i], Cd_drag)
        return (ys === nothing || ys[2] / ys[1] < Umin) ? seed(i) : ys
    end
    y = Q₀ > 0 ? discharge_start(Q₀, zpath, dx, Tₐ[1], Sₐ[1], Cd_drag) : start(1)
    store!(1, y)
    nrestart = 0
    for i in 1:Nx-1
        dz   = zpath[i+1] - zpath[i]
        dX   = hypot(dx, dz)                  # along-slope distance
        Dnow   = y[1]^2 / y[2]                                   # current plume thickness
        nsub_i = max(nsub, ceil(Int, dX / hmax), ceil(Int, 4Cd_drag * dX / Dnow)) 
        sinα = dz / dX
        h    = dX / nsub_i
        Ta   = (Tₐ[i] + Tₐ[i+1]) / 2
        Sa   = (Sₐ[i] + Sₐ[i+1]) / 2
        stalled = false
        for k in 1:nsub_i
            z    = zpath[i] + (k - 0.5) / nsub_i * dz
            k1   = plume_rhs(y, z, sinα, Ta, Sa, Cd_drag)
            ymid = y .+ (h / 2) .* k1
            if ymid[2] <= 0; stalled = true; break; end
            k2   = plume_rhs(ymid, z, sinα, Ta, Sa, Cd_drag)
            y    = y .+ h .* k2
            if y[2] <= 0; stalled = true; break; end
        end
        if stalled || y[2] / y[1] < Umin
            y = start(i + 1)
            nrestart += 1
        end
        store!(i + 1, y)
    end
    return nrestart
end

# Kernel lookup: u★_plume at this x (p.plume_on = 0 switches it off)
@inline _plume_ustar(x, p) = @inbounds p.plume_on *
                             plume_ustar_transfer(p.Uplume[clamp(unsafe_trunc(Int, x / p.dx) + 1, 1, p.Nx)])
#---
@inline _plume_idx(x, p) = clamp(unsafe_trunc(Int, x / p.dx) + 1, 1, p.Nx)
@inline _plume_T(x, p)   = @inbounds p.Tplume[_plume_idx(x, p)]
@inline _plume_S(x, p)   = @inbounds p.Splume[_plume_idx(x, p)]

#+++ Tracer flux boundary conditions at the ice underside (2-D: x,z ; 3-D: x,y,z)
# `p` carries (Cd, z1, sfac, dx, Nx): sfac is the per-x basal-slope factor array (built by the
# driver), looked up by the cell's x-index. Signs: contact with ice cools the near-ice ocean
# toward freezing and freshens it. If a short test warms/salinifies, flip the sign of the returns.
@inline _slopefac(x, p) = @inbounds p.sfac[clamp(unsafe_trunc(Int, x / p.dx) + 1, 1, p.Nx)]


@inline function melt_heat_flux(x, z, t, u, v, w, T, S, p)
    _, T_b, _, γᵀ, _, Tm, _ = solve_melt(sqrt(u^2 + v^2 + w^2), T, S, z, p.Cd, p.z1, _slopefac(x, p),
                                         _plume_ustar(x, p), _plume_T(x, p), _plume_S(x, p))
    return γᵀ * (T_b - Tm)       # heat used by melting (plume water when the plume branch wins)
end

@inline function melt_salt_flux(x, z, t, u, v, w, T, S, p)
    _, _, S_b, _, γˢ, _, Sm = solve_melt(sqrt(u^2 + v^2 + w^2), T, S, z, p.Cd, p.z1, _slopefac(x, p),
                                         _plume_ustar(x, p), _plume_T(x, p), _plume_S(x, p))
    return γˢ * (S_b - Sm)       # freshening by meltwater
end

# 3-D variants (x, y, z, t, …) for the y-extruded periodic run (iceshelfcavity3d.jl). The slope
# factor depends on x only (geometry is extruded in y).
@inline function melt_heat_flux_3d(x, y, z, t, u, v, w, T, S, p)
    _, T_b, _, γᵀ, _ = solve_melt(sqrt(u^2 + v^2 + w^2), T, S, z, p.Cd, p.z1, _slopefac(x, p))
    return γᵀ * (T_b - T)
end

@inline function melt_salt_flux_3d(x, y, z, t, u, v, w, T, S, p)
    _, _, S_b, _, γˢ = solve_melt(sqrt(u^2 + v^2 + w^2), T, S, z, p.Cd, p.z1, _slopefac(x, p))
    return γˢ * (S_b - S)
end
#---

#+++ SIMPLIFIED "slope-linear" melt (--melt_mode=slope): a PRESCRIBED, geometric melt rate.
# ṁ(x) is precomputed by the driver [m/s] as a clamped linear function of the basal slope angle
# (min…max m/yr). The heat flux is the latent cooling and the salt flux the freshwater dilution
# implied by that melt. NOTE: this has NO thermodynamic feedback — the melt does not shut off in
# cold water, so it can drive the near-ice layer below the local freezing point. It is meant as a
# clean, controllable geometric BUOYANCY forcing for cavity-dynamics / superparameterization runs.
@inline _mdot(x, p) = @inbounds p.mdot[clamp(unsafe_trunc(Int, x / p.dx) + 1, 1, p.Nx)]
@inline melt_heat_flux_slope(x, z, t, S, p)       = -ρⁱ * Lᶠ * _mdot(x, p) / (ρʷ * cᵖʷ)   # latent cooling
@inline melt_salt_flux_slope(x, z, t, S, p)       = -_mdot(x, p) * S                       # freshwater dilution
@inline melt_heat_flux_slope_3d(x, y, z, t, S, p) = -ρⁱ * Lᶠ * _mdot(x, p) / (ρʷ * cᵖʷ)
@inline melt_salt_flux_slope_3d(x, y, z, t, S, p) = -_mdot(x, p) * S
#---

# =====================================================================================
# Constant prescribed melt
#
# mdot is the ice-equivalent melt rate [m/s].
# This is a diagnostic experiment, not a physical melt parameterization.
# =====================================================================================

@inline function constant_heat_flux(x, z, t, S, p)
    return -ρⁱ * Lᶠ * p.mdot / (ρʷ * cᵖʷ)
end

@inline function constant_salt_flux(x, z, t, S, p)
    return -(ρⁱ / ρʷ) * p.mdot * S
end

@inline function constant_heat_flux_3d(x, y, z, t, S, p)
    return -ρⁱ * Lᶠ * p.mdot / (ρʷ * cᵖʷ)
end

@inline function constant_salt_flux_3d(x, y, z, t, S, p)
    return -(ρⁱ / ρʷ) * p.mdot * S
end