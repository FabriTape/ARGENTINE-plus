"""Verificacion numerica reproducible de contacto JKR/DMT y dinamica viscoelastica
JKR-Brilliantov ante truncamiento decimal de d_0.

Uso:
    python3 tools/verificacion_jkr_brilliantov.py

Salidas:
    data/processed/verificacion_jkr_brilliantov.json

Calcula:
1. Referencia de equilibrio JKR (k=3) y DMT (k=9) en 128 bits (mpmath, dps=36)
   para silice (Millan et al., 2025, Tabla 2) en pares monodispersos y asimetricos.
2. Magnitudes de la relajacion viscoelastica JKR-Brilliantov: rigidez tangencial
   K = (6/5) E* a_0, frecuencia natural omega_0, punto critico de ruptura
   (pull-off) u_crit = (1/6)^(1/3), velocidad termica RMS (T = 10 K) y velocidad
   critica de captura de Chokshi, Tielens & Hollenbach (1993) / Dominik & Tielens (1997).
3. Integracion numerica (solve_ivp + Newton-Raphson sobre 3 u^4 - 2 u - delta_tilde = 0)
   de la perturbacion inicial inducida por truncar d_0 (en um) de 1 a 9 decimales,
   tanto por redondeo como por truncamiento (piso), para amortiguamiento nulo
   (zeta = 0, cota energetica) y amortiguamiento compatible con e = 0.69
   (zeta = -ln(e) / sqrt(pi^2 + ln(e)^2) ~ 0.1173).
"""

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "data" / "processed" / "verificacion_jkr_brilliantov.json"

# Constantes fisicas de silice (Millan et al., 2025, Tabla 2; SI)
Y_SI = 70.0e9          # Modulo de Young [Pa]
NU_SI = 0.17           # Coeficiente de Poisson
GAMMA_SI = 0.025       # Energia libre superficial [J/m^2]
RHO_SI = 2200.0        # Densidad masica [kg/m^3] (2.2e3 kg/m^3)
E_REST = 0.69          # Coeficiente de restitucion (Tabla 2)
K_B = 1.380649e-23     # Constante de Boltzmann [J/K]
T_ASTRO = 10.0         # Temperatura de referencia [K]
G_GRAV = 9.81          # Gravedad terrestre [m/s^2]


def referencia_mpmath_pares():
    """Calcula delta_0 y d_0 a 36 digitos para pares de silice (JKR y DMT)."""
    mp.mp.dps = 36
    Y = mp.mpf("70e9")
    nu = mp.mpf("0.17")
    gamma = mp.mpf("0.025")
    E_star = Y / (mp.mpf("2.0") * (mp.mpf("1.0") - nu**2))
    um = mp.mpf("1e6")

    pares_um = [
        ("mono_0.5_0.5", "0.5", "0.5"),
        ("ss_0.4_0.4", "0.4", "0.4"),
        ("sl_0.4_1.6", "0.4", "1.6"),
        ("ll_1.6_1.6", "1.6", "1.6"),
    ]
    salida = {
        "E_star_Pa": str(E_star),
        "C_mat_jkr_m2": str(mp.mpf("3.0") * (mp.pi * gamma / E_star) ** 2),
        "C_mat_dmt_m2": str(mp.mpf("9.0") * (mp.pi * gamma / E_star) ** 2),
        "pares": {},
    }
    for nombre, r1_s, r2_s in pares_um:
        R1 = mp.mpf(r1_s) * mp.mpf("1e-6")
        R2 = mp.mpf(r2_s) * mp.mpf("1e-6")
        R_star = (R1 * R2) / (R1 + R2)
        item = {"R1_um": float(r1_s), "R2_um": float(r2_s), "R_star_m": str(R_star)}
        for mod, k_s in (("jkr", "3.0"), ("dmt", "9.0")):
            k = mp.mpf(k_s)
            delta_0 = (k * R_star * (mp.pi * gamma / E_star) ** 2) ** (
                mp.mpf("1.0") / mp.mpf("3.0")
            )
            a_0 = (mp.mpf("9.0") * mp.pi * gamma * R_star**2 / E_star) ** (
                mp.mpf("1.0") / mp.mpf("3.0")
            )
            d_0 = R1 + R2 - delta_0
            item[mod] = {
                "a_0_m": str(a_0) if mod == "jkr" else None,
                "delta_0_m": str(delta_0),
                "delta_0_um": str(delta_0 * um),
                "d_0_um": str(d_0 * um),
            }
        salida["pares"][nombre] = item
    return salida


def resolver_u_newton(delta_tilde, u_init=1.0, tol=1e-14, max_iter=50):
    """Resuelve 3 u^4 - 2 u - delta_tilde = 0 en la rama estable u > u_crit."""
    u_crit = (1.0 / 6.0) ** (1.0 / 3.0)
    delta_crit = -1.5 * u_crit
    if delta_tilde <= delta_crit:
        return math.nan
    u = max(u_init, u_crit + 1e-6)
    for _ in range(max_iter):
        f = 3.0 * u**4 - 2.0 * u - delta_tilde
        df = 12.0 * u**3 - 2.0
        du = f / df
        u_next = u - du
        if u_next <= u_crit:
            u_next = 0.5 * (u + u_crit)
        if abs(u_next - u) < tol and abs(f) < tol:
            return u_next
        u = u_next
    return u


def simular_relajacion_jkr(delta_init, R_m, zeta, n_periodos=5.0):
    """Integra m* ddot(delta) + eta_0 (a/a_0) dot(delta) + F_el(a(delta)) = 0."""
    E_star = Y_SI / (2.0 * (1.0 - NU_SI**2))
    R_star = 0.5 * R_m
    m_grain = (4.0 / 3.0) * math.pi * R_m**3 * RHO_SI
    m_star = 0.5 * m_grain

    a_0 = (9.0 * math.pi * GAMMA_SI * R_star**2 / E_star) ** (1.0 / 3.0)
    delta_0 = a_0**2 / (3.0 * R_star)
    K = 1.2 * E_star * a_0
    omega_0 = math.sqrt(K / m_star)
    T_0 = 2.0 * math.pi / omega_0
    eta_0 = 2.0 * zeta * math.sqrt(K * m_star)

    u_crit = (1.0 / 6.0) ** (1.0 / 3.0)
    delta_crit = -1.5 * u_crit * delta_0

    delta_tilde_0 = delta_init / delta_0
    if delta_init <= delta_crit:
        return {
            "despegue_inmediato": True,
            "delta_tilde_0": delta_tilde_0,
            "F_el_0_N": 0.0,
            "v_pico_m_s": math.nan,
            "v_lineal_m_s": omega_0 * abs(delta_init - delta_0),
        }

    u0 = resolver_u_newton(delta_tilde_0)
    a_init = a_0 * u0 * u0
    F_el_0 = (4.0 * E_star * a_init**3) / (3.0 * R_star) - 4.0 * math.sqrt(
        math.pi * GAMMA_SI * E_star * a_init**3
    )

    u_cache = [u0]

    def rhs(_t, y):
        delta, v = y
        if delta <= delta_crit:
            return [v, 0.0]
        u = resolver_u_newton(delta / delta_0, u_init=u_cache[0])
        if math.isnan(u):
            return [v, 0.0]
        u_cache[0] = u
        a = a_0 * u * u
        F_el = (4.0 * E_star * a**3) / (3.0 * R_star) - 4.0 * math.sqrt(
            math.pi * GAMMA_SI * E_star * a**3
        )
        eta_n = eta_0 * (a / a_0)
        acc = -(eta_n * v + F_el) / m_star
        return [v, acc]

    def evento_ruptura(_t, y):
        return y[0] - (delta_crit * (1.0 - 1e-6))

    evento_ruptura.terminal = True
    evento_ruptura.direction = -1

    t_max = n_periodos * T_0
    t_eval = np.linspace(0.0, t_max, 4000)
    sol = solve_ivp(
        rhs,
        (0.0, t_max),
        [delta_init, 0.0],
        method="RK45",
        t_eval=t_eval,
        events=evento_ruptura,
        rtol=1e-11,
        atol=1e-18,
    )
    v_pico = float(np.max(np.abs(sol.y[1])))
    despegue_din = bool(len(sol.t_events[0]) > 0)
    return {
        "despegue_inmediato": False,
        "despegue_dinamico": despegue_din,
        "delta_tilde_0": delta_tilde_0,
        "F_el_0_N": F_el_0,
        "v_pico_m_s": v_pico,
        "v_lineal_m_s": omega_0 * abs(delta_init - delta_0),
    }


def main():
    R_m = 0.5e-6
    E_star = Y_SI / (2.0 * (1.0 - NU_SI**2))
    R_star = 0.5 * R_m
    m_grain = (4.0 / 3.0) * math.pi * R_m**3 * RHO_SI
    m_star = 0.5 * m_grain

    a_0 = (9.0 * math.pi * GAMMA_SI * R_star**2 / E_star) ** (1.0 / 3.0)
    delta_0 = a_0**2 / (3.0 * R_star)
    d_0_um = 2.0 * (R_m * 1e6) - (delta_0 * 1e6)

    K = 1.2 * E_star * a_0
    omega_0 = math.sqrt(K / m_star)
    T_0 = 2.0 * math.pi / omega_0
    zeta_e = -math.log(E_REST) / math.sqrt(math.pi**2 + math.log(E_REST) ** 2)
    eta_0_e = 2.0 * zeta_e * math.sqrt(K * m_star)

    u_crit = (1.0 / 6.0) ** (1.0 / 3.0)
    delta_tilde_crit = -1.5 * u_crit
    delta_crit_m = delta_tilde_crit * delta_0
    F_po_N = -3.0 * math.pi * GAMMA_SI * R_star

    # Ordenes de magnitud: adhesion vs gravedad
    F_grav_N = m_grain * G_GRAV
    ratio_adh_grav = abs(F_po_N) / F_grav_N

    # Velocidades fisicas de referencia
    v_th = math.sqrt(3.0 * K_B * T_ASTRO / m_star)
    v_crit_107 = 1.07 * (
        GAMMA_SI ** (5.0 / 6.0)
        / (E_star ** (1.0 / 3.0) * R_star ** (5.0 / 6.0) * RHO_SI**0.5)
    )
    v_crit_386 = 3.86 * (
        GAMMA_SI ** (5.0 / 6.0)
        / (E_star ** (1.0 / 3.0) * R_star ** (5.0 / 6.0) * RHO_SI**0.5)
    )

    tabla_redondeo = []
    tabla_piso = []

    for dec in range(1, 10):
        # 1) Redondeo estandar (round)
        d_round = round(d_0_um, dec)
        delta_init_r = (1.0 - d_round) * 1e-6
        res_r_0 = simular_relajacion_jkr(delta_init_r, R_m, zeta=0.0)
        res_r_e = simular_relajacion_jkr(delta_init_r, R_m, zeta=zeta_e)
        tabla_redondeo.append({
            "decimales": dec,
            "d0_um": d_round,
            "err_delta_m": delta_init_r - delta_0,
            "err_rel_delta0": (delta_init_r - delta_0) / delta_0,
            "delta_tilde_0": res_r_e["delta_tilde_0"],
            "F_el_0_N": res_r_e["F_el_0_N"],
            "v_pico_zeta0_m_s": res_r_0["v_pico_m_s"],
            "v_pico_zeta_e_m_s": res_r_e["v_pico_m_s"],
            "v_lineal_m_s": res_r_e["v_lineal_m_s"],
            "ratio_vth": res_r_e["v_pico_m_s"] / v_th if not math.isnan(res_r_e["v_pico_m_s"]) else None,
            "ratio_vcrit": res_r_e["v_pico_m_s"] / v_crit_107 if not math.isnan(res_r_e["v_pico_m_s"]) else None,
            "despegue_inmediato": res_r_e["despegue_inmediato"],
            "despegue_dinamico": res_r_e.get("despegue_dinamico", False),
        })

        # 2) Truncamiento por piso (floor)
        factor = 10**dec
        d_floor = math.floor(d_0_um * factor) / factor
        delta_init_f = (1.0 - d_floor) * 1e-6
        res_f_0 = simular_relajacion_jkr(delta_init_f, R_m, zeta=0.0)
        res_f_e = simular_relajacion_jkr(delta_init_f, R_m, zeta=zeta_e)
        tabla_piso.append({
            "decimales": dec,
            "d0_um": d_floor,
            "err_delta_m": delta_init_f - delta_0,
            "err_rel_delta0": (delta_init_f - delta_0) / delta_0,
            "delta_tilde_0": res_f_e["delta_tilde_0"],
            "F_el_0_N": res_f_e["F_el_0_N"],
            "v_pico_zeta0_m_s": res_f_0["v_pico_m_s"],
            "v_pico_zeta_e_m_s": res_f_e["v_pico_m_s"],
            "v_lineal_m_s": res_f_e["v_lineal_m_s"],
            "ratio_vth": res_f_e["v_pico_m_s"] / v_th if not math.isnan(res_f_e["v_pico_m_s"]) else None,
            "ratio_vcrit": res_f_e["v_pico_m_s"] / v_crit_107 if not math.isnan(res_f_e["v_pico_m_s"]) else None,
            "despegue_inmediato": res_f_e["despegue_inmediato"],
            "despegue_dinamico": res_f_e.get("despegue_dinamico", False),
        })

    datos = {
        "parametros_silice": {
            "Y_Pa": Y_SI,
            "nu": NU_SI,
            "gamma_J_m2": GAMMA_SI,
            "rho_kg_m3": RHO_SI,
            "e_restitucion": E_REST,
            "R_m": R_m,
            "R_star_m": R_star,
            "E_star_Pa": E_star,
            "m_grain_kg": m_grain,
            "m_star_kg": m_star,
        },
        "equilibrio_jkr": {
            "a_0_m": a_0,
            "delta_0_m": delta_0,
            "d_0_um": d_0_um,
            "K_N_m": K,
            "omega_0_rad_s": omega_0,
            "T_0_s": T_0,
            "zeta_e": zeta_e,
            "eta_0_e_kg_s": eta_0_e,
            "u_crit": u_crit,
            "delta_tilde_crit": delta_tilde_crit,
            "delta_crit_m": delta_crit_m,
            "F_pull_off_N": F_po_N,
            "F_grav_N": F_grav_N,
            "ratio_adh_grav": ratio_adh_grav,
        },
        "velocidades_referencia": {
            "T_K": T_ASTRO,
            "v_th_m_s": v_th,
            "v_crit_dominik1997_m_s": v_crit_107,
            "v_crit_chokshi1993_orig_m_s": v_crit_386,
        },
        "referencia_128bit": referencia_mpmath_pares(),
        "truncamiento_redondeo": tabla_redondeo,
        "truncamiento_piso": tabla_piso,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(datos, indent=2), encoding="utf-8")

    print(f"Guardado: {OUT_JSON}")
    print(f"E* = {E_star:.6e} Pa | R* = {R_star:.3e} m | m* = {m_star:.6e} kg")
    print(f"a_0 = {a_0:.6e} m | delta_0 = {delta_0:.6e} m | d_0 = {d_0_um:.12f} um")
    print(f"K = {K:.6e} N/m | omega_0 = {omega_0:.6e} rad/s | T_0 = {T_0:.6e} s")
    print(f"zeta(e=0.69) = {zeta_e:.6f} | eta_0 = {eta_0_e:.6e} kg/s")
    print(f"F_po = {F_po_N:.6e} N | F_grav = {F_grav_N:.6e} N | |F_po|/F_grav = {ratio_adh_grav:.3e}")
    print(f"v_th(10K) = {v_th:.6e} m/s | v_crit(1.07) = {v_crit_107:.6e} m/s | v_crit(3.86) = {v_crit_386:.6e} m/s")
    print("\n--- Redondeo estandar (round) ---")
    print("dec | d0 [um]       | d_delta/d0 | F_el(0) [nN] | v_pico(z=0) [m/s] | v_pico(z_e) [m/s] | v/v_th   | v/v_crit")
    for r in tabla_redondeo:
        print(
            f"{r['decimales']:3d} | {r['d0_um']:13.9f} | {r['err_rel_delta0']:+10.3e} | "
            f"{r['F_el_0_N']*1e9:+12.4e} | {r['v_pico_zeta0_m_s']:17.4e} | "
            f"{r['v_pico_zeta_e_m_s']:17.4e} | {r['ratio_vth']:8.2e} | {r['ratio_vcrit']:8.2e}"
        )
    print("\n--- Truncamiento por piso (floor) ---")
    print("dec | d0 [um]       | d_delta/d0 | F_el(0) [nN] | v_pico(z=0) [m/s] | v_pico(z_e) [m/s] | v/v_th   | v/v_crit")
    for r in tabla_piso:
        print(
            f"{r['decimales']:3d} | {r['d0_um']:13.9f} | {r['err_rel_delta0']:+10.3e} | "
            f"{r['F_el_0_N']*1e9:+12.4e} | {r['v_pico_zeta0_m_s']:17.4e} | "
            f"{r['v_pico_zeta_e_m_s']:17.4e} | {r['ratio_vth']:8.2e} | {r['ratio_vcrit']:8.2e}"
        )


if __name__ == "__main__":
    main()
