"""Estructura radial de centros: acumulada vs uniforme en la bola accesible.

Compara N(<r)/N con (r/R_max)^3, con R_max = R_agg - r_i por el confinamiento
de centros. Hace tres casos a R=20: agregado completo, solo grandes con
T=1e-4 y solo grandes con T=1e5. El caso solo-grandes aísla la fase esqueleto
del llenado con chicos.

Uso:
    python3 tools/control_radial_centros.py
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np

import grafico_phi as gp
from generador import generar_agregado_esferico_produccion


def acumulada(d, r_max, n=20):
    r = np.linspace(0.0, r_max, n + 1)[1:]
    frac = np.array([np.count_nonzero(d <= x) for x in r]) / len(d)
    uniforme = (r / r_max) ** 3
    print("     r   r/Rmax   N(<r)/N   uniforme   desvio")
    for x, f, u in zip(r, frac, uniforme):
        print(f"  {x:5.2f}  {x/r_max:6.3f}  {f:8.4f}  {u:8.4f}   {f-u:+.4f}")
    return float(np.max(np.abs(frac - uniforme)))


def main():
    R = 20.0
    r_s, r_l = 0.4, 1.6
    V = 4.0 / 3.0 * np.pi * R ** 3
    N_l = int(round(0.175 * V / (4.0 / 3.0 * np.pi * r_l ** 3)))
    N_s = 64 * N_l

    casos = {
        "completo_T1e-4": (generar_agregado_esferico_produccion(
            N_s, N_l, r_s, r_l, R, c_sigma=1.5, T=1e-4), r_s, r_l),
        "completo_T1e5": (generar_agregado_esferico_produccion(
            N_s, N_l, r_s, r_l, R, c_sigma=1.5, T=1e5), r_s, r_l),
        "solo_grandes_T1e-4": (generar_agregado_esferico_produccion(
            0, N_l, r_s, r_l, R, c_sigma=1.5, T=1e-4), r_s, r_l),
        "solo_grandes_T1e5": (generar_agregado_esferico_produccion(
            0, N_l, r_s, r_l, R, c_sigma=1.5, T=1e5), r_s, r_l),
    }

    for nombre, ((F, pos, rad, gh, centro), rs, rl) in casos.items():
        d = np.linalg.norm(pos - centro, axis=1)
        print(f"\n=== {nombre}: N={len(rad)} ghosts={len(gh)} ===")
        for etiqueta, mask, rg in (("grandes", np.isclose(rad, rl), rl),
                                   ("chicos", np.isclose(rad, rs), rs)):
            if not np.any(mask):
                continue
            print(f"-- {etiqueta} (Rmax={R - rg:.2f}) --")
            desvio = acumulada(d[mask], R - rg)
            print(f"   max|desvio| = {desvio:.4f}")


if __name__ == "__main__":
    main()
