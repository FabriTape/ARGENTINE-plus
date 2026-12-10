"""Referencia JKR/DMT en precisión cuádruple (128 bits / 36 dígitos).

Usa mpmath para evitar limitaciones de float64 al calcular delta_0 y d_0.
No modifica el motor; sirve como referencia numérica para los tests.
"""

import mpmath as mp

# Precisión de 36 dígitos decimales significativos (128 bits de mantisa).
mp.mp.dps = 36

# Constantes físicas (sílice), en SI.
Y = mp.mpf("70e9")       # Módulo de Young [Pa]
NU = mp.mpf("0.17")      # Coeficiente de Poisson
GAMMA = mp.mpf("0.025")  # Energía superficial [J/m^2]
R1 = mp.mpf("0.5e-6")    # Radio partícula 1 [m] (0.5 µm)
R2 = mp.mpf("0.5e-6")    # Radio partícula 2 [m] (0.5 µm)


def calcular_referencia(modelo="jkr"):
    """Devuelve (delta_0_m, d_0_m, delta_0_um, d_0_um) en precisión extendida."""
    k = mp.mpf("3.0") if modelo.lower() == "jkr" else mp.mpf("9.0")
    E_star = Y / (mp.mpf("2.0") * (mp.mpf("1.0") - NU**2))
    R_star = (R1 * R2) / (R1 + R2)
    termino_adhesivo = (mp.pi * GAMMA / E_star) ** mp.mpf("2.0")
    delta_0 = (k * R_star * termino_adhesivo) ** (mp.mpf("1.0") / mp.mpf("3.0"))
    d_0 = R1 + R2 - delta_0
    um = mp.mpf("1e6")
    return delta_0, d_0, delta_0 * um, d_0 * um


def main():
    delta_0, d_0, delta_0_um, d_0_um = calcular_referencia("jkr")
    E_star = Y / (mp.mpf("2.0") * (mp.mpf("1.0") - NU**2))
    R_star = (R1 * R2) / (R1 + R2)
    print("=== CÁLCULO DE PRECISIÓN CUÁDRUPLE (128 BITS - mpmath) ===")
    print(f"E_star (Módulo efectivo):     {E_star} Pa")
    print(f"R_star (Radio efectivo):     {R_star} m")
    print(f"delta_0 (Solapamiento):      {delta_0} m")
    print(f"delta_0 en micrómetros (um): {delta_0_um} um")
    print(f"d_0 de equilibrio en um:     {d_0_um} um")


if __name__ == "__main__":
    main()
