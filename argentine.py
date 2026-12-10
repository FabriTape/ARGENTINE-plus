"""Generador monodisperso cohesivo (evolución histórica, reconstruida).

Este módulo arranca con la física de contacto cohesivo JKR/DMT. Las
funciones de crecimiento y sus optimizaciones se agregan en commits
posteriores; el historial de Git preserva las versiones anteriores.
"""

import math
from math import cbrt, pi

# Constantes de material (sílice), usadas por los modelos de contacto.
Y = 70e9       # Módulo de Young [Pa]
NU = 0.17      # Coeficiente de Poisson
GAMMA = 0.025  # Energía superficial [J/m^2]


def calcular_propiedades_efectivas(Y, nu, R1_um, R2_um):
    """Módulo efectivo E* [Pa] y radio efectivo R* [m] para un par (µm)."""
    E_star = Y / (2 * (1 - nu**2))
    R_star_um = (R1_um * R2_um) / (R1_um + R2_um)
    return E_star, R_star_um * 1e-6


def distancia_equilibrio(R1_um, R2_um, Y=70e9, nu=0.17, gamma=0.025, modelo="jkr"):
    """Distancia de equilibrio d0 [µm] y solapamiento delta0 [µm].

    k=3 (JKR) o k=9 (DMT). La raíz cúbica proviene de la condición de fuerza
    normal nula F_elastica(delta0) + F_adhesiva(delta0) = 0.
    """
    k = 3 if modelo.lower() == "jkr" else 9
    E_star, R_star = calcular_propiedades_efectivas(Y, nu, R1_um, R2_um)
    delta_0 = cbrt(k * R_star * (pi * gamma / E_star) ** 2)
    delta_0_um = delta_0 * 1e6
    d_0 = R1_um + R2_um - delta_0_um
    return d_0, delta_0_um
