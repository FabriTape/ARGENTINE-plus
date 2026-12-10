import math

from argentine import (
    Y,
    NU,
    GAMMA,
    calcular_propiedades_efectivas,
    distancia_equilibrio,
)


def test_constantes_silice():
    assert Y == 70e9
    assert NU == 0.17
    assert GAMMA == 0.025


def test_propiedades_efectivas_silice_05um():
    e_star, r_star = calcular_propiedades_efectivas(Y, NU, 0.5, 0.5)
    assert math.isclose(e_star, 70e9 / (2 * (1 - 0.17**2)), rel_tol=0, abs_tol=0)
    assert math.isclose(r_star, 0.25e-6, rel_tol=0, abs_tol=0)


def test_distancia_equilibrio_jkr_05um():
    d0, delta0 = distancia_equilibrio(0.5, 0.5, Y=Y, nu=NU, gamma=GAMMA, modelo="jkr")
    assert math.isclose(delta0, 1.5274e-4, rel_tol=1e-3)
    assert math.isclose(d0, 0.999847, rel_tol=1e-5)


def test_distancia_equilibrio_dmt_mayor_que_jkr():
    d0_jkr, delta0_jkr = distancia_equilibrio(0.5, 0.5, modelo="jkr")
    d0_dmt, delta0_dmt = distancia_equilibrio(0.5, 0.5, modelo="dmt")
    # DMT usa k=9 > 3 => mayor solapamiento y menor distancia centro-centro.
    assert delta0_dmt > delta0_jkr
    assert d0_dmt < d0_jkr
