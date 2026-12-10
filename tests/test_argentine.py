import math

import numpy as np

from argentine import (
    Y,
    NU,
    GAMMA,
    LinkedCellGrid,
    calcular_propiedades_efectivas,
    distancia_equilibrio,
    generar_agregado_monodisperso_jit,
    generar_agregado_monodisperso_lazy_heap_jit,
    LazyParentHeap,
    _splat_particle_jit,
    muestrear_esfera_unitaria,
    proponer_candidata,
    splat_particle,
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


def test_linked_cell_insercion_lifo():
    grid = LinkedCellGrid(box_size=(10.0, 10.0, 10.0), cell_size=2.0, max_particles=10)
    p0 = grid.insert_particle(np.array([1.0, 1.0, 1.0]), 0.5)
    p1 = grid.insert_particle(np.array([1.2, 1.0, 1.0]), 0.5)
    p2 = grid.insert_particle(np.array([1.4, 1.0, 1.0]), 0.5)
    assert (p0, p1, p2) == (0, 1, 2)

    cell = grid.coord_to_cell(np.array([1.0, 1.0, 1.0]))
    # LIFO: la cabeza apunta al último insertado y la cadena baja hasta -1.
    assert grid.head[cell] == 2
    assert grid.next_particle[2] == 1
    assert grid.next_particle[1] == 0
    assert grid.next_particle[0] == -1

    # Otra celda queda independiente.
    p3 = grid.insert_particle(np.array([8.0, 8.0, 8.0]), 0.5)
    cell2 = grid.coord_to_cell(np.array([8.0, 8.0, 8.0]))
    assert p3 == 3
    assert grid.head[cell2] == 3
    assert grid.next_particle[3] == -1


def test_check_overlap_tres_casos():
    radio = 0.5
    d0, _ = distancia_equilibrio(radio, radio, Y=Y, nu=NU, gamma=GAMMA, modelo="jkr")
    grid = LinkedCellGrid(box_size=(10.0, 10.0, 10.0), cell_size=1.5, max_particles=10)
    grid.insert_particle(np.array([5.0, 5.0, 5.0]), radio)

    # (1) Choca: centros mucho más cerca que d0.
    choca = grid.check_overlap(
        np.array([5.2, 5.0, 5.0]), radio, parent_idx=-1, delta_tol=1e-4,
        periodic=(True, True, True)
    )
    assert choca is True

    # (2) Libre: bien separado.
    libre = grid.check_overlap(
        np.array([7.0, 5.0, 5.0]), radio, parent_idx=-1, delta_tol=1e-4,
        periodic=(True, True, True)
    )
    assert libre is False

    # (3) Contacto de equilibrio d0: no debe marcarse como solapamiento.
    # Se usa delta_tol >= delta0 (la indentación JKR es ~1.53e-4 um).
    _, delta0 = distancia_equilibrio(radio, radio, Y=Y, nu=NU, gamma=GAMMA, modelo="jkr")
    en_contacto = grid.check_overlap(
        np.array([5.0 + d0, 5.0, 5.0]), radio, parent_idx=-1,
        delta_tol=delta0 + 1e-6, periodic=(True, True, True)
    )
    assert en_contacto is False


def test_splat_conserva_volumen_renormalizado():
    # C(3*sigma) = [erf(3/sqrt(2)) - sqrt(2/pi)*3*exp(-9/2)]^-1 = 1.03017473
    ng, L, sigma, radius = 50, 10.0, 0.5, 0.5
    h = L / ng
    F = np.zeros((ng, ng, ng), dtype=np.float64)
    splat_particle(
        F, np.array([5.0, 5.0, 5.0]), radius, h, ng, sigma,
        periodic=(True, True, True), L=(L, L, L),
    )
    v_esfera = (4.0 / 3.0) * math.pi * radius**3
    v_integrado = 1.03017473 * np.sum(F) * h**3
    assert abs(v_integrado - v_esfera) / v_esfera < 0.02


def test_muestreo_esfera_unitaria():
    dirs = np.array([muestrear_esfera_unitaria() for _ in range(1000)])
    normas = np.linalg.norm(dirs, axis=1)
    assert np.allclose(normas, 1.0)
    # Componentes acotadas a [-1, 1].
    assert np.all(np.abs(dirs) <= 1.0 + 1e-12)


def test_trimetro_guiado_por_densidad():
    import random

    random.seed(0)
    L, ng, sigma = 10.0, 50, 0.5
    h = L / ng
    grid = LinkedCellGrid((L, L, L), cell_size=2.0, max_particles=100)
    F = np.zeros((ng, ng, ng), dtype=np.float64)

    pos0 = np.array([5.0, 5.0, 5.0])
    p0 = grid.insert_particle(pos0, 0.5)
    splat_particle(F, pos0, 0.5, h, ng, sigma, periodic=(False, False, False),
                   L=(L, L, L))

    d0, _ = distancia_equilibrio(0.5, 0.5, modelo="jkr")
    pos1 = np.array([5.0 + d0, 5.0, 5.0])
    grid.insert_particle(pos1, 0.5)
    splat_particle(F, pos1, 0.5, h, ng, sigma, periodic=(False, False, False),
                   L=(L, L, L))

    cand = proponer_candidata(pos0, d0, F, h, ng, grid, 0.5, padre_idx=p0,
                              n_intentos=64, periodic=(False, False, False),
                              L=(L, L, L))

    assert cand is not None
    assert math.isclose(np.linalg.norm(cand - pos0), d0, rel_tol=1e-4)
    assert np.linalg.norm(cand - pos1) >= d0 - 1e-4
    # Crecimiento hacia la zona vacia (-X), no hacia la vecina p1 (+X).
    assert cand[0] < pos0[0]


def test_splat_jit_coincide_con_python():
    ng, L, sigma, radius = 30, 10.0, 0.5, 0.5
    h = L / ng
    F_py = np.zeros((ng, ng, ng), dtype=np.float64)
    F_jit = np.zeros((ng, ng, ng), dtype=np.float64)
    pos = np.array([5.0, 5.0, 5.0])
    splat_particle(F_py, pos, radius, h, ng, sigma,
                   periodic=(True, True, True), L=(L, L, L))
    _splat_particle_jit(F_jit, pos, radius, h, ng, sigma,
                        (True, True, True), np.array([L, L, L]))
    assert np.allclose(F_py, F_jit)


def test_agregado_jit_50_sin_solapamientos():
    pos, _ = generar_agregado_monodisperso_jit(
        50, radio=0.5, L_box=15.0, n_intentos=32,
    )
    assert len(pos) == 50

    d0, _ = distancia_equilibrio(0.5, 0.5, modelo="jkr")
    solapamientos = 0
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            dist = np.linalg.norm(pos[i] - pos[j])
            if dist < d0 - 1e-3:
                solapamientos += 1
    assert solapamientos == 0


def test_lazy_heap_extrae_padre_actualizado():
    F = np.zeros((10, 10, 10), dtype=np.float64)
    grid_pos = np.array([
        [5.0, 5.0, 5.0],
        [2.0, 2.0, 2.0],
        [8.0, 8.0, 8.0],
    ])
    h, ng = 1.0, 10

    heap = LazyParentHeap()
    for p in (0, 1, 2):
        heap.push_parent(p, 0.0)

    # p0 sube a 5.0 y p2 a 2.5; p1 sigue en 0.0 (el mas vacio real).
    F[5, 5, 5] = 5.0
    F[8, 8, 8] = 2.5

    assert heap.pop_best_parent(F, grid_pos, h, ng) == 1
    assert heap.pop_best_parent(F, grid_pos, h, ng) == 2


def test_lazy_heap_generador_smoke():
    pos, _ = generar_agregado_monodisperso_lazy_heap_jit(
        50, radio=0.5, L_box=15.0, n_intentos=32,
    )
    assert len(pos) == 50

    d0, _ = distancia_equilibrio(0.5, 0.5, modelo="jkr")
    solapamientos = 0
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            if np.linalg.norm(pos[i] - pos[j]) < d0 - 1e-3:
                solapamientos += 1
    assert solapamientos == 0
    assert np.all(pos >= 0.0) and np.all(pos <= 15.0)
