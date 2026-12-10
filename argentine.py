"""Generador monodisperso cohesivo (evolución histórica, reconstruida).

Este módulo arranca con la física de contacto cohesivo JKR/DMT. Las
funciones de crecimiento y sus optimizaciones se agregan en commits
posteriores; el historial de Git preserva las versiones anteriores.
"""

import math
from math import cbrt, pi

import numpy as np
from numba import njit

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


# =============================================================================
# Grilla de celdas enlazadas (linked-cell) para detección O(1)
# =============================================================================

@njit
def _coord_to_cell_jit(pos, d, n_vec):
    ix = min(int(pos[0] / d[0]), n_vec[0] - 1)
    iy = min(int(pos[1] / d[1]), n_vec[1] - 1)
    iz = min(int(pos[2] / d[2]), n_vec[2] - 1)
    return int(ix + n_vec[0] * (iy + n_vec[1] * iz))


@njit
def _check_overlap_jit(pos_cand, pos, rad, head, next_particle, L, rad_cand,
                       d, n_vec, parent_idx=-1, delta_tol=1e-4,
                       periodic=(True, True, False)):
    """Chequea solapamiento en 27 celdas vecinas con imagen mínima (PBC)."""
    ix = min(int(pos_cand[0] / d[0]), n_vec[0] - 1)
    iy = min(int(pos_cand[1] / d[1]), n_vec[1] - 1)
    iz = min(int(pos_cand[2] / d[2]), n_vec[2] - 1)

    for dz in range(iz - 1, iz + 2):
        if not periodic[2]:
            if dz < 0 or dz >= n_vec[2]:
                continue
            cz = dz
        else:
            cz = dz % int(n_vec[2])

        for dy in range(iy - 1, iy + 2):
            if not periodic[1]:
                if dy < 0 or dy >= n_vec[1]:
                    continue
                cy = dy
            else:
                cy = dy % int(n_vec[1])

            for dx in range(ix - 1, ix + 2):
                if not periodic[0]:
                    if dx < 0 or dx >= n_vec[0]:
                        continue
                    cx = dx
                else:
                    cx = dx % int(n_vec[0])

                cell_id = int(cx + n_vec[0] * (cy + n_vec[1] * cz))
                j = head[cell_id]
                while j != -1:
                    if j != parent_idx:
                        ddx = pos_cand[0] - pos[j, 0]
                        if periodic[0]:
                            if ddx > L[0] * 0.5:
                                ddx -= L[0]
                            elif ddx < -L[0] * 0.5:
                                ddx += L[0]

                        ddy = pos_cand[1] - pos[j, 1]
                        if periodic[1]:
                            if ddy > L[1] * 0.5:
                                ddy -= L[1]
                            elif ddy < -L[1] * 0.5:
                                ddy += L[1]

                        ddz = pos_cand[2] - pos[j, 2]
                        if periodic[2]:
                            if ddz > L[2] * 0.5:
                                ddz -= L[2]
                            elif ddz < -L[2] * 0.5:
                                ddz += L[2]

                        dist_square = ddx * ddx + ddy * ddy + ddz * ddz
                        min_dist = rad_cand + rad[j] - delta_tol
                        if dist_square < min_dist * min_dist:
                            return True
                    j = next_particle[j]
    return False


class LinkedCellGrid:
    """Grilla de celdas enlazadas con arreglos planos head/next (O(1))."""

    def __init__(self, box_size, cell_size, max_particles):
        L = np.array(box_size, dtype=np.float64)
        L_cell = np.array(cell_size, dtype=np.float64)
        self.n_vec = np.floor(L / L_cell).astype(np.int32)
        self.d = L / self.n_vec
        total_cells = int(np.prod(self.n_vec))

        self.head = np.full(total_cells, -1, dtype=np.int32)
        self.next_particle = np.full(max_particles, -1, dtype=np.int32)
        self.pos = np.zeros((max_particles, 3), dtype=np.float64)
        self.rad = np.zeros(max_particles, dtype=np.float64)
        self.count = 0

    def coord_to_cell(self, pos):
        return _coord_to_cell_jit(pos, self.d, self.n_vec)

    def insert_particle(self, pos, radius):
        p_idx = self.count
        self.pos[p_idx] = pos
        self.rad[p_idx] = radius
        cell_id = self.coord_to_cell(pos)
        self.next_particle[p_idx] = self.head[cell_id]
        self.head[cell_id] = p_idx
        self.count += 1
        return p_idx

    def check_overlap(self, pos_cand, rad_cand, parent_idx=-1, delta_tol=1e-4,
                      periodic=(True, True, False)):
        return _check_overlap_jit(
            pos_cand=pos_cand.astype(np.float64),
            pos=self.pos,
            rad=self.rad,
            head=self.head,
            next_particle=self.next_particle,
            L=self.d * self.n_vec,
            rad_cand=float(rad_cand),
            d=self.d,
            n_vec=self.n_vec,
            parent_idx=parent_idx,
            delta_tol=float(delta_tol),
            periodic=periodic,
        )
