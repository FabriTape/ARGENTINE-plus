"""Generador monodisperso cohesivo (evolución histórica, reconstruida).

Este módulo arranca con la física de contacto cohesivo JKR/DMT. Las
funciones de crecimiento y sus optimizaciones se agregan en commits
posteriores; el historial de Git preserva las versiones anteriores.
"""

import math
import random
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


# =============================================================================
# Campo continuo de densidad: splatting gaussiano truncado a 3 sigma
# =============================================================================

def splat_particle(F, pos, radius, h, ng, sigma, periodic=(True, True, False),
                   L=(10.0, 10.0, 10.0)):
    """Suma el aporte gaussiano 3D de una particula al campo F (ng x ng x ng).

    El kernel se trunca en r_cut = 3*sigma. Con periodicidad se usa imagen
    minima y se envuelven los indices de voxel con modulo ng.
    """
    x, y, z = pos
    V = (4.0 / 3.0) * math.pi * (radius ** 3)

    r_cut = 3.0 * sigma
    r_cut2 = r_cut * r_cut
    inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)
    pref = 1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5)

    R_vox = int(math.ceil(r_cut / h))
    ix = int(math.floor(x / h))
    iy = int(math.floor(y / h))
    iz = int(math.floor(z / h))

    for a in range(-R_vox, R_vox + 1):
        kx = ix + a
        if not periodic[0]:
            if kx < 0 or kx >= ng:
                continue
            kx_wrapped = kx
        else:
            kx_wrapped = kx % ng

        for b in range(-R_vox, R_vox + 1):
            ky = iy + b
            if not periodic[1]:
                if ky < 0 or ky >= ng:
                    continue
                ky_wrapped = ky
            else:
                ky_wrapped = ky % ng

            for c in range(-R_vox, R_vox + 1):
                kz = iz + c
                if not periodic[2]:
                    if kz < 0 or kz >= ng:
                        continue
                    kz_wrapped = kz
                else:
                    kz_wrapped = kz % ng

                x_vox = (kx + 0.5) * h
                y_vox = (ky + 0.5) * h
                z_vox = (kz + 0.5) * h

                dx = x_vox - x
                dy = y_vox - y
                dz = z_vox - z

                if periodic[0]:
                    if dx > L[0] * 0.5:
                        dx -= L[0]
                    elif dx < -L[0] * 0.5:
                        dx += L[0]
                if periodic[1]:
                    if dy > L[1] * 0.5:
                        dy -= L[1]
                    elif dy < -L[1] * 0.5:
                        dy += L[1]
                if periodic[2]:
                    if dz > L[2] * 0.5:
                        dz -= L[2]
                    elif dz < -L[2] * 0.5:
                        dz += L[2]

                dist2 = dx * dx + dy * dy + dz * dz
                if dist2 <= r_cut2:
                    F[kx_wrapped, ky_wrapped, kz_wrapped] += (
                        V * pref * math.exp(-dist2 * inv_2sigma2)
                    )


def muestrear_esfera_unitaria():
    """Vector unitario 3D uniforme (esfera de Arquimedes/Marsaglia).

    z ~ U(-1, 1) y phi ~ U(0, 2*pi) evitan el sesgo polar de muestrear
    theta y phi de forma uniforme.
    """
    z = random.uniform(-1.0, 1.0)
    phi = random.uniform(0.0, 2.0 * math.pi)
    r_perp = math.sqrt(1.0 - z * z)
    return np.array(
        [r_perp * math.cos(phi), r_perp * math.sin(phi), z],
        dtype=np.float64,
    )


def proponer_candidata(padre_pos, d0, F, h, ng, grid, rad_cand, padre_idx=-1,
                       n_intentos=16, periodic=(True, True, False),
                       L=(10.0, 10.0, 10.0)):
    """Elige la posicion candidata libre de menor densidad local.

    Prueba hasta n_intentos direcciones sobre la esfera de contacto del padre
    (radio d0). Descarta las que solapan y, entre las libres, devuelve la de
    menor valor en el campo F. Devuelve None si ninguna quedo libre.
    """
    mejor_pos = None
    min_densidad = float("inf")

    for _ in range(n_intentos):
        u = muestrear_esfera_unitaria()
        pos_propuesta = padre_pos + d0 * u

        # Envoltura o descarte por frontera.
        fuera = False
        for k in range(3):
            if periodic[k]:
                pos_propuesta[k] = pos_propuesta[k] % L[k]
            elif pos_propuesta[k] < 0.0 or pos_propuesta[k] > L[k]:
                fuera = True
                break
        if fuera:
            continue

        if grid.check_overlap(pos_propuesta, rad_cand, parent_idx=padre_idx,
                              delta_tol=1e-4, periodic=periodic):
            continue

        ix = int(math.floor(pos_propuesta[0] / h)) % ng
        iy = int(math.floor(pos_propuesta[1] / h)) % ng
        iz = int(math.floor(pos_propuesta[2] / h)) % ng

        densidad_local = F[ix, iy, iz]
        if densidad_local < min_densidad:
            min_densidad = densidad_local
            mejor_pos = pos_propuesta

    return mejor_pos


# =============================================================================
# 5. Motor principal de generacion acelerado con Numba JIT
# =============================================================================

@njit
def _splat_particle_jit(F, pos, radius, h, ng, sigma, periodic, L):
    """Version JIT del splatting gaussiano truncado a 3 sigma."""
    x, y, z = pos[0], pos[1], pos[2]
    V = (4.0 / 3.0) * math.pi * (radius ** 3)

    r_cut = 3.0 * sigma
    r_cut2 = r_cut * r_cut
    inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)
    pref = 1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5)

    R_vox = int(math.ceil(r_cut / h))
    ix = int(math.floor(x / h))
    iy = int(math.floor(y / h))
    iz = int(math.floor(z / h))

    for a in range(-R_vox, R_vox + 1):
        kx = ix + a
        if not periodic[0]:
            if kx < 0 or kx >= ng:
                continue
            kx_wrapped = kx
        else:
            kx_wrapped = kx % ng

        for b in range(-R_vox, R_vox + 1):
            ky = iy + b
            if not periodic[1]:
                if ky < 0 or ky >= ng:
                    continue
                ky_wrapped = ky
            else:
                ky_wrapped = ky % ng

            for c in range(-R_vox, R_vox + 1):
                kz = iz + c
                if not periodic[2]:
                    if kz < 0 or kz >= ng:
                        continue
                    kz_wrapped = kz
                else:
                    kz_wrapped = kz % ng

                x_vox = (kx + 0.5) * h
                y_vox = (ky + 0.5) * h
                z_vox = (kz + 0.5) * h

                dx = x_vox - x
                dy = y_vox - y
                dz = z_vox - z

                if periodic[0]:
                    if dx > L[0] * 0.5:
                        dx -= L[0]
                    elif dx < -L[0] * 0.5:
                        dx += L[0]
                if periodic[1]:
                    if dy > L[1] * 0.5:
                        dy -= L[1]
                    elif dy < -L[1] * 0.5:
                        dy += L[1]
                if periodic[2]:
                    if dz > L[2] * 0.5:
                        dz -= L[2]
                    elif dz < -L[2] * 0.5:
                        dz += L[2]

                dist2 = dx * dx + dy * dy + dz * dz
                if dist2 <= r_cut2:
                    F[kx_wrapped, ky_wrapped, kz_wrapped] += (
                        V * pref * math.exp(-dist2 * inv_2sigma2)
                    )


@njit
def _proponer_candidata_jit(padre_pos, d0, F, h, ng, grid_pos, grid_rad,
                            grid_head, grid_next, grid_d, grid_n_vec,
                            rad_cand, padre_idx=-1, n_intentos=16,
                            periodic=(True, True, False), L_box=15.0):
    """Version JIT de la propuesta de candidata de menor densidad."""
    mejor_pos = np.zeros(3, dtype=np.float64)
    encontrada = False
    min_densidad = 1e30
    L = grid_d * grid_n_vec

    for _ in range(n_intentos):
        z = random.uniform(-1.0, 1.0)
        phi = random.uniform(0.0, 2.0 * math.pi)
        r_perp = math.sqrt(1.0 - z * z)
        u = np.array(
            [r_perp * math.cos(phi), r_perp * math.sin(phi), z],
            dtype=np.float64,
        )

        pos_propuesta = padre_pos + d0 * u

        # Acotar a la caja: envolver si el eje es periodico, descartar si no
        # lo es y la candidata se sale del dominio [0, L_box].
        fuera = False
        for k in range(3):
            if periodic[k]:
                pos_propuesta[k] = pos_propuesta[k] % L_box
            elif pos_propuesta[k] < 0.0 or pos_propuesta[k] > L_box:
                fuera = True
                break
        if fuera:
            continue

        if _check_overlap_jit(pos_propuesta, grid_pos, grid_rad, grid_head,
                              grid_next, L, rad_cand, grid_d, grid_n_vec,
                              padre_idx, 1e-4, periodic):
            continue

        ix = int(math.floor(pos_propuesta[0] / h)) % ng
        iy = int(math.floor(pos_propuesta[1] / h)) % ng
        iz = int(math.floor(pos_propuesta[2] / h)) % ng

        densidad_local = F[ix, iy, iz]
        if densidad_local < min_densidad:
            min_densidad = densidad_local
            mejor_pos = pos_propuesta
            encontrada = True

    if encontrada:
        return mejor_pos
    return np.array([-1e9, -1e9, -1e9], dtype=np.float64)


@njit
def generar_agregado_monodisperso_jit(N_particulas, radio=0.5, L_box=15.0,
                                      n_voxels=60, sigma=0.5, n_intentos=32,
                                      periodic=(False, False, False)):
    """Genera y compacta un agregado monodisperso acelerado con Numba JIT.

    Devuelve (posiciones, F): array [N, 3] de centros finales y el campo de
    densidad continuo.
    """
    E_star = 70e9 / (2.0 * (1.0 - 0.17 ** 2))
    R_star_m = (radio * radio) / (radio + radio) * 1e-6
    delta_0 = (3.0 * R_star_m * (math.pi * 0.025 / E_star) ** 2) ** (1.0 / 3.0)
    d0 = radio + radio - delta_0 * 1e6

    h = L_box / n_voxels

    L = np.array([L_box, L_box, L_box], dtype=np.float64)
    L_cell = np.array(
        [2.0 * radio * 1.5, 2.0 * radio * 1.5, 2.0 * radio * 1.5],
        dtype=np.float64,
    )
    n_vec = np.floor(L / L_cell).astype(np.int32)
    grid_d = L / n_vec
    total_cells = int(n_vec[0] * n_vec[1] * n_vec[2])

    grid_head = np.full(total_cells, -1, dtype=np.int32)
    grid_next = np.full(N_particulas + 10, -1, dtype=np.int32)
    grid_pos = np.zeros((N_particulas + 10, 3), dtype=np.float64)
    grid_rad = np.zeros(N_particulas + 10, dtype=np.float64)
    grid_count = 0

    F = np.zeros((n_voxels, n_voxels, n_voxels), dtype=np.float64)

    centro = np.array([L_box / 2.0, L_box / 2.0, L_box / 2.0],
                      dtype=np.float64)
    grid_pos[0] = centro
    grid_rad[0] = radio

    ix = min(int(centro[0] / grid_d[0]), n_vec[0] - 1)
    iy = min(int(centro[1] / grid_d[1]), n_vec[1] - 1)
    iz = min(int(centro[2] / grid_d[2]), n_vec[2] - 1)
    cell_id = int(ix + n_vec[0] * (iy + n_vec[1] * iz))
    grid_head[cell_id] = 0
    grid_count += 1

    _splat_particle_jit(F, centro, radio, h, n_voxels, sigma, periodic, L)

    padres_activos = np.zeros(N_particulas + 10, dtype=np.int32)
    n_padres = 1
    padres_activos[0] = 0

    for step in range(1, N_particulas):
        colocada = False

        while not colocada and n_padres > 0:
            min_dens = 1e30
            idx_mejor_lista = -1
            for idx in range(n_padres):
                p_idx = padres_activos[idx]
                p_pos = grid_pos[p_idx]
                v_ix = int(p_pos[0] / h) % n_voxels
                v_iy = int(p_pos[1] / h) % n_voxels
                v_iz = int(p_pos[2] / h) % n_voxels
                dens = F[v_ix, v_iy, v_iz]
                if dens < min_dens:
                    min_dens = dens
                    idx_mejor_lista = idx

            padre_elegido = padres_activos[idx_mejor_lista]
            pos_padre = grid_pos[padre_elegido]

            nueva_pos = _proponer_candidata_jit(
                padre_pos=pos_padre,
                d0=d0,
                F=F,
                h=h,
                ng=n_voxels,
                grid_pos=grid_pos,
                grid_rad=grid_rad,
                grid_head=grid_head,
                grid_next=grid_next,
                grid_d=grid_d,
                grid_n_vec=n_vec,
                rad_cand=radio,
                padre_idx=padre_elegido,
                n_intentos=n_intentos,
                periodic=periodic,
                L_box=L_box,
            )

            if nueva_pos[0] > -1e8:
                p_idx_new = grid_count
                grid_pos[p_idx_new] = nueva_pos
                grid_rad[p_idx_new] = radio

                c_ix = min(int(nueva_pos[0] / grid_d[0]), n_vec[0] - 1)
                c_iy = min(int(nueva_pos[1] / grid_d[1]), n_vec[1] - 1)
                c_iz = min(int(nueva_pos[2] / grid_d[2]), n_vec[2] - 1)
                c_id = int(c_ix + n_vec[0] * (c_iy + n_vec[1] * c_iz))

                grid_next[p_idx_new] = grid_head[c_id]
                grid_head[c_id] = p_idx_new
                grid_count += 1

                _splat_particle_jit(F, nueva_pos, radio, h, n_voxels, sigma,
                                    periodic, L)

                padres_activos[n_padres] = p_idx_new
                n_padres += 1
                colocada = True
            else:
                padres_activos[idx_mejor_lista] = padres_activos[n_padres - 1]
                n_padres -= 1

        if not colocada:
            break

    return grid_pos[:grid_count], F


# =============================================================================
# 6. Seleccion O(log N) mediante Lazy Min-Heap
# =============================================================================

@njit
def _heap_push_jit(heap_dens, heap_idxs, size, dens, p_idx):
    """Inserta (dens, p_idx) en un min-heap plano y devuelve el nuevo tamano."""
    i = size
    heap_dens[i] = dens
    heap_idxs[i] = p_idx

    while i > 0:
        padre = (i - 1) // 2
        if heap_dens[i] < heap_dens[padre]:
            tmp_d, tmp_idx = heap_dens[padre], heap_idxs[padre]
            heap_dens[padre], heap_idxs[padre] = heap_dens[i], heap_idxs[i]
            heap_dens[i], heap_idxs[i] = tmp_d, tmp_idx
            i = padre
        else:
            break
    return size + 1


@njit
def _heap_pop_jit(heap_dens, heap_idxs, size):
    """Extrae el minimo de un min-heap plano y devuelve (dens, idx, nuevo_size)."""
    if size == 0:
        return -1.0, -1, size
    min_dens, min_idx = heap_dens[0], heap_idxs[0]
    heap_dens[0], heap_idxs[0] = heap_dens[size - 1], heap_idxs[size - 1]
    nuevo_size = size - 1

    i = 0
    while True:
        hijo_izq = 2 * i + 1
        hijo_der = 2 * i + 2
        mejor = i

        if hijo_izq < nuevo_size and heap_dens[hijo_izq] < heap_dens[mejor]:
            mejor = hijo_izq
        if hijo_der < nuevo_size and heap_dens[hijo_der] < heap_dens[mejor]:
            mejor = hijo_der

        if mejor != i:
            tmp_d, tmp_idx = heap_dens[i], heap_idxs[i]
            heap_dens[i], heap_idxs[i] = heap_dens[mejor], heap_idxs[mejor]
            heap_dens[mejor], heap_idxs[mejor] = tmp_d, tmp_idx
            i = mejor
        else:
            break
    return min_dens, min_idx, nuevo_size


def generar_agregado_monodisperso_lazy_heap_jit(N_particulas, radio=0.5,
                                                L_box=15.0, n_voxels=60,
                                                sigma=0.5, n_intentos=32,
                                                periodic=(False, False, False)):
    """Motor monodisperso con seleccion de padre por Lazy Min-Heap.

    La densidad del campo F solo crece al insertar particulas. El heap guarda
    una densidad estimada; al extraer el minimo se compara con la densidad real
    actual y, si subio, se reinserta actualizada (seleccion perezosa).
    Devuelve (posiciones, F).
    """
    return _generar_lazy_heap_core(
        N_particulas, radio, L_box, n_voxels, sigma, n_intentos, periodic
    )


@njit
def _generar_lazy_heap_core(N_particulas, radio, L_box, n_voxels, sigma,
                            n_intentos, periodic):
    E_star = 70e9 / (2.0 * (1.0 - 0.17 ** 2))
    R_star_m = (radio * radio) / (radio + radio) * 1e-6
    delta_0 = (3.0 * R_star_m * (math.pi * 0.025 / E_star) ** 2) ** (1.0 / 3.0)
    d0 = radio + radio - delta_0 * 1e6
    h = L_box / n_voxels

    L = np.array([L_box, L_box, L_box], dtype=np.float64)
    L_cell = np.array(
        [2.0 * radio * 1.5, 2.0 * radio * 1.5, 2.0 * radio * 1.5],
        dtype=np.float64,
    )
    n_vec = np.floor(L / L_cell).astype(np.int32)
    grid_d = L / n_vec
    total_cells = int(n_vec[0] * n_vec[1] * n_vec[2])

    grid_head = np.full(total_cells, -1, dtype=np.int32)
    grid_next = np.full(N_particulas + 10, -1, dtype=np.int32)
    grid_pos = np.zeros((N_particulas + 10, 3), dtype=np.float64)
    grid_rad = np.zeros(N_particulas + 10, dtype=np.float64)
    grid_count = 0
    F = np.zeros((n_voxels, n_voxels, n_voxels), dtype=np.float64)

    heap_dens = np.zeros(N_particulas * 10, dtype=np.float64)
    heap_idxs = np.zeros(N_particulas * 10, dtype=np.int32)
    heap_size = 0

    centro = np.array([L_box / 2.0, L_box / 2.0, L_box / 2.0],
                      dtype=np.float64)
    grid_pos[0] = centro
    grid_rad[0] = radio

    ix = min(int(centro[0] / grid_d[0]), n_vec[0] - 1)
    iy = min(int(centro[1] / grid_d[1]), n_vec[1] - 1)
    iz = min(int(centro[2] / grid_d[2]), n_vec[2] - 1)
    cell_id = int(ix + n_vec[0] * (iy + n_vec[1] * iz))
    grid_head[cell_id] = 0
    grid_count += 1

    _splat_particle_jit(F, centro, radio, h, n_voxels, sigma, periodic, L)
    heap_size = _heap_push_jit(heap_dens, heap_idxs, heap_size, 0.0, 0)

    for step in range(1, N_particulas):
        colocada = False
        while not colocada and heap_size > 0:
            dens_estimada, padre_elegido, heap_size = _heap_pop_jit(
                heap_dens, heap_idxs, heap_size
            )

            pos_padre = grid_pos[padre_elegido]
            v_ix = int(pos_padre[0] / h) % n_voxels
            v_iy = int(pos_padre[1] / h) % n_voxels
            v_iz = int(pos_padre[2] / h) % n_voxels
            dens_real = F[v_ix, v_iy, v_iz]

            if abs(dens_real - dens_estimada) > 1e-8:
                heap_size = _heap_push_jit(
                    heap_dens, heap_idxs, heap_size, dens_real, padre_elegido
                )
                continue

            nueva_pos = _proponer_candidata_jit(
                pos_padre, d0, F, h, n_voxels, grid_pos, grid_rad, grid_head,
                grid_next, grid_d, n_vec, radio, padre_elegido, n_intentos,
                periodic, L_box,
            )

            if nueva_pos[0] > -1e8:
                p_idx_new = grid_count
                grid_pos[p_idx_new] = nueva_pos
                grid_rad[p_idx_new] = radio

                c_ix = min(int(nueva_pos[0] / grid_d[0]), n_vec[0] - 1)
                c_iy = min(int(nueva_pos[1] / grid_d[1]), n_vec[1] - 1)
                c_iz = min(int(nueva_pos[2] / grid_d[2]), n_vec[2] - 1)
                c_id = int(c_ix + n_vec[0] * (c_iy + n_vec[1] * c_iz))

                grid_next[p_idx_new] = grid_head[c_id]
                grid_head[c_id] = p_idx_new
                grid_count += 1

                _splat_particle_jit(F, nueva_pos, radio, h, n_voxels, sigma,
                                    periodic, L)
                heap_size = _heap_push_jit(
                    heap_dens, heap_idxs, heap_size, dens_real, padre_elegido
                )

                v_ix_new = int(nueva_pos[0] / h) % n_voxels
                v_iy_new = int(nueva_pos[1] / h) % n_voxels
                v_iz_new = int(nueva_pos[2] / h) % n_voxels
                heap_size = _heap_push_jit(
                    heap_dens, heap_idxs, heap_size,
                    F[v_ix_new, v_iy_new, v_iz_new], p_idx_new,
                )
                colocada = True

        if not colocada:
            break

    return grid_pos[:grid_count], F


class LazyParentHeap:
    """Version pedagogica en Python puro del Lazy Min-Heap (con heapq)."""

    def __init__(self):
        import heapq

        self._heapq = heapq
        self.heap = []

    def push_parent(self, p_idx, densidad):
        self._heapq.heappush(self.heap, (densidad, p_idx))

    def pop_best_parent(self, F, grid_pos, h, n_voxels):
        while len(self.heap) > 0:
            densidad_guardada, p_idx = self._heapq.heappop(self.heap)

            pos_p = grid_pos[p_idx]
            ix = int(pos_p[0] / h) % n_voxels
            iy = int(pos_p[1] / h) % n_voxels
            iz = int(pos_p[2] / h) % n_voxels
            densidad_real = F[ix, iy, iz]

            if np.isclose(densidad_real, densidad_guardada, atol=1e-8):
                return p_idx

            self._heapq.heappush(self.heap, (densidad_real, p_idx))

        return None
