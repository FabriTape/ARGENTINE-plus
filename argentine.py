"""Generador monodisperso cohesivo y primitivas JIT optimizadas.

Incluye física de contacto JKR/DMT, grilla Linked-Cell, splatting gaussiano
separable 1D (float32 vectorizable) y Bucket Queue O(1) (algoritmo de Dial).
"""

import heapq
import math
import random

import numpy as np
from numba import njit

Y = 70e9          # Módulo de Young [Pa] (sílice)
NU = 0.17         # Coeficiente de Poisson
GAMMA = 0.025     # Energía superficial [J/m^2]
NORM_3SIGMA = 1.03017473  # Corrección analítica de truncación gaussiana a 3 sigma


def calcular_propiedades_efectivas(Y, nu, R1_um, R2_um):
    """Módulo efectivo E* [Pa] y radio efectivo R* [m] para un par (µm)."""
    return Y / (2.0 * (1.0 - nu**2)), (R1_um * R2_um) / (R1_um + R2_um) * 1e-6


@njit(inline="always")
def _clamp(i, n):
    return 0 if i < 0 else (n - 1 if i >= n else i)


@njit(inline="always")
def _d0_jit(r1, r2, Y, nu, gamma, k):
    """Distancia de equilibrio d_0 y solapamiento delta_0 [µm] (JKR k=3, DMT k=9)."""
    E_star = Y / (2.0 * (1.0 - nu * nu))
    R_star = (r1 * r2) / (r1 + r2) * 1e-6
    delta_0_um = ((k * R_star * (math.pi * gamma / E_star) ** 2) ** (1.0 / 3.0)) * 1e6
    return r1 + r2 - delta_0_um, delta_0_um


def distancia_equilibrio(R1_um, R2_um, Y=Y, nu=NU, gamma=GAMMA, modelo="jkr"):
    """Calcula la distancia de equilibrio d_0 [µm] y el solapamiento estático delta_0 [µm]."""
    k = 3 if modelo.lower() == "jkr" else 9
    return _d0_jit(float(R1_um), float(R2_um), float(Y), float(nu), float(gamma), k)


# =============================================================================
# Grilla Linked-Cell O(1)
# =============================================================================

@njit(inline="always")
def _coord_to_cell_jit(pos, d, n_vec):
    ix = _clamp(int(pos[0] / d[0]), int(n_vec[0]))
    iy = _clamp(int(pos[1] / d[1]), int(n_vec[1]))
    iz = _clamp(int(pos[2] / d[2]), int(n_vec[2]))
    return int(ix + n_vec[0] * (iy + n_vec[1] * iz))


@njit(fastmath=True)
def _check_overlap_jit(pos_cand, pos, rad, head, next_particle, L, rad_cand,
                       d, n_vec, parent_idx=-1, delta_tol=1e-4,
                       periodic=(True, True, False)):
    """Chequea solapamiento en 27 celdas vecinas con imagen mínima (PBC)."""
    nx, ny, nz = int(n_vec[0]), int(n_vec[1]), int(n_vec[2])
    ix = _clamp(int(pos_cand[0] / d[0]), nx)
    iy = _clamp(int(pos_cand[1] / d[1]), ny)
    iz = _clamp(int(pos_cand[2] / d[2]), nz)
    hx, hy, hz = L[0] * 0.5, L[1] * 0.5, L[2] * 0.5
    p0, p1, p2 = periodic[0], periodic[1], periodic[2]
    cx0, cy0, cz0 = pos_cand[0], pos_cand[1], pos_cand[2]

    z0 = iz - 1 if p2 else (0 if iz == 0 else iz - 1)
    z1 = iz + 2 if p2 else (nz if iz + 2 > nz else iz + 2)
    y0 = iy - 1 if p1 else (0 if iy == 0 else iy - 1)
    y1 = iy + 2 if p1 else (ny if iy + 2 > ny else iy + 2)
    x0 = ix - 1 if p0 else (0 if ix == 0 else ix - 1)
    x1 = ix + 2 if p0 else (nx if ix + 2 > nx else ix + 2)

    for dz in range(z0, z1):
        cz = dz % nz if p2 else dz
        for dy in range(y0, y1):
            cy = dy % ny if p1 else dy
            base = nx * (cy + ny * cz)
            for dx in range(x0, x1):
                cx = dx % nx if p0 else dx
                j = head[base + cx]
                while j != -1:
                    if j != parent_idx:
                        ddx = cx0 - pos[j, 0]
                        if p0:
                            if ddx > hx:
                                ddx -= L[0]
                            elif ddx < -hx:
                                ddx += L[0]
                        ddy = cy0 - pos[j, 1]
                        if p1:
                            if ddy > hy:
                                ddy -= L[1]
                            elif ddy < -hy:
                                ddy += L[1]
                        ddz = cz0 - pos[j, 2]
                        if p2:
                            if ddz > hz:
                                ddz -= L[2]
                            elif ddz < -hz:
                                ddz += L[2]
                        md = rad_cand + rad[j] - delta_tol
                        if ddx * ddx + ddy * ddy + ddz * ddz < md * md:
                            return True
                    j = next_particle[j]
    return False


class LinkedCellGrid:
    """Grilla Linked-Cell con arreglos planos head/next (O(1))."""

    def __init__(self, box_size, cell_size, max_particles):
        L = np.asarray(box_size, dtype=np.float64)
        self.n_vec = np.maximum(1, np.floor(L / np.asarray(cell_size, dtype=np.float64)).astype(np.int32))
        self.d = L / self.n_vec
        self.head = np.full(int(np.prod(self.n_vec)), -1, dtype=np.int32)
        self.next_particle = np.full(max_particles, -1, dtype=np.int32)
        self.pos = np.zeros((max_particles, 3), dtype=np.float64)
        self.rad = np.zeros(max_particles, dtype=np.float64)
        self.count = 0

    def coord_to_cell(self, pos):
        return _coord_to_cell_jit(np.asarray(pos, dtype=np.float64), self.d, self.n_vec)

    def insert_particle(self, pos, radius):
        p_idx = self.count
        self.pos[p_idx] = pos
        self.rad[p_idx] = radius
        cid = self.coord_to_cell(pos)
        self.next_particle[p_idx] = self.head[cid]
        self.head[cid] = p_idx
        self.count += 1
        return p_idx

    def check_overlap(self, pos_cand, rad_cand, parent_idx=-1, delta_tol=1e-4,
                      periodic=(True, True, False)):
        return _check_overlap_jit(
            np.asarray(pos_cand, dtype=np.float64), self.pos, self.rad, self.head,
            self.next_particle, self.d * self.n_vec, float(rad_cand), self.d,
            self.n_vec, parent_idx, float(delta_tol), periodic,
        )


# =============================================================================
# Splatting gaussiano separable 1D (truncado a 3 sigma)
# =============================================================================

@njit(fastmath=True)
def _splat_core_jit(F, pos, radius, h, ng, c_sigma, periodic, peso, ex, ey, ez, dx2, dy2):
    """Inyecta aporte gaussiano 3D separable 1D (float32 AVX2, cero allocs)."""
    x, y, z = pos[0], pos[1], pos[2]
    sigma = c_sigma * radius
    r_cut = 3.0 * sigma
    r_cut2 = r_cut * r_cut
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    V = (4.0 / 3.0) * math.pi * (radius ** 3)
    coeff = peso * NORM_3SIGMA * V / ((2.0 * math.pi * sigma * sigma) ** 1.5)

    hx, hy, hz = h[0], h[1], h[2]
    ngx, ngy, ngz = int(ng[0]), int(ng[1]), int(ng[2])
    Rx, Ry, Rz = int(math.ceil(r_cut / hx)), int(math.ceil(r_cut / hy)), int(math.ceil(r_cut / hz))
    ix, iy, iz = int(math.floor(x / hx)), int(math.floor(y / hy)), int(math.floor(z / hz))

    for a in range(-Rx, Rx + 1):
        d2 = ((ix + a + 0.5) * hx - x) ** 2
        dx2[a + Rx] = d2
        ex[a + Rx] = math.exp(-d2 * inv_2s2)
    for b in range(-Ry, Ry + 1):
        d2 = ((iy + b + 0.5) * hy - y) ** 2
        dy2[b + Ry] = d2
        ey[b + Ry] = math.exp(-d2 * inv_2s2)
    for c in range(-Rz, Rz + 1):
        d2 = ((iz + c + 0.5) * hz - z) ** 2
        ez[c + Rz] = math.exp(-d2 * inv_2s2)

    p0, p1, p2 = periodic[0], periodic[1], periodic[2]
    for a in range(-Rx, Rx + 1):
        rem_x = r_cut2 - dx2[a + Rx]
        if rem_x < 0.0:
            continue
        kx = ix + a
        if not p0:
            if kx < 0 or kx >= ngx:
                continue
            kx_w = kx
        else:
            kx_w = kx % ngx
        cx_val = coeff * ex[a + Rx]

        for b in range(-Ry, Ry + 1):
            rem_xy = rem_x - dy2[b + Ry]
            if rem_xy < 0.0:
                continue
            ky = iy + b
            if not p1:
                if ky < 0 or ky >= ngy:
                    continue
                ky_w = ky
            else:
                ky_w = ky % ngy
            cxy_val = cx_val * ey[b + Ry]

            half_z = math.sqrt(rem_xy)
            kz_lo = int(math.ceil((z - half_z) / hz - 0.5))
            kz_hi = int(math.floor((z + half_z) / hz - 0.5))
            if kz_lo < iz - Rz:
                kz_lo = iz - Rz
            if kz_hi > iz + Rz:
                kz_hi = iz + Rz
            if not p2:
                if kz_lo < 0:
                    kz_lo = 0
                if kz_hi >= ngz:
                    kz_hi = ngz - 1
                for kz in range(kz_lo, kz_hi + 1):
                    F[kx_w, ky_w, kz] += cxy_val * ez[kz - iz + Rz]
            elif kz_lo >= 0 and kz_hi < ngz:
                for kz in range(kz_lo, kz_hi + 1):
                    F[kx_w, ky_w, kz] += cxy_val * ez[kz - iz + Rz]
            else:
                for kz in range(kz_lo, kz_hi + 1):
                    F[kx_w, ky_w, kz % ngz] += cxy_val * ez[kz - iz + Rz]


@njit(fastmath=True)
def _splat_particle_jit(F, pos, radius, h, ng, c_sigma, periodic, L, peso):
    """Inyecta aporte gaussiano 3D separable 1D (3K llamadas a exp)."""
    r_cut = 3.0 * c_sigma * radius
    nx = 2 * int(math.ceil(r_cut / h[0])) + 1
    ny = 2 * int(math.ceil(r_cut / h[1])) + 1
    nz = 2 * int(math.ceil(r_cut / h[2])) + 1
    _splat_core_jit(
        F, pos, radius, h, ng, c_sigma, periodic, peso,
        np.empty(nx, dtype=np.float64), np.empty(ny, dtype=np.float64),
        np.empty(nz, dtype=np.float64), np.empty(nx, dtype=np.float64), np.empty(ny, dtype=np.float64),
    )


def splat_particle(F, pos, radius, h, ng, sigma, periodic=(True, True, False), L=(10.0, 10.0, 10.0)):
    """Wrapper Python sobre el kernel separable 1D."""
    c_sigma = float(sigma) / max(float(radius), 1e-12)
    _splat_particle_jit(
        F, np.asarray(pos, dtype=np.float64), float(radius),
        (float(h), float(h), float(h)), (int(ng), int(ng), int(ng)),
        c_sigma, periodic, L, 1.0 / NORM_3SIGMA,
    )


# =============================================================================
# Propuesta de candidata y Bucket Queue O(1) (Dial)
# =============================================================================

def muestrear_esfera_unitaria():
    """Vector unitario 3D uniforme."""
    z = random.uniform(-1.0, 1.0)
    phi = random.uniform(0.0, 2.0 * math.pi)
    rp = math.sqrt(1.0 - z * z)
    return np.array([rp * math.cos(phi), rp * math.sin(phi), z], dtype=np.float64)


def proponer_candidata(padre_pos, d0, F, h, ng, grid, rad_cand, padre_idx=-1,
                       n_intentos=16, periodic=(True, True, False), L=(10.0, 10.0, 10.0)):
    """Elige la posición candidata libre de menor densidad local."""
    mejor, min_d = None, float("inf")
    for _ in range(n_intentos):
        p = padre_pos + d0 * muestrear_esfera_unitaria()
        fuera = False
        for k in range(3):
            if periodic[k]:
                p[k] %= L[k]
            elif not (0.0 <= p[k] <= L[k]):
                fuera = True
                break
        if fuera or grid.check_overlap(p, rad_cand, parent_idx=padre_idx, delta_tol=1e-4, periodic=periodic):
            continue
        dens = float(F[int(p[0] // h) % ng, int(p[1] // h) % ng, int(p[2] // h) % ng])
        if dens < min_d:
            min_d, mejor = dens, p
    return mejor


@njit(fastmath=True)
def _proponer_candidata_jit(padre_pos, d0, F, h, ng, grid_pos, grid_rad,
                            grid_head, grid_next, grid_d, grid_n_vec, L,
                            rad_cand, padre_idx, n_intentos, periodic, L_box, pos_tmp):
    """Versión JIT sin asignaciones de memoria por intento."""
    bx, by, bz = -1e9, -1e9, -1e9
    min_d = 1e30
    inv_h = 1.0 / h

    for _ in range(n_intentos):
        z = random.uniform(-1.0, 1.0)
        phi = random.uniform(0.0, 2.0 * math.pi)
        rp = math.sqrt(max(0.0, 1.0 - z * z))
        px = padre_pos[0] + d0 * rp * math.cos(phi)
        py = padre_pos[1] + d0 * rp * math.sin(phi)
        pz = padre_pos[2] + d0 * z

        if periodic[0]:
            px %= L_box
        elif px < 0.0 or px > L_box:
            continue
        if periodic[1]:
            py %= L_box
        elif py < 0.0 or py > L_box:
            continue
        if periodic[2]:
            pz %= L_box
        elif pz < 0.0 or pz > L_box:
            continue

        pos_tmp[0], pos_tmp[1], pos_tmp[2] = px, py, pz
        if _check_overlap_jit(pos_tmp, grid_pos, grid_rad, grid_head, grid_next,
                              L, rad_cand, grid_d, grid_n_vec, padre_idx, 1e-4, periodic):
            continue

        dens = float(F[int(px * inv_h) % ng, int(py * inv_h) % ng, int(pz * inv_h) % ng])
        if dens < min_d:
            min_d = dens
            bx, by, bz = px, py, pz

    return bx, by, bz


@njit(inline="always")
def _bqueue_dens_to_bucket(dens, inv_bin, n_buckets):
    return _clamp(int(dens * inv_bin), n_buckets)


@njit(inline="always")
def _bqueue_push_jit(b_head, b_next, in_queue, min_bucket, q_size, p_idx, dens, inv_bin, n_buckets):
    if in_queue[p_idx] != 0:
        return min_bucket, q_size
    b = _bqueue_dens_to_bucket(dens, inv_bin, n_buckets)
    b_next[p_idx] = b_head[b]
    b_head[b] = p_idx
    in_queue[p_idx] = 1
    return (b if b < min_bucket else min_bucket), q_size + 1


@njit(inline="always")
def _bqueue_pop_jit(b_head, b_next, in_queue, min_bucket, q_size, n_buckets):
    if q_size == 0:
        return -1, -1, n_buckets, 0
    b = min_bucket
    while b < n_buckets and b_head[b] == -1:
        b += 1
    if b >= n_buckets:
        return -1, -1, n_buckets, 0
    p_idx = b_head[b]
    b_head[b] = b_next[p_idx]
    b_next[p_idx] = -1
    in_queue[p_idx] = 0
    return b, p_idx, b, q_size - 1


@njit(fastmath=True)
def _generar_lazy_heap_core(N_particulas, radio, L_box, n_voxels, sigma, n_intentos, periodic):
    d0, _ = _d0_jit(radio, radio, Y, NU, GAMMA, 3)
    h = L_box / n_voxels
    inv_h = 1.0 / h
    h_vec, ng_vec, L_vec = (h, h, h), (n_voxels, n_voxels, n_voxels), (L_box, L_box, L_box)
    c_sigma = sigma / radio

    L = np.array([L_box, L_box, L_box], dtype=np.float64)
    n_vec = np.maximum(1, np.floor(L / (2.0 * radio)).astype(np.int32))
    grid_d = L / n_vec
    grid_head = np.full(int(n_vec[0] * n_vec[1] * n_vec[2]), -1, dtype=np.int32)
    grid_next = np.full(N_particulas + 10, -1, dtype=np.int32)
    grid_pos = np.zeros((N_particulas + 10, 3), dtype=np.float64)
    grid_rad = np.full(N_particulas + 10, radio, dtype=np.float64)
    F = np.zeros((n_voxels, n_voxels, n_voxels), dtype=np.float32)

    n_buckets = 4096
    inv_bin = n_buckets / 2.0
    b_head = np.full(n_buckets, -1, dtype=np.int32)
    b_next = np.full(N_particulas + 10, -1, dtype=np.int32)
    in_queue = np.zeros(N_particulas + 10, dtype=np.uint8)
    pos_tmp = np.empty(3, dtype=np.float64)
    n_splat = 2 * int(math.ceil(3.0 * sigma / h)) + 2
    ex_b, ey_b = np.empty(n_splat, dtype=np.float64), np.empty(n_splat, dtype=np.float64)
    ez_b = np.empty(n_splat, dtype=np.float64)
    dx2_b, dy2_b = np.empty(n_splat, dtype=np.float64), np.empty(n_splat, dtype=np.float64)

    grid_pos[0, 0] = grid_pos[0, 1] = grid_pos[0, 2] = L_box * 0.5
    grid_head[_coord_to_cell_jit(grid_pos[0], grid_d, n_vec)] = 0
    grid_count = 1
    _splat_core_jit(F, grid_pos[0], radio, h_vec, ng_vec, c_sigma, periodic, 1.0, ex_b, ey_b, ez_b, dx2_b, dy2_b)
    min_bucket, q_size = _bqueue_push_jit(b_head, b_next, in_queue, n_buckets, 0, 0, 0.0, inv_bin, n_buckets)

    for _ in range(1, N_particulas):
        colocada = False
        while not colocada and q_size > 0:
            b_est, padre, min_bucket, q_size = _bqueue_pop_jit(
                b_head, b_next, in_queue, min_bucket, q_size, n_buckets
            )
            pp = grid_pos[padre]
            vx, vy, vz = int(pp[0] * inv_h) % n_voxels, int(pp[1] * inv_h) % n_voxels, int(pp[2] * inv_h) % n_voxels
            dens_real = float(F[vx, vy, vz])
            if _bqueue_dens_to_bucket(dens_real, inv_bin, n_buckets) > b_est:
                min_bucket, q_size = _bqueue_push_jit(
                    b_head, b_next, in_queue, min_bucket, q_size, padre, dens_real, inv_bin, n_buckets
                )
                continue

            nx_p, ny_p, nz_p = _proponer_candidata_jit(
                pp, d0, F, h, n_voxels, grid_pos, grid_rad, grid_head, grid_next,
                grid_d, n_vec, L, radio, padre, n_intentos, periodic, L_box, pos_tmp,
            )
            if nx_p > -1e8:
                p_new = grid_count
                grid_pos[p_new, 0], grid_pos[p_new, 1], grid_pos[p_new, 2] = nx_p, ny_p, nz_p
                cid = _coord_to_cell_jit(grid_pos[p_new], grid_d, n_vec)
                grid_next[p_new] = grid_head[cid]
                grid_head[cid] = p_new
                grid_count += 1

                _splat_core_jit(F, grid_pos[p_new], radio, h_vec, ng_vec, c_sigma, periodic, 1.0, ex_b, ey_b, ez_b, dx2_b, dy2_b)
                min_bucket, q_size = _bqueue_push_jit(
                    b_head, b_next, in_queue, min_bucket, q_size, padre, float(F[vx, vy, vz]), inv_bin, n_buckets
                )
                dn = float(F[int(nx_p * inv_h) % n_voxels, int(ny_p * inv_h) % n_voxels, int(nz_p * inv_h) % n_voxels])
                min_bucket, q_size = _bqueue_push_jit(
                    b_head, b_next, in_queue, min_bucket, q_size, p_new, dn, inv_bin, n_buckets
                )
                colocada = True
        if not colocada:
            break

    return grid_pos[:grid_count], F


def generar_agregado_monodisperso_lazy_heap_jit(N_particulas, radio=0.5, L_box=15.0, n_voxels=60,
                                                sigma=0.5, n_intentos=32, periodic=(False, False, False)):
    """Motor monodisperso optimizado con Bucket Queue O(1) y campo float32."""
    return _generar_lazy_heap_core(N_particulas, radio, L_box, n_voxels, sigma, n_intentos, periodic)


class LazyParentHeap:
    """Versión pedagógica en Python puro del Lazy Min-Heap (heapq)."""

    def __init__(self):
        self.heap = []

    def push_parent(self, p_idx, densidad):
        heapq.heappush(self.heap, (densidad, p_idx))

    def pop_best_parent(self, F, grid_pos, h, n_voxels):
        while self.heap:
            dens_guardada, p_idx = heapq.heappop(self.heap)
            p = grid_pos[p_idx]
            dens_real = float(F[int(p[0] / h) % n_voxels, int(p[1] / h) % n_voxels, int(p[2] / h) % n_voxels])
            if np.isclose(dens_real, dens_guardada, atol=1e-8):
                return p_idx
            heapq.heappush(self.heap, (dens_real, p_idx))
        return None
