import numpy as np
import math
import random
from numba import njit

# Correccion analitica de la truncacion gaussiana a 3 sigma: 1/P_3(3).
NORM_3SIGMA = 1.03017473

# =============================================================================
# 1. FÍSICA DE CONTACTO COHESIVO (JKR / DMT)
# =============================================================================

def calcular_propiedades_efectivas(Y, nu, R1_um, R2_um):
    """Calcula el módulo elástico efectivo E* [Pa] y el radio equivalente R* [m]."""
    E_star = Y / (2.0 * (1.0 - nu**2))
    R_star_um = (R1_um * R2_um) / (R1_um + R2_um)
    return E_star, R_star_um * 1e-6

@njit
def _d0_jit(r1, r2, Y, nu, gamma, k):
    """Distancia de equilibrio JKR/DMT para un par de radios [um].

    Núcleo numérico único: lo usan el bucle de crecimiento y la función
    Python `distancia_equilibrio`. Se compila para poder llamarlo dentro de
    código Numba y para que (r1, r2) pueda ser un par continuo.
    """
    E_star = Y / (2.0 * (1.0 - nu * nu))
    R_star = (r1 * r2) / (r1 + r2) * 1e-6          # m
    delta_0 = (k * R_star * (math.pi * gamma / E_star) ** 2) ** (1.0 / 3.0)
    delta_0_um = delta_0 * 1e6
    return r1 + r2 - delta_0_um, delta_0_um

def distancia_equilibrio(R1_um, R2_um, Y=70e9, nu=0.17, gamma=0.025, modelo="jkr"):
    """Calcula la distancia de equilibrio d_0 [um] y el solapamiento estático delta_0 [um]."""
    k = 3 if modelo.lower() == "jkr" else 9
    return _d0_jit(float(R1_um), float(R2_um), float(Y), float(nu), float(gamma), k)

# =============================================================================
# 2. DETECCIÓN ESPACIAL ACELERADA POR NUMBA
# =============================================================================

@njit
def _coord_to_cell_jit(pos, d, n_vec):
    """Asigna un punto 3D al ID unidimensional de celda en la grilla."""
    ix = min(int(pos[0] / d[0]), n_vec[0] - 1)
    iy = min(int(pos[1] / d[1]), n_vec[1] - 1)
    iz = min(int(pos[2] / d[2]), n_vec[2] - 1)
    return int(ix + n_vec[0] * (iy + n_vec[1] * iz))

@njit
def _check_overlap_jit(pos_cand, pos, rad, head, next_particle, L, rad_cand, d, n_vec, parent_idx=-1, delta_tol=1e-4, periodic=(True, True, False)):
    """Comprobación de colisiones O(1) en las 27 celdas vecinas con condiciones de contorno."""
    ix = min(int(pos_cand[0] / d[0]), n_vec[0] - 1)
    iy = min(int(pos_cand[1] / d[1]), n_vec[1] - 1)
    iz = min(int(pos_cand[2] / d[2]), n_vec[2] - 1)

    for dz in range(iz - 1, iz + 2):
        if not periodic[2]:
            if dz < 0 or dz >= n_vec[2]: continue
            cz = dz
        else:
            cz = dz % int(n_vec[2])

        for dy in range(iy - 1, iy + 2):
            if not periodic[1]:
                if dy < 0 or dy >= n_vec[1]: continue
                cy = dy
            else:
                cy = dy % int(n_vec[1])

            for dx in range(ix - 1, ix + 2):
                if not periodic[0]:
                    if dx < 0 or dx >= n_vec[0]: continue
                    cx = dx
                else:
                    cx = dx % int(n_vec[0])

                cell_id = int(cx + n_vec[0] * (cy + n_vec[1] * cz))
                j = head[cell_id]
                while j != -1:
                    if j != parent_idx:
                        ddx = pos_cand[0] - pos[j, 0]
                        if periodic[0]:
                            if ddx > L[0] * 0.5: ddx -= L[0]
                            elif ddx < -L[0] * 0.5: ddx += L[0]

                        ddy = pos_cand[1] - pos[j, 1]
                        if periodic[1]:
                            if ddy > L[1] * 0.5: ddy -= L[1]
                            elif ddy < -L[1] * 0.5: ddy += L[1]

                        ddz = pos_cand[2] - pos[j, 2]
                        if periodic[2]:
                            if ddz > L[2] * 0.5: ddz -= L[2]
                            elif ddz < -L[2] * 0.5: ddz += L[2]

                        dist_square = ddx*ddx + ddy*ddy + ddz*ddz
                        min_dist = rad_cand + rad[j] - delta_tol
                        if dist_square < min_dist * min_dist:
                            return True
                    j = next_particle[j]
    return False

class LinkedCellGrid:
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

    def check_overlap(self, pos_cand, rad_cand, parent_idx=-1, delta_tol=1e-4, periodic=(True, True, False)):
        return _check_overlap_jit(
            pos_cand, self.pos, self.rad, self.head, self.next_particle,
            self.d * self.n_vec, rad_cand, self.d, self.n_vec, parent_idx, delta_tol, periodic
        )

# =============================================================================
# 3. KERNEL DE DENSIDAD CONTINUA (SPLATTING JIT)
# =============================================================================

@njit
def _splat_particle_jit(F, pos, radius, h, ng, c_sigma, periodic, L, peso):
    """Inyecta el aporte de densidad gaussiana de un grano en el campo F tridimensional.

    sigma_i = c_sigma * radius: cada grano y cada ghost usan su propio ancho.
    La normalizacion de truncacion a 3 sigma se aplica por particula, de modo
    que la integral discreta de cada kernel aproxima su volumen geometrico.

    `peso` multiplica el aporte: +1 suma, -1 resta (para quitar ghosts sin
    duplicar la grilla).
    """
    x, y, z = pos[0], pos[1], pos[2]
    V = (4.0 / 3.0) * math.pi * (radius**3)
    sigma = c_sigma * radius

    r_cut = 3.0 * sigma
    r_cut2 = r_cut * r_cut
    inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)
    pref = 1.0 / ((2.0 * math.pi * sigma * sigma) ** 1.5)

    Rx = math.ceil(r_cut / h[0])
    Ry = math.ceil(r_cut / h[1])
    Rz = math.ceil(r_cut / h[2])
    ix = math.floor(x / h[0])
    iy = math.floor(y / h[1])
    iz = math.floor(z / h[2])

    for a in range(-Rx, Rx + 1):
        kx = ix + a
        if not periodic[0]:
            if kx < 0 or kx >= ng[0]: continue
            kx_wrapped = kx
        else:
            kx_wrapped = kx % ng[0]

        for b in range(-Ry, Ry + 1):
            ky = iy + b
            if not periodic[1]:
                if ky < 0 or ky >= ng[1]: continue
                ky_wrapped = ky
            else:
                ky_wrapped = ky % ng[1]

            for c in range(-Rz, Rz + 1):
                kz = iz + c
                if not periodic[2]:
                    if kz < 0 or kz >= ng[2]: continue
                    kz_wrapped = kz
                else:
                    kz_wrapped = kz % ng[2]

                x_vox = (kx + 0.5) * h[0]
                y_vox = (ky + 0.5) * h[1]
                z_vox = (kz + 0.5) * h[2]

                dx = x_vox - x
                dy = y_vox - y
                dz = z_vox - z

                if periodic[0]:
                    if dx > L[0] * 0.5: dx -= L[0]
                    elif dx < -L[0] * 0.5: dx += L[0]
                if periodic[1]:
                    if dy > L[1] * 0.5: dy -= L[1]
                    elif dy < -L[1] * 0.5: dy += L[1]
                if periodic[2]:
                    if dz > L[2] * 0.5: dz -= L[2]
                    elif dz < -L[2] * 0.5: dz += L[2]

                dist2 = dx*dx + dy*dy + dz*dz
                if dist2 <= r_cut2:
                    F[kx_wrapped, ky_wrapped, kz_wrapped] += peso * NORM_3SIGMA * V * pref * math.exp(-dist2 * inv_2sigma2)

# =============================================================================
# 4. MIN-HEAP PLANO Y ESTRUCTURA LAZY JIT
# =============================================================================

@njit
def _heap_push_jit(heap_dens, heap_idxs, size, dens, p_idx):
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
    if size == 0: return -1.0, -1, size
    min_dens, min_idx = heap_dens[0], heap_idxs[0]
    heap_dens[0], heap_idxs[0] = heap_dens[size - 1], heap_idxs[size - 1]
    nuevo_size = size - 1
    i = 0
    while True:
        hijo_izq = 2 * i + 1
        hijo_der = 2 * i + 2
        mejor = i
        if hijo_izq < nuevo_size and heap_dens[hijo_izq] < heap_dens[mejor]: mejor = hijo_izq
        if hijo_der < nuevo_size and heap_dens[hijo_der] < heap_dens[mejor]: mejor = hijo_der
        if mejor != i:
            tmp_d, tmp_idx = heap_dens[i], heap_idxs[i]
            heap_dens[i], heap_idxs[i] = heap_dens[mejor], heap_idxs[mejor]
            heap_dens[mejor], heap_idxs[mejor] = tmp_d, tmp_idx
            i = mejor
        else:
            break
    return min_dens, min_idx, nuevo_size

# =============================================================================

@njit
def _proponer_candidata_confinada_jit(padre_pos, d0, F, h, ng, grid_pos, grid_rad, grid_head, grid_next, grid_d, grid_n_vec, rad_cand, centro_agg, R_agg, padre_idx=-1, n_intentos=16, T=1):
    """Propone una posición de contacto entre las candidatas válidas.

    Cada candidata i recibe un peso w_i = exp(-(rho_i - rho_min)/T) y se
    elige una por ruleta (CDF inversa). T es adimensional y se mide en las
    mismas unidades que F (fracción de volumen sólido). T -> 0 recupera el
    argmin; T -> inf da selección uniforme.
    """
    L = grid_d * grid_n_vec
    cand_pos = np.empty((n_intentos, 3), dtype=np.float64)
    cand_rho = np.empty(n_intentos, dtype=np.float64)
    n_cand = 0

    for _ in range(n_intentos):
        z = random.uniform(-1.0, 1.0)
        phi = random.uniform(0.0, 2.0 * math.pi)
        r_perp = math.sqrt(1.0 - z*z)
        u = np.array([r_perp * math.cos(phi), r_perp * math.sin(phi), z], dtype=np.float64)

        pos_propuesta = padre_pos + d0 * u

        dist_centro = math.sqrt((pos_propuesta[0]-centro_agg[0])**2 + (pos_propuesta[1]-centro_agg[1])**2 + (pos_propuesta[2]-centro_agg[2])**2)
        if dist_centro > (R_agg - rad_cand):
            continue

        if _check_overlap_jit(pos_propuesta, grid_pos, grid_rad, grid_head, grid_next, L, rad_cand, grid_d, grid_n_vec, padre_idx, 0.0, (False, False, False)):
            continue

        ix = int(math.floor(pos_propuesta[0] / h))
        iy = int(math.floor(pos_propuesta[1] / h))
        iz = int(math.floor(pos_propuesta[2] / h))

        if ix < 0 or ix >= ng or iy < 0 or iy >= ng or iz < 0 or iz >= ng:
            continue

        cand_pos[n_cand, 0] = pos_propuesta[0]
        cand_pos[n_cand, 1] = pos_propuesta[1]
        cand_pos[n_cand, 2] = pos_propuesta[2]
        cand_rho[n_cand] = F[ix, iy, iz]
        n_cand += 1

    if n_cand == 0:
        return np.array([-1e9, -1e9, -1e9], dtype=np.float64)

    if T <= 0.0:
        T = 1e-12

    rho_min = cand_rho[0]
    for i in range(1, n_cand):
        if cand_rho[i] < rho_min:
            rho_min = cand_rho[i]

    total = 0.0
    for i in range(n_cand):
        w = math.exp(-(cand_rho[i] - rho_min) / T)
        cand_rho[i] = w
        total += w

    if total <= 0.0:
        elegido = random.randint(0, n_cand - 1)
    else:
        u_r = random.uniform(0.0, total)
        acum = 0.0
        elegido = n_cand - 1
        for i in range(n_cand):
            acum += cand_rho[i]
            if u_r <= acum:
                elegido = i
                break

    return cand_pos[elegido].copy()

# =============================================================================
# 5. GEOMETRÍA DE FRONTERA (FIBONACCI GHOST GRAINS)
# =============================================================================

def generar_ghost_grains_esfera(centro, R_agg, radio_grano, cobertura=0.75):
    """Distribuye uniformemente ghost grains en una cáscara usando Fibonacci."""
    R_shell = R_agg + radio_grano
    N_ghost = int(4.0 * (R_agg / radio_grano) ** 2 * cobertura)
    pos_ghosts = np.zeros((N_ghost, 3), dtype=np.float64)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))

    for i in range(N_ghost):
        y = 1.0 - (2.0 * i + 1.0) / N_ghost
        r_perp = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * i
        x = r_perp * math.cos(theta)
        z = r_perp * math.sin(theta)
        pos_ghosts[i] = centro + R_shell * np.array([x, y, z])
    return pos_ghosts

# =============================================================================
# 6. MOTOR DE ENSAMBLAJE DE AGREGADOS ESFÉRICOS
# =============================================================================

@njit
def _fijar_semilla_jit(seed):
    """Fija los generadores pseudoaleatorios internos de Numba."""
    random.seed(seed)
    np.random.seed(seed)


@njit
def _reconstruir_heap_jit(grid_pos, F, h, ng, heap_dens, heap_idxs, count):
    """Reconstruye el heap con todos los granos colocados.

    Se usa cuando el heap se agota en una fase: recupera los padres que fueron
    descartados por no encontrar candidata, sin reiniciar el agregado.
    """
    size = 0
    for idx in range(count):
        ix = int(grid_pos[idx, 0] / h) % ng
        iy = int(grid_pos[idx, 1] / h) % ng
        iz = int(grid_pos[idx, 2] / h) % ng
        size = _heap_push_jit(heap_dens, heap_idxs, size, F[ix, iy, iz], idx)
    return size


def generar_agregado_esferico_produccion(
    N_s,
    N_l,
    r_s=0.4,
    r_l=1.6,
    R_agg=30.0,
    c_sigma=1.25,
    n_intentos=32,
    cobertura_ghosts=1.0,
    T=1e-2,
    Y=70e9,
    nu=0.17,
    gamma=0.025,
    seed=None,
):
    """Genera un agregado esférico bisdisperso en dos fases.

    Fase 1: semilla grande + N_l granos grandes (esqueleto).
    Fase 2: N_s granos chicos sobre el esqueleto.

    En cada fase el radio de la candidata es fijo y se usa `_d0_jit` para el
    par padre-candidata. Los vecinos no-padre se controlan con contacto duro
    (delta_tol = 0).

    Suavizado por grano: sigma_i = c_sigma * r_i. La normalizacion de
    truncacion a 3 sigma se aplica dentro de `_splat_particle_jit`, por
    particula y por ghost.

    Si `seed` no es None, fija los generadores pseudoaleatorios de Python,
    NumPy y Numba para obtener realizaciones 100 % reproducibles (incluidos
    los ghosts).

    F se construye con granos reales + ghosts durante el crecimiento (el heap
    necesita ver la capa externa). Al final se restan los ghosts, de modo que
    el F devuelto contiene solo granos reales. El volumen de los ghosts se
    suma aparte al verificar la conservación total.

    Devuelve (F, pos, rad, ghosts, centro).
    """
    if seed is not None:
        s = int(seed)
        random.seed(s)
        np.random.seed(s)
        _fijar_semilla_jit(s)

    N_total = int(N_s + N_l)
    r_max = max(r_s, r_l)

    margen_caja = max(4.0, 3.0 * c_sigma - 1.0) * r_max
    L_box = 2.0 * (R_agg + margen_caja)
    centro = np.array([L_box / 2.0, L_box / 2.0, L_box / 2.0], dtype=np.float64)

    n_voxels = int(L_box / (0.5 * r_s))
    h = L_box / n_voxels
    h_vec = (h, h, h)
    ng_vec = (n_voxels, n_voxels, n_voxels)
    L_vec = (L_box, L_box, L_box)

    # Ghosts: cascara fija, cobertura por area
    r_g = r_l
    R_shell = R_agg + r_g
    N_ghost_max = int(4.0 * (R_agg / r_g) ** 2 * cobertura_ghosts)
    ghost_pos = np.zeros((N_ghost_max, 3), dtype=np.float64)
    n_ghost = 0

    capacidad = N_total + 50
    grid = LinkedCellGrid(
        box_size=L_vec,
        cell_size=2.0 * r_max * 1.5,
        max_particles=capacidad,
    )
    F = np.zeros((n_voxels, n_voxels, n_voxels), dtype=np.float64)

    # Semilla grande: inicia el esqueleto.
    p0 = grid.insert_particle(centro, r_l)
    _splat_particle_jit(F, centro, r_l, h_vec, ng_vec, c_sigma,
                        (False, False, False), L_vec, 1.0)

    heap_dens = np.zeros(capacidad * 10, dtype=np.float64)
    heap_idxs = np.zeros(capacidad * 10, dtype=np.int32)
    heap_size = _heap_push_jit(heap_dens, heap_idxs, 0, 0.0, p0)

    n_l_col = 1
    n_s_col = 0
    fase = 1
    ultimo_reseed = -1

    while (n_l_col < N_l) or (n_s_col < N_s):
        if fase == 1:
            r_cand = r_l
            pendientes = N_l - n_l_col
        else:
            r_cand = r_s
            pendientes = N_s - n_s_col

        if pendientes <= 0:
            if fase == 1:
                fase = 2
                # Pasar a chicos: recuperar todos los grandes como padres.
                heap_size = _reconstruir_heap_jit(
                    grid.pos, F, h, n_voxels, heap_dens, heap_idxs, grid.count
                )
                ultimo_reseed = n_l_col + n_s_col
                continue
            break

        if heap_size == 0:
            total_colocados = n_l_col + n_s_col
            if total_colocados == ultimo_reseed:
                break  # una pasada completa sin colocar nada
            ultimo_reseed = total_colocados
            heap_size = _reconstruir_heap_jit(
                grid.pos, F, h, n_voxels, heap_dens, heap_idxs, grid.count
            )
            if heap_size == 0:
                break

        dens_estimada, padre_elegido, heap_size = _heap_pop_jit(
            heap_dens, heap_idxs, heap_size
        )

        pos_padre = grid.pos[padre_elegido]
        v_ix = int(pos_padre[0] / h) % n_voxels
        v_iy = int(pos_padre[1] / h) % n_voxels
        v_iz = int(pos_padre[2] / h) % n_voxels
        dens_real = F[v_ix, v_iy, v_iz]

        if abs(dens_real - dens_estimada) > 1e-8:
            heap_size = _heap_push_jit(
                heap_dens, heap_idxs, heap_size, dens_real, padre_elegido
            )
            continue

        r_padre = grid.rad[padre_elegido]
        d0, _delta0 = _d0_jit(
            float(r_padre), float(r_cand), float(Y), float(nu), float(gamma), 3
        )

        nueva_pos = _proponer_candidata_confinada_jit(
            pos_padre, d0, F, h, n_voxels, grid.pos, grid.rad, grid.head,
            grid.next_particle, grid.d, grid.n_vec, r_cand, centro, R_agg,
            padre_elegido, n_intentos, T,
        )

        if nueva_pos[0] > -1e8:
            p_nuevo = grid.insert_particle(nueva_pos, r_cand)
            _splat_particle_jit(F, nueva_pos, r_cand, h_vec, ng_vec, c_sigma,
                                (False, False, False), L_vec, 1.0)
            if fase == 1:
                n_l_col += 1
            else:
                n_s_col += 1

            # Ghost al alcanzar el borde
            dist_centro = math.sqrt(
                (nueva_pos[0] - centro[0]) ** 2
                + (nueva_pos[1] - centro[1]) ** 2
                + (nueva_pos[2] - centro[2]) ** 2
            )
            if n_ghost < N_ghost_max and dist_centro >= (R_agg - r_cand - h):
                ux = (nueva_pos[0] - centro[0]) / dist_centro
                uy = (nueva_pos[1] - centro[1]) / dist_centro
                uz = (nueva_pos[2] - centro[2]) / dist_centro
                gpos = centro + R_shell * np.array([ux, uy, uz], dtype=np.float64)
                if n_ghost == 0 or np.min(
                    np.linalg.norm(ghost_pos[:n_ghost] - gpos, axis=1)
                ) >= 2.0 * r_g:
                    ghost_pos[n_ghost] = gpos
                    _splat_particle_jit(F, gpos, r_g, h_vec, ng_vec, c_sigma,
                                        (False, False, False), L_vec, 1.0)
                    n_ghost += 1

            # Re-ingresar padre e ingresar nuevo grano (lazy heap)
            heap_size = _heap_push_jit(
                heap_dens, heap_idxs, heap_size, dens_real, padre_elegido
            )
            v_ix_new = int(nueva_pos[0] / h) % n_voxels
            v_iy_new = int(nueva_pos[1] / h) % n_voxels
            v_iz_new = int(nueva_pos[2] / h) % n_voxels
            heap_size = _heap_push_jit(
                heap_dens, heap_idxs, heap_size,
                F[v_ix_new, v_iy_new, v_iz_new], p_nuevo,
            )
        # Si falla, el padre se descarta; el reseed lo recupera.

    # Devolver F con solo granos reales: restar la contribucion de los ghosts.
    for i in range(n_ghost):
        _splat_particle_jit(F, ghost_pos[i], r_g, h_vec, ng_vec, c_sigma,
                            (False, False, False), L_vec, -1.0)

    return (
        F,
        grid.pos[:grid.count].copy(),
        grid.rad[:grid.count].copy(),
        ghost_pos[:n_ghost].copy(),
        centro,
    )
