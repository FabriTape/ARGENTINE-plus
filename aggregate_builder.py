"""Motor generalizado O(N) de generación de agregados granulares polidispersos.

Soporta cualquier dominio afín H (esfera, elipsoide, cubo, prisma, paralelepípedo
monoclínico/triclínico) en coordenadas fraccionales s in [0, 1)^3 con:
- Grilla Linked-Cell jerárquica por octavas de radio (O(log lambda))
- Splatting gaussiano 3D exacto en s (separable AVX2 en cajas ortogonales y
  cotas elipsoidales + recurrencia 2do orden vía Cholesky en cajas triclínicas)
- Bucket Queue O(1) (Dial) y selección térmica de Boltzmann
"""

from __future__ import annotations

import math
import random

import numpy as np
from numba import njit
from scipy.fft import irfftn, rfftn

from argentine import (
    NORM_3SIGMA,
    _bqueue_dens_to_bucket,
    _bqueue_pop_jit,
    _bqueue_push_jit,
    _clamp,
    _d0_jit,
)


# Constantes analíticas de sigma(r) = sqrt((a*r)^2 + b^2):
# - C_ALIAS: piso anti-aliasing en grilla discreta (error Poisson <= 1e-4 => c_h = sqrt(ln(6e4)/2)/pi)
C_ALIAS = math.sqrt(0.5 * math.log(6.0 / 1e-4)) / math.pi  # ~0.74659


def sigma_opt_params(phi_obj: float = 0.35, delta_ripple: float = 0.02, h_max: float = 0.0,
                     eps_alias: float = 1e-4) -> tuple[float, float]:
    """Devuelve (a, b) óptimos analíticos para sigma(r) = sqrt((a*r)^2 + b^2).

    - a: suprime el rizado de Fourier en bulk (<= delta_ripple) a empaquetamiento phi_obj.
    - b: acota el error de aliasing discreto de Poisson en la grilla h_max (<= eps_alias).
    """
    l_over_r = ((4.0 * math.pi) / (3.0 * max(float(phi_obj), 1e-6))) ** (1.0 / 3.0)
    a = l_over_r * math.sqrt(0.5 * math.log(6.0 / max(float(delta_ripple), 1e-12))) / math.pi
    b = (math.sqrt(0.5 * math.log(6.0 / max(float(eps_alias), 1e-12))) / math.pi) * float(h_max)
    return a, b


@njit(inline="always")
def _sigma_quad_jit(radius, a, b):
    """Ancho de kernel gaussiano en cuadratura: sigma(r) = sqrt((a*r)^2 + b^2)."""
    ar = a * radius
    return math.sqrt(ar * ar + b * b)


# =============================================================================
# 1. DISTRIBUCIÓN POWER-LAW Y MUESTREO
# =============================================================================

def powerlaw(r, alpha, a, b):
    """PDF acotada p(r) ~ r^(-alpha) en [a, b] (soporta alpha == 1)."""
    if abs(1.0 - alpha) < 1e-8:
        return 1.0 / (r * np.log(b / a))
    g = 1.0 - alpha
    return g * (r ** -alpha) / (b**g - a**g)


def powerlaw_CDF(r, alpha, a, b):
    if abs(1.0 - alpha) < 1e-8:
        return np.log(r / a) / np.log(b / a)
    g = 1.0 - alpha
    return (r**g - a**g) / (b**g - a**g)


def powerlaw_CDF_inv(u, alpha, a, b):
    if abs(1.0 - alpha) < 1e-8:
        return a * ((b / a) ** u)
    g = 1.0 - alpha
    return (a**g + u * (b**g - a**g)) ** (1.0 / g)


def powerlaw_moment(k, alpha, a, b):
    """Momento E[r^k] para power-law acotada en [a, b]."""
    g = 1.0 - alpha
    if abs(g) < 1e-8:
        return 1.0 if k == 0 else (b**k - a**k) / (k * math.log(b / a))
    C = g / (b**g - a**g)
    gk = g + k
    return C * math.log(b / a) if abs(gk) < 1e-12 else (C / gk) * (b**gk - a**gk)


def muestrear_radios_general(
    phi_obj: float, V_dom: float, r_min: float, r_max: float, alpha: float, rng) -> tuple[np.ndarray, float]:
    """Muestrea radios hasta cubrir V_esp = phi_obj * V_dom."""
    V_esp = float(phi_obj) * float(V_dom)
    if abs(r_max - r_min) < 1e-12:
        v1 = (4.0 / 3.0) * math.pi * (r_min**3)
        n = max(1, int(round(V_esp / v1)))
        return np.full(n, float(r_min), dtype=np.float64), float(n * v1)

    N_esp = V_esp / ((4.0 / 3.0) * math.pi * powerlaw_moment(3, alpha, r_min, r_max))
    factor = 1.25
    while True:
        radios = powerlaw_CDF_inv(rng.random(max(10, round(N_esp * factor))), alpha, r_min, r_max)
        vol_acum = np.cumsum((4.0 / 3.0) * np.pi * (radios**3))
        if vol_acum[-1] >= V_esp:
            break
        factor *= 1.5
    corte = max(1, min(int(np.searchsorted(vol_acum, V_esp, side="right")), len(radios)))
    return radios[:corte].astype(np.float64), float(vol_acum[corte - 1])


def muestrear_radios_powerlaw(phi_obj, R_agg, alpha, r_min, r_max, rng) -> tuple:
    """Wrapper esférico sobre muestrear_radios_general."""
    return muestrear_radios_general(phi_obj, (4.0 / 3.0) * math.pi * (R_agg**3), r_min, r_max, alpha, rng)


def pos_aleatoria(r0, rng, pos):
    """Punto uniforme en una bola de radio r0 centrada en pos."""
    u1, u2, u3 = rng.random(3)
    phi, z_u = 2.0 * math.pi * u1, 1.0 - 2.0 * u2
    s = math.sqrt(1.0 - z_u * z_u)
    return pos + (r0 * (u3 ** (1.0 / 3.0))) * np.array([s * math.cos(phi), s * math.sin(phi), z_u])


# =============================================================================
# 2. GEOMETRÍA AFÍN H, CHOLESKY, QR TRICLÍNICA Y FFT
# =============================================================================

@njit
def _fijar_semilla_jit(seed):
    random.seed(seed)
    np.random.seed(seed)


def calcular_alturas_perpendiculares(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (H^{-1}, H_perp) con H_perp_k = 1 / ||(H^{-1})_{k,:}||_2."""
    H = np.asarray(H, dtype=np.float64)
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError("La matriz H es singular (det(H) ≈ 0).")
    H_inv = np.linalg.inv(H)
    return H_inv, 1.0 / np.linalg.norm(H_inv, axis=1)


def descomponer_metrica_cholesky(H: np.ndarray) -> np.ndarray:
    """Descompone G = H^T H en U D U^T (s2 -> s1 -> s0) vía np.linalg.cholesky.

    Devuelve [q0, q1, q2, c10, c20, c21] tal que:
      ||H ds||^2 = q2*(ds2 + c20*ds0 + c21*ds1)^2 + q1*(ds1 + c10*ds0)^2 + q0*ds0^2.
    """
    H = np.asarray(H, dtype=np.float64)
    L = np.linalg.cholesky((H.T @ H)[::-1, ::-1])
    return np.array(
        [L[2, 2] ** 2, L[1, 1] ** 2, L[0, 0] ** 2, L[2, 1] / L[1, 1], L[2, 0] / L[0, 0], L[1, 0] / L[0, 0]],
        dtype=np.float64,
    )


def qr_triclinica(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factoriza H -> (R, U) ortogonal/triangular superior con diag(U) > 0 (R @ H = U).

    Convención estándar de caja triclínica LAMMPS / freud: [[lx, xy, xz], [0, ly, yz], [0, 0, lz]].
    """
    Q, U = np.linalg.qr(np.asarray(H, dtype=np.float64))
    if np.any(np.abs(np.diag(U)) < 1e-15):
        raise ValueError("Matriz H degenerada.")
    s = np.where(np.diag(U) < 0.0, -1.0, 1.0)
    return (Q * s).T, U * s[:, None]


def convolucionar_gaussiana_fft_H(F: np.ndarray, H: np.ndarray, sigma_conv: float) -> np.ndarray:
    """Convolución gaussiana isotrópica exacta en caja periódica general H vía scipy.fft."""
    if sigma_conv <= 0.0:
        return F
    ng0, ng1, ng2 = F.shape
    H_inv_T = np.linalg.inv(np.asarray(H, dtype=np.float64)).T
    m0 = np.fft.fftfreq(ng0) * ng0
    m1 = np.fft.fftfreq(ng1) * ng1
    m2 = np.fft.rfftfreq(ng2) * ng2
    factor = -2.0 * (math.pi * sigma_conv) ** 2
    F_hat = rfftn(F)
    k12 = H_inv_T[:, 1:2, None] * m1[None, :, None] + H_inv_T[:, 2:3, None] * m2[None, None, :]
    for i0, v0 in enumerate(m0):
        k = H_inv_T[:, 0:1, None] * v0 + k12
        F_hat[i0] *= np.exp(factor * np.sum(k * k, axis=0))
    return irfftn(F_hat, s=(ng0, ng1, ng2)).astype(F.dtype, copy=False)


def construir_H_y_grilla(
    geometria: str,
    M: np.ndarray,
    r_min: float,
    r_max: float,
    factor_h: float = 0.5,
    c_sigma: float = 1.25,
    R_agg: float = 30.0,
    L: tuple[float, float, float] | list[float] = (60.0, 60.0, 60.0),) -> dict:
    """Construye la matriz de celda H, su descomposición métrica y la grilla en s."""
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (3, 3):
        raise ValueError("M debe ser una matriz 3x3.")
    det_M = abs(float(np.linalg.det(M)))
    if det_M < 1e-12:
        raise ValueError("det(M) ≈ 0: los vectores de base son linealmente dependientes.")

    if geometria.strip().lower().startswith("esf"):
        A = float(R_agg) * M
        beta = np.linalg.norm(np.linalg.inv(M), axis=1)
        h_est = float(factor_h) * float(r_min)
        sig_max = math.hypot(float(c_sigma) * float(r_max), C_ALIAS * h_est)
        margen = max(4.0 * float(r_max), 3.0 * sig_max - float(r_max))
        H = M * (2.0 * (float(R_agg) + margen * beta))[None, :]
        V_dom = (4.0 / 3.0) * math.pi * (float(R_agg) ** 3) * det_M
        geo_tipo = 0
    else:
        L_arr = np.asarray(L, dtype=np.float64)
        if L_arr.shape != (3,) or np.any(L_arr <= 0.0):
            raise ValueError("L debe contener 3 longitudes positivas.")
        H = M * L_arr[None, :]
        A = H.copy()
        V_dom = abs(float(np.linalg.det(H)))
        geo_tipo = 1

    H_inv, H_perp = calcular_alturas_perpendiculares(H)
    ng = np.maximum(4, np.floor(H_perp / (float(factor_h) * float(r_min))).astype(np.int32))
    h_perp = H_perp / ng.astype(np.float64)
    return {
        "geo_tipo": geo_tipo,
        "H": np.ascontiguousarray(H, dtype=np.float64),
        "H_inv": np.ascontiguousarray(H_inv, dtype=np.float64),
        "H_perp": np.ascontiguousarray(H_perp, dtype=np.float64),
        "G_chol": np.ascontiguousarray(descomponer_metrica_cholesky(H), dtype=np.float64),
        "A": np.ascontiguousarray(A, dtype=np.float64),
        "A_inv": np.ascontiguousarray(np.linalg.inv(A), dtype=np.float64),
        "V_dom": float(V_dom),
        "ng": ng,
        "h_perp": h_perp,
        "b_sigma": C_ALIAS * float(h_perp.max()),
    }


# =============================================================================
# 3. GRILLA LINKED-CELL JERÁRQUICA POR OCTAVAS EN COORDENADAS s
# =============================================================================

@njit(inline="always")
def _radius_to_level_jit(r, r_hi_levels, n_levels):
    for k in range(n_levels - 1):
        if r <= r_hi_levels[k]:
            return k
    return n_levels - 1


@njit(fastmath=True)
def _insert_hier_H_jit(
    p_idx, s0, s1, s2, radius, H, s_pos, pos, rad, head_flat, next_particle,
    level_offsets, n_vec_levels, r_hi_levels, level_count, n_levels,):
    s_pos[p_idx, 0], s_pos[p_idx, 1], s_pos[p_idx, 2] = s0, s1, s2
    pos[p_idx, 0] = H[0, 0] * s0 + H[0, 1] * s1 + H[0, 2] * s2
    pos[p_idx, 1] = H[1, 0] * s0 + H[1, 1] * s1 + H[1, 2] * s2
    pos[p_idx, 2] = H[2, 0] * s0 + H[2, 1] * s1 + H[2, 2] * s2
    rad[p_idx] = radius

    lvl = _radius_to_level_jit(radius, r_hi_levels, n_levels)
    nx, ny, nz = int(n_vec_levels[lvl, 0]), int(n_vec_levels[lvl, 1]), int(n_vec_levels[lvl, 2])
    ix = _clamp(int(math.floor(s0 * nx)), nx)
    iy = _clamp(int(math.floor(s1 * ny)), ny)
    iz = _clamp(int(math.floor(s2 * nz)), nz)
    cid = level_offsets[lvl] + int(ix + nx * (iy + ny * iz))
    next_particle[p_idx] = head_flat[cid]
    head_flat[cid] = p_idx
    level_count[lvl] += 1


@njit(fastmath=True)
def _check_overlap_hier_H_jit(
    s0, s1, s2, s_pos, rad, head_flat, next_particle, level_offsets, n_vec_levels,
    r_hi_levels, level_count, n_levels, H, H_perp, rad_cand, parent_idx, delta_tol, periodic,):
    """Chequeo de solapamiento jerárquico O(log lambda) con MIC exacta en H."""
    p0, p1, p2 = periodic[0], periodic[1], periodic[2]
    inv_Hp0, inv_Hp1, inv_Hp2 = 1.0 / H_perp[0], 1.0 / H_perp[1], 1.0 / H_perp[2]

    for lvl in range(n_levels):
        if level_count[lvl] == 0:
            continue
        nx, ny, nz = int(n_vec_levels[lvl, 0]), int(n_vec_levels[lvl, 1]), int(n_vec_levels[lvl, 2])
        offset = int(level_offsets[lvl])
        ix = _clamp(int(math.floor(s0 * nx)), nx)
        iy = _clamp(int(math.floor(s1 * ny)), ny)
        iz = _clamp(int(math.floor(s2 * nz)), nz)

        reach = rad_cand + r_hi_levels[lvl]
        sx = int(math.ceil(reach * nx * inv_Hp0))
        sy = int(math.ceil(reach * ny * inv_Hp1))
        sz = int(math.ceil(reach * nz * inv_Hp2))

        x0, x1 = (0, nx) if (p0 and 2 * sx + 1 >= nx) else (ix - sx, ix + sx + 1)
        y0, y1 = (0, ny) if (p1 and 2 * sy + 1 >= ny) else (iy - sy, iy + sy + 1)
        z0, z1 = (0, nz) if (p2 and 2 * sz + 1 >= nz) else (iz - sz, iz + sz + 1)
        if not p0:
            x0, x1 = max(0, x0), min(nx, x1)
        if not p1:
            y0, y1 = max(0, y0), min(ny, y1)
        if not p2:
            z0, z1 = max(0, z0), min(nz, z1)

        for dz in range(z0, z1):
            cz = dz % nz if p2 else dz
            for dy in range(y0, y1):
                cy = dy % ny if p1 else dy
                base_yz = offset + nx * (cy + ny * cz)
                for dx in range(x0, x1):
                    cx = dx % nx if p0 else dx
                    j = head_flat[base_yz + cx]
                    while j != -1:
                        if j != parent_idx:
                            ds0 = s0 - s_pos[j, 0]
                            ds1 = s1 - s_pos[j, 1]
                            ds2 = s2 - s_pos[j, 2]
                            if p0:
                                ds0 -= math.floor(ds0 + 0.5)
                            if p1:
                                ds1 -= math.floor(ds1 + 0.5)
                            if p2:
                                ds2 -= math.floor(ds2 + 0.5)
                            dr0 = H[0, 0] * ds0 + H[0, 1] * ds1 + H[0, 2] * ds2
                            dr1 = H[1, 0] * ds0 + H[1, 1] * ds1 + H[1, 2] * ds2
                            dr2 = H[2, 0] * ds0 + H[2, 1] * ds1 + H[2, 2] * ds2
                            md = rad_cand + rad[j] - delta_tol
                            if dr0 * dr0 + dr1 * dr1 + dr2 * dr2 < md * md:
                                return True
                        j = next_particle[j]
    return False


class HierarchicalLinkedCellH:
    """Grilla Linked-Cell jerárquica por octavas de radio en coordenadas s."""

    def __init__(self, H, r_min, r_max, max_particles):
        self.H = np.ascontiguousarray(H, dtype=np.float64)
        self.H_inv, self.H_perp = calcular_alturas_perpendiculares(self.H)
        r_lo, r_hi = float(r_min), float(r_max)
        n_oct = 1 if r_hi <= r_lo * 1.0001 else max(1, int(math.ceil(math.log2(r_hi / r_lo))))
        self.r_hi_levels = np.array(
            [r_hi] if n_oct == 1 else [min(r_hi, r_lo * (2.0 ** (k + 1))) for k in range(n_oct)],
            dtype=np.float64,
        )
        self.n_levels = len(self.r_hi_levels)
        self.n_vec_levels = np.maximum(
            1, np.floor(self.H_perp[None, :] / (2.0 * self.r_hi_levels[:, None])).astype(np.int32)
        )
        cells_per_lvl = np.prod(self.n_vec_levels, axis=1, dtype=np.int64)
        self.level_offsets = np.concatenate(([0], np.cumsum(cells_per_lvl[:-1]))).astype(np.int32)
        self.level_count = np.zeros(self.n_levels, dtype=np.int32)

        self.head_flat = np.full(int(cells_per_lvl.sum()), -1, dtype=np.int32)
        self.next_particle = np.full(max_particles, -1, dtype=np.int32)
        self.s_pos = np.zeros((max_particles, 3), dtype=np.float64)
        self.pos = np.zeros((max_particles, 3), dtype=np.float64)
        self.rad = np.zeros(max_particles, dtype=np.float64)
        self.count = 0

    def insert_particle_s(self, s, radius):
        p_idx = self.count
        _insert_hier_H_jit(
            p_idx, float(s[0]), float(s[1]), float(s[2]), float(radius),
            self.H, self.s_pos, self.pos, self.rad, self.head_flat, self.next_particle,
            self.level_offsets, self.n_vec_levels, self.r_hi_levels, self.level_count, self.n_levels,
        )
        self.count += 1
        return p_idx


class LinkedCellGridH(HierarchicalLinkedCellH):
    """Alias de compatibilidad hacia atrás."""

    def __init__(self, H, cell_size_perp, max_particles):
        super().__init__(H, float(cell_size_perp) * 0.5, float(cell_size_perp) * 0.5, max_particles)


# =============================================================================
# 4. SPLATTING GAUSSIANO EXACTO EN s (SEPARABLE AVX2 + TRICLÍNICO CHOLESKY)
# =============================================================================

@njit(fastmath=True)
def _splat_H_core(F, s0, s1, s2, radius, G_chol, ng, c_sigma, b_sigma, periodic, peso, ey_buf, ez_buf):
    sigma = _sigma_quad_jit(radius, c_sigma, b_sigma)
    r_cut = 3.0 * sigma
    r_cut2 = r_cut * r_cut
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    V = (4.0 / 3.0) * math.pi * (radius ** 3)
    coeff = peso * NORM_3SIGMA * V / ((2.0 * math.pi * sigma * sigma) ** 1.5)

    q0, q1, q2, c10, c20, c21 = G_chol[0], G_chol[1], G_chol[2], G_chol[3], G_chol[4], G_chol[5]
    ng0, ng1, ng2 = int(ng[0]), int(ng[1]), int(ng[2])
    inv_ng0, inv_ng1, inv_ng2 = 1.0 / ng0, 1.0 / ng1, 1.0 / ng2
    p0, p1, p2 = periodic[0], periodic[1], periodic[2]

    half_w0 = math.sqrt(r_cut2 / q0)
    kx_min = int(math.ceil((s0 - half_w0) * ng0 - 0.5))
    kx_max = int(math.floor((s0 + half_w0) * ng0 - 0.5))
    if not p0:
        kx_min, kx_max = max(0, kx_min), min(ng0 - 1, kx_max)

    # Ruta rápida separable (H ortogonal): 3K exp() + bucle interno vectorizable AVX2 en float32
    if abs(c10) < 1e-12 and abs(c20) < 1e-12 and abs(c21) < 1e-12:
        hw1_m = math.sqrt(r_cut2 / q1)
        ky0, ky1 = int(math.ceil((s1 - hw1_m) * ng1 - 0.5)), int(math.floor((s1 + hw1_m) * ng1 - 0.5))
        if not p1:
            ky0, ky1 = max(0, ky0), min(ng1 - 1, ky1)
        hw2_m = math.sqrt(r_cut2 / q2)
        kz0, kz1 = int(math.ceil((s2 - hw2_m) * ng2 - 0.5)), int(math.floor((s2 + hw2_m) * ng2 - 0.5))
        if not p2:
            kz0, kz1 = max(0, kz0), min(ng2 - 1, kz1)
        if ky0 > ky1 or kz0 > kz1:
            return
        for i in range(ky1 - ky0 + 1):
            ds1 = (ky0 + i + 0.5) * inv_ng1 - s1
            ey_buf[i] = math.exp(-q1 * ds1 * ds1 * inv_2s2)
        for i in range(kz1 - kz0 + 1):
            ds2 = (kz0 + i + 0.5) * inv_ng2 - s2
            ez_buf[i] = np.float32(math.exp(-q2 * ds2 * ds2 * inv_2s2))

        for kx in range(kx_min, kx_max + 1):
            ds0 = (kx + 0.5) * inv_ng0 - s0
            d0_sq = q0 * ds0 * ds0
            rem1 = r_cut2 - d0_sq
            if rem1 < 0.0:
                continue
            kx_w = kx % ng0 if p0 else kx
            cx = coeff * math.exp(-d0_sq * inv_2s2)
            hw1 = math.sqrt(rem1 / q1)
            kya = max(ky0, int(math.ceil((s1 - hw1) * ng1 - 0.5)))
            kyb = min(ky1, int(math.floor((s1 + hw1) * ng1 - 0.5)))
            for ky in range(kya, kyb + 1):
                ds1 = (ky + 0.5) * inv_ng1 - s1
                rem2 = rem1 - q1 * ds1 * ds1
                if rem2 < 0.0:
                    continue
                ky_w = ky % ng1 if p1 else ky
                cxy = np.float32(cx * ey_buf[ky - ky0])
                hw2 = math.sqrt(rem2 / q2)
                kza = max(kz0, int(math.ceil((s2 - hw2) * ng2 - 0.5)))
                kzb = min(kz1, int(math.floor((s2 + hw2) * ng2 - 0.5)))
                if (not p2) or (kza >= 0 and kzb < ng2):
                    for kz in range(kza, kzb + 1):
                        F[kx_w, ky_w, kz] += cxy * ez_buf[kz - kz0]
                else:
                    for kz in range(kza, kzb + 1):
                        F[kx_w, ky_w, kz % ng2] += cxy * ez_buf[kz - kz0]
        return

    # Ruta general triclínica: cotas elipsoidales + recurrencia de 2do orden en kz
    alpha2 = math.exp(-2.0 * q2 * inv_ng2 * inv_ng2 * inv_2s2)
    q2_d2_inv2s2 = q2 * inv_ng2 * inv_2s2
    for kx in range(kx_min, kx_max + 1):
        ds0 = (kx + 0.5) * inv_ng0 - s0
        d0_sq = q0 * ds0 * ds0
        rem1 = r_cut2 - d0_sq
        if rem1 < 0.0:
            continue
        kx_w = kx % ng0 if p0 else kx
        ds1_c = -c10 * ds0
        hw1 = math.sqrt(rem1 / q1)
        kya = int(math.ceil((s1 + ds1_c - hw1) * ng1 - 0.5))
        kyb = int(math.floor((s1 + ds1_c + hw1) * ng1 - 0.5))
        if not p1:
            kya, kyb = max(0, kya), min(ng1 - 1, kyb)
        for ky in range(kya, kyb + 1):
            ds1 = (ky + 0.5) * inv_ng1 - s1
            diff1 = ds1 - ds1_c
            base_d2 = d0_sq + q1 * diff1 * diff1
            rem2 = r_cut2 - base_d2
            if rem2 < 0.0:
                continue
            ky_w = ky % ng1 if p1 else ky
            ds2_c = -(c20 * ds0 + c21 * ds1)
            hw2 = math.sqrt(rem2 / q2)
            kza = int(math.ceil((s2 + ds2_c - hw2) * ng2 - 0.5))
            kzb = int(math.floor((s2 + ds2_c + hw2) * ng2 - 0.5))
            if not p2:
                kza, kzb = max(0, kza), min(ng2 - 1, kzb)
            if kza > kzb:
                continue
            diff2 = (kza + 0.5) * inv_ng2 - s2 - ds2_c
            e_val = coeff * math.exp(-(base_d2 + q2 * diff2 * diff2) * inv_2s2)
            ratio = math.exp(-(2.0 * diff2 + inv_ng2) * q2_d2_inv2s2)
            if (not p2) or (kza >= 0 and kzb < ng2):
                for kz in range(kza, kzb + 1):
                    F[kx_w, ky_w, kz] += e_val
                    e_val *= ratio
                    ratio *= alpha2
            else:
                for kz in range(kza, kzb + 1):
                    F[kx_w, ky_w, kz % ng2] += e_val
                    e_val *= ratio
                    ratio *= alpha2


@njit(fastmath=True)
def _splat_particle_H_jit(F, s_part, radius, G_chol, ng, c_sigma, periodic, peso, b_sigma=0.0):
    """Wrapper standalone sobre _splat_H_core con sigma(r) = sqrt((c_sigma*r)^2 + b_sigma^2)."""
    r_cut = 3.0 * _sigma_quad_jit(radius, c_sigma, b_sigma)
    ny = int(math.ceil(2.0 * r_cut / math.sqrt(G_chol[1]) * ng[1])) + 4
    nz = int(math.ceil(2.0 * r_cut / math.sqrt(G_chol[2]) * ng[2])) + 4
    _splat_H_core(
        F, s_part[0], s_part[1], s_part[2], radius, G_chol, ng, c_sigma, b_sigma, periodic, peso,
        np.empty(ny, dtype=np.float64), np.empty(nz, dtype=np.float32),
    )


# =============================================================================
# 5. PROPUESTA DE CANDIDATA Y BUCLE PRINCIPAL EN NUMBA (O(N))
# =============================================================================

@njit(fastmath=True)
def _proponer_candidata_H_jit(
    padre_r, d0, F, ng, H, H_inv, H_perp, A_inv, centro_r,
    s_pos, rad, head_flat, next_particle, level_offsets, n_vec_levels, r_hi_levels,
    level_count, n_levels, rad_cand, geo_tipo, periodic, padre_idx, n_intentos, T,
    cand_s, cand_rho):
    """Propone una candidata libre en contacto a distancia d0 (cero heap allocs)."""
    n_cand = 0
    ng0, ng1, ng2 = int(ng[0]), int(ng[1]), int(ng[2])
    p0, p1, p2 = periodic[0], periodic[1], periodic[2]
    m0, m1, m2 = rad_cand / H_perp[0], rad_cand / H_perp[1], rad_cand / H_perp[2]

    for _ in range(n_intentos):
        z = random.uniform(-1.0, 1.0)
        phi = random.uniform(0.0, 2.0 * math.pi)
        rp = math.sqrt(max(0.0, 1.0 - z * z))
        px = padre_r[0] + d0 * rp * math.cos(phi)
        py = padre_r[1] + d0 * rp * math.sin(phi)
        pz = padre_r[2] + d0 * z

        s0 = H_inv[0, 0] * px + H_inv[0, 1] * py + H_inv[0, 2] * pz
        s1 = H_inv[1, 0] * px + H_inv[1, 1] * py + H_inv[1, 2] * pz
        s2 = H_inv[2, 0] * px + H_inv[2, 1] * py + H_inv[2, 2] * pz

        if geo_tipo == 0:
            if s0 < 0.0 or s0 >= 1.0 or s1 < 0.0 or s1 >= 1.0 or s2 < 0.0 or s2 >= 1.0:
                continue
            dx, dy, dz = px - centro_r[0], py - centro_r[1], pz - centro_r[2]
            u0 = A_inv[0, 0] * dx + A_inv[0, 1] * dy + A_inv[0, 2] * dz
            u1 = A_inv[1, 0] * dx + A_inv[1, 1] * dy + A_inv[1, 2] * dz
            u2 = A_inv[2, 0] * dx + A_inv[2, 1] * dy + A_inv[2, 2] * dz
            u_norm = math.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
            if u_norm >= 1.0:
                continue
            if u_norm > 1e-12:
                g0 = A_inv[0, 0] * u0 + A_inv[1, 0] * u1 + A_inv[2, 0] * u2
                g1 = A_inv[0, 1] * u0 + A_inv[1, 1] * u1 + A_inv[2, 1] * u2
                g2 = A_inv[0, 2] * u0 + A_inv[1, 2] * u1 + A_inv[2, 2] * u2
                if (1.0 - u_norm) * u_norm < rad_cand * math.sqrt(g0 * g0 + g1 * g1 + g2 * g2):
                    continue
        else:
            if p0:
                s0 -= math.floor(s0)
            elif s0 < m0 or s0 > 1.0 - m0:
                continue
            if p1:
                s1 -= math.floor(s1)
            elif s1 < m1 or s1 > 1.0 - m1:
                continue
            if p2:
                s2 -= math.floor(s2)
            elif s2 < m2 or s2 > 1.0 - m2:
                continue

        if _check_overlap_hier_H_jit(
            s0, s1, s2, s_pos, rad, head_flat, next_particle, level_offsets, n_vec_levels,
            r_hi_levels, level_count, n_levels, H, H_perp, rad_cand, padre_idx, 0.0, periodic,
        ):
            continue

        ix, iy, iz = int(math.floor(s0 * ng0)), int(math.floor(s1 * ng1)), int(math.floor(s2 * ng2))
        if p0:
            ix %= ng0
        elif ix < 0 or ix >= ng0:
            continue
        if p1:
            iy %= ng1
        elif iy < 0 or iy >= ng1:
            continue
        if p2:
            iz %= ng2
        elif iz < 0 or iz >= ng2:
            continue

        cand_s[n_cand, 0], cand_s[n_cand, 1], cand_s[n_cand, 2] = s0, s1, s2
        cand_rho[n_cand] = float(F[ix, iy, iz])
        n_cand += 1

    if n_cand == 0:
        return False, 0.0, 0.0, 0.0

    best_i, rho_min = 0, cand_rho[0]
    for i in range(1, n_cand):
        if cand_rho[i] < rho_min:
            rho_min, best_i = cand_rho[i], i

    if T <= 1e-10:
        return True, cand_s[best_i, 0], cand_s[best_i, 1], cand_s[best_i, 2]

    inv_T = 1.0 / T
    total = 0.0
    for i in range(n_cand):
        w = math.exp(-(cand_rho[i] - rho_min) * inv_T)
        cand_rho[i] = w
        total += w

    elegido = best_i
    if total > 0.0:
        u_r, acum = random.uniform(0.0, total), 0.0
        elegido = n_cand - 1
        for i in range(n_cand):
            acum += cand_rho[i]
            if u_r <= acum:
                elegido = i
                break
    return True, cand_s[elegido, 0], cand_s[elegido, 1], cand_s[elegido, 2]


@njit(fastmath=True)
def _reconstruir_bqueue_H_jit(s_pos, F, ng, b_head, b_next, in_queue, count, inv_bin, n_buckets):
    ng0, ng1, ng2 = int(ng[0]), int(ng[1]), int(ng[2])
    b_head[:] = -1
    in_queue[:count] = 0
    b_next[:count] = -1
    min_b, q_size = n_buckets, 0
    for idx in range(count):
        ix = _clamp(int(math.floor(s_pos[idx, 0] * ng0)), ng0)
        iy = _clamp(int(math.floor(s_pos[idx, 1] * ng1)), ng1)
        iz = _clamp(int(math.floor(s_pos[idx, 2] * ng2)), ng2)
        min_b, q_size = _bqueue_push_jit(
            b_head, b_next, in_queue, min_b, q_size, idx, float(F[ix, iy, iz]), inv_bin, n_buckets
        )
    return min_b, q_size


@njit(fastmath=True)
def _generar_bloque_H_jit(
    radios, idx_inicio, idx_fin, F, ng, H, H_inv, H_perp, G_chol, A, A_inv, centro,
    s_pos, pos, rad, head_flat, next_particle, level_offsets, n_vec_levels, r_hi_levels,
    level_count, n_levels, b_head, b_next, in_queue, inv_bin, n_buckets,
    ghost_pos, ghost_s, N_ghost_max, r_g, h_min, geo_tipo, periodic,
    c_sigma, b_sigma, n_intentos, T, Y, nu, gamma, es_decreciente, estado,
    cand_s, cand_rho, ey_buf, ez_buf,):
    count, min_bucket, q_size = int(estado[0]), int(estado[1]), int(estado[2])
    n_ghost, n_rechazados = int(estado[3]), int(estado[4])
    r_fail_limit = float(estado[5]) * 1e-9
    ng0, ng1, ng2 = int(ng[0]), int(ng[1]), int(ng[2])
    r_g2_sq = (2.0 * r_g) ** 2

    for idx_r in range(idx_inicio, idx_fin):
        r_cand = radios[idx_r]
        if es_decreciente and r_fail_limit > 0.0 and r_cand >= r_fail_limit:
            n_rechazados += 1
            continue

        reconstruido = False
        while True:
            if q_size == 0:
                if reconstruido:
                    n_rechazados += 1
                    if es_decreciente:
                        r_fail_limit = r_cand
                    break
                min_bucket, q_size = _reconstruir_bqueue_H_jit(
                    s_pos, F, ng, b_head, b_next, in_queue, count, inv_bin, n_buckets
                )
                reconstruido = True
                if q_size == 0:
                    n_rechazados += 1
                    break

            b_est, padre, min_bucket, q_size = _bqueue_pop_jit(
                b_head, b_next, in_queue, min_bucket, q_size, n_buckets
            )
            vx = _clamp(int(math.floor(s_pos[padre, 0] * ng0)), ng0)
            vy = _clamp(int(math.floor(s_pos[padre, 1] * ng1)), ng1)
            vz = _clamp(int(math.floor(s_pos[padre, 2] * ng2)), ng2)
            dens_real = float(F[vx, vy, vz])

            if _bqueue_dens_to_bucket(dens_real, inv_bin, n_buckets) > b_est:
                min_bucket, q_size = _bqueue_push_jit(
                    b_head, b_next, in_queue, min_bucket, q_size, padre, dens_real, inv_bin, n_buckets
                )
                continue

            d0, _ = _d0_jit(rad[padre], r_cand, Y, nu, gamma, 3)
            ok, ns0, ns1, ns2 = _proponer_candidata_H_jit(
                pos[padre], d0, F, ng, H, H_inv, H_perp, A_inv, centro,
                s_pos, rad, head_flat, next_particle, level_offsets, n_vec_levels, r_hi_levels,
                level_count, n_levels, r_cand, geo_tipo, periodic, padre, n_intentos, T,
                cand_s, cand_rho,
            )
            if not ok:
                continue

            p_new = count
            _insert_hier_H_jit(
                p_new, ns0, ns1, ns2, r_cand, H, s_pos, pos, rad, head_flat, next_particle,
                level_offsets, n_vec_levels, r_hi_levels, level_count, n_levels,
            )
            count += 1
            r_fail_limit = 0.0
            _splat_H_core(F, ns0, ns1, ns2, r_cand, G_chol, ng, c_sigma, b_sigma, periodic, 1.0, ey_buf, ez_buf)

            # Ghost adaptativo en superficie normal de esfera/elipsoide
            if geo_tipo == 0 and n_ghost < N_ghost_max:
                dr0, dr1, dr2 = pos[p_new, 0] - centro[0], pos[p_new, 1] - centro[1], pos[p_new, 2] - centro[2]
                u0 = A_inv[0, 0] * dr0 + A_inv[0, 1] * dr1 + A_inv[0, 2] * dr2
                u1 = A_inv[1, 0] * dr0 + A_inv[1, 1] * dr1 + A_inv[1, 2] * dr2
                u2 = A_inv[2, 0] * dr0 + A_inv[2, 1] * dr1 + A_inv[2, 2] * dr2
                u_norm = math.sqrt(u0 * u0 + u1 * u1 + u2 * u2)
                if u_norm > 1e-12:
                    g0 = A_inv[0, 0] * u0 + A_inv[1, 0] * u1 + A_inv[2, 0] * u2
                    g1 = A_inv[0, 1] * u0 + A_inv[1, 1] * u1 + A_inv[2, 1] * u2
                    g2 = A_inv[0, 2] * u0 + A_inv[1, 2] * u1 + A_inv[2, 2] * u2
                    g_norm = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2)
                    if (1.0 - u_norm) * u_norm / g_norm <= (r_cand + h_min):
                        iu, ig_n = 1.0 / u_norm, r_g / g_norm
                        un0, un1, un2 = u0 * iu, u1 * iu, u2 * iu
                        gp0 = centro[0] + A[0, 0] * un0 + A[0, 1] * un1 + A[0, 2] * un2 + g0 * ig_n
                        gp1 = centro[1] + A[1, 0] * un0 + A[1, 1] * un1 + A[1, 2] * un2 + g1 * ig_n
                        gp2 = centro[2] + A[2, 0] * un0 + A[2, 1] * un1 + A[2, 2] * un2 + g2 * ig_n
                        gs0 = H_inv[0, 0] * gp0 + H_inv[0, 1] * gp1 + H_inv[0, 2] * gp2
                        gs1 = H_inv[1, 0] * gp0 + H_inv[1, 1] * gp1 + H_inv[1, 2] * gp2
                        gs2 = H_inv[2, 0] * gp0 + H_inv[2, 1] * gp1 + H_inv[2, 2] * gp2
                        if 0.0 <= gs0 < 1.0 and 0.0 <= gs1 < 1.0 and 0.0 <= gs2 < 1.0:
                            libre = True
                            for ig in range(n_ghost):
                                dgx = ghost_pos[ig, 0] - gp0
                                dgy = ghost_pos[ig, 1] - gp1
                                dgz = ghost_pos[ig, 2] - gp2
                                if dgx * dgx + dgy * dgy + dgz * dgz < r_g2_sq:
                                    libre = False
                                    break
                            if libre:
                                ghost_pos[n_ghost, 0], ghost_pos[n_ghost, 1], ghost_pos[n_ghost, 2] = gp0, gp1, gp2
                                ghost_s[n_ghost, 0], ghost_s[n_ghost, 1], ghost_s[n_ghost, 2] = gs0, gs1, gs2
                                _splat_H_core(F, gs0, gs1, gs2, r_g, G_chol, ng, c_sigma, b_sigma, periodic, 1.0, ey_buf, ez_buf)
                                n_ghost += 1

            min_bucket, q_size = _bqueue_push_jit(
                b_head, b_next, in_queue, min_bucket, q_size, padre, float(F[vx, vy, vz]), inv_bin, n_buckets
            )
            vnx = _clamp(int(math.floor(ns0 * ng0)), ng0)
            vny = _clamp(int(math.floor(ns1 * ng1)), ng1)
            vnz = _clamp(int(math.floor(ns2 * ng2)), ng2)
            min_bucket, q_size = _bqueue_push_jit(
                b_head, b_next, in_queue, min_bucket, q_size, p_new, float(F[vnx, vny, vnz]), inv_bin, n_buckets
            )
            break

    estado[0], estado[1], estado[2] = count, min_bucket, q_size
    estado[3], estado[4], estado[5] = n_ghost, n_rechazados, int(round(r_fail_limit * 1e9))


# =============================================================================
# 6. MOTORES DE ALTO NIVEL
# =============================================================================

def generar_agregado_general(
    geometria="Esfera", M=None, phi_obj=0.35, R_agg=30.0, L=(60.0, 60.0, 60.0),
    periodic=(False, False, False), r_min=0.4, r_max=1.6, alpha=3.0,
    c_sigma_choosed=None, b_sigma=None, n_intentos=32, cobertura_ghosts=1.0, factor_h=0.5,
    T=1e-2, Y=70e9, nu=0.17, gamma=0.025, c_ghost=1.0, choosed_seed=None,
    orden="decreciente", progress_callback=None, n_buckets=4096):
    """Genera un agregado granular general y devuelve (F, pos, rad, ghosts, centro, n_rech, H, s_pos)."""
    if choosed_seed is not None:
        s_seed = int(choosed_seed)
        random.seed(s_seed)
        np.random.seed(s_seed)
        _fijar_semilla_jit(s_seed)
    rng = np.random.default_rng(seed=choosed_seed)

    a_sigma = float(sigma_opt_params(phi_obj=phi_obj)[0] if c_sigma_choosed is None else c_sigma_choosed)
    M_arr = np.eye(3, dtype=np.float64) if M is None else np.asarray(M, dtype=np.float64)
    info = construir_H_y_grilla(geometria, M_arr, r_min, r_max, factor_h, a_sigma, R_agg, L)
    geo_tipo, H, H_inv, H_perp = info["geo_tipo"], info["H"], info["H_inv"], info["H_perp"]
    G_chol, A, A_inv, V_dom, ng = info["G_chol"], info["A"], info["A_inv"], info["V_dom"], info["ng"]
    b_sig = float(info["b_sigma"] if b_sigma is None else b_sigma)

    per = (False, False, False) if geo_tipo == 0 else tuple(bool(p) for p in periodic)
    centro = H @ np.array([0.5, 0.5, 0.5], dtype=np.float64)

    Radios, _ = muestrear_radios_general(phi_obj, V_dom, r_min, r_max, alpha, rng)
    es_dec = orden.lower() == "decreciente"
    if es_dec:
        Radios = np.sort(Radios)[::-1].copy()
    elif orden.lower() == "creciente":
        Radios = np.sort(Radios).copy()

    N_tot = len(Radios)
    cap = N_tot + 16
    grid = HierarchicalLinkedCellH(H, r_min, r_max, cap)
    F = np.zeros(tuple(int(v) for v in ng), dtype=np.float32)

    r_g = float(r_max) * float(c_ghost)
    if geo_tipo == 0:
        r_eq = (3.0 * V_dom / (4.0 * math.pi)) ** (1.0 / 3.0)
        N_ghost_max = max(1, int(4.0 * (r_eq / max(r_g, 1e-6)) ** 2 * cobertura_ghosts))
    else:
        N_ghost_max = 0
    ghost_pos = np.zeros((N_ghost_max, 3), dtype=np.float64)
    ghost_s = np.zeros((N_ghost_max, 3), dtype=np.float64)

    n_buckets = int(n_buckets)
    inv_bin = float(n_buckets) / 2.0
    b_head = np.full(n_buckets, -1, dtype=np.int32)
    b_next = np.full(cap, -1, dtype=np.int32)
    in_queue = np.zeros(cap, dtype=np.uint8)

    # Buffers preasignados para cero mallocs por partícula
    r_cut_max = 3.0 * math.hypot(a_sigma * max(float(r_max), r_g), b_sig)
    ey_buf = np.empty(int(math.ceil(2.0 * r_cut_max / math.sqrt(G_chol[1]) * ng[1])) + 8, dtype=np.float64)
    ez_buf = np.empty(int(math.ceil(2.0 * r_cut_max / math.sqrt(G_chol[2]) * ng[2])) + 8, dtype=np.float32)
    cand_s = np.empty((int(n_intentos), 3), dtype=np.float64)
    cand_rho = np.empty(int(n_intentos), dtype=np.float64)

    # Semilla inicial
    s0 = H_inv @ pos_aleatoria(min(Radios[0], 0.1 * float(H_perp.min())), rng, centro)
    for k in range(3):
        s0[k] = (s0[k] - math.floor(s0[k])) if per[k] else np.clip(s0[k], Radios[0] / H_perp[k], 1.0 - Radios[0] / H_perp[k])

    p0 = grid.insert_particle_s(s0, Radios[0])
    _splat_H_core(F, grid.s_pos[p0, 0], grid.s_pos[p0, 1], grid.s_pos[p0, 2], Radios[0], G_chol, ng, a_sigma, b_sig, per, 1.0, ey_buf, ez_buf)
    i0 = np.clip(np.floor(grid.s_pos[p0] * ng).astype(np.int32), 0, ng - 1)
    min_b, q_sz = _bqueue_push_jit(b_head, b_next, in_queue, n_buckets, 0, p0, float(F[i0[0], i0[1], i0[2]]), inv_bin, n_buckets)

    estado = np.array([grid.count, min_b, q_sz, 0, 0, 0], dtype=np.int64)
    h_min = float(info["h_perp"].min())
    if progress_callback:
        progress_callback(1, N_tot)

    bloque = max(25, N_tot // 100) if progress_callback else N_tot
    for idx in range(1, N_tot, bloque):
        fin = min(idx + bloque, N_tot)
        _generar_bloque_H_jit(
            Radios, idx, fin, F, ng, H, H_inv, H_perp, G_chol, A, A_inv, centro,
            grid.s_pos, grid.pos, grid.rad, grid.head_flat, grid.next_particle,
            grid.level_offsets, grid.n_vec_levels, grid.r_hi_levels, grid.level_count, grid.n_levels,
            b_head, b_next, in_queue, inv_bin, n_buckets, ghost_pos, ghost_s, N_ghost_max,
            r_g, h_min, geo_tipo, per, a_sigma, b_sig, int(n_intentos), float(T),
            float(Y), float(nu), float(gamma), es_dec, estado, cand_s, cand_rho, ey_buf, ez_buf,
        )
        if progress_callback:
            progress_callback(fin, N_tot)

    count, n_ghost, n_rech = int(estado[0]), int(estado[3]), int(estado[4])
    for i in range(n_ghost):
        _splat_H_core(F, ghost_s[i, 0], ghost_s[i, 1], ghost_s[i, 2], r_g, G_chol, ng, a_sigma, b_sig, per, -1.0, ey_buf, ez_buf)

    return F, grid.pos[:count].copy(), grid.rad[:count].copy(), ghost_pos[:n_ghost].copy(), centro, n_rech, H, grid.s_pos[:count].copy()


def generar_agregado_esferico_polidisperso(N_esp, **kwargs):
    """Wrapper esférico de compatibilidad sobre generar_agregado_general."""
    F, pos, rad, ghosts, centro, n_rech, _, _ = generar_agregado_general(
        geometria="Esfera", M=np.eye(3, dtype=np.float64), periodic=(False, False, False), **kwargs
    )
    return F, pos, rad, ghosts, centro, n_rech
