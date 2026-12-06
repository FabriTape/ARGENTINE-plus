"""Genera un agregado granular y diagnostica su fracción de empaquetamiento.

Uso:
    python3 grafico_phi.py

Salidas:
    figures/densidad_r.png
    figures/plot_nuevo.png
    figures/densidad_por_especie_acum.png
    figures/histograma_Z.png

La organización es deliberada: parámetros arriba, funciones con una
responsabilidad cada una, y `main()` como único punto de entrada.
"""

import math
from pathlib import Path

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generador import generar_agregado_esferico_produccion

# =============================================================================
# Parámetros del experimento
# =============================================================================

PHI_OBJETIVO = 0.35
R_AGG = 40.0
R_S = 0.4
R_L = 1.6
Q_NUMERICO = (R_L / R_S) ** 3   # 64: fija phi_s = phi_l
FACTOR_H = 0.5                  # h = 0.5 * r_s
C_SIGMA = 1.25                  # sigma_i = C_SIGMA * r_i (elegido tras barrido)
T_SELECCION = 1e-2              # temperatura adimensional de la ruleta
SEED = 42                       # semilla reproducible (Python, NumPy y Numba)
N_ANILLOS = 15
R_BULK_MIN = 1.0
N_BINS_DERIVADA = 30
N_BINS_RADIALES = 2000
ANCHO_VENTANA_GEO = 2.0 * R_L   # 3.2 um (1 diametro grande) para dM_i/dV geometrico

FIGS = Path("figures")


# =============================================================================
# Construcción de la grilla y del campo de densidad
# =============================================================================

def construir_grilla(R_agg, r_s, r_max, factor_h, c_sigma=1.0):
    """Devuelve (L_box, n_vox, h) para una caja cúbica que contiene el agregado.

    Se usa la misma caja y la misma resolucion que el generador para que las
    dos grillas sean comparables.
    """
    margen_caja = max(4.0, 3.0 * c_sigma - 1.0) * r_max
    L_box = 2.0 * (R_agg + margen_caja)
    n_vox = int(L_box / (factor_h * r_s))
    h = L_box / n_vox
    return L_box, n_vox, h


def generar_campo_densidad(N_s, N_l, r_s, r_l, R_agg, c_sigma,
                           T=T_SELECCION, seed=SEED):
    """Genera el agregado y devuelve (F, pos, rad, ghosts, centro).

    F viene del generador conteniendo solo granos reales (los ghosts ya fueron
    restados). Cada particula lleva su propia normalizacion de truncacion
    dentro del splat, con sigma_i = c_sigma * r_i.
    """
    return generar_agregado_esferico_produccion(
        N_s, N_l, r_s, r_l, R_agg, c_sigma=c_sigma, T=T, seed=seed
    )


def distancias_al_centro(n_vox, h, centro):
    """Devuelve la distancia al cuadrado de cada centro de voxel al centro.

    Se llena por planos en float32 para evitar los temporales 3D que hacian
    fallar por memoria en R_agg grande.
    """
    eje = ((np.arange(n_vox) + 0.5) * h).astype(np.float32)
    dx2 = (eje - np.float32(centro[0])) ** 2
    dy2 = (eje - np.float32(centro[1])) ** 2
    dz2 = (eje - np.float32(centro[2])) ** 2
    dist2 = np.empty((n_vox, n_vox, n_vox), dtype=np.float32)
    plano_xy = dx2[:, None] + dy2[None, :]
    for k in range(n_vox):
        dist2[:, :, k] = plano_xy + dz2[k]
    return dist2


# =============================================================================
# Histograma radial y diagnóstico acumulativo
# =============================================================================

def histograma_radial(F, dist2, R_agg, n_anillos, V_vox):
    """Devuelve (densidad_F, densidad_r, delta_r).

    densidad_F: suma de F en cada anillo.
    densidad_r: densidad media de cada anillo, dividida por su volumen.

    Se acumula plano por plano (2D) para no materializar arrays de todo el
    volumen, que a R_agg grande agotaban la memoria.
    """
    delta_r = R_agg / n_anillos
    densidad_F = np.zeros(n_anillos, dtype=np.float64)

    for k in range(F.shape[2]):
        dk = np.sqrt(dist2[:, :, k])
        fk = F[:, :, k]
        m = dk < R_agg
        if not np.any(m):
            continue
        idx = np.minimum((dk[m] / delta_r).astype(np.int64), n_anillos - 1)
        densidad_F += np.bincount(idx, weights=fk[m], minlength=n_anillos)

    idx = np.arange(n_anillos)
    volumen_anillo = (4.0 / 3.0) * np.pi * ((idx + 1) ** 3 - idx ** 3) * delta_r ** 3
    densidad_r = densidad_F * V_vox / volumen_anillo
    return densidad_F, densidad_r, delta_r


def _ajustar_recta_bulk(V, M, zona_bulk):
    """Ajusta M(V) = pendiente * V + intercepto en la zona bulk, reescalando."""
    if np.count_nonzero(zona_bulk) < 2:
        raise ValueError("La zona bulk tiene menos de dos puntos; no se puede ajustar.")
    V_bulk = V[zona_bulk]
    M_bulk = M[zona_bulk]
    escala_V = V_bulk.max()
    escala_M = M_bulk.max()
    if escala_V <= 0.0 or escala_M <= 0.0:
        return 0.0, 0.0
    p, q = np.polyfit(V_bulk / escala_V, M_bulk / escala_M, deg=1)
    return float(p * escala_M / escala_V), float(q * escala_M)


def diagnostico_acumulativo(F, dist2, V_vox, R_agg, r_grano, n_bins=N_BINS_RADIALES):
    """Ordena la masa por radio mediante bins radiales y ajusta phi_0 en el bulk.

    Devuelve (r, M, V, zona_bulk, pendiente, intercepto). Se usan bins en vez
    de ordenar todos los voxels: el argsort de ~10^8 elementos era el pico de
    memoria a R_agg = 40.
    """
    r_max_box = R_agg + r_grano
    bordes = np.linspace(0.0, r_max_box, n_bins + 1)
    delta_r = bordes[1] - bordes[0]
    masa_bin = np.zeros(n_bins, dtype=np.float64)

    for k in range(F.shape[2]):
        dk = np.sqrt(dist2[:, :, k])
        fk = F[:, :, k]
        m = dk <= r_max_box
        if not np.any(m):
            continue
        idx = np.minimum((dk[m] / delta_r).astype(np.int64), n_bins - 1)
        masa_bin += np.bincount(idx, weights=fk[m] * V_vox, minlength=n_bins)

    r = 0.5 * (bordes[1:] + bordes[:-1])
    M = np.cumsum(masa_bin)
    V = (4.0 / 3.0) * np.pi * r ** 3

    zona_bulk = (r >= R_BULK_MIN) & (r <= (R_agg - r_grano))
    pendiente, intercepto = _ajustar_recta_bulk(V, M, zona_bulk)
    return r, M, V, zona_bulk, pendiente, intercepto

def conectividad_esqueleto_grande(pos, rad, r_l, tol=1e-4):
    """Analiza si los granos grandes forman una sola red conectada por contactos l-l."""
    mask_l = np.isclose(rad, r_l)
    idx_l = np.flatnonzero(mask_l)
    n_l = len(idx_l)
    if n_l == 0:
        return {"n_l": 0, "n_componentes": 0, "tam_mayor": 0, "frac_aislados_ll": 0.0}

    pos_l = pos[idx_l]
    tree_l = cKDTree(pos_l)
    pares_ll = tree_l.query_pairs(2.0 * r_l + tol, output_type="ndarray")

    if len(pares_ll) == 0:
        return {
            "n_l": n_l,
            "n_componentes": n_l,
            "tam_mayor": 1,
            "frac_aislados_ll": 1.0,
        }

    dist_ll = np.linalg.norm(pos_l[pares_ll[:, 0]] - pos_l[pares_ll[:, 1]], axis=1)
    toca_ll = dist_ll <= (2.0 * r_l + tol)
    edges = pares_ll[toca_ll]

    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    ady = csr_matrix((data, (rows, cols)), shape=(n_l, n_l))

    n_comp, labels = connected_components(ady, directed=False)
    grados_ll = np.bincount(edges.ravel(), minlength=n_l)
    tam_componentes = np.bincount(labels, minlength=n_comp)

    return {
        "n_l": n_l,
        "n_componentes": int(n_comp),
        "tam_mayor": int(tam_componentes.max()),
        "frac_aislados_ll": float(np.mean(grados_ll == 0)),
    }


def coordinacion_radial_por_especie(pos, rad, Z, centro, R_agg, r_s, r_l, n_casc=10):
    """Calcula <Z_s>(r) y <Z_l>(r) en n_casc cáscaras concéntricas [0, R_agg]."""
    bordes = np.linspace(0.0, R_agg, n_casc + 1)
    r_centros = 0.5 * (bordes[1:] + bordes[:-1])
    dists = np.linalg.norm(pos - centro, axis=1)

    mask_s = np.isclose(rad, r_s)
    mask_l = np.isclose(rad, r_l)

    z_s_r = np.full(n_casc, np.nan, dtype=np.float64)
    z_l_r = np.full(n_casc, np.nan, dtype=np.float64)

    for i in range(n_casc):
        en_casc = (dists >= bordes[i]) & (dists < bordes[i + 1])
        m_s = en_casc & mask_s
        m_l = en_casc & mask_l
        if np.any(m_s):
            z_s_r[i] = float(Z[m_s].mean())
        if np.any(m_l):
            z_l_r[i] = float(Z[m_l].mean())

    return r_centros, z_s_r, z_l_r

def analisis_coordinacion(pos, rad, r_s, r_l, tol=1e-4):
    """Calcula Z total y por especie, desglosando contactos ss, ll y sl."""
    n = len(pos)
    tree = cKDTree(pos)
    pares = tree.query_pairs(2.0 * rad.max() + tol, output_type="ndarray")

    if len(pares) == 0:
        Z = np.zeros(n, dtype=np.int64)
        return {
            "Z": Z,
            "Z_mean": 0.0,
            "Z_s_mean": 0.0,
            "Z_l_mean": 0.0,
            "Z_ss_mean": 0.0,
            "Z_ll_mean": 0.0,
            "Z_sl_s_mean": 0.0,
            "Z_sl_l_mean": 0.0,
            "n_pares_ss": 0,
            "n_pares_ll": 0,
            "n_pares_sl": 0,
        }

    dist = np.linalg.norm(pos[pares[:, 0]] - pos[pares[:, 1]], axis=1)
    toca = dist <= rad[pares[:, 0]] + rad[pares[:, 1]] + tol
    pares_tocan = pares[toca]

    Z = np.bincount(pares_tocan.ravel(), minlength=n)

    es_s = np.isclose(rad, r_s)
    es_l = np.isclose(rad, r_l)

    s0 = es_s[pares_tocan[:, 0]]
    s1 = es_s[pares_tocan[:, 1]]
    l0 = es_l[pares_tocan[:, 0]]
    l1 = es_l[pares_tocan[:, 1]]

    mask_ss = s0 & s1
    mask_ll = l0 & l1
    mask_sl = (s0 & l1) | (l0 & s1)

    Z_ss = np.bincount(pares_tocan[mask_ss].ravel(), minlength=n)
    Z_ll = np.bincount(pares_tocan[mask_ll].ravel(), minlength=n)

    idx_s_en_sl = np.where(s0 & l1, pares_tocan[:, 0], np.where(l0 & s1, pares_tocan[:, 1], -1))
    idx_l_en_sl = np.where(s0 & l1, pares_tocan[:, 1], np.where(l0 & s1, pares_tocan[:, 0], -1))
    Z_sl_s = np.bincount(idx_s_en_sl[mask_sl], minlength=n)
    Z_sl_l = np.bincount(idx_l_en_sl[mask_sl], minlength=n)

    n_s = int(es_s.sum())
    n_l = int(es_l.sum())

    return {
        "Z": Z,
        "Z_mean": float(Z.mean()),
        "Z_s_mean": float(Z[es_s].mean()) if n_s > 0 else 0.0,
        "Z_l_mean": float(Z[es_l].mean()) if n_l > 0 else 0.0,
        "Z_ss_mean": float(Z_ss[es_s].mean()) if n_s > 0 else 0.0,
        "Z_ll_mean": float(Z_ll[es_l].mean()) if n_l > 0 else 0.0,
        "Z_sl_s_mean": float(Z_sl_s[es_s].mean()) if n_s > 0 else 0.0,
        "Z_sl_l_mean": float(Z_sl_l[es_l].mean()) if n_l > 0 else 0.0,
        "n_pares_ss": int(mask_ss.sum()),
        "n_pares_ll": int(mask_ll.sum()),
        "n_pares_sl": int(mask_sl.sum()),
    }
# =============================================================================
# Gráficos
# =============================================================================
def graficar_cordiancion(Z, Z_medio, ruta):
    bins = np.arange(-0.5, max(Z)+1.5,1)
    plt.hist(Z, bins=bins, rwidth=0.8, color='#257de0', edgecolor='black', alpha=0.85)
    plt.yscale("log")
    plt.axvline( Z_medio, color='#d63031', ls='--', lw=2, label=fr'Promedio $\langle Z \rangle = {Z_medio:.2f}$', )
    plt.xlabel(r'Número de coordinación $Z$', fontsize=11)
    plt.ylabel('Cantidad de partículas', fontsize=11)
    plt.title('Distribución del Número de Coordinación', fontsize=12)
    plt.xticks(range(0, int(np.max(Z)) + 1))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(ruta)
    plt.close()

def graficar_perfil_radial(densidad_r, ruta):
    fig, ax = plt.subplots()
    ax.plot(densidad_r)
    ax.set_xlabel("anillo")
    ax.set_ylabel("densidad acumulada")
    ax.set_title("Densidad radial del agregado")
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_diagnostico(r, M, V, zona_bulk, pendiente, intercepto, ruta):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Gráfico A: M(r) vs V(r). Debe ser una recta de pendiente phi_0.
    ax1.plot(V, M, label="Masa acumulada $M(V)$", color="navy", lw=2)
    ax1.plot(
        V[zona_bulk],
        pendiente * V[zona_bulk] + intercepto,
        "r--",
        lw=2,
        label=f"Ajuste lineal (pendiente $\\phi_0 = {pendiente:.3f}$)",
    )
    ax1.set_xlabel(r"Volumen geométrico $V(r) = \frac{4}{3}\pi r^3$ [$\mu$m$^3$]")
    ax1.set_ylabel(r"Masa sólida acumulada $M(r)$ [$\mu$m$^3$]")
    ax1.set_title("Relación Masa-Volumen Acumulada")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Gráfico B: derivada local dM/dV con un paso discreto.
    paso = max(1, len(V) // N_BINS_DERIVADA)
    dM = M[paso:] - M[:-paso]
    dV = V[paso:] - V[:-paso]
    r_centros = 0.5 * (r[paso:] + r[:-paso])

    ax2.plot(
        r_centros,
        dM / dV,
        color="teal",
        lw=2,
        label=r"$\phi(r) = \frac{dM}{dV}$",
    )
    ax2.axhline(
        pendiente,
        color="r",
        ls="--",
        label=f"$\\phi_0$ bulk = {pendiente:.3f}",
    )
    ax2.axvline(
        R_AGG - R_L,
        color="gray",
        ls=":",
        label=r"Límite centros ($R_{\mathrm{agg}} - r_\ell$)",
    )
    ax2.set_xlabel(r"Radio $r$ [$\mu$m]")
    ax2.set_ylabel(r"Densidad local $\phi(r)$")
    ax2.set_title("Derivada Continua del Perfil Acumulado")
    ax2.set_ylim(0, max(0.5, pendiente * 1.4))
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)

@njit
def _acumulada_geometrica_jit(dists, rads, R_agg, n_bins):
    """Volumen solido geometrico exacto M(r_k) dentro de |x - c| <= r_k.

    Evalua r_k = k * (R_agg / n_bins) para k = 0..n_bins. Usa un arreglo de
    diferencias para la cola constante r_k >= d_j + a_j (aporte v_j) y la
    formula exacta de lente esferica solo en la banda |d_j - a_j| < r_k < d_j + a_j.
    """
    n_pts = n_bins + 1
    dr = R_agg / n_bins
    parcial = np.zeros(n_pts, dtype=np.float64)
    diff_completo = np.zeros(n_pts, dtype=np.float64)

    for j in range(len(dists)):
        d = dists[j]
        a = rads[j]
        v_j = (4.0 / 3.0) * math.pi * a * a * a

        # 1. Cola completa: para todo k >= k_hi el grano queda entero dentro.
        r_hi = d + a
        k_hi = int(math.ceil(r_hi / dr))
        if k_hi < 0:
            k_hi = 0
        if k_hi < n_pts:
            diff_completo[k_hi] += v_j

        k_lim = k_hi if k_hi < n_pts else n_pts

        # 2. Caso d < a (p. ej. la semilla en el origen): para r_k <= a - d
        #    la bola de radio r_k esta contenida dentro del grano.
        if d < a:
            k_in_max = int(math.floor((a - d) / dr))
            if k_in_max >= k_lim:
                k_in_max = k_lim - 1
            for k in range(1, k_in_max + 1):
                rk = k * dr
                parcial[k] += (4.0 / 3.0) * math.pi * rk * rk * rk
            k_lo = k_in_max + 1
            if k_lo < 1:
                k_lo = 1
        else:
            k_lo = int(math.floor((d - a) / dr)) + 1
            if k_lo < 1:
                k_lo = 1

        # 3. Interseccion parcial (lente esferica): |d - a| < r_k < d + a.
        r_lo = abs(d - a)
        for k in range(k_lo, k_lim):
            rk = k * dr
            if rk <= r_lo:
                if d < a:
                    parcial[k] += (4.0 / 3.0) * math.pi * rk * rk * rk
                continue
            if rk >= r_hi:
                parcial[k] += v_j
                continue
            if d > 0.0:
                parcial[k] += (
                    math.pi
                    * (rk + a - d) ** 2
                    * (d * d + 2.0 * d * (a + rk) - 3.0 * (a - rk) ** 2)
                    / (12.0 * d)
                )
            else:
                r_min = a if a < rk else rk
                parcial[k] += (4.0 / 3.0) * math.pi * r_min * r_min * r_min

    M = np.empty(n_pts, dtype=np.float64)
    acum_comp = 0.0
    for k in range(n_pts):
        acum_comp += diff_completo[k]
        M[k] = parcial[k] + acum_comp
    return M


def perfil_phi_geometrico(
    pos,
    rad,
    centro,
    R_agg,
    r_s,
    r_l,
    n_bins=N_BINS_RADIALES,
    ancho_ventana_um=None,
    r_bulk_min=R_BULK_MIN,
):
    """Calcula M_i(r) exacto y la derivada continua dM_i/dV por especie.

    M_i(R) = integral de chi_i(x) dV sobre |x-c| <= R, evaluada en forma
    exacta por interseccion esfera-bola sobre una grilla radial fina.
    La derivada phi_i(r) = dM_i/dV se toma por ventana deslizante de ancho
    fisico `ancho_ventana_um` (por defecto 2*r_l, un diametro de grano grande).
    """
    dists = np.linalg.norm(pos - centro, axis=1)
    r = np.linspace(0.0, R_agg, n_bins + 1)
    dr = R_agg / n_bins
    V = (4.0 / 3.0) * np.pi * r ** 3

    mask_s = np.isclose(rad, r_s)
    mask_l = np.isclose(rad, r_l)

    M_s = _acumulada_geometrica_jit(dists[mask_s], rad[mask_s], float(R_agg), int(n_bins))
    M_l = _acumulada_geometrica_jit(dists[mask_l], rad[mask_l], float(R_agg), int(n_bins))
    M_tot = M_s + M_l

    zona_bulk = (r >= r_bulk_min) & (r <= (R_agg - r_l))
    fits = {
        "s": _ajustar_recta_bulk(V, M_s, zona_bulk),
        "l": _ajustar_recta_bulk(V, M_l, zona_bulk),
        "tot": _ajustar_recta_bulk(V, M_tot, zona_bulk),
    }

    if ancho_ventana_um is None:
        ancho_ventana_um = 2.0 * r_l
    paso = max(1, min(int(round(ancho_ventana_um / dr)), int(n_bins)))
    dV = V[paso:] - V[:-paso]
    r_c = 0.5 * (r[paso:] + r[:-paso])
    phi_s = (M_s[paso:] - M_s[:-paso]) / dV
    phi_l = (M_l[paso:] - M_l[:-paso]) / dV
    phi_tot = (M_tot[paso:] - M_tot[:-paso]) / dV

    v_s = (4.0 / 3.0) * np.pi * r_s ** 3
    v_l = (4.0 / 3.0) * np.pi * r_l ** 3
    vol_s_tot = mask_s.sum() * v_s
    vol_l_tot = mask_l.sum() * v_l

    return {
        "r": r_c,
        "r_grid": r,
        "V": V,
        "M_s": M_s,
        "M_l": M_l,
        "M_tot": M_tot,
        "zona_bulk": zona_bulk,
        "fits": fits,
        "phi_s": phi_s,
        "phi_l": phi_l,
        "phi_tot": phi_tot,
        "dV": dV,
        "dr": dr,
        "paso": paso,
        "ancho_um": paso * dr,
        "frac_solido_dentro_s": float(M_s[-1] / vol_s_tot) if vol_s_tot > 0 else 1.0,
        "frac_solido_dentro_l": float(M_l[-1] / vol_l_tot) if vol_l_tot > 0 else 1.0,
    }


def graficar_perfil_especies_acumulado(geo, phi_nom_especie, R_agg, r_l, ruta):
    """Figura de dos paneles al estilo de plot_nuevo.png, desglosada por especie.

    Panel izquierdo: volumen solido acumulado M_i(V) vs V(r) y ajustes en el bulk.
    Panel derecho: derivada continua phi_i(r) = dM_i/dV por ventana deslizante.
    """
    V = geo["V"]
    zb = geo["zona_bulk"]
    p_tot, b_tot = geo["fits"]["tot"]
    p_s, b_s = geo["fits"]["s"]
    p_l, b_l = geo["fits"]["l"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel A: M_i(V) vs V(r) y ajustes lineales en el bulk.
    ax1.plot(V, geo["M_tot"], color="0.2", lw=2, label=r"Total $M_{\mathrm{tot}}(V)$")
    ax1.plot(V, geo["M_s"], color="#257de0", lw=2, label=r"Chicos $M_s(V)$")
    ax1.plot(V, geo["M_l"], color="#d63031", lw=2, label=r"Grandes $M_\ell(V)$")
    ax1.plot(
        V[zb], p_tot * V[zb] + b_tot, ls="--", color="0.2", lw=1.5, alpha=0.85,
        label=fr"Ajuste total ($\phi_0 = {p_tot:.3f}$)",
    )
    ax1.plot(
        V[zb], p_s * V[zb] + b_s, ls="--", color="#257de0", lw=1.5, alpha=0.85,
        label=fr"Ajuste chicos ($\phi_{{0,s}} = {p_s:.3f}$)",
    )
    ax1.plot(
        V[zb], p_l * V[zb] + b_l, ls="--", color="#d63031", lw=1.5, alpha=0.85,
        label=fr"Ajuste grandes ($\phi_{{0,\ell}} = {p_l:.3f}$)",
    )
    ax1.set_xlabel(r"Volumen geométrico $V(r) = \frac{4}{3}\pi r^3$ [$\mu$m$^3$]")
    ax1.set_ylabel(r"Volumen sólido acumulado $M_i(r)$ [$\mu$m$^3$]")
    ax1.set_title("Volumen Sólido Acumulado por Especie")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Panel B: derivada continua dM_i/dV por ventana deslizante.
    ax2.plot(geo["r"], geo["phi_tot"], color="0.2", lw=2,
             label=r"Total $\phi_s(r) + \phi_\ell(r)$")
    ax2.plot(geo["r"], geo["phi_s"], color="#257de0", lw=2,
             label=r"Chicos $\phi_s(r) = dM_s/dV$")
    ax2.plot(geo["r"], geo["phi_l"], color="#d63031", lw=2,
             label=r"Grandes $\phi_\ell(r) = dM_\ell/dV$")
    ax2.axhline(2.0 * phi_nom_especie, color="0.4", ls="--", lw=1.2,
                label=fr"Nominal global ({2.0 * phi_nom_especie:.3f})")
    ax2.axhline(phi_nom_especie, color="gray", ls=":", lw=1.4,
                label=fr"Nominal por especie ({phi_nom_especie:.3f})")
    ax2.axvline(R_agg - r_l, color="gray", ls="-.", lw=1.2,
                label=r"Límite centros ($R_{\mathrm{agg}} - r_\ell$)")
    ax2.set_xlabel(r"Radio $r$ [$\mu$m]")
    ax2.set_ylabel(r"Densidad local $\phi_i(r)$")
    ax2.set_title(
        fr"Derivada Continua por Especie ($\Delta r = {geo['ancho_um']:.2f}\,\mu$m)"
    )
    ax2.set_ylim(0, max(0.55, p_tot * 1.5))
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def guardar_perfil_acumulado(perfil, ruta):
    """Guarda el perfil geometrico continuo dM_i/dV por especie en CSV."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tabla = np.column_stack([
        perfil["r"],
        perfil["phi_s"],
        perfil["phi_l"],
        perfil["phi_tot"],
        perfil["dV"],
    ])
    np.savetxt(
        ruta, tabla, delimiter=",", fmt="%.10g",
        header=("r_um,phi_s,phi_l,phi_tot,dV_um3; "
                f"ventana={perfil['ancho_um']:.6g}_um; "
                f"dr={perfil['dr']:.6g}_um; paso={perfil['paso']}_bins"),
        comments="# ",
    )


def resumen_bulk_perfil(perfil, r_min, r_max_bulk):
    """Fraccion volumetrica exacta en la cascara [r_min, r_max_bulk].

    Calcula (M_i(r_max) - M_i(r_min)) / (V(r_max) - V(r_min)) directamente
    sobre la acumulada geometrica (independiente del ancho de ventana).
    `disp` es la desviacion estandar ponderada por volumen del perfil continuo
    dentro del mismo rango y cuantifica la oscilacion radial en la escala de
    la ventana, no un error estadistico de la media.
    """
    r_grid = perfil["r_grid"]
    V_grid = perfil["V"]
    if r_min < r_grid[0] or r_max_bulk > r_grid[-1] or r_min >= r_max_bulk:
        raise ValueError("Rango bulk invalido respecto de la grilla radial.")

    V_lo = float(np.interp(r_min, r_grid, V_grid))
    V_hi = float(np.interp(r_max_bulk, r_grid, V_grid))
    dV_bulk = V_hi - V_lo

    en_bulk = (perfil["r"] >= r_min) & (perfil["r"] <= r_max_bulk)
    res = {}
    for clave in ("s", "l", "tot"):
        M_lo = float(np.interp(r_min, r_grid, perfil[f"M_{clave}"]))
        M_hi = float(np.interp(r_max_bulk, r_grid, perfil[f"M_{clave}"]))
        media = (M_hi - M_lo) / dV_bulk
        if np.any(en_bulk):
            w = perfil["dV"][en_bulk]
            w = w / w.sum()
            phi_b = perfil[f"phi_{clave}"][en_bulk]
            disp = float(np.sqrt(np.sum(w * (phi_b - media) ** 2)))
        else:
            disp = float("nan")
        res[clave] = {"phi": float(media), "disp": disp, "dV": float(dV_bulk)}
    return res
# =============================================================================
# Punto de entrada
# =============================================================================

def main(n_particulas=None, output_dir=FIGS):
    """Corre el diagnostico bisdisperso.

    La composicion no se declara por numero sino por volumen: phi_s = phi_l =
    PHI_OBJETIVO/2. Con q = (r_l/r_s)^3, N_s = 64 N_l y el reparto volumetrico
    sale 50/50 por construccion.
    """
    V_agg = (4.0 / 3.0) * np.pi * R_AGG ** 3
    v_s = (4.0 / 3.0) * np.pi * R_S ** 3
    v_l = (4.0 / 3.0) * np.pi * R_L ** 3

    N_l = int(round(0.5 * PHI_OBJETIVO * V_agg / v_l))
    N_s = int(round(Q_NUMERICO * N_l))
    r_max = max(R_S, R_L)
    sigma_s = C_SIGMA * R_S
    sigma_l = C_SIGMA * R_L

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"N_s={N_s}  N_l={N_l}  N={N_s + N_l}  q={N_s / N_l:.3f}")
    print(
        f"c_sigma={C_SIGMA}  sigma_s={sigma_s:.4f}  sigma_l={sigma_l:.4f}  "
        f"s_s={sigma_s / (FACTOR_H * R_S):.3f}  s_l={sigma_l / (FACTOR_H * R_S):.3f}"
    )
    print(f"T_seleccion={T_SELECCION:g}  seed={SEED}")

    L_box, n_vox, h = construir_grilla(R_AGG, R_S, r_max, FACTOR_H, c_sigma=C_SIGMA)
    V_vox = h ** 3
    cell_size = 2.0 * r_max * 1.5
    d_cell = L_box / int(L_box / cell_size)
    print("L:", L_box, "n_vox:", n_vox, "h:", h)
    print(
        f"cell_size={cell_size:.4f}  2*r_max={2.0 * r_max:.4f}  "
        f"d_cell={d_cell:.4f}  cumple={d_cell >= 2.0 * r_max}"
    )

    F, pos, rad, ghosts, centro = generar_campo_densidad(
        N_s, N_l, R_S, R_L, R_AGG, C_SIGMA, T=T_SELECCION, seed=SEED
    )
    n_s_col = int(np.isclose(rad, R_S).sum())
    n_l_col = int(np.isclose(rad, R_L).sum())
    print(
        f"El algoritmo genero {len(rad)}/{N_s + N_l} "
        f"({100.0 * len(rad) / (N_s + N_l):.1f}%)  "
        f"chicas={n_s_col}/{N_s}  grandes={n_l_col}/{N_l}  "
        f"q_col={n_s_col / max(n_l_col, 1):.2f}  ghosts={len(ghosts)}"
    )

    dist2 = distancias_al_centro(n_vox, h, centro)
    _densidad_F, densidad_r, _delta_r = histograma_radial(
        F, dist2, R_AGG, N_ANILLOS, V_vox
    )

    # Conservacion del campo real (F ya viene normalizado por particula y no incluye ghosts).
    vol_real_grilla = np.sum(F) * V_vox
    vol_real_teorico = n_s_col * v_s + n_l_col * v_l
    print("Volumen real integrado de F:", vol_real_grilla)
    print("Volumen real teorico:", vol_real_teorico)
    print("Ratio real:", vol_real_grilla / vol_real_teorico)

    # Conservacion total: los ghosts se suman aparte como volumen geometrico.
    vol_ghosts = len(ghosts) * v_l
    print("Volumen total (real de F + ghosts):", vol_real_grilla + vol_ghosts)
    print("Volumen total teorico:", vol_real_teorico + vol_ghosts)

    # phi global y por especie, contando solo granos reales.
    phi_s = n_s_col * v_s / V_agg
    phi_l = n_l_col * v_l / V_agg
    print(f"phi global={phi_s + phi_l:.4f}  phi_s={phi_s:.4f}  phi_l={phi_l:.4f}")
    print(f"phi nominal={PHI_OBJETIVO:.4f}  phi_s nominal=phi_l nominal={0.5 * PHI_OBJETIVO:.4f}")

    graficar_perfil_radial(densidad_r, output_dir / "densidad_r.png")

    r, M, V, zona_bulk, pendiente, intercepto = diagnostico_acumulativo(
        F, dist2, V_vox, R_AGG, r_max
    )
    print(f"Fraccion de empaquetamiento ajustada en el bulk: phi_0 = {pendiente:.4f}")

    graficar_diagnostico(
        r, M, V, zona_bulk, pendiente, intercepto,
        output_dir / "plot_nuevo.png",
    )

    # ------------------------------------------------------------------
    # phi por especie: acumulada geometrica exacta y derivada continua
    # ------------------------------------------------------------------
    perfil_geo = perfil_phi_geometrico(
        pos, rad, centro, R_AGG, R_S, R_L, ancho_ventana_um=ANCHO_VENTANA_GEO
    )
    p_tot, _ = perfil_geo["fits"]["tot"]
    p_s, _ = perfil_geo["fits"]["s"]
    p_l, _ = perfil_geo["fits"]["l"]
    print(
        f"Acumulada geometrica: dr={perfil_geo['dr']:.4f} um  "
        f"paso={perfil_geo['paso']} bins  ventana={perfil_geo['ancho_um']:.3f} um  "
        f"puntos={len(perfil_geo['r'])}"
    )
    print(
        f"  fraccion del volumen solido dentro de r < R_agg: "
        f"s={perfil_geo['frac_solido_dentro_s']:.6f}  "
        f"l={perfil_geo['frac_solido_dentro_l']:.6f}"
    )
    print(
        f"  phi medio geometrico en la bola: "
        f"{perfil_geo['M_tot'][-1] / V_agg:.4f} "
        f"(igual al global: el generador exige centro <= R_agg - r_i)"
    )
    print(
        f"  ajuste lineal M_i(V) en r in [{R_BULK_MIN}, {R_AGG - R_L:.1f}] um: "
        f"phi_0,s={p_s:.4f}  phi_0,l={p_l:.4f}  phi_0,tot={p_tot:.4f}"
    )

    for mult_rl in (2.0, 4.0):
        r_corte = R_AGG - mult_rl * R_L
        if r_corte <= R_BULK_MIN:
            continue
        bulk_geo = resumen_bulk_perfil(perfil_geo, R_BULK_MIN, r_corte)
        print(
            f"  bulk exacto r in [{R_BULK_MIN}, {r_corte:.2f}] (R-{int(mult_rl)}r_l): "
            f"phi_s={bulk_geo['s']['phi']:.4f} +- {bulk_geo['s']['disp']:.4f}  "
            f"phi_l={bulk_geo['l']['phi']:.4f} +- {bulk_geo['l']['disp']:.4f}  "
            f"total={bulk_geo['s']['phi'] + bulk_geo['l']['phi']:.4f}"
        )

    etiqueta = f"R{int(R_AGG)}_csig{C_SIGMA:g}_T{T_SELECCION:g}_s{SEED}"
    guardar_perfil_acumulado(
        perfil_geo, Path("data/processed") / f"perfil_phi_geo_{etiqueta}.csv"
    )
    print(f"  guardado: data/processed/perfil_phi_geo_{etiqueta}.csv")

    graficar_perfil_especies_acumulado(
        perfil_geo, 0.5 * PHI_OBJETIVO, R_AGG, R_L,
        output_dir / "densidad_por_especie_acum.png",
    )
    stats_Z = analisis_coordinacion(pos, rad, R_S, R_L)
    Z = stats_Z["Z"]
    Z_mean = stats_Z["Z_mean"]
    print(
        f"<Z>={Z_mean:.4f}  <Z>_s={stats_Z['Z_s_mean']:.4f}  "
        f"<Z>_l={stats_Z['Z_l_mean']:.4f}  suma_Z={Z.sum()} "
        f"(2(N-1)={2 * (len(pos) - 1)})"
    )
    print(
        f"Pares: ss={stats_Z['n_pares_ss']}  ll={stats_Z['n_pares_ll']}  "
        f"sl={stats_Z['n_pares_sl']} | "
        f"<Z_ll>={stats_Z['Z_ll_mean']:.4f}  <Z_sl>_l={stats_Z['Z_sl_l_mean']:.4f}  "
        f"<Z_ss>={stats_Z['Z_ss_mean']:.4f}  <Z_sl>_s={stats_Z['Z_sl_s_mean']:.4f}"
    )

    conn = conectividad_esqueleto_grande(pos, rad, R_L)
    frac_mayor = conn["tam_mayor"] / max(conn["n_l"], 1)
    print("Conectividad esqueleto grande (solo contactos l-l):")
    print(
        f"  n_l={conn['n_l']}  componentes={conn['n_componentes']}  "
        f"tam_mayor={conn['tam_mayor']} ({frac_mayor:.4f} de n_l)  "
        f"frac_aislados_ll={conn['frac_aislados_ll']:.4f}"
    )

    r_casc, z_s_r, z_l_r = coordinacion_radial_por_especie(
        pos, rad, Z, centro, R_AGG, R_S, R_L
    )
    print("Perfil radial de coordinacion por especie:")
    print("      r    <Z_s>    <Z_l>")
    for ri, zs, zl in zip(r_casc, z_s_r, z_l_r):
        print(f"  {ri:6.2f}  {zs:7.4f}  {zl:7.4f}")

    graficar_cordiancion(Z, Z_mean, output_dir / "histograma_Z.png")


if __name__ == "__main__":
    main()
