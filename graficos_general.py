"""Diagnósticos y gráficos generalizados para agregados granulares polidispersos.

Soporta cualquier dominio afín H (Esfera, Elipsoide, Cubo/Prisma, Paralelepípedo
monoclínico/triclínico) usando freud (vecinos MIC y g(r) en C++), SciPy
(binned_statistic) y Numba (acumulación homotética M(lambda)).
"""

from __future__ import annotations

import math
from pathlib import Path

import freud
import matplotlib
import numpy as np
from numba import njit
from scipy.stats import binned_statistic

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aggregate_builder as ab


# =============================================================================
# 1. UTILIDADES GEOMÉTRICAS Y CAJA FREUD (MIC EXACTA PARA CUALQUIER H)
# =============================================================================

def _guardar_fig(fig, ruta: str | Path, **kwargs) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150, **kwargs)
    plt.close(fig)


def _inferir_geometria_y_dominio(
    geometria: str, H: np.ndarray | None, centro: np.ndarray | None,
    R_agg: float | None, M_base: np.ndarray | None = None,
) -> dict:
    """Normaliza parámetros geométricos para Esfera, Elipsoide, Cubo o Paralelepípedo."""
    es_esf = geometria.strip().lower().startswith("esf")
    H_arr = None if H is None else np.asarray(H, dtype=np.float64)
    H_inv, H_perp = ab.calcular_alturas_perpendiculares(H_arr) if H_arr is not None else (None, None)

    if es_esf:
        if R_agg is None:
            raise ValueError("Para geometria='Esfera' se requiere R_agg.")
        M_arr = np.eye(3, dtype=np.float64) if M_base is None else np.asarray(M_base, dtype=np.float64)
        A = float(R_agg) * M_arr
        A_inv = np.linalg.inv(A)
        V_dom = (4.0 / 3.0) * math.pi * abs(float(np.linalg.det(A)))
        L_char = float(np.min(np.linalg.svd(A, compute_uv=False)))
        c_def = (H_arr @ np.full(3, 0.5)) if H_arr is not None else np.zeros(3)
        es_pura = bool(np.allclose(M_arr, np.eye(3), atol=1e-6))
    else:
        if H_arr is None:
            raise ValueError("Para geometria='Cubo' / 'Paralelepípedo' se requiere la matriz H.")
        A, A_inv = H_arr, H_inv
        V_dom = abs(float(np.linalg.det(H_arr)))
        L_char = 0.5 * float(np.min(H_perp))
        c_def = H_arr @ np.full(3, 0.5)
        es_pura = False

    return {
        "es_esfera": es_esf,
        "es_esfera_pura": es_pura,
        "A": A,
        "A_inv": A_inv,
        "H": H_arr,
        "H_inv": H_inv,
        "H_perp": H_perp,
        "centro": c_def if centro is None else np.asarray(centro, dtype=np.float64),
        "V_dom": V_dom,
        "R_agg": None if R_agg is None else float(R_agg),
        "R_eq": (3.0 * V_dom / (4.0 * math.pi)) ** (1.0 / 3.0),
        "L_char": L_char,
    }


def _lambda_particulas(pos: np.ndarray, dom: dict) -> np.ndarray:
    """Coordenada homotética lambda_i in [0, 1] del centro de cada partícula."""
    if dom["es_esfera"]:
        return np.linalg.norm((pos - dom["centro"]) @ dom["A_inv"].T, axis=1)
    return 2.0 * np.max(np.abs(pos @ dom["H_inv"].T - 0.5), axis=1)


def _caja_y_puntos_freud(pos: np.ndarray, r_cut: float, H: np.ndarray | None, periodic: tuple[bool, bool, bool]):
    """Construye (freud.box.Box, pts_rot) con MIC exacta para periodicidad total o parcial."""
    pos = np.asarray(pos, dtype=np.float64)
    if H is not None and any(bool(p) for p in periodic):
        R, U = ab.qr_triclinica(H)
        pts = pos @ R.T - 0.5 * U.sum(axis=1)
        _, H_perp = ab.calcular_alturas_perpendiculares(U)
        U_eff = U.copy()
        for k in range(3):
            if not periodic[k]:
                U_eff[:, k] *= max(3.0, 2.0 + 3.0 * r_cut / max(H_perp[k], 1e-12))
        return freud.box.Box.from_matrix(U_eff), pts
    span = np.ptp(pos, axis=0) if len(pos) else np.ones(3)
    return freud.box.Box.from_box(span + 4.0 * r_cut + 1.0), pos - pos.mean(axis=0)


def _pares_vecinos_mic(
    pos: np.ndarray, rad: np.ndarray, r_cut: float,
    H: np.ndarray | None = None, s_pos: np.ndarray | None = None,
    periodic: tuple[bool, bool, bool] = (False, False, False),
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (pares [M, 2], distancias [M]) con MIC exacta vía freud.AABBQuery."""
    pos = np.asarray(pos, dtype=np.float64)
    if len(pos) < 2:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.float64)
    box, pts = _caja_y_puntos_freud(pos, r_cut, H, periodic)
    nl = freud.locality.AABBQuery(box, pts).query(pts, {"r_max": r_cut, "exclude_ii": True}).toNeighborList()
    mask = nl.query_point_indices < nl.point_indices
    pares = np.column_stack([nl.query_point_indices[mask], nl.point_indices[mask]]).astype(np.int64)
    return pares, nl.distances[mask].astype(np.float64)


# =============================================================================
# 2. PERFIL HOMOTÉTICO ACUMULADO M(V) Y DERIVADA phi(lambda) = dM/dV
# =============================================================================

@njit(inline="always")
def _cap(u):
    if u <= -1.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return 0.25 * (2.0 + 3.0 * u - u * u * u)


@njit(fastmath=True)
def _acumular_M_esfera_jit(dists, rad, vol_part, R_agg, n_bins):
    dR = R_agg / n_bins
    diff = np.zeros(n_bins + 2, dtype=np.float64)
    M_par = np.zeros(n_bins + 1, dtype=np.float64)
    for p in range(len(rad)):
        d, a, v = dists[p], rad[p], vol_part[p]
        i_lo = max(1, int(math.floor((d - a) / dR)) + 1)
        i_hi = min(n_bins, int(math.floor((d + a) / dR)))
        if i_hi + 1 <= n_bins:
            diff[i_hi + 1] += v
        for i in range(i_lo, i_hi + 1):
            R = i * dR
            if R + d <= a:
                M_par[i] += (4.0 / 3.0) * math.pi * (R**3)
            elif d > 0.0:
                t = R + a - d
                M_par[i] += math.pi * t * t * (d*d + 2.0*d*a - 3.0*a*a + 2.0*d*R + 6.0*a*R - 3.0*R*R) / (12.0 * d)
    acc = 0.0
    for i in range(1, n_bins + 1):
        acc += diff[i]
        M_par[i] += acc
    return M_par


@njit(fastmath=True)
def _acumular_M_elipsoide_jit(lam_i, dn_dlam, rad, vol_part, n_bins):
    dlam = 1.0 / n_bins
    diff = np.zeros(n_bins + 2, dtype=np.float64)
    M_par = np.zeros(n_bins + 1, dtype=np.float64)
    for p in range(len(rad)):
        li, dl, a, v = lam_i[p], dn_dlam[p], rad[p], vol_part[p]
        w = a / max(dl, 1e-12)
        i_lo = max(1, int(math.floor((li - w) / dlam)) + 1)
        i_hi = min(n_bins, int(math.floor((li + w) / dlam)))
        if i_hi + 1 <= n_bins:
            diff[i_hi + 1] += v
        for i in range(i_lo, i_hi + 1):
            M_par[i] += v * _cap((i * dlam - li) * dl / a)
    acc = 0.0
    for i in range(1, n_bins + 1):
        acc += diff[i]
        M_par[i] += acc
    return M_par


@njit(fastmath=True)
def _acumular_M_caja_jit(d_perp, H_perp, rad, vol_part, n_bins):
    dlam = 1.0 / n_bins
    diff = np.zeros(n_bins + 2, dtype=np.float64)
    M_par = np.zeros(n_bins + 1, dtype=np.float64)
    h0, h1, h2 = 0.5 * H_perp[0], 0.5 * H_perp[1], 0.5 * H_perp[2]
    for p in range(len(rad)):
        a, v = rad[p], vol_part[p]
        inv_a = 1.0 / a
        d0, d1, d2 = d_perp[p, 0], d_perp[p, 1], d_perp[p, 2]
        lam_lo = max(max((d0 - a) / h0, (d1 - a) / h1), (d2 - a) / h2)
        lam_hi = max(max((d0 + a) / h0, (d1 + a) / h1), (d2 + a) / h2)
        i_lo = max(1, int(math.floor(lam_lo / dlam)) + 1)
        i_hi = min(n_bins, int(math.floor(lam_hi / dlam)))
        if i_hi + 1 <= n_bins:
            diff[i_hi + 1] += v
        for i in range(i_lo, i_hi + 1):
            l = i * dlam
            f0 = _cap((l * h0 - d0) * inv_a) - _cap((-l * h0 - d0) * inv_a)
            f1 = _cap((l * h1 - d1) * inv_a) - _cap((-l * h1 - d1) * inv_a)
            f2 = _cap((l * h2 - d2) * inv_a) - _cap((-l * h2 - d2) * inv_a)
            M_par[i] += v * f0 * f1 * f2
    acc = 0.0
    for i in range(1, n_bins + 1):
        acc += diff[i]
        M_par[i] += acc
    return M_par


def perfil_phi_homotetico(
    pos: np.ndarray, rad: np.ndarray, geometria: str = "Esfera",
    H: np.ndarray | None = None, centro: np.ndarray | None = None,
    R_agg: float | None = None, M_base: np.ndarray | None = None,
    periodic: tuple[bool, bool, bool] = (False, False, False),
    n_bins: int = 800, ancho_ventana_lambda: float | None = None,
    lambda_bulk_min: float = 0.15, r_max_exclusion: float | None = None,
) -> dict:
    """Calcula M(lambda) acumulado dentro de Omega(lambda) y phi(lambda) = dM/dV."""
    pos, rad = np.asarray(pos, dtype=np.float64), np.asarray(rad, dtype=np.float64)
    dom = _inferir_geometria_y_dominio(geometria, H, centro, R_agg, M_base=M_base)
    n_bins = int(n_bins)
    lam = np.linspace(0.0, 1.0, n_bins + 1)
    dlam = 1.0 / n_bins
    V = (lam**3) * dom["V_dom"]
    vol_part = (4.0 / 3.0) * np.pi * (rad**3)
    vol_total = float(vol_part.sum())

    if dom["es_esfera_pura"]:
        dists = np.linalg.norm(pos - dom["centro"], axis=1)
        M_tot = _acumular_M_esfera_jit(dists, rad, vol_part, dom["R_agg"], n_bins)
    elif dom["es_esfera"]:
        u = (pos - dom["centro"]) @ dom["A_inv"].T
        lam_i = np.linalg.norm(u, axis=1)
        g_norm = np.linalg.norm(u @ dom["A_inv"], axis=1)
        dn_dlam = np.where(lam_i > 1e-12, lam_i / np.maximum(g_norm, 1e-12), dom["L_char"])
        M_tot = _acumular_M_elipsoide_jit(lam_i, dn_dlam, rad, vol_part, n_bins)
    else:
        d_perp = np.abs(pos @ dom["H_inv"].T - 0.5) * dom["H_perp"][None, :]
        M_tot = _acumular_M_caja_jit(d_perp, dom["H_perp"], rad, vol_part, n_bins)

    r_excl = float(rad.max()) if (r_max_exclusion is None and len(rad)) else float(r_max_exclusion or 0.0)
    todo_per = (not dom["es_esfera"]) and all(bool(p) for p in periodic)
    lam_excl = None if todo_per else max(0.0, 1.0 - r_excl / max(dom["L_char"], 1e-12))
    zona_bulk = (lam >= lambda_bulk_min) & (lam <= (0.99 if todo_per else lam_excl))

    if np.count_nonzero(zona_bulk) >= 2:
        p_tot, b_tot = (float(x) for x in np.polyfit(V[zona_bulk], M_tot[zona_bulk], 1))
    else:
        p_tot, b_tot = (float(M_tot[-1] / V[-1]) if V[-1] > 0 else 0.0), 0.0

    w_lam = ancho_ventana_lambda or min(0.25, max(0.04, 2.0 * r_excl / max(dom["L_char"], 1e-12)))
    paso = max(1, min(int(round(w_lam / dlam)), n_bins - 1))
    dV = V[paso:] - V[:-paso]

    return {
        "geometria": geometria, "V_dom": dom["V_dom"], "R_eq": dom["R_eq"], "L_char": dom["L_char"],
        "lambda": 0.5 * (lam[paso:] + lam[:-paso]), "lambda_grid": lam, "V": V, "M_tot": M_tot,
        "zona_bulk": zona_bulk, "lam_exclusion": lam_excl, "fit_tot": (p_tot, b_tot),
        "phi_tot": (M_tot[paso:] - M_tot[:-paso]) / dV, "dV": dV, "dlam": dlam, "paso": paso,
        "ancho_lambda": paso * dlam, "ancho_um": paso * dlam * dom["L_char"],
        "frac_solido_dentro": float(M_tot[-1] / vol_total) if vol_total > 0 else 1.0,
    }


def graficar_perfil_phi_homotetico(geo: dict, ruta: str | Path, phi_obj: float | None = None) -> None:
    """Dos paneles: M(V) acumulado y derivada local phi(lambda) = dM/dV."""
    V, zb, (p_tot, b_tot) = geo["V"], geo["zona_bulk"], geo["fit_tot"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax1.plot(V, geo["M_tot"], color="#1f2937", lw=2.0, label=r"$M(V)$ acumulado")
    if np.any(zb):
        ax1.plot(V[zb], p_tot * V[zb] + b_tot, "--", color="#d63031", lw=1.6, label=fr"Ajuste bulk ($\phi_0 = {p_tot:.4f}$)")
    ax1.set(xlabel=r"Volumen homotético $V(\lambda) = \lambda^3 V_{\mathrm{dom}}$ [$\mu$m$^3$]",
            ylabel=r"Volumen sólido acumulado $M(\lambda)$ [$\mu$m$^3$]",
            title=f"Volumen sólido acumulado ({geo['geometria']})")
    ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)

    ax2.plot(geo["lambda"], geo["phi_tot"], color="#1f2937", lw=2.0, label=r"$\phi(\lambda) = dM/dV$")
    ax2.axhline(p_tot, color="#d63031", ls="--", lw=1.3, label=fr"$\phi_0$ bulk = {p_tot:.4f}")
    if phi_obj is not None:
        ax2.axhline(float(phi_obj), color="#0984e3", ls=":", lw=1.6, label=fr"$\phi_{{\mathrm{{obj}}}} = {float(phi_obj):.4f}$")
    if geo["lam_exclusion"] is not None:
        ax2.axvline(geo["lam_exclusion"], color="#636e72", ls="-.", lw=1.2, label=fr"Zona borde ($\lambda = {geo['lam_exclusion']:.2f}$)")
    ymax = max(0.55, p_tot * 1.45, (float(phi_obj) * 1.4 if phi_obj is not None else 0.0))
    ax2.set(xlabel=r"Escala homotética $\lambda \in [0, 1]$", ylabel=r"Densidad local $\phi(\lambda)$",
            title=fr"Derivada $\phi(\lambda)=dM/dV$ ($\Delta\lambda={geo['ancho_lambda']:.3f}$, $\approx {geo['ancho_um']:.2f}\,\mu$m)",
            xlim=(0.0, 1.0), ylim=(0.0, ymax))
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
    L_c = geo["L_char"]
    ax2.secondary_xaxis("top", functions=(lambda x: x * L_c, lambda x: x / max(L_c, 1e-12))).set_xlabel(
        r"Distancia característica al centro $\lambda L_{\mathrm{char}}$ [$\mu$m]", fontsize=9
    )
    fig.tight_layout()
    _guardar_fig(fig, ruta)


def guardar_perfil_phi_csv(geo: dict, ruta: str | Path) -> None:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        ruta, np.column_stack([geo["lambda"], geo["lambda"] * geo["L_char"], geo["phi_tot"], geo["dV"]]),
        delimiter=",", fmt="%.10g", comments="# ",
        header=(f"lambda,dist_char_um,phi_tot,dV_um3; geometria={geo['geometria']}; "
                f"dlam_ventana={geo['ancho_lambda']:.6g}; ancho_um={geo['ancho_um']:.6g}"),
    )


# =============================================================================
# 3. DISTRIBUCIÓN DE TAMAÑOS, COORDINACIÓN Z, g(r) Y CORTES DE F
# =============================================================================

def histograma_phi_por_radio(rad: np.ndarray, V_dom: float, n_bins: int = 20, rango=None) -> dict:
    """Contribución de cada bin de radio a phi_sim = V_solido / V_dom vía np.histogram."""
    rad = np.asarray(rad, dtype=np.float64)
    vols = (4.0 / 3.0) * np.pi * (rad**3)
    r_lo, r_hi = (float(rad.min()), float(rad.max())) if rango is None else (float(rango[0]), float(rango[1]))
    if abs(r_hi - r_lo) < 1e-12:
        r_lo, r_hi, n_bins = r_lo * 0.95, r_hi * 1.05, 1
    conteo, bordes = np.histogram(rad, bins=n_bins, range=(r_lo, r_hi))
    vol_bin, _ = np.histogram(rad, bins=bordes, weights=vols)
    phi_bin = vol_bin / float(V_dom)
    return {
        "bordes": bordes, "centros": 0.5 * (bordes[:-1] + bordes[1:]),
        "phi_bin": phi_bin, "conteo": conteo.astype(np.int64), "vol_bin": vol_bin,
        "phi_total": float(phi_bin.sum()), "V_dom": float(V_dom),
    }


def graficar_distribucion_tamanos(
    rad: np.ndarray, V_dom: float, ruta: str | Path, n_bins: int = 20,
    alpha: float | None = None, r_min: float | None = None, r_max: float | None = None,
    phi_obj: float | None = None,
) -> dict:
    """Dos paneles: PDF numérica p(r) vs teórica y contribución a phi_sim por bin."""
    rad = np.asarray(rad, dtype=np.float64)
    es_mono = (float(rad.max()) - float(rad.min())) < 1e-9
    h = histograma_phi_por_radio(rad, V_dom, n_bins=(1 if es_mono else n_bins))
    anchos = np.diff(h["bordes"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    if es_mono:
        ax1.bar([float(rad[0])], [len(rad)], width=0.1 * float(rad[0]), color="#00b894", edgecolor="black")
        ax1.set(ylabel="Conteo de granos $N$", title=fr"Distribución monodispersa ($r_0 = {float(rad[0]):.3f}\,\mu$m, $N={len(rad)}$)")
    else:
        ax1.bar(h["centros"], h["conteo"] / (len(rad) * anchos), width=anchos, color="#00b894", edgecolor="black", alpha=0.8, label="Simulación")
        if alpha is not None and r_min is not None and r_max is not None and r_max > r_min:
            rg = np.linspace(r_min, r_max, 200)
            ax1.plot(rg, ab.powerlaw(rg, alpha, r_min, r_max), color="#d63031", lw=2.0, label=fr"Teórica ($\alpha={alpha:.2f}$)")
        ax1.set(ylabel=r"Densidad de probabilidad $p(r_g)$ [$\mu$m$^{-1}$]", title=fr"Distribución numérica de tamaños ($N={len(rad)}$)")
        ax1.legend(fontsize=9)
    ax1.set_xlabel(r"Radio de grano $r_g$ [$\mu$m]"); ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(h["centros"], h["phi_bin"], width=anchos, color="#4c78a8", edgecolor="black", alpha=0.85,
            label=fr"$\phi_{{\mathrm{{sim}}}}$ por bin (total = {h['phi_total']:.4f})")
    if phi_obj is not None and len(h["phi_bin"]) > 1:
        ref = float(phi_obj) / len(h["phi_bin"])
        ax2.axhline(ref, color="gray", ls="--", lw=1.3, label=fr"$\phi_{{\mathrm{{obj}}}}/M = {ref:.5f}$")
    ax2.set(xlabel=r"Radio de grano $r_g$ [$\mu$m]", ylabel=r"Contribución a $\phi_{\mathrm{sim}}$",
            title="Contribución al empaquetamiento por tamaño")
    ax2.legend(fontsize=9); ax2.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    _guardar_fig(fig, ruta)
    return h


def analisis_coordinacion(
    pos: np.ndarray, rad: np.ndarray, H: np.ndarray | None = None, s_pos: np.ndarray | None = None,
    periodic: tuple[bool, bool, bool] = (False, False, False), tol: float = 1e-4,
) -> dict:
    """Número de coordinación Z por contacto geométrico con MIC exacta (freud)."""
    pos, rad = np.asarray(pos, dtype=np.float64), np.asarray(rad, dtype=np.float64)
    n = len(pos)
    if n == 0:
        return {"Z": np.zeros(0, dtype=np.int64), "Z_mean": 0.0, "Z_std": 0.0, "n_pares_contacto": 0}
    pares, dist = _pares_vecinos_mic(pos, rad, 2.0 * float(rad.max()) + float(tol), H=H, s_pos=s_pos, periodic=periodic)
    pares_tocan = pares[dist <= (rad[pares[:, 0]] + rad[pares[:, 1]] + tol)] if len(pares) else pares
    Z = np.bincount(pares_tocan.ravel(), minlength=n).astype(np.int64)
    return {"Z": Z, "Z_mean": float(Z.mean()), "Z_std": float(Z.std()), "n_pares_contacto": int(len(pares_tocan))}


def graficar_coordinacion(
    pos: np.ndarray, rad: np.ndarray, coord: dict, ruta: str | Path,
    geometria: str = "Esfera", H: np.ndarray | None = None, centro: np.ndarray | None = None,
    R_agg: float | None = None, M_base: np.ndarray | None = None, n_casc: int = 10,
) -> None:
    """Tres paneles: P(Z), <Z>(lambda) y correlación Z vs radio r_g (scipy.stats.binned_statistic)."""
    Z, rad = coord["Z"], np.asarray(rad, dtype=np.float64)
    dom = _inferir_geometria_y_dominio(geometria, H, centro, R_agg, M_base=M_base)
    lam_i = _lambda_particulas(np.asarray(pos, dtype=np.float64), dom)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.5))

    z_max = max(1, int(Z.max()))
    ax1.bar(np.arange(z_max + 1), np.bincount(Z, minlength=z_max + 1) / max(len(Z), 1), color="#6c5ce7", edgecolor="black", alpha=0.85)
    ax1.axvline(coord["Z_mean"], color="#d63031", ls="--", lw=1.6, label=fr"$\langle Z \rangle = {coord['Z_mean']:.2f}$")
    ax1.set(xlabel="Número de coordinación $Z$", ylabel="Fracción de granos $P(Z)$", title="Distribución de contactos")
    ax1.legend(fontsize=9); ax1.grid(True, axis="y", alpha=0.3)

    z_med, edges, _ = binned_statistic(lam_i, Z, statistic="mean", bins=n_casc, range=(0.0, 1.0))
    z_std, _, _ = binned_statistic(lam_i, Z, statistic="std", bins=edges)
    z_cnt, _, _ = binned_statistic(lam_i, Z, statistic="count", bins=edges)
    z_err = np.where(z_cnt > 0, z_std / np.sqrt(np.maximum(z_cnt, 1)), np.nan)
    ax2.errorbar(0.5 * (edges[:-1] + edges[1:]), z_med, yerr=z_err, fmt="o-", color="#0984e3", capsize=3, lw=1.8)
    ax2.axhline(coord["Z_mean"], color="#d63031", ls="--", lw=1.2)
    ax2.set(xlabel=r"Escala homotética $\lambda$", ylabel=r"$\langle Z \rangle(\lambda)$",
            title="Coordinación en capas homotéticas", xlim=(0.0, 1.0))
    ax2.grid(True, alpha=0.3)

    if (float(rad.max()) - float(rad.min())) < 1e-9:
        ax3.text(0.5, 0.5, f"Sistema monodisperso\nr_0 = {rad[0]:.3f} µm\n<Z> = {coord['Z_mean']:.2f}",
                 ha="center", va="center", transform=ax3.transAxes, fontsize=11)
        ax3.set_title("Z vs radio de grano")
    else:
        ax3.scatter(rad, Z, s=10, alpha=0.25, color="#2d3436", edgecolors="none", label="Granos")
        nb = min(12, max(4, len(rad) // 40))
        zm, rb, _ = binned_statistic(rad, Z, statistic="mean", bins=nb)
        ax3.plot(0.5 * (rb[:-1] + rb[1:]), zm, "o-", color="#d63031", lw=2.0, label=r"$\langle Z \rangle(r_g)$")
        ax3.set(xlabel=r"Radio de grano $r_g$ [$\mu$m]", ylabel="Número de coordinación $Z$", title=r"Dependencia de $Z$ con el tamaño")
        ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

    fig.tight_layout()
    _guardar_fig(fig, ruta)


def calcular_gr(
    pos: np.ndarray, rad: np.ndarray, geometria: str = "Esfera", H: np.ndarray | None = None,
    s_pos: np.ndarray | None = None, centro: np.ndarray | None = None, R_agg: float | None = None,
    M_base: np.ndarray | None = None, periodic: tuple[bool, bool, bool] = (False, False, False),
    r_max_gr: float | None = None, n_bins: int = 80,
) -> dict:
    """Calcula g(r) vía freud.density.RDF (periódico) o filtro bulk + freud.AABBQuery (confinado)."""
    pos, rad = np.asarray(pos, dtype=np.float64), np.asarray(rad, dtype=np.float64)
    dom = _inferir_geometria_y_dominio(geometria, H, centro, R_agg, M_base=M_base)
    r_max_gr = float(r_max_gr or min(6.0 * float(rad.mean()), 0.45 * dom["L_char"]))

    if (not dom["es_esfera"]) and all(bool(p) for p in periodic):
        box, pts = _caja_y_puntos_freud(pos, r_max_gr, dom["H"], periodic)
        rdf = freud.density.RDF(bins=n_bins, r_max=r_max_gr).compute((box, pts))
        return {"r": rdf.bin_centers.astype(np.float64), "g_r": rdf.rdf.astype(np.float64), "r_max_gr": r_max_gr}

    pares, dist = _pares_vecinos_mic(pos, rad, r_max_gr, H=dom["H"], s_pos=s_pos, periodic=periodic)
    bordes = np.linspace(0.0, r_max_gr, n_bins + 1)
    dV_shell = (4.0 / 3.0) * np.pi * (bordes[1:] ** 3 - bordes[:-1] ** 3)
    en_bulk = _lambda_particulas(pos, dom) <= max(0.0, 1.0 - r_max_gr / max(dom["L_char"], 1e-12))
    n_ref = int(np.count_nonzero(en_bulk))
    if n_ref < 5 or len(pares) == 0:
        g_r = np.zeros(n_bins, dtype=np.float64)
    else:
        counts, _ = np.histogram(np.concatenate([dist[en_bulk[pares[:, 0]]], dist[en_bulk[pares[:, 1]]]]), bins=bordes)
        g_r = counts / (n_ref * (len(pos) / dom["V_dom"]) * dV_shell)
    return {"r": 0.5 * (bordes[:-1] + bordes[1:]), "g_r": g_r, "r_max_gr": r_max_gr}


def graficar_gr(gr_data: dict, rad: np.ndarray, ruta: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(gr_data["r"], gr_data["g_r"], color="#1f2937", lw=1.8, label=r"$g(r)$")
    ax.axhline(1.0, color="gray", ls="--", lw=1.2, label="Gas ideal ($g=1$)")
    ax.axvline(2.0 * float(np.min(rad)), color="#d63031", ls=":", lw=1.3, label=fr"$2 r_{{\min}} = {2*np.min(rad):.2f}\,\mu$m")
    ax.axvline(2.0 * float(np.mean(rad)), color="#0984e3", ls="-.", lw=1.3, label=fr"$2 \langle r \rangle = {2*np.mean(rad):.2f}\,\mu$m")
    ax.set(xlabel=r"Distancia entre centros $r$ [$\mu$m]", ylabel=r"$g(r)$", title="Función de distribución radial $g(r)$")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _guardar_fig(fig, ruta)


def graficar_cortes_campo_F(F: np.ndarray, ruta: str | Path, phi_obj: float | None = None) -> None:
    nx, ny, nz = F.shape
    cortes = [
        (F[:, :, nz // 2].T, r"Plano $s_3 = 0.5$", r"$s_1$", r"$s_2$"),
        (F[:, ny // 2, :].T, r"Plano $s_2 = 0.5$", r"$s_1$", r"$s_3$"),
        (F[nx // 2, :, :].T, r"Plano $s_1 = 0.5$", r"$s_2$", r"$s_3$"),
    ]
    vmax = max(float(np.percentile(F, 99.5)), (phi_obj * 1.5 if phi_obj else 0.5))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    for ax, (sl, titulo, xl, yl) in zip(axes, cortes):
        im = ax.imshow(sl, origin="lower", extent=[0, 1, 0, 1], vmin=0.0, vmax=vmax, cmap="viridis", aspect="equal")
        ax.set(title=titulo, xlabel=xl, ylabel=yl)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02).set_label(r"Campo de densidad local $F(\mathbf{s})$")
    fig.suptitle("Cortes centrales del campo continuo de densidad", y=1.02)
    _guardar_fig(fig, ruta, bbox_inches="tight")


def generar_suite_graficos(
    pos: np.ndarray, rad: np.ndarray, geometria: str = "Esfera", H: np.ndarray | None = None,
    s_pos: np.ndarray | None = None, centro: np.ndarray | None = None, R_agg: float | None = None,
    M_base: np.ndarray | None = None, periodic: tuple[bool, bool, bool] = (False, False, False),
    phi_obj: float | None = None, alpha: float | None = None, r_min: float | None = None,
    r_max: float | None = None, F: np.ndarray | None = None,
    carpeta_salida: str | Path = "figures", prefijo: str = "diag",
) -> dict:
    """Genera todos los gráficos diagnósticos en `carpeta_salida` y devuelve métricas."""
    carpeta = Path(carpeta_salida)
    carpeta.mkdir(parents=True, exist_ok=True)
    dom = _inferir_geometria_y_dominio(geometria, H, centro, R_agg, M_base=M_base)
    kw_dom = dict(geometria=geometria, H=H, centro=centro, R_agg=R_agg, M_base=M_base)

    geo = perfil_phi_homotetico(pos, rad, periodic=periodic, **kw_dom)
    graficar_perfil_phi_homotetico(geo, carpeta / f"{prefijo}_phi_homotetico.png", phi_obj=phi_obj)
    guardar_perfil_phi_csv(geo, carpeta / f"{prefijo}_phi_homotetico.csv")

    hist = graficar_distribucion_tamanos(rad, dom["V_dom"], carpeta / f"{prefijo}_tamanos_phi.png",
                                         alpha=alpha, r_min=r_min, r_max=r_max, phi_obj=phi_obj)
    coord = analisis_coordinacion(pos, rad, H=dom["H"], s_pos=s_pos, periodic=periodic)
    graficar_coordinacion(pos, rad, coord, carpeta / f"{prefijo}_coordinacion.png", **kw_dom)

    gr = calcular_gr(pos, rad, s_pos=s_pos, periodic=periodic, **kw_dom)
    graficar_gr(gr, rad, carpeta / f"{prefijo}_gr.png")

    if F is not None:
        graficar_cortes_campo_F(F, carpeta / f"{prefijo}_cortes_F.png", phi_obj=phi_obj)

    return {
        "phi_bulk": geo["fit_tot"][0], "phi_total": hist["phi_total"],
        "frac_solido_dentro": geo["frac_solido_dentro"], "Z_mean": coord["Z_mean"],
        "Z_std": coord["Z_std"], "n_pares_contacto": coord["n_pares_contacto"], "carpeta": str(carpeta),
    }
