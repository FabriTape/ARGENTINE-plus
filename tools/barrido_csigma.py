"""Barrido sistemático en c_sigma (sigma_i = c_sigma * r_i).

Evalúa la dispersión radial de phi_s, phi_l y phi_tot en el bulk (con ventana
geométrica fija Delta r = 2 r_l = 3.2 um), el reparto volumétrico, el pico de
pared, la conservación de volumen, los pares de contacto (ss, ll, sl), la
conectividad del esqueleto grande y la distribución del número de coordinación
Z (global y por especie) en función de c_sigma.

Uso:
    python3 tools/barrido_csigma.py

Salidas:
    data/processed/barrido_csigma_R30.csv
    data/processed/barrido_csigma_R30_resumen.csv
    figures/barrido_csigma_phi.png
    figures/barrido_csigma_pares_Z.png
"""

import csv
import resource
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generador import generar_agregado_esferico_produccion
import grafico_phi as gp


# =============================================================================
# Parámetros del barrido (Opción A)
# =============================================================================

PHI_OBJETIVO = 0.35
R_AGG = 30.0
R_S = 0.4
R_L = 1.6
Q_NUMERICO = (R_L / R_S) ** 3       # 64
FACTOR_H = 0.5
T_SELECCION = 1e-2
R_BULK_MIN = 1.0
ANCHO_VENTANA_GEO = 2.0 * R_L       # 3.2 um fija para todos los c_sigma

C_SIGMA_LIST = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
SEEDS = [42, 43, 44]

OUT_CSV = RAIZ / "data/processed" / f"barrido_csigma_R{int(R_AGG)}.csv"
OUT_RESUMEN = RAIZ / "data/processed" / f"barrido_csigma_R{int(R_AGG)}_resumen.csv"
FIG_PHI = RAIZ / "figures/barrido_csigma_phi.png"
FIG_Z = RAIZ / "figures/barrido_csigma_pares_Z.png"


def correr_punto(N_s, N_l, c_sigma, seed):
    """Ejecuta una realización y devuelve diccionario de métricas + perfiles + Z."""
    t0 = time.perf_counter()
    F, pos, rad, ghosts, centro = generar_agregado_esferico_produccion(
        N_s, N_l, R_S, R_L, R_AGG, c_sigma=c_sigma, T=T_SELECCION, seed=seed
    )
    dt_gen = time.perf_counter() - t0

    n_vox = F.shape[0]
    L_box, _, h = gp.construir_grilla(R_AGG, R_S, max(R_S, R_L), FACTOR_H, c_sigma=c_sigma)
    V_vox = (L_box / n_vox) ** 3

    mask_s = np.isclose(rad, R_S)
    mask_l = np.isclose(rad, R_L)
    n_s_col = int(mask_s.sum())
    n_l_col = int(mask_l.sum())
    v_s = (4.0 / 3.0) * np.pi * R_S ** 3
    v_l = (4.0 / 3.0) * np.pi * R_L ** 3
    vol_teorico = n_s_col * v_s + n_l_col * v_l
    ratio_real = float(np.sum(F) * V_vox / vol_teorico)
    del F  # liberar memoria 3D antes de los análisis siguientes

    perfil = gp.perfil_phi_geometrico(
        pos, rad, centro, R_AGG, R_S, R_L, ancho_ventana_um=ANCHO_VENTANA_GEO
    )
    b2 = gp.resumen_bulk_perfil(perfil, R_BULK_MIN, R_AGG - 2.0 * R_L)
    b4 = gp.resumen_bulk_perfil(perfil, R_BULK_MIN, R_AGG - 4.0 * R_L)

    en_pared = perfil["r"] >= (R_AGG - 4.0 * R_L)
    max_phi_l_pared = float(perfil["phi_l"][en_pared].max())
    max_phi_tot_pared = float(perfil["phi_tot"][en_pared].max())

    st = gp.analisis_coordinacion(pos, rad, R_S, R_L)
    Z = st["Z"]
    Z_s = Z[mask_s]
    Z_l = Z[mask_l]
    conn = gp.conectividad_esqueleto_grande(pos, rad, R_L)

    fila = {
        "c_sigma": c_sigma,
        "seed": seed,
        "dt_s": dt_gen,
        "n_vox": n_vox,
        "n_col": len(rad),
        "n_s_col": n_s_col,
        "n_l_col": n_l_col,
        "ghosts": len(ghosts),
        "ratio_real": ratio_real,
        "phi_s_b4": b4["s"]["phi"],
        "disp_s_b4": b4["s"]["disp"],
        "phi_l_b4": b4["l"]["phi"],
        "disp_l_b4": b4["l"]["disp"],
        "phi_tot_b4": b4["tot"]["phi"],
        "disp_tot_b4": b4["tot"]["disp"],
        "phi_s_b2": b2["s"]["phi"],
        "disp_s_b2": b2["s"]["disp"],
        "phi_l_b2": b2["l"]["phi"],
        "disp_l_b2": b2["l"]["disp"],
        "phi_tot_b2": b2["tot"]["phi"],
        "disp_tot_b2": b2["tot"]["disp"],
        "max_phi_l_pared": max_phi_l_pared,
        "max_phi_tot_pared": max_phi_tot_pared,
        "Z_mean": st["Z_mean"],
        "Z_s_mean": st["Z_s_mean"],
        "Z_s_std": float(Z_s.std()),
        "Z_l_mean": st["Z_l_mean"],
        "Z_l_std": float(Z_l.std()),
        "Z_max": int(Z.max()),
        "Z_ss_mean": st["Z_ss_mean"],
        "Z_ll_mean": st["Z_ll_mean"],
        "Z_sl_s_mean": st["Z_sl_s_mean"],
        "Z_sl_l_mean": st["Z_sl_l_mean"],
        "n_pares_ss": st["n_pares_ss"],
        "n_pares_ll": st["n_pares_ll"],
        "n_pares_sl": st["n_pares_sl"],
        "n_comp_ll": conn["n_componentes"],
        "frac_aislados_ll": conn["frac_aislados_ll"],
    }
    return fila, perfil, Z, Z_s, Z_l


def escribir_csv(filas, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    claves = list(filas[0].keys())
    with ruta.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=claves)
        w.writeheader()
        for fila in filas:
            w.writerow(fila)


def agregar_por_csigma(filas):
    """Calcula media y std entre semillas para cada c_sigma."""
    claves_num = [k for k in filas[0].keys() if k not in ("c_sigma", "seed")]
    resumen = []
    for cs in C_SIGMA_LIST:
        sub = [f for f in filas if f["c_sigma"] == cs]
        row = {"c_sigma": cs, "n_seeds": len(sub)}
        for k in claves_num:
            vals = np.array([f[k] for f in sub], dtype=np.float64)
            row[f"{k}_mean"] = float(vals.mean())
            row[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        resumen.append(row)
    return resumen


def graficar_phi(resumen, perfiles_por_cs, ruta):
    cs = np.array([r["c_sigma"] for r in resumen])
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(C_SIGMA_LIST)))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))

    # (0, 0) Dispersión radial en bulk [1, R-4r_l]
    ax = axes[0, 0]
    ax.errorbar(
        cs, [r["disp_s_b4_mean"] for r in resumen],
        yerr=[r["disp_s_b4_std"] for r in resumen],
        fmt="s-", color="#257de0", lw=2, capsize=3, label=r"Chicos $\mathrm{disp}(\phi_s)$",
    )
    ax.errorbar(
        cs, [r["disp_l_b4_mean"] for r in resumen],
        yerr=[r["disp_l_b4_std"] for r in resumen],
        fmt="^-", color="#d63031", lw=2, capsize=3, label=r"Grandes $\mathrm{disp}(\phi_\ell)$",
    )
    ax.errorbar(
        cs, [r["disp_tot_b4_mean"] for r in resumen],
        yerr=[r["disp_tot_b4_std"] for r in resumen],
        fmt="o-", color="0.2", lw=2, capsize=3, label=r"Total $\mathrm{disp}(\phi_{\mathrm{tot}})$",
    )
    ax.set_xlabel(r"$c_\sigma$ ($\sigma_i = c_\sigma r_i$)")
    ax.set_ylabel(r"Dispersión radial en bulk $[1, R - 4r_\ell]$")
    ax.set_title(fr"Dispersión radial de $\phi$ ($\Delta r = {ANCHO_VENTANA_GEO:.1f}\,\mu$m, 3 semillas)")
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # (0, 1) Reparto medio en bulk [1, R-4r_l] y pico de pared
    ax = axes[0, 1]
    ax.errorbar(
        cs, [r["phi_s_b4_mean"] for r in resumen],
        yerr=[r["phi_s_b4_std"] for r in resumen],
        fmt="s-", color="#257de0", lw=2, capsize=3, label=r"Bulk $\phi_s$",
    )
    ax.errorbar(
        cs, [r["phi_l_b4_mean"] for r in resumen],
        yerr=[r["phi_l_b4_std"] for r in resumen],
        fmt="^-", color="#d63031", lw=2, capsize=3, label=r"Bulk $\phi_\ell$",
    )
    ax.errorbar(
        cs, [r["phi_tot_b4_mean"] for r in resumen],
        yerr=[r["phi_tot_b4_std"] for r in resumen],
        fmt="o-", color="0.2", lw=2, capsize=3, label=r"Bulk $\phi_{\mathrm{tot}}$",
    )
    ax.errorbar(
        cs, [r["max_phi_l_pared_mean"] for r in resumen],
        yerr=[r["max_phi_l_pared_std"] for r in resumen],
        fmt="D--", color="#e67e22", lw=1.6, capsize=3, label=r"Pico pared $\max\,\phi_\ell$",
    )
    ax.axhline(0.5 * PHI_OBJETIVO, color="gray", ls=":", lw=1.2, label="Nominal especie (0.175)")
    ax.axhline(PHI_OBJETIVO, color="0.4", ls="--", lw=1.1, label="Nominal global (0.350)")
    ax.set_xlabel(r"$c_\sigma$")
    ax.set_ylabel(r"Fracción de volumen $\phi$")
    ax.set_title(r"Reparto exacto en bulk $[1, R - 4r_\ell]$ y pico de pared")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # (1, 0) Perfiles radiales promedio de phi_s(r)
    ax = axes[1, 0]
    for idx, c_val in enumerate(C_SIGMA_LIST):
        r_c = perfiles_por_cs[c_val]["r"]
        phi_s_mean = perfiles_por_cs[c_val]["phi_s_mean"]
        ax.plot(r_c, phi_s_mean, color=cmap[idx], lw=1.8, label=fr"$c_\sigma={c_val:g}$")
    ax.axhline(0.5 * PHI_OBJETIVO, color="gray", ls=":", lw=1.2)
    ax.axvline(R_AGG - 4.0 * R_L, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel(r"Radio $r$ [$\mu$m]")
    ax.set_ylabel(r"$\langle \phi_s(r) \rangle$ (media 3 semillas)")
    ax.set_title(r"Perfil radial medio de chicos $\phi_s(r)$")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # (1, 1) Perfiles radiales promedio de phi_l(r)
    ax = axes[1, 1]
    for idx, c_val in enumerate(C_SIGMA_LIST):
        r_c = perfiles_por_cs[c_val]["r"]
        phi_l_mean = perfiles_por_cs[c_val]["phi_l_mean"]
        ax.plot(r_c, phi_l_mean, color=cmap[idx], lw=1.8, label=fr"$c_\sigma={c_val:g}$")
    ax.axhline(0.5 * PHI_OBJETIVO, color="gray", ls=":", lw=1.2)
    ax.axvline(R_AGG - 4.0 * R_L, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel(r"Radio $r$ [$\mu$m]")
    ax.set_ylabel(r"$\langle \phi_\ell(r) \rangle$ (media 3 semillas)")
    ax.set_title(r"Perfil radial medio de grandes $\phi_\ell(r)$")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        fr"Barrido en $c_\sigma$ ($R_{{\mathrm{{agg}}}} = {R_AGG:.0f}\,\mu$m, $T = {T_SELECCION:g}$, $\Delta r = {ANCHO_VENTANA_GEO:.1f}\,\mu$m)",
        fontsize=12.5,
    )
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def graficar_pares_y_Z(resumen, hist_por_cs, ruta):
    cs = np.array([r["c_sigma"] for r in resumen])
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(C_SIGMA_LIST)))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))

    # (0, 0) Pares ss, sl, ll vs c_sigma
    ax = axes[0, 0]
    ax.errorbar(
        cs, [r["n_pares_ss_mean"] / 1e3 for r in resumen],
        yerr=[r["n_pares_ss_std"] / 1e3 for r in resumen],
        fmt="s-", color="#257de0", lw=2, capsize=3, label="Pares s–s (×10³)",
    )
    ax.errorbar(
        cs, [r["n_pares_sl_mean"] / 1e3 for r in resumen],
        yerr=[r["n_pares_sl_std"] / 1e3 for r in resumen],
        fmt="^-", color="#d63031", lw=2, capsize=3, label="Pares s–l (×10³)",
    )
    ax.errorbar(
        cs, [r["n_pares_ll_mean"] / 1e3 for r in resumen],
        yerr=[r["n_pares_ll_std"] / 1e3 for r in resumen],
        fmt="o-", color="#27ae60", lw=2, capsize=3, label="Pares l–l (×10³)",
    )
    ax.set_xlabel(r"$c_\sigma$")
    ax.set_ylabel("Cantidad de pares [×10³]")
    ax.set_title(r"Pares de contacto (`ss`, `sl`, `ll`) vs. $c_\sigma$")
    ax.legend(fontsize=8.5, loc="center right")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.errorbar(
        cs, [r["Z_l_mean_mean"] for r in resumen],
        yerr=[r["Z_l_mean_std"] for r in resumen],
        fmt="D--", color="0.25", lw=1.4, ms=4, capsize=2, label=r"$\langle Z_\ell \rangle$",
    )
    ax2.set_ylabel(r"Coordinación media grandes $\langle Z_\ell \rangle$", color="0.25")
    ax2.tick_params(axis="y", labelcolor="0.25")

    # (0, 1) Distribución global P(Z) en escala log
    ax = axes[0, 1]
    for idx, c_val in enumerate(C_SIGMA_LIST):
        z_vals, p_z = hist_por_cs[c_val]["all"]
        m = p_z > 0
        ax.plot(z_vals[m], p_z[m], color=cmap[idx], lw=1.6, label=fr"$c_\sigma={c_val:g}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Número de coordinación $Z$")
    ax.set_ylabel(r"Fracción de partículas $P(Z)$")
    ax.set_title(r"Distribución global $P(Z)$ (escala log)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # (1, 0) Distribución de chicos P(Z_s) en escala log
    ax = axes[1, 0]
    for idx, c_val in enumerate(C_SIGMA_LIST):
        z_vals, p_zs = hist_por_cs[c_val]["s"]
        m = p_zs > 0
        ax.plot(z_vals[m], p_zs[m], "o-", ms=3.5, color=cmap[idx], lw=1.6,
                label=fr"$c_\sigma={c_val:g}$")
    ax.set_yscale("log")
    ax.set_xlabel(r"Coordinación de chicos $Z_s$")
    ax.set_ylabel(r"Fracción de chicos $P(Z_s)$")
    ax.set_title(r"Distribución de coordinación en chicos $P(Z_s)$")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    # (1, 1) Distribución de grandes P(Z_l) (bins de ancho 2 para claridad)
    ax = axes[1, 1]
    z_max_l = max(int(hist_por_cs[c]["l"][0][-1]) for c in C_SIGMA_LIST)
    bordes = np.arange(0, z_max_l + 4, 2) - 0.5
    centros = 0.5 * (bordes[:-1] + bordes[1:])
    for idx, c_val in enumerate(C_SIGMA_LIST):
        z_vals, p_zl = hist_por_cs[c_val]["l"]
        # Reagrupar en bins de ancho 2 conservando normalización (probabilidad por bin)
        p_bin = np.zeros(len(centros), dtype=np.float64)
        for zv, pv in zip(z_vals, p_zl):
            b = int(zv) // 2
            if b < len(p_bin):
                p_bin[b] += pv
        ax.plot(centros, p_bin, color=cmap[idx], lw=1.8, label=fr"$c_\sigma={c_val:g}$")
    ax.set_xlabel(r"Coordinación de grandes $Z_\ell$")
    ax.set_ylabel(r"Probabilidad por bin ($\Delta Z = 2$)")
    ax.set_title(r"Distribución de coordinación en grandes $P(Z_\ell)$")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        fr"Pares de contacto e histogramas de $Z$ vs. $c_\sigma$ ($R_{{\mathrm{{agg}}}} = {R_AGG:.0f}\,\mu$m, $T = {T_SELECCION:g}$, 3 semillas)",
        fontsize=12.5,
    )
    fig.tight_layout()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def main():
    t_ini = time.perf_counter()
    V_agg = (4.0 / 3.0) * np.pi * R_AGG ** 3
    v_l = (4.0 / 3.0) * np.pi * R_L ** 3
    N_l = int(round(0.5 * PHI_OBJETIVO * V_agg / v_l))
    N_s = int(round(Q_NUMERICO * N_l))

    print(
        f"Barrido c_sigma: R_agg={R_AGG}  N_s={N_s}  N_l={N_l}  N={N_s + N_l}  "
        f"T={T_SELECCION:g}  ventana={ANCHO_VENTANA_GEO:.2f} um",
        flush=True,
    )
    print(f"c_sigma={C_SIGMA_LIST}  seeds={SEEDS}\n", flush=True)

    filas = []
    perfiles_por_cs = {}
    hist_por_cs = {}

    for cs in C_SIGMA_LIST:
        lista_phi_s = []
        lista_phi_l = []
        r_ref = None
        Z_all_cat = []
        Z_s_cat = []
        Z_l_cat = []

        for seed in SEEDS:
            fila, perfil, Z, Z_s, Z_l = correr_punto(N_s, N_l, cs, seed)
            filas.append(fila)
            r_ref = perfil["r"]
            lista_phi_s.append(perfil["phi_s"])
            lista_phi_l.append(perfil["phi_l"])
            Z_all_cat.append(Z)
            Z_s_cat.append(Z_s)
            Z_l_cat.append(Z_l)
            print(
                f"c_sig={cs:4.2f} s={seed} | {fila['dt_s']:5.1f}s n_vox={fila['n_vox']} "
                f"ratio={fila['ratio_real']:.7f} | "
                f"b4: phi_s={fila['phi_s_b4']:.4f}+-{fila['disp_s_b4']:.4f} "
                f"phi_l={fila['phi_l_b4']:.4f}+-{fila['disp_l_b4']:.4f} "
                f"disp_tot={fila['disp_tot_b4']:.4f} pared_l={fila['max_phi_l_pared']:.3f} | "
                f"ss={fila['n_pares_ss']} sl={fila['n_pares_sl']} ll={fila['n_pares_ll']} "
                f"<Z_l>={fila['Z_l_mean']:.2f} comp={fila['n_comp_ll']}",
                flush=True,
            )

        perfiles_por_cs[cs] = {
            "r": r_ref,
            "phi_s_mean": np.mean(lista_phi_s, axis=0),
            "phi_l_mean": np.mean(lista_phi_l, axis=0),
        }

        z_all_c = np.concatenate(Z_all_cat)
        z_s_c = np.concatenate(Z_s_cat)
        z_l_c = np.concatenate(Z_l_cat)
        hist_por_cs[cs] = {
            "all": (np.arange(z_all_c.max() + 1), np.bincount(z_all_c) / len(z_all_c)),
            "s": (np.arange(z_s_c.max() + 1), np.bincount(z_s_c) / len(z_s_c)),
            "l": (np.arange(z_l_c.max() + 1), np.bincount(z_l_c) / len(z_l_c)),
        }

    resumen = agregar_por_csigma(filas)
    escribir_csv(filas, OUT_CSV)
    escribir_csv(resumen, OUT_RESUMEN)
    graficar_phi(resumen, perfiles_por_cs, FIG_PHI)
    graficar_pares_y_Z(resumen, hist_por_cs, FIG_Z)

    dt_tot = time.perf_counter() - t_ini
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    print("\n=== RESUMEN (media +- std sobre 3 semillas, bulk [1, R-4r_l]) ===")
    print(
        "c_sig  ratio_real  disp_s   disp_l  disp_tot   phi_s    phi_l   pared_l  "
        "  ss      sl     ll   <Z_l>  std_Zl"
    )
    for r in resumen:
        print(
            f"{r['c_sigma']:5.2f}  {r['ratio_real_mean']:.7f}  "
            f"{r['disp_s_b4_mean']:.4f}   {r['disp_l_b4_mean']:.4f}   {r['disp_tot_b4_mean']:.4f}  "
            f"{r['phi_s_b4_mean']:.4f}   {r['phi_l_b4_mean']:.4f}   {r['max_phi_l_pared_mean']:.4f}  "
            f"{r['n_pares_ss_mean']:6.0f}  {r['n_pares_sl_mean']:6.0f}  {r['n_pares_ll_mean']:5.0f}  "
            f"{r['Z_l_mean_mean']:5.2f}   {r['Z_l_std_mean']:5.2f}"
        )
    print(
        f"\n[FIN] tiempo_total={dt_tot:.1f} s  pico_RSS={rss_mib:.1f} MiB\n"
        f"  CSV: {OUT_CSV}\n  Resumen: {OUT_RESUMEN}\n"
        f"  Figuras: {FIG_PHI}, {FIG_Z}",
        flush=True,
    )


if __name__ == "__main__":
    main()
