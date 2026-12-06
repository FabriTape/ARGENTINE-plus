"""Control 2x2: suavizado (sigma global vs sigma_i) x temperatura T.

Genera el mismo agregado (R=20, phi_s = phi_l = 0.175) con la version previa
del generador (commit efec22d, sigma global) y con la actual
(sigma_i = c_sigma * r_i), pasando T explicito en los dos casos. Compara el
perfil phi(r) por especie con el MISMO estimador geometrico.

El generador viejo se extrae del propio repositorio con `git show`, para no
depender de una copia suelta en /tmp.

Uso:
    python3 tools/control_sigma_T.py
"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np

import grafico_phi as gp


def cargar_generador(commit, destino):
    src = subprocess.check_output(
        ["git", "-C", str(RAIZ), "show", f"{commit}:generador.py"], text=True
    )
    destino.write_text(src)
    spec = importlib.util.spec_from_file_location(f"generador_{commit}", destino)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    commit_viejo = "efec22d"
    gen_viejo = cargar_generador(
        commit_viejo, Path(tempfile.gettempdir()) / f"generador_{commit_viejo}.py"
    )

    R = 20.0
    r_s, r_l = 0.4, 1.6
    V = 4.0 / 3.0 * np.pi * R ** 3
    N_l = int(round(0.175 * V / (4.0 / 3.0 * np.pi * r_l ** 3)))
    N_s = 64 * N_l
    print(f"R={R}  N_s={N_s}  N_l={N_l}\n")

    filas = []
    for T in (1e-4, 1e5):
        casos = {
            "sigma_global": gen_viejo.generar_agregado_esferico_produccion(
                N_s, N_l, r_s, r_l, R, T=T
            ),
            "sigma_i_c1.5": gp.generar_agregado_esferico_produccion(
                N_s, N_l, r_s, r_l, R, c_sigma=1.5, T=T
            ),
        }
        for nombre, (F, pos, rad, gh, centro) in casos.items():
            p = gp.perfil_phi_geometrico(
                pos, rad, centro, R, r_s, r_l
            )
            # Corte convencional R-2r_l: solo compara los dos suavizados; no
            # define un "bulk" fisico (ver la nota sobre la capa de pared).
            b = gp.resumen_bulk_perfil(p, 1.0, R - 2.0 * r_l)
            st = gp.analisis_coordinacion(pos, rad, r_s, r_l)
            filas.append((T, nombre, b["s"]["phi"], b["l"]["phi"],
                          b["s"]["phi"] + b["l"]["phi"], st["Z_l_mean"],
                          st["n_pares_sl"], len(gh)))
            print(f"T={T:g}  {nombre}: colocadas={len(rad)} ghosts={len(gh)} "
                  f"bulk(R-2r_l) phi_s={b['s']['phi']:.4f} "
                  f"phi_l={b['l']['phi']:.4f} "
                  f"total={b['s']['phi'] + b['l']['phi']:.4f} "
                  f"<Z_l>={st['Z_l_mean']:.3f} sl={st['n_pares_sl']}")
            gp.guardar_perfil_acumulado(
                p,
                RAIZ / "data/processed"
                / f"perfil_phi_geo_control_{nombre}_R20_T{T:g}.csv",
            )
            print()

    print("T       sigma           phi_s    phi_l   total   <Z_l>   sl    ghosts")
    for f in filas:
        print(f"{f[0]:<7g} {f[1]:<15s} {f[2]:.4f}  {f[3]:.4f}  {f[4]:.4f}  "
              f"{f[5]:6.3f} {f[6]:6d}  {f[7]:5d}")


if __name__ == "__main__":
    main()
