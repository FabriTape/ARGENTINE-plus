"""Analisis y visualizacion de los agregados generados con `argentine`.

Uso:
    python3 tools/analisis_argentine.py

Genera un agregado monodisperso de 50 particulas y guarda una vista 3D en
`figures/agregado_argentine_3d.png`. Los centros se colorean por orden de
insercion (la semilla queda en un extremo del mapa de color).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from argentine import generar_agregado_monodisperso  # noqa: E402


def visualizar_agregado_3d(grid, ruta_salida):
    """Grafica los centros de las particulas coloreados por paso de insercion."""
    pos = grid.pos[: grid.count]
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        x, y, z, c=range(len(x)), cmap="viridis", s=120,
        edgecolors="k", alpha=0.9,
    )
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6)
    cbar.set_label("Paso de insercion")

    ax.set_xlabel("X [um]")
    ax.set_ylabel("Y [um]")
    ax.set_zlabel("Z [um]")
    ax.set_title(f"Agregado cohesivo JKR (N = {grid.count} particulas)")

    max_range = np.array(
        [x.max() - x.min(), y.max() - y.min(), z.max() - z.min()]
    ).max() / 2.0
    mid_x, mid_y, mid_z = (
        (x.max() + x.min()) * 0.5,
        (y.max() + y.min()) * 0.5,
        (z.max() + z.min()) * 0.5,
    )
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)
    return ruta_salida


def main():
    grid, _ = generar_agregado_monodisperso(
        N_particulas=50, radio=0.5, L_box=15.0,
    )
    salida = ROOT / "figures" / "agregado_argentine_3d.png"
    salida.parent.mkdir(parents=True, exist_ok=True)
    visualizar_agregado_3d(grid, salida)
    print(f"Particulas generadas: {grid.count}")
    print(f"Figura guardada en: {salida}")


if __name__ == "__main__":
    main()
