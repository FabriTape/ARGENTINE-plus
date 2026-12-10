"""Analisis, visualizacion y micro-benchmarks de `argentine`.

Uso:
    python3 tools/analisis_argentine.py

Genera:
  - figures/agregado_argentine_3d.png   (agregado de 50 particulas)
  - figures/benchmark_coord_to_cell.png (escalamiento de coord_to_cell)
  - figures/benchmark_generador_jit.png (tiempo del motor JIT vs N)
  - data/processed/analisis_argentine.json (datos crudos de los benchmarks)

No usa red. Los tiempos incluyen jitter de wall-clock; se reporta media y
desviacion estandar de varias repeticiones por tamano.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from argentine import generar_agregado_monodisperso_jit  # noqa: E402


# ---------------------------------------------------------------------------
# Visualizacion del agregado
# ---------------------------------------------------------------------------

def visualizar_agregado_3d(pos, ruta_salida):
    """Grafica los centros coloreados por orden de insercion."""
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
    ax.set_title(f"Agregado cohesivo JKR (N = {len(pos)} particulas)")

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


# ---------------------------------------------------------------------------
# Micro-benchmarks de coord_to_cell
# ---------------------------------------------------------------------------

@njit
def coord_to_cell_array(pos, d, n_vec):
    ix = min(int(pos[0] / d[0]), n_vec[0] - 1)
    iy = min(int(pos[1] / d[1]), n_vec[1] - 1)
    iz = min(int(pos[2] / d[2]), n_vec[2] - 1)
    return int(ix + n_vec[0] * (iy + n_vec[1] * iz))


@njit
def coord_to_cell_scalars(x, y, z, dx, dy, dz, nx, ny, nz):
    ix = min(int(x / dx), nx - 1)
    iy = min(int(y / dy), ny - 1)
    iz = min(int(z / dz), nz - 1)
    return int(ix + nx * (iy + ny * iz))


@njit
def loop_jit_scalar(pos_array, d, n_vec):
    n = pos_array.shape[0]
    cell_ids = np.empty(n, dtype=np.int32)
    nx_lim = int(n_vec[0] - 1)
    ny_lim = int(n_vec[1] - 1)
    nz_lim = int(n_vec[2] - 1)
    nx_val = n_vec[0]
    ny_val = n_vec[1]
    for i in range(n):
        ix = min(int(pos_array[i, 0] / d[0]), nx_lim)
        iy = min(int(pos_array[i, 1] / d[1]), ny_lim)
        iz = min(int(pos_array[i, 2] / d[2]), nz_lim)
        cell_ids[i] = int(ix + nx_val * (iy + ny_val * iz))
    return cell_ids


@njit
def loop_jit_combined_vector(pos_array, d, n_vec):
    n = pos_array.shape[0]
    cell_ids = np.empty(n, dtype=np.int32)
    n_vec_int = n_vec.astype(np.int32)
    for i in range(n):
        indices = np.minimum((pos_array[i] / d).astype(np.int32), n_vec_int - 1)
        cell_ids[i] = int(indices[0] + n_vec[0] * (indices[1] + n_vec[1] * indices[2]))
    return cell_ids


def coord_to_cell_total_vectorial(pos_array, d, n_vec):
    indices = np.minimum(
        (pos_array / d).astype(np.int32), (n_vec - 1).astype(np.int32)
    )
    return (
        indices[:, 0] + n_vec[0] * (indices[:, 1] + n_vec[1] * indices[:, 2])
    ).astype(np.int32)


def _benchmark_coord_to_cell(n_sizes, reps, seed=1234):
    rng = np.random.default_rng(seed)
    d = np.array([2.0, 2.0, 2.0])
    n_vec = np.array([5.0, 5.0, 5.0])
    dx, dy, dz = 2.0, 2.0, 2.0
    nx, ny, nz = 5, 5, 5

    # Warmup JIT
    warm = rng.random((4, 3)) * 10.0
    coord_to_cell_array(warm[0], d, n_vec)
    coord_to_cell_scalars(warm[0, 0], warm[0, 1], warm[0, 2], dx, dy, dz, nx, ny, nz)
    loop_jit_scalar(warm, d, n_vec)
    loop_jit_combined_vector(warm, d, n_vec)
    coord_to_cell_total_vectorial(warm, d, n_vec)

    series = {
        "JIT bucle escalar": [],
        "JIT combinado (Array[3])": [],
        "NumPy vectorial total": [],
        "JIT escalar en bucle Python": [],
    }
    sizes_out = []

    for n in n_sizes:
        pos = rng.random((n, 3)) * 10.0
        t = {k: [] for k in series}
        for _ in range(reps):
            t0 = time.perf_counter()
            loop_jit_scalar(pos, d, n_vec)
            t["JIT bucle escalar"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            loop_jit_combined_vector(pos, d, n_vec)
            t["JIT combinado (Array[3])"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            coord_to_cell_total_vectorial(pos, d, n_vec)
            t["NumPy vectorial total"].append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            for i in range(n):
                coord_to_cell_scalars(
                    pos[i, 0], pos[i, 1], pos[i, 2], dx, dy, dz, nx, ny, nz
                )
            t["JIT escalar en bucle Python"].append(time.perf_counter() - t0)

        sizes_out.append(n)
        for k in series:
            series[k].append(
                [float(np.mean(t[k])), float(np.std(t[k], ddof=1)) if reps > 1 else 0.0]
            )

    return {"N": sizes_out, "series": series}


def graficar_benchmark_coord(data, ruta_salida):
    fig, ax = plt.subplots(figsize=(9, 6))
    for label, vals in data["series"].items():
        arr = np.array(vals)
        ax.errorbar(
            data["N"], arr[:, 0], yerr=arr[:, 1], fmt="-o", capsize=4,
            label=label, lw=1.8,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Numero de particulas (N)")
    ax.set_ylabel("Tiempo de ejecucion [s]")
    ax.set_title("coord_to_cell: escalamiento y barras de error")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)
    return ruta_salida


# ---------------------------------------------------------------------------
# Benchmark del motor JIT
# ---------------------------------------------------------------------------

def _benchmark_generador(n_sizes, reps):
    # Warmup con los MISMOS argumentos explicitos que la medicion. En Numba,
    # omitir un kwarg usa la ruta "Omitted" y compila una especializacion
    # distinta; por eso el warmup debe replicar la llamada exacta.
    generar_agregado_monodisperso_jit(
        min(n_sizes), radio=0.5, L_box=15.0, n_voxels=60, sigma=0.5,
        n_intentos=32,
    )

    out = {"N": [], "media_s": [], "std_s": [], "particulas": []}
    for n in n_sizes:
        tiempos = []
        n_final = None
        for _ in range(reps):
            t0 = time.perf_counter()
            pos, _ = generar_agregado_monodisperso_jit(
                n, radio=0.5, L_box=15.0, n_voxels=60, sigma=0.5,
                n_intentos=32,
            )
            tiempos.append(time.perf_counter() - t0)
            n_final = len(pos)
        out["N"].append(n)
        out["media_s"].append(float(np.mean(tiempos)))
        out["std_s"].append(float(np.std(tiempos, ddof=1)) if reps > 1 else 0.0)
        out["particulas"].append(int(n_final))
    return out


def graficar_benchmark_generador(data, ruta_salida):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.errorbar(
        data["N"], data["media_s"], yerr=data["std_s"], fmt="-s",
        capsize=4, lw=1.8, color="tab:purple",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N solicitado")
    ax.set_ylabel("Tiempo de ejecucion [s]")
    ax.set_title("Motor JIT monodisperso: tiempo vs N")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(ruta_salida, dpi=150)
    plt.close(fig)
    return ruta_salida


def main():
    fig_dir = ROOT / "figures"
    out_dir = ROOT / "data" / "processed"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    pos, _ = generar_agregado_monodisperso_jit(50, radio=0.5, L_box=15.0)
    f_agg = visualizar_agregado_3d(pos, fig_dir / "agregado_argentine_3d.png")
    print(f"Agregado: {len(pos)} particulas -> {f_agg}")

    coord = _benchmark_coord_to_cell(
        n_sizes=[10, 100, 1000, 10000, 100000, 1000000], reps=3,
    )
    f_coord = graficar_benchmark_coord(coord, fig_dir / "benchmark_coord_to_cell.png")
    print(f"Benchmark coord_to_cell -> {f_coord}")

    gen = _benchmark_generador(n_sizes=[50, 200, 500, 1000], reps=3)
    f_gen = graficar_benchmark_generador(gen, fig_dir / "benchmark_generador_jit.png")
    print(f"Benchmark generador JIT -> {f_gen}")

    con = {"coord_to_cell": coord, "generador_jit": gen}
    ruta_json = out_dir / "analisis_argentine.json"
    ruta_json.write_text(json.dumps(con, indent=2, ensure_ascii=False))
    print(f"Datos -> {ruta_json}")


if __name__ == "__main__":
    main()
