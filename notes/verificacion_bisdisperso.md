# Verificación del agregado bisdisperso en dos fases

Fecha: 2026-12-05. Árbol de trabajo, sin control de versiones.

## Cambios aplicados

- `generador.py`
  - `_splat_particle_jit(..., peso)`: peso firmado (+1 suma, -1 resta). Permite
    restar los ghosts del campo sin una segunda grilla.
  - `_reconstruir_heap_jit`: recupera todos los granos como padres cuando el
    heap se agota; evita perder sitios de crecimiento.
  - `generar_agregado_esferico_produccion`:
    - Fase 1: semilla grande + `N_l` grandes.
    - Fase 2: `N_s` chicos sobre el esqueleto.
    - `d0` por par con `_d0_jit`; `delta_tol = 0.0` para no-padres.
    - `F` se devuelve con solo granos reales: los ghosts se suman durante el
      crecimiento y se restan al final con `peso = -1`.
    - Devuelve `(F, pos, rad, ghosts, centro)`.
- `grafico_phi.py`
  - Composición por volumen: `φ_s = φ_l = φ/2`; `N_l = round(0.5·φ·V_agg/v_l)`,
    `N_s = 64·N_l`.
  - `NORM_TRUNC` se aplica una sola vez sobre `F` real.
  - `distancias_al_centro` llena por planos en float32.
  - `histograma_radial` y `diagnostico_acumulativo` acumulan por planos; el
    diagnóstico usa 2000 bins radiales en vez de ordenar todos los voxels.

## Parámetros

`r_s = 0.4 µm`, `r_l = 1.6 µm`, `q = 64`, `φ = 0.35` (φ_s = φ_l = 0.175),
`σ_i = c_σ·r_i` con `c_σ = 1.0` (`σ_s = 0.4`, `σ_l = 1.6` µm), `h = 0.5·r_s`,
`NORM_3SIGMA = 1.03017473` dentro del splat (por partícula y por ghost),
`delta_tol = 0`, `T = 1e5`, `cobertura_ghosts = 1.0`.

## Entorno

- Python 3.13.5
- numpy 2.5.3
- numba 0.68.1
- scipy 1.18.1

## Comandos

```bash
cd "…/Medio granular polidisperso"
python3 -m py_compile generador.py grafico_phi.py
python3 - <<'PY'
import grafico_phi as gp
gp.R_AGG = 40.0
gp.main(output_dir="/tmp/opencode/figs_bidi_R40")
PY
```

## Resultados

| R_agg | colocadas | grandes | q_col | φ | φ_s | φ_l | ratio real | pico RSS |
|---|---|---|---|---|---|---|---|---|
| 8  | 1430/1430   | 22/22     | 64.00 | 0.3520 | 0.1760 | 0.1760 | 1.000118 | — |
| 20 | 22230/22230 | 342/342   | 64.00 | 0.3502 | 0.1751 | 0.1751 | 1.000037 | — |
| 30 | 75010/75010 | 1154/1154 | 64.00 | 0.3501 | 0.1751 | 0.1751 | 1.000037 | 960 MiB |
| 40 | 177710/177710 | 2734/2734 | 64.00 | 0.3500 | 0.1750 | 0.1750 | 1.000032 | 1828 MiB |

Coordinación (R=40): `⟨Z⟩ = 2.0004`, `⟨Z⟩_s = 2.0003`, `⟨Z⟩_l = 2.0077`.
`ΣZ = 355498` vs `2(N−1) = 355418`: 40 pares no padre–hijo (0.023 %).
R=30: `ΣZ = 150050` vs `150018`: 16 pares (0.021 %). R=20: 3 pares (0.014 %).

`φ_0` bulk (bins radiales): 0.3755 (R=30), 0.3729 (R=40).

## Advertencias

- No se fijó semilla: el número de ghosts y la realización varían entre
  corridas (R=30: 668–675 ghosts). Para reproducibilidad exacta, fijar
  `random.seed()` y la semilla de NumPy.
- La semilla del agregado es grande por elección de implementación. Si se
  quiere sortear, cambiar `grid.insert_particle(centro, r_l)` por el sorteo.
- La conservación es del orden de `3×10^{-5}` relativo, consistente con el
  residuo de fase sub-vóxel del kernel, no exacta a máquina.
- `φ_0` bulk es mayor que `φ` global en R=30 y R=40, lo que indica un núcleo
  más denso que el promedio y una corteza menos densa. No se interpretó.
- Los ghosts no entran a la grilla de celdas y no restringen la geometría;
  solo aportan a `F` durante el crecimiento. Al devolver `F` real, su volumen
  se suma aparte en la verificación total.

## Conectividad y coordinación radial (R_agg = 40)

`conectividad_esqueleto_grande` (solo contactos l–l):

- `n_l = 2734`
- `componentes = 1`
- `tam_mayor = 2734` (100 % de los grandes)
- `frac_aislados_ll = 0.0000`

Pares de contacto: `ss = 174982`, `ll = 2733`, `sl = 23`.
`⟨Z_ll⟩ = 1.9993`, `⟨Z_sl⟩_l = 0.0084`, `⟨Z_ss⟩ = 2.0001`, `⟨Z_sl⟩_s = 0.0001`.

Perfil radial (10 cáscaras, `r` en µm). El número de grandes por cáscara
crece como `r³`: ≈3, 19, 52, 101, 167, 249, 347, 462, 593, 741.

| r | ⟨Z_s⟩ | ⟨Z_l⟩ |
|---|---|---|
| 2  | 2.0000 | 1.5000 |
| 6  | 2.0009 | 2.1290 |
| 10 | 2.0083 | 1.9853 |
| 14 | 1.9981 | 2.0066 |
| 18 | 1.9979 | 2.0157 |
| 22 | 1.9984 | 2.1497 |
| 26 | 2.0018 | 1.9378 |
| 30 | 1.9983 | 2.0538 |
| 34 | 2.0016 | 2.1143 |
| 38 | 2.0003 | 1.7343 |

Lectura: `⟨Z_l⟩` es plano ≈2 en el interior; la última cáscara cae a 1.73
por falta de vecinos fuera de `R_agg`; la primera (≈3 grandes) es ruido.
`⟨Z_l⟩ ≈ 2` es una red ramificada, no un empaquetamiento denso de grandes.

## Rediseño σ_i = c_σ·r_i (R_agg = 40)

Cambios: `_splat_particle_jit` calcula `σ_i = c_sigma·radius` y aplica
`NORM_3SIGMA` por partícula; se eliminó el factor global `F *= NORM_TRUNC`.
`generar_agregado_esferico_produccion` recibe `c_sigma=1.0`.

Verificación:

- `cell_size = 4.80`, `2·r_max = 3.20`, `d_cell = 4.884` → cumple.
- Colocadas: 177710/177710 (100 %), `q_col = 64`.
- `φ = 0.3500`, `φ_s = φ_l = 0.1750`.
- Conservación real: `∫F dV / ΣV_i = 1.0000014`.
- Conservación real+ghosts: `110132.741 / 110132.610 = 1.0000012`.
- `⟨Z⟩ = 2.0009`, `⟨Z_s⟩ = 1.6124`, `⟨Z_l⟩ = 26.8672`.
- Pares: `ss = 107067`, `ll = 2733`, `sl = 67989`.
- `⟨Z_ll⟩ = 1.9993`, `⟨Z_sl⟩_l = 24.868`, `⟨Z_ss⟩ = 1.224`,
  `⟨Z_sl⟩_s = 0.389`.
- Conectividad l–l: 1 componente, 2734/2734 (100 %), 0 aislados.

Perfil `⟨Z_l⟩(r)`: 28.0, 27.1, 28.2, 27.2, 27.1, 27.2, 26.9, 27.2, 26.2,
27.0 para las 10 cáscaras. Plano: no hay gradiente radial. `⟨Z_s⟩(r)` varía
entre 1.16 y 1.73; la primera cáscara (≈3 grandes) es ruido.

Contraste con σ global (commit anterior), mismo T=1e-7 aislado en R=20:

| σ | `⟨Z_l⟩` | pares sl |
|---|---|---|
| global 0.476 | 2.008 | 23 |
| σ_i = r_i | 28.78 | 9161 |

El rediseño cambia la morfología: con σ global los chicos casi no tocaban a
los grandes; con σ_i los recubren (`Z_l ≈ 27`, máximo geométrico ≈
`4(r_l/r_s)² = 64`). El campo `F` deja de ser una medida de fracción de
volumen comparable entre especies cuando `σ_i ∝ r_i`: el pico del kernel es
constante pero el ancho cambia, y el criterio de mínima densidad del heap
deja de ser neutral. La conservación de volumen sí se mantiene.
