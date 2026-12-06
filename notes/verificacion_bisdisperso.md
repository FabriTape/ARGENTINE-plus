# Verificación del agregado bisdisperso en dos fases

Fecha: 2026-12-05. Repositorio Git local. Las secciones están en orden
cronológico: las primeras describen el estado con σ global; las últimas, el
rediseño σ_i y el estimador de φ por especie.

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
`σ_i = c_σ·r_i` con `c_σ` configurable (`c_σ = 1.0` en la sección de
rediseño; `c_σ = 1.5` en la sección del estimador geométrico),
`h = 0.5·r_s`, `NORM_3SIGMA = 1.03017473` dentro del splat (por partícula y
por ghost), `delta_tol = 0`, `cobertura_ghosts = 1.0`.

`T` es la temperatura adimensional de la ruleta que elige la candidata
(`w_i ∝ exp(−(ρ_i − ρ_min)/T)`; `T → 0` recupera el argmin y `T → ∞` la
elección uniforme). **No es neutro** (ver control 2×2): cambia el reparto
φ_s/φ_l en el bulk en ~0.02 a R=20 y debe registrarse en cada corrida. Al
escribir esta nota el default del generador es `T = 1e-4` (cambio en el
árbol de trabajo, sin commitear); las corridas de la sección σ_i con
`c_σ = 1.0` usaron `T = 1e5`. Los resultados de R=30 y R=40 con `c_σ = 1.5`
de este documento usan `T = 1e-4`.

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
python3 tools/control_sigma_T.py
python3 tools/control_radial_centros.py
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
- `φ_0` bulk es mayor que `φ` global en R=30 y R=40 (sección σ global). Con
  σ global el núcleo más denso es real (ver control R=20). Con σ_i el
  `φ_0 = 0.3558` del ajuste de `F` queda ~1.5 % sobre el promedio geométrico
  de la bola (0.3500) por filtración del kernel en `R_agg`; no es una medida
  del bulk. El estimador geométrico no tiene ese sesgo (el `F` suavizado con
  `σ_l = 2.4 µm` tampoco resuelve la capa de pared de ~2 µm, que el estimador
  geométrico sí ve).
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

Contraste con σ global (R=20, misma composición, mismo estimador): la
comparación definitiva, con `T` explícito en las dos versiones, está en la
sección del control 2×2. En resumen: `⟨Z_l⟩` pasa de ~2.0 (σ global) a
~27 (σ_i) con `c_σ = 1.5`, y los pares `sl` de 3–7 a ~8500.

El rediseño cambia la morfología: con σ global los chicos casi no tocaban a
los grandes; con σ_i los recubren (`Z_l ≈ 27`, máximo geométrico ≈
`4(r_l/r_s)² = 64`). El campo `F` deja de ser una medida de fracción de
volumen comparable entre especies cuando `σ_i ∝ r_i`: el pico del kernel es
constante pero el ancho cambia, y el criterio de mínima densidad del heap
deja de ser neutral. La conservación de volumen sí se mantiene.

## Estimador de φ por especie: acumulada geométrica

Pregunta: los valores de `φ_s(r)` y `φ_l(r)` se obtienen tomando la
acumulada y derivándola. Hay dos maneras de hacerlo y no son equivalentes.

### 1. Acumular centros (lo que ya hacía el conteo por cáscaras)

`M_i(r) = Σ_{d_j ≤ r} v_i`, asignando a cada grano su volumen entero al
anillo que contiene su centro. `φ_i = dM_i/dV`.

Es exactamente el conteo por cáscaras, no un método nuevo: con
`ventana = R_agg/10` los anillos coinciden con las cáscaras y las dos curvas
dan `max|Δφ| ≈ 3·10⁻¹⁶`. Lo único que cambia es la escala de derivación.

Sesgo: con `r_l = 1.6 µm` y ventana de 2 µm el grano grande es comparable al
anillo; asignarle el volumen entero produce saltos de `±v_l`.

### 2. Acumular volumen sólido geométrico (implementado)

`M_i(R) = ∫ χ_i(x) dV` sobre `|x-c| ≤ R`, con `χ_i` el indicador del sólido.
Se calcula exacto por grano con la intersección esfera–bola
(`_volumen_interseccion`); `φ_i = dM_i/dV` sobre anillos exactos.

Esto sí es una fracción de volumen local: `M_i(R)` es continua y monótona, y
no asigna granos enteros a un anillo.

Validación de `_volumen_interseccion` contra Monte Carlo (4·10⁶ puntos, bola
unidad): acuerdo dentro del error estadístico en 7 configuraciones; el caso
`a = R = 2`, `d = 2` da `10.4719755` exacto y las semillas MC dispersan
alrededor de ese valor. Monotonía y saturación (`M(R→∞) = v_esfera`)
verificadas.

Comparación de estimadores, R=40, `c_σ = 1.5`, ventana 2 µm:

- Para los chicos (`r_s = 0.4 ≪ 2 µm`) coinciden a `≤ 1.5·10⁻³` para `r ≥ 5`;
  en la primera ventana interior (`r = 3`) difieren `0.013` por los volúmenes
  parciales de granos centrados fuera del anillo.
- Para los grandes difieren hasta `±0.05` (`r = 5`) con ventana de 2 µm: el
  estimador por centros agrega dispersión por el tamaño finito del grano. La
  diferencia baja al ensanchar la ventana de derivación.

### Resultados (R_agg = 40, c_σ = 1.5)

- `σ_s = 0.6`, `σ_l = 2.4 µm`; `s_s = 3`, `s_l = 12`.
- Conservación real: `1.0000052`; total con ghosts: `1.0000043`.
- Fracción del sólido dentro de `r < 40`: `s = l = 1.000000`. No es un bug:
  el generador exige `dist_centro ≤ R_agg − r_i`, así que el sólido queda
  entero dentro. El `φ` medio de la bola coincide con el global (0.3500).
- Bulk `r ∈ [1, 36.8] µm`:

| estimador | φ_s | φ_l | total |
|---|---|---|---|
| geométrico | 0.1865 ± 0.0068 | 0.1640 ± 0.0150 | 0.3506 |
| centros | 0.1865 ± 0.0073 | 0.1640 ± 0.0185 | 0.3505 |

El ± es la dispersión entre anillos ponderada por volumen (estructura radial
real en la escala de la ventana), no error de medición.

Perfil geométrico (ventana 2 µm, r en µm): `φ_s` = 0.17–0.20 en el interior y
cae a 0.140/0.147 en las dos últimas ventanas; `φ_l` oscila 0.13–0.20 con
pico 0.280 en `r = 37`; el total se mantiene 0.32–0.39 con promedio 0.350.

### Estructura radial inducida por la pared

La lectura anterior de la pared (más chicos en la superficie por el
confinamiento `R_agg − r_i`) describe solo la última ventana. La estructura
es más fuerte y va en el sentido opuesto en la capa anterior.

Acumulada de centros normalizada, R=20, `c_σ = 1.5`, `T = 1e-4`, comparada
con la uniforme `(r/R_max)³`:

| r/R_max | grandes N(<r)/N | uniforme | desvío |
|---|---|---|---|
| 0.50 | 0.0906 | 0.1250 | −0.034 |
| 0.70 | 0.2661 | 0.3430 | −0.077 |
| 0.85 | 0.4240 | 0.6141 | −0.190 |
| 0.90 | 0.4825 | 0.7290 | −0.247 |
| 0.95 | 0.6491 | 0.8574 | −0.208 |
| 1.00 | 1.0000 | 1.0000 | 0 |

Mismo cálculo para los chicos: desvío máximo `|Δ| = 0.041` en toda la curva,
con sesgo hacia afuera (`N(<r)/N > uniforme` entre 0.4 y 0.85).

Interpretación: **el 52 % de los centros grandes está en el 10 % exterior del
radio** (uniforme: 27 %) y el **35 % en el 5 % exterior** (uniforme: 14 %).
La fase chicos es casi uniforme y rellena los huecos, incluida la piel
`18.4 < r < 19.6` que los grandes no pueden ocupar. El perfil total no es
plano: sube a `φ_tot = 0.47` en `r = 17.5` (R=20) / `0.42` en `r = 37` (R=40)
y cae a `0.22` / `0.28` en la última ventana.

El exceso de grandes en la pared **no viene del llenado ni de `T`**: aparece
igual en una corrida solo-grandes (`N_s = 0`) con `T = 1e-4` y con `T = 1e5`.
Es consistente con un crecimiento de superficie confinado: el esqueleto crece
desde la semilla hacia afuera y los últimos grandes aceptados tienen que
ubicarse en la capa accesible `r ≤ R_agg − r_l`. Es una propiedad del
algoritmo de crecimiento, no del empaquetamiento que se quiere modelar.
Hipótesis rival (a discriminar): el campo `F` incluye los ghosts con peso +1
durante el crecimiento (se restan al final), de modo que la pared no debería
ser atractiva por densidad; si el exceso persiste al desactivar los ghosts,
la causa es la regla de crecimiento y no el campo.

Contraargumento: el sesgo podría ser un artefacto de una sola realización.
Contra eso, la estructura se repite a R=20 y R=40 a la misma distancia de la
pared en unidades de `r_l`, y con dos valores de `T`. La prueba que falta es
la dispersión entre realizaciones (semilla fija, `n ≥ 5`).

### Consecuencia: el "bulk" depende del corte

El promedio volumétrico de φ por especie cambia según dónde se corta, porque
la capa de pared mide varios diámetros grandes:

| corte `r ≤` | anillos | φ_s | φ_l | total |
|---|---|---|---|---|
| 40.0 (todo) | 19 | 0.1750 | 0.1749 | 0.3499 |
| 38.4 (`R−r_l`) | 18 | 0.1796 | 0.1814 | 0.3610 |
| 36.8 (`R−2r_l`) | 17 | 0.1865 | 0.1640 | 0.3506 |
| 35.2 (`R−3r_l`) | 16 | 0.1887 | 0.1663 | 0.3550 |
| 33.6 (`R−4r_l`) | 15 | 0.1869 | 0.1724 | 0.3593 |
| 28.8 (`R−7r_l`) | 13 | 0.1868 | 0.1691 | 0.3559 |

(Cada fila excluye además la ventana `[0, 2]`, por `R_BULK_MIN = 1`.)

Dos lecturas:

1. El `φ_l` del bulk se puede mover entre 0.164 y 0.181 solo cambiando el
   corte. Citar un único valor sin criterio de corte no tiene sentido.
2. La coincidencia `total = 0.3497 ≈ 0.350` con el corte `R−2r_l` es
   accidental: el interior `[0, 32]` da 0.359 y la capa `[32, 36]` da 0.33;
   el corte los mezcla. **El total del bulk no es uniforme.**

Criterio propuesto: a R=20 no existe una meseta libre de pared (la acumulada
de grandes se desvía de la uniforme desde `r ≈ 0.4 R_max`); a R=40 la capa
perturbada ocupa `r > 30`. Hay que reportar el corte explícito y, para tener
un interior no perturbado, usar `R_agg ≳ 8–10 r_l`. Con corte `R−4r_l` el
reparto es `φ_s = 0.187`, `φ_l = 0.172` (total 0.359) a R=40 y
`0.191 / 0.173` (total 0.364) a R=30. Es decir, el sólido del interior es
52/48, no 50/50.

Hipótesis: ese exceso de chicos en el interior es la contrapartida
volumétrica del exceso de grandes en la pared, no una segregación
independiente. Predicción: debe decrecer con `R_agg` (la capa de pared ocupa
una fracción de volumen `∝ 1/R`). R=30 → 40 da 0.018 → 0.015: demasiado poco
para discriminarlo. Test: R ≥ 60, o crecer en una esfera mayor y analizar una
subesfera interior. Si el exceso persiste en el límite `R_agg → ∞`, entonces
sí hay un sesgo del criterio de elección de padre.

Sobre el `±`: es la dispersión entre anillos ponderada por volumen. Mide
estructura radial real, no error del promedio. Con una sola realización y sin
semilla fija no hay estimación de la incertidumbre de la media. Además el
perfil interior de `φ_l` oscila ±0.02 a escala de ~4 µm (red de cadenas,
`⟨Z_ll⟩ ≈ 2`), del mismo orden que el reparto 52/48: el resultado primario es
el perfil, no el promedio.

### Control 2×2: suavizado (σ global vs σ_i) y temperatura T

R=20, misma composición, mismo estimador geométrico, `T` explícito en las
dos versiones del generador (la vieja, commit `efec22d`, usa σ global; la
actual, `σ_i = 1.5·r_i`). El control anterior mezclaba `T = 1e5` (default
viejo) con `T = 1e-4` (default actual), así que no separaba los dos factores.

| T | σ | φ_s | φ_l | total | pares sl | ⟨Z_l⟩ |
|---|---|---|---|---|---|---|
| 1e-4 | global 0.476 | 0.1597 | 0.2358 | 0.3955 | 7 | 2.015 |
| 1e-4 | σ_i | 0.1973 | 0.1499 | 0.3472 | 8433 | 26.652 |
| 1e5 | global 0.476 | 0.1674 | 0.2159 | 0.3834 | 3 | 2.003 |
| 1e5 | σ_i | 0.1785 | 0.1921 | 0.3705 | 8561 | 27.026 |

- `T` no cambia la conclusión morfológica: con σ global los pares `sl` son
  3–7 (segregación casi total) y con σ_i son ~8500 (recubrimiento), para
  los dos `T`.
- `T` sí cambia el reparto en ~0.02–0.04 (φ_s 0.197 vs 0.179; φ_l 0.150 vs
  0.192). Es un parámetro de la física simulada, no un detalle numérico.
- Con σ global el total del bulk es 0.38–0.40, no 0.35: el núcleo es más
  denso que el promedio y la pared menos. Con σ_i el total cae a 0.347–0.371
  según `T`, dentro de la variabilidad de una realización.
- La segregación fuerte por especie era del suavizado global, no del
  estimador ni de la construcción en dos fases.

Conclusión: la morfología que importa (¿los chicos recubren a los grandes?)
depende del suavizado; el reparto radial fino depende de `T` y de la pared.
Ninguno de los dos invalida la conservación de volumen.

### Advertencia sobre `φ_0` del ajuste de `F`

`φ_0 = 0.3558` (ajuste `M(V)` sobre el campo suavizado) contra `0.3500`, el
promedio geométrico de la bola. Hay dos sesgos: el kernel `σ_l = 2.4 µm`
filtra volumen a través de `R_agg`, y el ajuste en `[1, 38.4]` incluye la
capa densa de pared (`r = 37`), donde el campo suavizado no resuelve el
gradiente. El estimador geométrico no tiene ninguno de los dos; la diferencia
es 1.7 %.

### Reproducibilidad

- `grafico_phi.py`: `N_BINS_ACUM = 400`, `ANCHO_VENTANA_UM = 2.0`.
- Salidas: `data/processed/perfil_phi_geo_R40_csig1.5_w2.csv`,
  `data/processed/perfil_phi_centros_R40_csig1.5_w2.csv`,
  `data/processed/perfil_phi_geo_R30_csig1.5_w2.csv`,
  `data/processed/perfil_phi_geo_control_*_R20_T*.csv`.
- Figura: `figures/densidad_por_especie_acum.png` (geométrico lleno,
  centros huecos).
- Controles: `tools/control_sigma_T.py` (2×2 suavizado × T) y
  `tools/control_radial_centros.py` (acumulada de centros vs uniforme).
  El generador con σ global se extrae de `git show efec22d:generador.py`.
- `c_σ`, `R_AGG` y `T` no se tocan desde `main`: `c_σ` y `R_AGG` se fijan en
  las constantes del módulo o por monkeypatch en el script de corrida;
  `T` toma el default de `generar_agregado_esferico_produccion`, que al
  escribir esta nota es `1e-4` (cambio sin commitear). Registrar siempre el
  `T` efectivo de la corrida.
- R=40 con `c_σ = 1.5`: ~76 s, pico ~1.8 GiB. R=30: ~20 s. R=20: ~5 s.

## Cierre del hito bidisperso (R_agg = 40, c_σ = 1.5, T = 1e-2, SEED = 42)

Fecha: 2026-12-05. Estado final verificado antes de pasar al caso polidisperso
continuo ($p_N(r) \propto r^{-3}$).

### Cambios de cierre aplicados

- `generador.py`:
  - `T = 1e-2` fijado como valor por defecto en `generar_agregado_esferico_produccion`.
  - Nuevo parámetro opcional `seed=None` + helper compilado `_fijar_semilla_jit(seed)`
    que inicializa `random.seed` y `np.random.seed` tanto en Python como dentro
    del generador interno de Numba.
- `grafico_phi.py`:
  - Parámetros explícitos de cierre: `R_AGG = 40.0`, `C_SIGMA = 1.5`,
    `T_SELECCION = 1e-2`, `SEED = 42`, pasados explícitamente al generador.
  - Acumulada geométrica exacta acelerada con Numba (`_acumulada_geometrica_jit`)
    sobre `N_BINS_RADIALES = 2000` puntos en `[0, R_agg]` usando arreglo de
    diferencias para la cola $r \ge d_j + a_j$ y lente esférica en la banda
    parcial $|d_j - a_j| < r < d_j + a_j$ (preparada para radios continuos).
  - Derivada continua por especie mediante ventana deslizante con el mismo
    criterio que `plot_nuevo.png` (`paso = len(V) // 30 = 66` bins,
    $\Delta r = 1.32\,\mu\text{m}$, `1935` puntos continuos).
  - Figura `figures/densidad_por_especie_acum.png` en dos paneles al estilo de
    `plot_nuevo.png`: $M_i(V)$ vs $V$ con ajustes lineales en el *bulk* y
    curvas continuas $\phi_i(r) = dM_i/dV$ sin marcadores discretos.
  - Simplificación: se eliminaron los estimadores redundantes por centros
    (`perfil_phi_acumulado_por_especie` y `perfil_radial_por_especie`).
  - `resumen_bulk_perfil(perfil, r_min, r_max_bulk)` calcula la fracción
    volumétrica exacta $(M_i(r_{\max}) - M_i(r_{\min}))/(V(r_{\max}) - V(r_{\min}))$,
    independiente del ancho de ventana deslizante.
- `tools/control_sigma_T.py`: corregida la etiqueta impresa `bulk(R-2r_l)` y
  actualizada la llamada a `perfil_phi_geometrico`.

### Pruebas unitarias y de reproducibilidad

- Exactitud de `_acumulada_geometrica_jit` frente a la fórmula analítica directa
  de lente esférica (207 granos incluyendo semilla en $d = 0$, $d < a$, $d = a$,
  $d > a$ y múltiplos exactos de $\Delta r$): error máximo `1.364e-12`,
  `M(R)/V_tot = 1.000000000000`, estrictamente monótona (`True`).
- Reproducibilidad bit a bit (`R_agg = 12`, `N = 4810`, `ghosts = 127`,
  `c_σ = 1.5`, `T = 1e-2`): dos corridas con `seed = 42` dieron `np.array_equal`
  exacto en `pos`, `rad`, `ghosts` y `F`; con `seed = 43` las posiciones difieren.

### Verificación de producción (R_agg = 40.0)

Entorno: Python 3.13.5, numpy 2.5.3, numba 0.68.1, scipy 1.18.1, matplotlib 3.11.2.
Comando: `python3 grafico_phi.py` (perfilado con `time.perf_counter` y `resource.getrusage`).

- **Tiempo de pared:** `87.20 s` | **Pico RSS:** `1830.6 MiB` (< 2 GiB).
- **Colocación:** `177 710 / 177 710` (100.0 %), `chicas = 174 976`, `grandes = 2734`, `q_col = 64.00`, `ghosts = 1168`.
- **Conservación de volumen:**
  - Real en `F`: `93 816.150 / 93 816.033` → ratio `1.00000125`.
  - Real + ghosts: `113 855.858 / 113 855.741` → ratio `1.00000103`.
  - Fracción del sólido geométrico dentro de $r < R_{\text{agg}}$: `s = 1.000000`, `l = 1.000000`.
- **Empaquetamiento global:** `φ = 0.3500`, `φ_s = 0.1750`, `φ_l = 0.1750`.
- **Ajustes lineales en `[1.0, 38.4] µm`:**
  - Campo suavizado `F` (`plot_nuevo.png`): `φ_0 = 0.3568`.
  - Acumulada geométrica (`densidad_por_especie_acum.png`): `φ_{0,s} = 0.1856`, `φ_{0,l} = 0.1717`, `φ_{0,tot} = 0.3573`.
- **Fracción volumétrica exacta en el *bulk* (independiente de la ventana):**
  - Corte `R − 2 r_l` (`[1.0, 36.80] µm`): `φ_s = 0.1836 ± 0.0156`, `φ_l = 0.1720 ± 0.0295`, `total = 0.3556`.
  - Corte `R − 4 r_l` (`[1.0, 33.60] µm`): `φ_s = 0.1907 ± 0.0046`, `φ_l = 0.1656 ± 0.0132`, `total = 0.3563`.
  (El `±` reporta la dispersión radial ponderada por volumen del perfil continuo con $\Delta r = 1.32\,\mu\text{m}$, no error de la media.)
- **Coordinación y acoplamiento:**
  - `⟨Z⟩ = 2.0004`, `⟨Z⟩_s = 1.5983`, `⟨Z⟩_l = 27.7348`, `ΣZ = 355 490` frente a `2(N−1) = 355 418` (36 contactos no padre–hijo, 0.020 %).
  - Pares: `ss = 104 651`, `ll = 2733`, `sl = 70 361` (`⟨Z_ll⟩ = 1.9993`, `⟨Z_sl⟩_l = 25.7356`, `⟨Z_ss⟩ = 1.1962`, `⟨Z_sl⟩_s = 0.4021`).
  - Perfil radial `⟨Z_l⟩(r)` (10 cáscaras): `29.00, 27.59, 28.22, 28.00, 28.49, 28.25, 28.33, 28.18, 28.10, 26.70` (estable en el interior; caída leve en la cáscara externa).
- **Conectividad del esqueleto grande (`l–l`):** 1 componente conexa, `2734 / 2734` (100 %), `0.0000` aislados.
- **Salidas generadas:** `data/processed/perfil_phi_geo_R40_csig1.5_T0.01_s42.csv`, `figures/plot_nuevo.png`, `figures/densidad_por_especie_acum.png`, `figures/densidad_r.png`, `figures/histograma_Z.png`.

## Selección definitiva de $c_\sigma = 1.25$ tras el barrido paramétrico (R_agg = 40, Δr = 3.20 µm)

Fecha: 2026-12-06. El barrido completo en $c_\sigma \in [0.50, 2.00]$ (3 semillas por punto a $R_{\text{agg}} = 30$, ventana fija $\Delta r = 2 r_\ell = 3.20\,\mu\text{m}$, `tools/barrido_csigma.py`) y su análisis físico detallado están documentados en `notes/barrido_csigma_bidisperso.md`.

### Cambios aplicados tras el barrido
- `generador.py`: `c_sigma = 1.25` por defecto y margen dinámico de caja `margen_caja = max(4.0, 3.0 * c_sigma - 1.0) * r_max` (sin cambios para $c_\sigma \le 5/3$; evita recorte de colas reales para $c_\sigma > 5/3$).
- `grafico_phi.py`: `C_SIGMA = 1.25`, `ANCHO_VENTANA_GEO = 2.0 * R_L` (`3.20 µm`, 1 diámetro grande) para la derivada deslizante geométrica, `construir_grilla` alineado con `margen_caja`, y `resumen_bulk_perfil` extendido para incluir `"tot"`.
- `tools/barrido_csigma.py`: script reproducible del barrido en $c_\sigma$.

### Verificación final de cierre (`R_agg = 40.0`, `c_σ = 1.25`, `T = 1e-2`, `SEED = 42`, `Δr = 3.20 µm`)
- **Tiempo / Memoria:** `69.81 s`, pico RSS `1854.5 MiB`.
- **Colocación y conservación:** `177 710 / 177 710` (100 %), `q_col = 64.00`, `ghosts = 1168`, `ratio_real = 0.9999958`, fracción sólida en $r < R_{\text{agg}}$ igual a `1.000000` en ambas especies.
- **Ajustes lineales en `[1.0, 38.4] µm`:** `φ_0` de `F` = `0.3595`; acumulada geométrica `φ_{0,s} = 0.1813`, `φ_{0,l} = 0.1789`, `φ_{0,tot} = 0.3602`.
- **Bulk exacto:**
  - `[1.0, 36.80] µm` (`R − 2 r_l`): `φ_s = 0.1797 ± 0.0100`, `φ_l = 0.1797 ± 0.0186`, total `0.3594`.
  - `[1.0, 33.60] µm` (`R − 4 r_l`): `φ_s = 0.1847 ± 0.0047`, `φ_l = 0.1742 ± 0.0088`, total `0.3590`.
- **Coordinación y conectividad:** `⟨Z⟩ = 2.0003`, `⟨Z_s⟩ = 1.5897`, `⟨Z_l⟩ = 28.2787`, pares `ss = 103 159`, `ll = 2733`, `sl = 71 848`, `1` componente conexa `l–l` (`2734 / 2734`, `0` aislados).
- **CSV de salida:** `data/processed/perfil_phi_geo_R40_csig1.25_T0.01_s42.csv`.
