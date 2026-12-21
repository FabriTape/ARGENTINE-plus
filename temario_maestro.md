# Temario Maestro: Reconstrucción del Simulador de Medio Granular Polidisperso

> **Alcance del proyecto de referencia:** reconstrucción desde cero del flujo principal final conformado por [argentine.py](argentine.py), [aggregate_builder.py](aggregate_builder.py), [graficos_general.py](graficos_general.py), [TUI.py](TUI.py) y [tui.css](tui.css).
>
> **Exclusiones arquitectónicas explícitas (no se implementan ni como pasos intermedios):**
> - Ley lineal obsoleta $\sigma_i = c_\sigma r_i$ (se adopta directamente el ancho en cuadratura que combina escala física y piso anti-aliasing, o un $\sigma$ explícito en pruebas puntuales de calentamiento).
> - `LazyParentHeap` en Python puro (`heapq`).
> - Aliases y *wrappers* de compatibilidad hacia atrás (`LinkedCellGridH`, `generar_agregado_esferico_polidisperso`, `muestrear_radios_powerlaw`, wrappers redundantes de Python sobre kernels JIT).

---

## 1. Mapa de Dependencias, Contratos Públicos y Dinámica Grupal

### 1.1 Diagrama de flujo entre módulos y bloques principales

```mermaid
flowchart TD
    subgraph TUI["TUI.py + tui.css (Interfaz, Validación y Exportación)"]
        CFG["ConfigSimulacion (@dataclass)"]
        P1["PantallaGeometria + vista 3D"]
        P2["PantallaMaterial (SI -> micro)"]
        P3["PantallaPropiedades + calcular_metricas + vista PDF"]
        P4["PantallaEjecucion (hilos)"]
        EXP["exportar_dump_lammps (units micro)"]
        P1 --> P2 --> P3 --> P4
        P1 -. actualiza .-> CFG
        P2 -. actualiza .-> CFG
        P3 -. lee/valida .-> CFG
        P4 --> EXP
    end

    subgraph ARG["argentine.py (Primitivas JIT y Calentamiento Extensible)"]
        JKR["Contacto adhesivo JKR/DMT"]
        LC1["Grilla Linked-Cell sobre rad[i]"]
        SP1["Splatting gaussiano separable 1D"]
        BQ["Bucket Queue O(1) (Dial)"]
        CAL["Motor de calentamiento extensible (rad[i])"]
        JKR --> CAL
        LC1 --> CAL
        SP1 --> CAL
        BQ --> CAL
    end

    subgraph AB["aggregate_builder.py (Motor Generalizado en Coordenadas s)"]
        SIG["Ancho de kernel en cuadratura (sigma_opt_params)"]
        PDF["Distribución power-law y muestreo por volumen"]
        GEO["Geometría afín H, métrica, QR triclínica y construir_H_y_grilla"]
        HLC["Grilla Linked-Cell jerárquica por octavas en s"]
        SPH["Splatting gaussiano exacto en s (ortogonal + triclínico)"]
        CAND["Propuesta de candidatas (bordes + Boltzmann)"]
        BLOQ["Bucle JIT por bloques + ghosts adaptativos"]
        GEN["generar_agregado_general"]
        SIG --> GEO
        GEO --> GEN
        PDF --> GEN
        HLC --> BLOQ
        SPH --> BLOQ
        CAND --> BLOQ
        BLOQ --> GEN
    end

    subgraph GG["graficos_general.py (Diagnósticos y Gráficos)"]
        DOM["Normalización de dominio y coordenada homotética"]
        FRD["Consultas de vecinos MIC con freud"]
        PHI["Perfil homotético M(lambda) y phi(lambda) + CSV"]
        TAM["Distribución de tamaños y aporte a phi"]
        COO["Análisis y gráficos de coordinación Z"]
        GR["Función de distribución radial g(r)"]
        CF["Cortes centrales del campo F"]
        SUITE["generar_suite_graficos"]
        DOM --> PHI
        DOM --> COO
        DOM --> GR
        FRD --> COO
        FRD --> GR
        PHI --> SUITE
        TAM --> SUITE
        COO --> SUITE
        GR --> SUITE
        CF --> SUITE
    end

    JKR --> BLOQ
    BQ --> BLOQ

    P3 -- "sigma_opt_params, construir_H_y_grilla, powerlaw*" --> AB
    P4 -- "generar_agregado_general(progress_callback)" --> GEN
    EXP -- "qr_triclinica" --> GEO
    P4 -- "generar_suite_graficos" --> SUITE
    FRD -- "qr_triclinica, calcular_alturas_perpendiculares" --> GEO
    TAM -- "powerlaw" --> PDF
```

---

### 1.2 Contratos públicos entre módulos (obligatorios para pruebas cruzadas e integración)

> **Libertad de diseño interno vs. contratos públicos:** **únicamente** las firmas, tipos, formas (*shapes*) y salidas públicas definidas en esta sección son obligatorias para poder intercambiar baterías de pruebas e integrar módulos entre los integrantes del equipo. Cualquier nombre de función privada (`_*`), subdivisión en funciones auxiliares o representación interna de estado (como arreglos de estado mutables, empaquetado de factores métricos o *buffers* internos) que aparezca en el resto del temario es **estrictamente orientativo**: cada integrante tiene libertad total para diseñar su propia implementación interna siempre que satisfaga los contratos públicos, los invariantes físicos y los objetivos de complejidad y memoria.

Convención común de unidades internas del motor: **longitudes en $\mu\text{m}$**, **módulo de Young en $\text{Pa}$**, **energía superficial en $\text{J/m}^2$** y **densidad de entrada en $\text{kg/m}^3$** (convertida a $\text{pg}/\mu\text{m}^3$ solo al exportar a LAMMPS `units micro`).

#### A. Utilidades públicas compartidas entre módulos (`argentine.py` y `aggregate_builder.py`)
| Módulo | Símbolo público | Firma / Tipo | Contrato de E/S e Invariante |
| :--- | :--- | :--- | :--- |
| `argentine.py` | `NORM_3SIGMA` | `float = 1.03017473` | Factor analítico de normalización por truncación gaussiana a $3\sigma$. |
| `argentine.py` | `distancia_equilibrio` | `(R1_um, R2_um, Y, nu, gamma, modelo="jkr") -> (float, float)` | Retorna `(d0_um, delta0_um)` con invariante `d0 = R1_um + R2_um - delta0` para modelos `"jkr"` y `"dmt"`. |
| `aggregate_builder.py` | `sigma_opt_params` | `(phi_obj=0.35, delta_ripple=0.02, h_max=0.0, eps_alias=1e-4) -> (float, float)` | Retorna `(a, b)` del ancho óptimo en cuadratura. |
| `aggregate_builder.py` | `powerlaw`, `powerlaw_moment` | `(r, alpha, a, b) -> ndarray/float`, `(k, alpha, a, b) -> float` | PDF acotada normalizada en `[a, b]` y momento $\mathbb{E}[r^k]$, ambos continuos en singularidades removibles. |
| `aggregate_builder.py` | `calcular_alturas_perpendiculares` | `(H) -> (H_inv, H_perp)` | `H_inv` `(3, 3)` y alturas perpendiculares `H_perp` `(3,)` en `float64`; lanza `ValueError` si `H` es singular. |
| `aggregate_builder.py` | `qr_triclinica` | `(H) -> (R, U)` | `R` ortogonal `(3, 3)`, `U` triangular superior `(3, 3)` con `diag(U) > 0` tal que `R @ H = U`. |

#### B. Contrato público de `construir_H_y_grilla(...)` (`aggregate_builder.py`)
```python
construir_H_y_grilla(
    geometria: str, M: np.ndarray, r_min: float, r_max: float,
    factor_h: float = 0.5, c_sigma: float = 1.25,
    R_agg: float = 30.0, L: tuple[float, float, float] | list[float] = (60.0, 60.0, 60.0),
) -> dict
```
Claves públicas obligatorias en el diccionario retornado (otras claves internas para el motor, como descomposiciones métricas propias, son libres):
- `"geo_tipo"`: `int` (`0` = Esfera/Elipsoide, `1` = Cubo/Paralelepípedo)
- `"H"`, `"H_inv"`, `"A"`, `"A_inv"`: `ndarray (3, 3)`, `float64`
- `"H_perp"`, `"h_perp"`: `ndarray (3,)`, `float64`
- `"ng"`: `ndarray (3,)`, `int32`
- `"V_dom"`, `"b_sigma"`: `float`

#### C. Contrato público del motor `generar_agregado_general(...)` (`aggregate_builder.py`)
```python
generar_agregado_general(
    geometria="Esfera", M=None, phi_obj=0.35, R_agg=30.0, L=(60.0, 60.0, 60.0),
    periodic=(False, False, False), r_min=0.4, r_max=1.6, alpha=3.0,
    c_sigma_choosed=None, b_sigma=None, n_intentos=32, cobertura_ghosts=1.0,
    factor_h=0.5, T=1e-2, Y=70e9, nu=0.17, gamma=0.025, c_ghost=1.0,
    choosed_seed=None, orden="decreciente", progress_callback=None, n_buckets=4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]
```
Tupla de retorno fija `(F, pos, rad, ghosts, centro, n_rech, H, s_pos)`:
| Posición | Variable | Shape | Dtype | Descripción |
| :---: | :--- | :--- | :--- | :--- |
| 0 | `F` | `(ng0, ng1, ng2)` | `float32` | Campo continuo de densidad en $\mathbf{s} \in [0, 1)^3$ (sin aporte de *ghosts*). |
| 1 | `pos` | `(N, 3)` | `float64` | Posiciones cartesianas $\mathbf{r}_i = H \mathbf{s}_i$ [$\mu$m]. |
| 2 | `rad` | `(N,)` | `float64` | Radios de las $N$ partículas colocadas [$\mu$m]. |
| 3 | `ghosts` | `(N_ghost, 3)` | `float64` | Posiciones cartesianas de partículas fantasma (vacío en caja). |
| 4 | `centro` | `(3,)` | `float64` | Centro del dominio $H \cdot [0.5, 0.5, 0.5]^T$. |
| 5 | `n_rech` | escalar | `int` | Cantidad de partículas rechazadas. |
| 6 | `H` | `(3, 3)` | `float64` | Matriz de celda (columnas = vectores de borde de la caja). |
| 7 | `s_pos` | `(N, 3)` | `float64` | Coordenadas fraccionarias $\mathbf{s}_i \in [0, 1)^3$. |
- `progress_callback`: opcional `Callable[[int, int], None]` invocado como `cb(procesadas, N_tot)`.

#### D. Contrato público de diagnósticos `generar_suite_graficos(...)` (`graficos_general.py`)
```python
generar_suite_graficos(
    pos: np.ndarray, rad: np.ndarray, geometria: str = "Esfera",
    H: np.ndarray | None = None, s_pos: np.ndarray | None = None,
    centro: np.ndarray | None = None, R_agg: float | None = None,
    M_base: np.ndarray | None = None, periodic: tuple[bool, bool, bool] = (False, False, False),
    phi_obj: float | None = None, alpha: float | None = None,
    r_min: float | None = None, r_max: float | None = None, F: np.ndarray | None = None,
    carpeta_salida: str | Path = "figures", prefijo: str = "diag",
) -> dict
```
Retorna diccionario fijo:
`{"phi_bulk": float, "phi_total": float, "frac_solido_dentro": float, "Z_mean": float, "Z_std": float, "n_pares_contacto": int, "carpeta": str}` y guarda en `carpeta_salida` los archivos `{prefijo}_phi_homotetico.png/.csv`, `{prefijo}_tamanos_phi.png`, `{prefijo}_coordinacion.png`, `{prefijo}_gr.png` y (si `F is not None`) `{prefijo}_cortes_F.png`.

#### E. Contrato público de estado y exportación (`TUI.py`)
- **`ConfigSimulacion` (`@dataclass`):**
  - Geometría: `geometria`, `M_raw`, `normalizar`, `periodico`.
  - Material (SI): `rho`, `Y`, `nu`, `gamma`.
  - Agregado: `phi_obj`, `R_agg`, `L`, `temp_nivel`, `T`.
  - Distribución y grilla: `distribucion`, `r_mono`, `r_min`, `r_max`, `alpha`, `factor_h`, `c_sigma`.
  - Propiedades derivadas (`@property`): `M`, `es_identidad`, `radios_eff`, `rho_pg_um3`.
- **`exportar_dump_lammps(ruta, pos, rad, H, centro, geometria, periodic, densidad_pg_um3=2.2) -> Path`:** genera un archivo `.dump` LAMMPS válido en `units micro` ($\mu\text{m}$, $\text{pg}$).

---

### 1.3 Dinámica grupal en carril único secuencial (2 a 3 personas)

Todo el equipo avanza de manera sincronizada por la misma secuencia **U0 → U1 → U2 → U3 → U4 → U5 → U6**, de modo que todos comprendan e implementen el sistema completo de punta a punta:

1. **Implementación independiente por clase:** cada integrante programa en su propia rama o carpeta de trabajo siguiendo las micro-etapas de la clase con libertad de diseño interno, respetando los contratos públicos de la Sección 1.2.
2. **Pruebas cruzadas entre pares (al cierre de cada clase o unidad):** como todos respetan los mismos contratos públicos, los integrantes intercambian sus scripts de verificación (invariantes físicos, casos borde y tiempos de ejecución) para auditar el código de los demás sin depender de detalles internos.
3. **Puesta en común breve (10–15 min al terminar cada unidad):** comparar decisiones internas (estructuras de datos, legibilidad, rendimiento en Numba, organización de clases), detectar errores sutiles encontrados durante los hitos de verificación y anotar mejoras.
4. **Continuidad hacia la siguiente unidad:** cada persona puede continuar sobre su propio código (recomendado para consolidar el aprendizaje) o, si desean mantener una única base consolidada del equipo, integrar las mejores partes al cierre de cada unidad antes de iniciar la siguiente.

---

## 2. Mapa de Unidades y Prerrequisitos (Progresión Secuencial)

```mermaid
flowchart LR
    U0["Unidad 0: Nivelación rápida"] --> U1["Unidad 1: Primitivas base y calentamiento extensible"]
    U1 --> U2["Unidad 2: Muestreo polidisperso"]
    U2 --> U3["Unidad 3: Motor generalizado en s"]
    U3 --> U4["Unidad 4: Gráficos y diagnósticos"]
    U4 --> U5["Unidad 5: TUI, CSS y LAMMPS"]
    U5 --> U6["Unidad 6: Líneas futuras"]
```

| Unidad | Título | Prerrequisitos obligatorios |
| :---: | :--- | :--- |
| **0** | Nivelación rápida (POO, Numba, Coordenadas $\mathbf{s}$ desde Bravais) | Álgebra lineal y física del sólido (base del equipo) |
| **1** | Primitivas base y calentamiento monodisperso extensible | Unidad 0 |
| **2** | Muestreo polidisperso y diseño limpio para futuras PDFs | Unidad 1 |
| **3** | Motor de generación generalizado en coordenadas $\mathbf{s}$ | Unidad 2 |
| **4** | Gráficos y diagnósticos (`freud`, perfil homotético, $Z$, $g(r)$, $F$) | Unidad 3 |
| **5** | Terminal User Interface (Textual, Plotext, hilos, `tui.css`, LAMMPS) | Unidad 4 |
| **6** | Líneas futuras (PDFs discretas/continuas, convolución FFT, extensiones) | Unidad 5 |

---

## 3. Diseño Curricular Detallado por Unidad y Clase

> *Nota sobre los componentes listados:* los símbolos públicos de la Sección 1.2 definen el contrato obligatorio; los nombres internos y subdivisiones en funciones auxiliares mencionadas en las fichas son orientativos y cada alumno puede organizarlos a su criterio.

---

### UNIDAD 0: Nivelación rápida
*Prerrequisitos: ninguno (aprovecha la base de álgebra lineal y física del sólido del equipo).*

#### Clase 0.1 — POO práctica para el proyecto (`class`, `@dataclass`, herencia y eventos)
- **Problemática a resolver:** pasar de scripts con diccionarios y variables sueltas a encapsular estado y comportamiento limpio: primero un objeto simple con atributos y métodos, luego configuración tipada con propiedades derivadas y, finalmente, subclasificación y manejo de eventos por decorador (base de las grillas espaciales, `ConfigSimulacion` y pantallas de Textual).
- **Componentes a programar:** ejercicios de laboratorio aislados (una clase contenedora mutable, un `@dataclass` con valores por defecto mutables seguros y `@property`, y una jerarquía padre/hijo con sobreescritura de método). *Lugar en el diagrama:* base transversal de `LC1`, `HLC`, `CFG` y pantallas de `TUI`.
- **Nivel de profundidad:** conciso y pragmático; centrado únicamente en estado de instancia, mutabilidad segura de valores por defecto, propiedades calculadas y herencia simple (sin metaclases ni patrones avanzados).
- **Hitos de verificación en vivo:**
  1. Instanciar dos objetos de un `@dataclass` con campos lista/array y verificar que modificar uno no muta el otro.
  2. Comprobar que una `@property` refleja automáticamente un cambio en el atributo base sin reasignación manual.
  3. Validar la inicialización correcta de una subclase mediante `isinstance` y delegación al constructor padre.
- **Evaluación integradora de cierre:** implementar un `@dataclass` de configuración física de juguete (con matriz $3\times 3$ por defecto, bandera booleana de normalización y propiedad derivada de determinante) junto a una clase administradora que valide su estado antes de ejecutar un método sobrescrito por una subclase.

#### Clase 0.2 — Numba desde cero (`@njit`, arreglos planos y cero alocaciones en *heap*)
- **Problemática a resolver:** acelerar un bucle numérico en Python puro de órdenes de magnitud: primero compilar una función escalar simple, luego operar sobre arreglos NumPy contiguos con tipos fijos y, por último, sustituir estructuras dinámicas de Python (listas de listas) por arreglos planos enlazados y *buffers* preasignados.
- **Componentes a programar:** kernels de práctica en Numba (`@njit`, opciones de *inlining* y precisión rápida), lista enlazada plana en arreglos enteros y función compilada que opera sobre *buffers* preasignados por el llamador. *Lugar en el diagrama:* base de todos los núcleos compilados en `argentine.py`, `aggregate_builder.py` y `graficos_general.py`.
- **Nivel de profundidad:** medio; énfasis en inferencia estática de tipos, diferencia entre tiempo de compilación (primera llamada) y ejecución, elección de tipos numéricos (`float64`, `float32`, `int32`, `uint8`), costo de reservar memoria dentro de bucles internos y control de reproducibilidad aleatoria dentro de Numba.
- **Hitos de verificación en vivo:**
  1. Medir tiempo de primera llamada vs. segunda llamada y confirmar aceleración $\ge 20\times$ respecto a Python puro en un cálculo doble sobre pares.
  2. Provocar intencionalmente un error de inferencia de tipos en Numba (p. ej. mezclar tipos heterogéneos) y resolverlo con tipos homogéneos.
  3. Recorrer una lista enlazada plana de 10 elementos y verificar que recupera exactamente los índices insertados sin usar listas de Python.
- **Evaluación integradora de cierre:** escribir un kernel `@njit` que inserte $M$ puntos en una grilla 1D usando arreglos planos enlazados y acumule una función de distancia en un arreglo `float32` empleando únicamente un *buffer* temporal preasignado por el llamador.

#### Clase 0.3 — Coordenadas fraccionarias $\mathbf{s}$ y tensor métrico $G = H^T H$ desde redes de Bravais
- **Problemática a resolver:** traducir la intuición de una red de Bravais con vectores primitivos $\{\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3\}$ a la formulación matricial $\mathbf{r} = H\mathbf{s}$ ($\mathbf{s} \in [0, 1)^3$): primero en una celda ortogonal trivial, luego en una celda monoclínica/triclínica general donde las distancias dejan de ser separables y aparecen el tensor métrico $G = H^T H$, la red recíproca y las alturas perpendiculares $H_\perp$ entre caras opuestas.
- **Componentes a programar:** funciones en NumPy para mapeo $\mathbf{r} \leftrightarrow \mathbf{s}$, cálculo de distancia con convención de imagen mínima (MIC) en coordenadas fraccionarias, cálculo de alturas perpendiculares $H_\perp$ desde $H^{-1}$ (conectado con vectores recíprocos) y verificación de volumen $|\det H|$. *Lugar en el diagrama:* cimiento matemático de `GEO`, `HLC`, `SPH` y `FRD`.
- **Nivel de profundidad:** detallado en matemática y geometría; riguroso en convenciones de columnas vs. filas en $H$, signos de MIC y cota máxima de radio de corte respecto a $H_\perp$.
- **Hitos de verificación en vivo:**
  1. Para una celda oblicua conocida (p. ej. ángulo $60^\circ$ en el plano $xy$), comprobar numéricamente que las alturas perpendiculares obtenidas desde $H^{-1}$ coinciden con el cociente volumen/área de cada cara con error $< 10^{-12}$.
  2. Verificar que la distancia euclidiana al cuadrado coincide con la forma cuadrática asociada a $G = H^T H$ en 100 pares aleatorios con error de máquina.
  3. Probar dos puntos cercanos a caras opuestas de la celda y confirmar que la MIC devuelve la distancia física exacta a través del borde periódico.
- **Evaluación integradora de cierre:** dada una matriz $H$ triclínica arbitraria y un conjunto de puntos en $\mathbf{r}$, transformarlos a $\mathbf{s} \in [0, 1)^3$, calcular la matriz de distancias MIC exactas y verificar la cota geométrica de distancia perpendicular de cada punto a las caras usando $H_\perp$.

---

### UNIDAD 1: Primitivas base y calentamiento monodisperso extensible (`argentine.py`)
*Prerrequisitos: Unidad 0.*

> **Advertencia para el oráculo (Clases 1.3 y 1.4):** el archivo [argentine.py](argentine.py) original todavía conserva la ley lineal legada $\sigma = c_\sigma r$ y un `radio` escalar en su bucle monodisperso. Por lo tanto, en las **Clases 1.3 y 1.4** la IA tutora **no** debe contrastar resultados contra el comportamiento legado de `argentine.py`, sino validar las implementaciones mediante **invariantes físicos/numéricos** (conservación de volumen, cero solapamientos, contactos JKR exactos, comparación contra evaluación 3D directa) y el diseño vigente de [aggregate_builder.py](aggregate_builder.py).

#### Clase 1.1 — Física de contacto adhesivo JKR/DMT sobre radios individuales
- **Problemática a resolver:** determinar a qué distancia entre centros $d_0$ quedan en equilibrio estático dos esferas cohesivas en contacto: primero dos esferas iguales de sílice ($r_1 = r_2 = r_0$), y luego generalizar desde el inicio a cualquier par $(r_1, r_2)$ mediante el radio efectivo y el módulo efectivo de contacto.
- **Componentes a programar:** constantes físicas por defecto (`Y`, `NU`, `GAMMA`), cálculo de propiedades efectivas del par, kernel JIT de contacto adhesivo (JKR/DMT) y función pública `distancia_equilibrio`. *Lugar en el diagrama:* bloque `JKR` en `argentine.py`, reutilizado luego en `CAL` y `BLOQ`.
- **Nivel de profundidad:** conciso en álgebra; estricto en conversión de unidades ($\mu\text{m} \leftrightarrow \text{m}$, $\text{Pa}$, $\text{J/m}^2$), distinción entre modelos JKR y DMT, y estabilidad numérica.
- **Hitos de verificación en vivo:**
  1. Verificar simetría $d_0(r_1, r_2) = d_0(r_2, r_1)$ y que el solapamiento estático cumple $0 < \delta_0 \ll r_1 + r_2$ para sílice micrométrica.
  2. Comprobar la razón analítica exacta entre los solapamientos de DMT y JKR para el mismo par con error relativo $< 10^{-12}$.
  3. Validar contra el valor numérico de referencia del oráculo para un par asimétrico $(r_1, r_2) = (0.5, 1.5)\,\mu\text{m}$.
- **Evaluación integradora de cierre:** construir una tabla de contactos $(d_0, \delta_0)$ para una mezcla bidispersa ($r \in \{0.4, 1.6\}\,\mu\text{m}$) bajo JKR y DMT invocando el kernel compilado desde un bucle Numba y verificar los invariantes físicos de escala con los radios.

#### Clase 1.2 — Grilla Linked-Cell $O(1)$ extensible sobre `rad[i]`
- **Problemática a resolver:** evitar el chequeo de solapamientos $O(N^2)$ al insertar partículas: primero en una caja cerrada con partículas iguales y, desde el diseño inicial, almacenando un arreglo `rad[i]` por partícula para soportar consultas exactas entre radios heterogéneos con condiciones periódicas selectivas por eje `(p0, p1, p2)`.
- **Componentes a programar:** utilidades JIT de indexación de celda y detección de solapamiento en vecindad local con exclusión de partícula padre y tolerancia de contacto, más clase contenedora de grilla espacial sobre arreglos planos. *Lugar en el diagrama:* bloque `LC1` en `argentine.py`.
- **Nivel de profundidad:** detallado en el criterio de tamaño de celda para garantizar exactitud en la vecindad inmediata, mapeo 3D→1D de celdas, manejo de bordes periódicos vs. confinados y complejidad $O(1)$ por inserción y consulta.
- **Hitos de verificación en vivo:**
  1. Insertar 200 partículas con radios heterogéneos y comparar la detección de solapamiento contra fuerza bruta $O(N^2)$ en 500 candidatas aleatorias (0 falsos positivos y 0 falsos negativos), tanto en caja cerrada como con periodicidad mixta.
  2. Verificar que una candidata en contacto cohesivo exacto con su padre es aceptada cuando se excluye al padre y rechazada cuando no se excluye.
- **Evaluación integradora de cierre:** poblar la grilla con una configuración bidispersa periódica en dos ejes y confinada en el tercero, e implementar una auditoría automatizada de integridad de las listas enlazadas (suma de longitudes igual al total insertado) y exactitud de solapamientos.

#### Clase 1.3 — Campo continuo de densidad $F$ (`float32`) y *splatting* gaussiano separable 1D
- **Problemática a resolver:** representar la fracción de volumen local en una grilla 3D suave para guiar el crecimiento hacia zonas vacías: primero plantear una evaluación 3D directa costosa, luego factorizar el núcleo gaussiano en perfiles 1D con poda esférica a $3\sigma$, corrección analítica de truncación (`NORM_3SIGMA`), ancho en cuadratura (evitando la ley lineal obsoleta $\sigma_i = c_\sigma r_i$) y *buffers* reutilizables sin alocaciones en *heap*.
- **Componentes a programar:** constante `NORM_3SIGMA`, función JIT de ancho en cuadratura y kernel JIT de *splatting* separable 1D con soporte de peso con signo ($\pm 1$), periodicidad por eje y acumulación en campo `F` (`float32`). *Lugar en el diagrama:* bloque `SP1` en `argentine.py`.
- **Nivel de profundidad:** detallado en conservación discreta del volumen sólido integrado sobre la grilla, reducción de llamadas exponenciales mediante separabilidad, dimensionamiento seguro de *buffers* temporales, vectorización del bucle interno y costo en RAM de `F` (`float32` vs. `float64`).
- **Hitos de verificación en vivo:**
  1. Inyectar una partícula en el centro de la caja y comprobar que el volumen integrado en `F` reproduce $\frac{4}{3}\pi r^3$ dentro de $< 1\%$ (y que inyectar con peso negativo restaura `F` a cero dentro de la precisión de `float32`).
  2. Inyectar una partícula junto a una esquina en modo totalmente periódico y verificar que el volumen integrado se conserva sin pérdidas por borde.
  3. Contrastar punto a punto el kernel separable contra una evaluación gaussiana 3D directa ($L_\infty < 10^{-5}$).
- **Evaluación integradora de cierre:** inyectar 50 esferas de dos radios distintos en una grilla `float32` periódica con *buffers* preasignados, restar selectivamente un subconjunto y verificar la conservación total del volumen sólido integrado.

#### Clase 1.4 — Bucket Queue $O(1)$ (Dial) y motor de calentamiento monodisperso extensible
- **Problemática a resolver:** elegir en tiempo $O(1)$ qué partícula existente reside en la zona de menor densidad local para hacer crecer el agregado: primero diseñar una cola de prioridad por cubetas cuantizadas con actualización perezosa (*lazy re-push* cuando la densidad real aumentó desde que la partícula fue encolada) y luego ensamblar el motor de calentamiento tomando como entrada un arreglo genérico `radios`, probándolo primero en monodisperso y luego en bidisperso sin modificar código.
- **Componentes a programar:** operaciones JIT de la Bucket Queue (mapeo densidad→cubeta, inserción idempotente y extracción $O(1)$ amortizado), muestreo uniforme sobre la esfera unitaria, propuesta de candidata libre de menor densidad y motor JIT de calentamiento extensible sobre `radios`. *Lugar en el diagrama:* bloques `BQ` y `CAL` en `argentine.py`.
- **Nivel de profundidad:** detallado en complejidad amortizada $O(1)$ de Dial, invariantes de pertenencia/tamaño de cola para evitar duplicados, ausencia de solapamientos prohibidos, preasignación total de memoria y criterio de parada.
- **Hitos de verificación en vivo:**
  1. Probar la Bucket Queue con 1000 inserciones aleatorias y re-inserciones duplicadas verificando extracción en orden no decreciente de cubeta y vaciado exacto.
  2. Ejecutar el motor de calentamiento en modo **monodisperso** ($N = 300$, $r = 0.5\,\mu\text{m}$): verificar 0 solapamientos ilegales, conectividad por contacto JKR y velocidad de generación.
  3. Ejecutar el **mismo motor sin modificar firmas** con un arreglo **bidisperso** (dos tamaños distintos) verificando que las distancias de contacto respetan $d_0(r_{\text{padre}}, r_{\text{cand}})$ y la conservación de volumen en `F`.
- **Evaluación integradora de cierre:** generar dos agregados (uno monodisperso y otro bidisperso 50/50) con el motor de calentamiento extensible y correr un script de auditoría automática que compruebe: ausencia de solapamientos, contactos JKR válidos, conservación de volumen en `F` y consistencia del conteo final.

---

### UNIDAD 2: Muestreo polidisperso y diseño limpio para futuras PDFs (`aggregate_builder.py`, sección 1)
*Prerrequisitos: Unidad 1.*

#### Clase 2.1 — Distribución *power-law* acotada: PDF, CDF, transformada inversa y momentos
- **Problemática a resolver:** generar radios que sigan una ley de potencias $p(r) \propto r^{-\alpha}$ en $[r_{\min}, r_{\max}]$: primero para un exponente regular (p. ej. $\alpha = 3$), y luego resolver analíticamente las singularidades removibles en la normalización y en el cálculo de momentos de orden $k$ sin divisiones por cero ni inestabilidad numérica.
- **Componentes a programar:** funciones públicas `powerlaw` y `powerlaw_moment`, junto con la CDF y su inversa para muestreo por transformada inversa. *Lugar en el diagrama:* bloque `PDF` en `aggregate_builder.py`, reutilizado luego por `TUI.py` y `graficos_general.py`.
- **Nivel de profundidad:** conciso en vectorización con NumPy; riguroso en casos borde y singularidades removibles, normalización $\int_a^b p(r)\,dr = 1$ y separación limpia entre evaluación de PDF, muestreo y momentos pensando en futuras distribuciones (Unidad 6).
- **Hitos de verificación en vivo:**
  1. Integrar numéricamente `powerlaw(r, alpha, a, b)` en $[a, b]$ para varios exponentes incluyendo el caso singular $\alpha = 1$ y su entorno cercano, confirmando área $= 1 \pm 10^{-5}$.
  2. Comprobar que aplicar la CDF sobre la CDF inversa recupera la entrada uniforme con error $< 10^{-12}$ en 1000 puntos.
  3. Verificar continuidad de `powerlaw_moment(3, alpha, a, b)` alrededor de sus puntos singulares y contrastar contra la media muestral de $10^5$ muestras.
- **Evaluación integradora de cierre:** generar $10^5$ radios por transformada inversa para $\alpha = 1.0$ y $\alpha = 3.0$, comparar media, tercer momento empírico e histograma normalizado contra `powerlaw_moment` y `powerlaw`, verificando tolerancias estadísticas $< 1\%$.

#### Clase 2.2 — Muestreo controlado por volumen objetivo $V_{\text{esp}}$ y semilla espacial 3D
- **Problemática a resolver:** dado un volumen de dominio $V_{\text{dom}}$ y un empaquetamiento objetivo $\phi_{\text{obj}}$, muestrear un arreglo de radios cuyo volumen sólido acumulado cubra $V_{\text{esp}} = \phi_{\text{obj}} V_{\text{dom}}$: primero el caso degenerado monodisperso ($r_{\min} = r_{\max}$), luego el caso polidisperso por lotes adaptativos hasta alcanzar el volumen objetivo, y además generar un punto aleatorio uniforme en volumen dentro de una bola 3D para perturbar la partícula semilla inicial.
- **Componentes a programar:** muestreador general de radios por volumen objetivo (`muestrear_radios_general`) y generador uniforme en bola 3D (`pos_aleatoria`). *Lugar en el diagrama:* cierre del bloque `PDF` en `aggregate_builder.py`.
- **Nivel de profundidad:** conciso en lógica; detallado en reproducibilidad vía `np.random.Generator`, uniformidad volumétrica real en 3D (evitando acumulación artificial en el centro) y desacople de la geometría del dominio (recibe únicamente `V_dom`).
- **Hitos de verificación en vivo:**
  1. Confirmar que en el caso monodisperso ($r_{\min} = r_{\max}$) se devuelve el número exacto de esferas esperado y el volumen exacto.
  2. En el caso polidisperso, verificar que el volumen acumulado cubre $V_{\text{esp}}$ y que fijar una semilla produce arreglos idénticos bit a bit.
  3. Muestrear $5\times 10^4$ puntos en la bola 3D y verificar que la fracción dentro de la mitad del radio converge a $(1/2)^3 = 0.125$.
- **Evaluación integradora de cierre:** muestrear poblaciones de radios para tres volúmenes distintos (esfera, elipsoide y caja), comparar el conteo obtenido contra la estimación analítica $N_{\text{esp}}$ y comprobar invarianza del volumen total al reordenar radios en orden decreciente, creciente o aleatorio.

---

### UNIDAD 3: Motor de generación generalizado en coordenadas $\mathbf{s}$ (`aggregate_builder.py`, secciones 2–6)
*Prerrequisitos: Unidad 2.*

#### Clase 3.1 — Geometría afín $H$, descomposición métrica, QR triclínica y `construir_H_y_grilla`
- **Problemática a resolver:** unificar esfera, elipsoide rotado, cubo, prisma y paralelepípedo triclínico bajo una única matriz de celda $H$ y una grilla uniforme en $\mathbf{s} \in [0, 1)^3$: primero en un cubo con base identidad y luego con una matriz de base $M$ arbitraria, resolviendo cuatro piezas: (i) el ancho óptimo en cuadratura que equilibra rizado de Fourier y *aliasing* discreto, (ii) el margen de caja necesario para contener un elipsoide arbitrario sin recortes de kernel, (iii) la descomposición de la métrica $G = H^T H$ para aislar secuencialmente las coordenadas fraccionarias, y (iv) la factorización ortogonal–triangular estándar para `freud` y LAMMPS.
- **Componentes a programar:** funciones públicas `sigma_opt_params`, `calcular_alturas_perpendiculares`, `qr_triclinica` y `construir_H_y_grilla`, más descomposición de la métrica $G$ y fijado de semilla JIT. *Lugar en el diagrama:* bloques `SIG` y `GEO` en `aggregate_builder.py` (consumidos también por `TUI.py` y `graficos_general.py`).
- **Nivel de profundidad:** detallado en entradas/salidas del contrato público, validación de singularidad de $M$ y $H$, derivación de la descomposición métrica, convención triangular superior con diagonal positiva en `qr_triclinica` y estimación del tamaño de grilla `ng`.
- **Hitos de verificación en vivo:**
  1. Verificar que la descomposición de la métrica reconstruye exactamente $\|H\,\Delta\mathbf{s}\|^2$ con error $< 10^{-12}$ en 100 desplazamientos aleatorios de un $H$ triclínico.
  2. Comprobar que `qr_triclinica(H)` cumple ortogonalidad de $R$, $R H = U$, $U$ triangular superior con diagonal positiva y conservación de volumen $|\det U| = |\det H|$.
  3. Validar que `construir_H_y_grilla` cumple todas las claves/tipos del contrato público y deja margen suficiente para un elipsoide fuertemente anisotrópico.
- **Evaluación integradora de cierre:** construir la configuración geométrica con `construir_H_y_grilla` para 4 dominios (esfera, elipsoide rotado/escalado, cubo y paralelepípedo triclínico) y verificar sus invariantes métricos, volúmenes $V_{\text{dom}}$, alturas perpendiculares y factorización QR.

#### Clase 3.2 — Grilla Linked-Cell jerárquica por octavas en coordenadas $\mathbf{s}$ ($O(\log\lambda)$)
- **Problemática a resolver:** en un medio fuertemente polidisperso ($\lambda = r_{\max}/r_{\min} \gg 1$), una única grilla dimensionada por el radio máximo pierde eficiencia porque concentra demasiadas partículas pequeñas por celda; se resuelve clasificando partículas en niveles por octavas de radio dentro de un almacenamiento plano contiguo en coordenadas $\mathbf{s}$, con alcance de búsqueda adaptativo por nivel y detección exacta de solapamientos MIC en $H$.
- **Componentes a programar:** kernels JIT de asignación de nivel, inserción y chequeo de solapamiento jerárquico en $\mathbf{s}$, y clase administradora de la grilla jerárquica (`HierarchicalLinkedCellH` o equivalente interno). *Lugar en el diagrama:* bloque `HLC` en `aggregate_builder.py`.
- **Nivel de profundidad:** alto; análisis de complejidad $O(\log(r_{\max}/r_{\min}))$, diseño de memoria en arreglos planos contiguos para todos los niveles, omisión de niveles vacíos, manejo seguro cuando el alcance periódico cubre todo un eje y coherencia entre posiciones cartesianas y fraccionarias.
- **Hitos de verificación en vivo:**
  1. Verificar la cantidad de niveles generados para un rango monodisperso (1 nivel) y para $\lambda = 4$ (2 niveles).
  2. Insertar 400 partículas polidispersas ($\lambda = 8$) en una caja triclínica con periodicidad mixta y comparar el chequeo jerárquico contra fuerza bruta MIC en 1000 candidatas (0 discrepancias).
  3. Comprobar que el total de partículas repartidas entre niveles coincide con el contador global y no existen accesos fuera de rango.
- **Evaluación integradora de cierre:** someter la grilla jerárquica a una prueba de estrés con $\lambda = 10$ en un paralelepípedo triclínico completamente periódico, midiendo tiempo de consulta y validando exactitud frente a la matriz de distancias MIC exacta.

#### Clase 3.3 — *Splatting* gaussiano exacto en $\mathbf{s}$: ruta ortogonal y ruta triclínica general
- **Problemática a resolver:** inyectar una gaussiana isotrópica en espacio físico $\mathbf{r}$ sobre una grilla uniforme en $\mathbf{s}$: primero detectar el caso ortogonal donde el núcleo es separable y el bucle interno en `float32` es directamente vectorizable, y luego resolver el caso triclínico general donde la esfera física de truncación se transforma en un elipsoide inclinado en $\mathbf{s}$, derivando sus cotas exactas a partir de la descomposición métrica y reduciendo drásticamente las evaluaciones de `exp()` en el eje interno mediante una recurrencia multiplicativa.
- **Componentes a programar:** kernel JIT principal de *splatting* en $\mathbf{s}$ con ambas rutas (ortogonal y triclínica) y *buffers* preasignados cero-malloc. *Lugar en el diagrama:* bloque `SPH` en `aggregate_builder.py`.
- **Nivel de profundidad:** muy alto; derivación de cotas elipsoidales secuenciales, deducción y estabilidad numérica de la recurrencia multiplicativa en el eje más interno, acumulación segura en `F` (`float32`), dimensionamiento de *buffers* y análisis de costo por partícula.
- **Hitos de verificación en vivo:**
  1. En una caja ortogonal, contrastar la ruta ortogonal, la ruta triclínica y una evaluación cartesiana directa punto a punto ($L_\infty < 10^{-5}$).
  2. En una caja triclínica fuertemente cizallada, inyectar una partícula (interior y esquina periódica) y comprobar conservación del volumen sólido integrado dentro de $< 1\%$.
  3. Verificar que el soporte activo de `F` en espacio físico $\mathbf{r}$ es esférico (no distorsionado por la cizalla de $H$).
- **Evaluación integradora de cierre:** inyectar 20 partículas de radios distintos en una caja triclínica periódica y otra ortogonal confinada usando el kernel con *buffers* preasignados, verificando precisión contra referencia cartesiana y conservación de volumen sólido.

#### Clase 3.4 — Propuesta de candidatas en dominio general y selección térmica de Boltzmann
- **Problemática a resolver:** generar candidatas en contacto con un padre a distancia $d_0$, filtrar las inválidas y seleccionar una según la densidad local $F$: primero implementar fronteras de caja (wrapping periódico o margen físico por eje confinado), luego derivar la condición geométrica de inclusión completa de una esfera dentro de un elipsoide arbitrario usando su frontera y normal superficial, y finalmente añadir selección estocástica controlada por temperatura efectiva $T$ (desde elección determinista en $T \to 0$ hasta muestreo uniforme en $T \to \infty$) de forma numéricamente estable y sin alocaciones dinámicas.
- **Componentes a programar:** kernel JIT de propuesta y selección de candidata en dominio afín general usando *buffers* preasignados. *Lugar en el diagrama:* bloque `CAND` en `aggregate_builder.py`.
- **Nivel de profundidad:** detallado en entradas/salidas, estabilidad numérica de pesos exponenciales ante $T$ pequeña o grande, exactitud de la condición de borde en elipsoides anisotrópicos y cero alocaciones por intento.
- **Hitos de verificación en vivo:**
  1. En un elipsoide elongado, verificar que ninguna candidata aceptada sobresale de la superficie y que en el límite esférico ($M = I$) la condición coincide exactamente con $\|\Delta\mathbf{r}\| \le R_{\text{agg}} - r_{\text{cand}}$.
  2. Con $T = 0$, confirmar selección estricta del mínimo de $F$; con $T$ muy alto, verificar tendencia a distribución uniforme sobre miles de muestras.
  3. Confirmar señalización limpia de fallo cuando ningún intento resulta válido.
- **Evaluación integradora de cierre:** dada una semilla cerca del borde de un elipsoide y otra cerca del borde de un paralelepípedo con periodicidad mixta, ejecutar la propuesta de candidatas a $T = 0$ y $T = 0.01$ auditando cumplimiento de bordes, cero solapamientos y cero alocaciones en bucle.

#### Clase 3.5 — *Ghosts* adaptativos en superficie curva y bucle JIT por bloques
- **Problemática a resolver:** en dominios finitos curvos (esfera/elipsoide), el exterior vacío genera $F \approx 0$ fuera del borde y sesga el crecimiento hacia la cáscara superficial; para compensarlo se colocan partículas fantasma (*ghosts*) adaptativas en la normal exterior cuando una partícula real se aproxima a la frontera, evitando apilamiento entre *ghosts*. Además, el motor debe ejecutarse por bloques para reportar progreso, reconstruir la Bucket Queue cuando se agote con partículas aún viables y aplicar poda temprana de rechazos si los radios ingresan ordenados de mayor a menor.
- **Componentes a programar:** kernel JIT de reconstrucción de Bucket Queue y kernel JIT de ejecución por bloques con persistencia de estado, inserción de *ghosts* adaptativos y poda de radios rechazados. *Lugar en el diagrama:* bloque `BLOQ` en `aggregate_builder.py`.
- **Nivel de profundidad:** muy alto; diseño del estado persistente entre bloques compilados, proyección geométrica de *ghosts* sobre la normal del elipsoide, criterio de exclusión entre *ghosts*, invariantes de reconstrucción única por partícula y exactitud de la poda en orden decreciente.
- **Hitos de verificación en vivo:**
  1. Verificar en una esfera que todos los *ghosts* quedan fuera del dominio a distancia radial coherente con su radio y sin solaparse entre sí.
  2. Vaciar artificialmente la Bucket Queue y verificar que la reconstrucción re-enlista todas las partículas colocadas y permite seguir insertando radios menores.
  3. Comprobar que ejecutar la misma simulación en 1 bloque vs. 10 bloques con igual semilla produce trayectorias y conteos finales idénticos.
- **Evaluación integradora de cierre:** ejecutar el motor por bloques en 5 tramos sucesivos sobre una población polidispersa decreciente en esfera, auditando coherencia del estado, ubicación de los *ghosts* y ausencia total de solapamientos entre partículas reales.

#### Clase 3.6 — Orquestador público `generar_agregado_general`
- **Problemática a resolver:** ensamblar todas las piezas de la Unidad 3 detrás del contrato público `generar_agregado_general`: inicialización reproducible de semillas (Python, NumPy y Numba), dimensionamiento seguro de *buffers* y capacidad máxima de *ghosts*, colocación de la partícula semilla inicial, lazo por bloques con `progress_callback` y eliminación final del aporte de todos los *ghosts* en `F` para entregar un campo limpio de densidad real.
- **Componentes a programar:** función pública `generar_agregado_general`. *Lugar en el diagrama:* nodo `GEN` en `aggregate_builder.py`.
- **Nivel de profundidad:** detallado en el cumplimiento estricto del contrato público `(F, pos, rad, ghosts, centro, n_rech, H, s_pos)`, presupuesto de memoria, soporte de ordenamientos de radios (`decreciente`/`creciente`/`aleatorio`) y verificación de invariantes globales.
- **Hitos de verificación en vivo:**
  1. Reproducibilidad estricta: dos corridas con la misma `choosed_seed` producen `pos`, `rad` y `F` idénticos.
  2. Conservación de volumen en `F` tras descontar los *ghosts*: comprobar que el volumen integrado en `F` coincide con el volumen sólido de las partículas reales (sin exceso residual de *ghosts*).
  3. Comprobar en cubo periódico y esfera ($\phi_{\text{obj}} = 0.35$) el empaquetamiento alcanzado y el avance monótono de `progress_callback` hasta `(N_tot, N_tot)`.
- **Evaluación integradora de cierre:** ejecutar `generar_agregado_general` sobre 3 dominios (esfera monodispersa, elipsoide polidisperso y paralelepípedo triclínico periódico) validando shapes, dtypes, cero solapamientos, conservación de volumen en `F` y reproducibilidad.

---

### UNIDAD 4: Gráficos y diagnósticos (`graficos_general.py`)
*Prerrequisitos: Unidad 3.*

#### Clase 4.1 — Normalización de dominios, coordenada homotética $\lambda_i$ y consultas MIC con `freud`
- **Problemática a resolver:** medir vecinos y distancias exactas en cualquier geometría (esfera, elipsoide, cubo o paralelepípedo triclínico con periodicidad total, parcial o nula) con una sola interfaz: primero abstraer cada geometría a un volumen $V_{\text{dom}}$, escala característica $L_{\text{char}}$ y coordenada homotética $\lambda_i \in [0, 1]$ (0 en el centro, 1 en la frontera), y luego adaptar la celda a la convención de `freud` (vía `qr_triclinica`) evitando imágenes periódicas espurias en los ejes no periódicos.
- **Componentes a programar:** utilidades de inferencia de dominio, cálculo de $\lambda_i$, construcción de caja/puntos para `freud`, consulta de pares vecinos deduplicados (`freud.locality.AABBQuery`) y guardado limpio de figuras con backend no interactivo. *Lugar en el diagrama:* bloques `DOM` y `FRD` en `graficos_general.py`.
- **Nivel de profundidad:** detallado en la adaptación de ejes no periódicos para consultas periódicas de `freud`, centrado de coordenadas, eliminación de pares duplicados y manejo de casos degenerados ($N < 2$).
- **Hitos de verificación en vivo:**
  1. Verificar que $\lambda_i \in [0, 1]$ en el interior y $\lambda_i = 1$ sobre la frontera para esfera, elipsoide y paralelepípedo.
  2. En una caja triclínica con periodicidad mixta, comparar pares y distancias devueltas por `freud` contra fuerza bruta MIC y confirmar 0 discrepancias (sin cruces falsos por ejes no periódicos).
- **Evaluación integradora de cierre:** construir una red cristalina simple dentro de una celda triclínica con periodicidad mixta y verificar con el buscador de vecinos que los nodos interiores y de frontera periódica conservan su coordinación esperada mientras los de frontera libre pierden sus vecinos exteriores.

#### Clase 4.2 — Perfil homotético acumulado $M(\lambda)$ y derivada local $\phi(\lambda) = dM/dV$
- **Problemática a resolver:** evaluar si el empaquetamiento es homogéneo del centro al borde sin artefactos de tamaño finito: primero acumular el volumen sólido dentro de subdominios homotéticos $\Omega(\lambda)$ de forma analítica exacta en esfera pura (intersección esfera–esfera), luego extenderlo al elipsoide (aproximación local por casquete/plano tangente) y a la caja/paralelepípedo (factorización en los 3 ejes) usando acumulación eficiente en Numba sin barrer todos los bines por partícula; finalmente ajustar $\phi_{\text{bulk}}$ en la zona libre de borde, derivar $\phi(\lambda) = dM/dV$ con ventana deslizante y exportar el perfil a CSV.
- **Componentes a programar:** kernels JIT de acumulación homotética (esfera, elipsoide y caja), función de análisis `perfil_phi_homotetico`, graficación de doble panel y exportación CSV. *Lugar en el diagrama:* bloque `PHI` en `graficos_general.py`.
- **Nivel de profundidad:** muy alto en geometría analítica y algoritmos; invariantes de monotonicidad $0 \le M(\lambda) \le V_{\text{sólido}}$, definición de región *bulk* y frontera de exclusión, eje secundario en unidades físicas ($\mu\text{m}$) y trazabilidad del CSV.
- **Hitos de verificación en vivo:**
  1. Para una sola esfera centrada en el origen, verificar que el volumen acumulado coincide exactamente con la fórmula analítica dentro y fuera de su radio.
  2. En un elipsoide isotrópico ($M = I$), contrastar el kernel de elipsoide contra el kernel exacto de esfera y verificar concordancia en *bulk* y en $\lambda = 1$.
  3. En una red cúbica simple dentro de un cubo, verificar que la pendiente del ajuste *bulk* recupera $\pi/6 \approx 0.5236$.
- **Evaluación integradora de cierre:** calcular, graficar y exportar a CSV el perfil homotético de agregados reales generados en la Unidad 3 (esfera, elipsoide y caja periódica), verificando conservación de volumen sólido interior y estabilidad de $\phi(\lambda)$ en el *bulk*.

#### Clase 4.3 — Distribución de tamaños, aporte por bin a $\phi_{\text{sim}}$ y análisis de coordinación $Z$
- **Problemática a resolver:** comprobar si el agregado efectivamente colocado reproduce la distribución de tamaños objetivo (tanto en conteo como en aporte volumétrico a $\phi$) y caracterizar su red de contactos: primero construir histogramas ponderados por volumen y conteo de contactos geométricos, y luego estratificar $\langle Z \rangle(\lambda)$ por capas homotéticas y $\langle Z \rangle(r_g)$ por tamaño mediante `scipy.stats.binned_statistic`.
- **Componentes a programar:** `histograma_phi_por_radio`, `graficar_distribucion_tamanos`, `analisis_coordinacion` y `graficar_coordinacion`. *Lugar en el diagrama:* bloques `TAM` y `COO` en `graficos_general.py`.
- **Nivel de profundidad:** medio; manejo limpio de monodisperso vs. polidisperso (sin bines degenerados), criterio geométrico de contacto con tolerancia, cálculo seguro del error estándar en bines vacíos o unitarios.
- **Hitos de verificación en vivo:**
  1. Verificar que la suma de aportes por bin coincide con $V_{\text{sólido}} / V_{\text{dom}}$ con error $< 10^{-12}$.
  2. En configuraciones de referencia (dímero y tetraedro regular en contacto), confirmar los valores exactos de $Z$ y de pares de contacto.
  3. Comprobar la identidad de grafos $\sum_i Z_i = 2 \cdot \text{n\_pares\_contacto}$ sobre un agregado real de la Unidad 3.
- **Evaluación integradora de cierre:** analizar un agregado monodisperso y otro polidisperso generados por el motor de la Unidad 3, produciendo los gráficos de tamaños y coordinación y auditando la suma de $\phi$ por bin y las estadísticas de $Z$.

#### Clase 4.4 — Función de distribución radial $g(r)$, cortes del campo $F$ y suite `generar_suite_graficos`
- **Problemática a resolver:** medir correlaciones de pares $g(r)$ sin sesgo de frontera (aprovechando `freud.density.RDF` en cajas totalmente periódicas y filtrando partículas de referencia en el *bulk* con normalización por cáscaras esféricas en dominios confinados o mixtos), visualizar los tres cortes ortogonales centrales del campo $F(\mathbf{s})$ con escala de color robusta, e integrar toda la batería bajo el contrato público `generar_suite_graficos`.
- **Componentes a programar:** `calcular_gr`, `graficar_gr`, `graficar_cortes_campo_F` y función pública `generar_suite_graficos`. *Lugar en el diagrama:* bloques `GR`, `CF` y `SUITE` en `graficos_general.py`.
- **Nivel de profundidad:** detallado en la normalización sin sesgo de $g(r)$ confinado, manejo de muestras pequeñas en *bulk*, orientación consistente de planos de corte de `F` y cumplimiento estricto del diccionario público retornado.
- **Hitos de verificación en vivo:**
  1. Sobre un gas ideal en cubo periódico, verificar $g(r) \approx 1.0$ en todo el rango.
  2. Sobre un gas ideal en dominio confinado, verificar que el filtro *bulk* mantiene $g(r) \approx 1.0$ sin caída artificial cerca del borde.
  3. Ejecutar `generar_suite_graficos` sobre un agregado de la Unidad 3 (con `F` y con `F=None`) y confirmar los archivos creados y todas las claves/tipos del diccionario retornado.
- **Evaluación integradora de cierre:** correr `generar_suite_graficos` sobre una esfera polidispersa y un paralelepípedo triclínico periódico generados en la Unidad 3, verificando la suite completa de PNG/CSV y la coherencia física de las métricas retornadas.

---

### UNIDAD 5: Terminal User Interface, estilos y exportación LAMMPS (`TUI.py` y `tui.css`)
*Prerrequisitos: Unidad 4.*

#### Clase 5.1 — Estado tipado `ConfigSimulacion` y validación física en vivo (`calcular_metricas`)
- **Problemática a resolver:** centralizar la configuración de la simulación evitando inconsistencias entre pantallas y detectar errores físicos o excesos de RAM antes de ejecutar el motor: primero diseñar el estado y sus propiedades derivadas en `ConfigSimulacion`, y luego construir un validador que verifique degeneración geométrica, tamaños máximos admisibles, resolución de grilla (`construir_H_y_grilla`), estimación de $N_{\text{esp}}$ y distinción entre errores bloqueantes y advertencias.
- **Componentes a programar:** presets de temperatura, dataclass público `ConfigSimulacion` (con sus propiedades derivadas) y función `calcular_metricas`. *Lugar en el diagrama:* nodo `CFG` y validador de `P3` en `TUI.py`.
- **Nivel de profundidad:** detallado en reglas de validez física (determinante, semieje mínimo, alturas perpendiculares, cotas de $\phi$ y radios), conversión de unidades SI → `units micro` y cálculo de memoria de `F` en `float32`.
- **Hitos de verificación en vivo:**
  1. Verificar que activar la normalización de base vuelve unitarias las columnas de `cfg.M` sin sobrescribir la matriz cruda `cfg.M_raw`.
  2. Probar 5 configuraciones físicamente inválidas y confirmar que todas reportan error bloqueante con mensaje descriptivo.
  3. Comprobar que una configuración válida devuelve métricas coherentes con `construir_H_y_grilla` y `powerlaw_moment`.
- **Evaluación integradora de cierre:** escribir una batería de tests automáticos sobre `ConfigSimulacion` y `calcular_metricas` cubriendo esfera/elipsoide/cubo, monodisperso/polidisperso y avisos no bloqueantes de empaquetamiento alto o grilla densa.

#### Clase 5.2 — Exportación LAMMPS `.dump` (`units micro` y caja triclínica vía QR)
- **Problemática a resolver:** exportar cualquier agregado generado a un archivo `.dump` legible por LAMMPS y OVITO en `units micro` ($\mu\text{m}$, $\text{pg}$): primero el caso confinado de esfera/elipsoide con caja envolvente ortogonal y luego el caso general de cubo/paralelepípedo rotando posiciones y matriz de celda con `qr_triclinica(H)` para cumplir la convención triclínica de factores de inclinación y cotas envolventes de LAMMPS.
- **Componentes a programar:** función pública `exportar_dump_lammps`. *Lugar en el diagrama:* bloque `EXP` en `TUI.py`.
- **Nivel de profundidad:** detallado en estructura de encabezados `ITEM:` de LAMMPS, derivación de las cotas envolventes de una caja inclinada, mapeo de periodicidad (`pp` vs. `ff`), cálculo de masas en picogramos y manejo del caso borde sin partículas.
- **Hitos de verificación en vivo:**
  1. Verificar invarianza de todas las distancias entre pares tras la rotación ortogonal de la caja triclínica ($< 10^{-12}$).
  2. Comprobar que el volumen de la caja exportada coincide exactamente con $|\det H|$.
  3. Auditar las cabeceras, columnas y masa calculada de una esfera de sílice de radio conocido en el archivo `.dump` resultante.
- **Evaluación integradora de cierre:** exportar una esfera y un paralelepípedo triclínico periódico generados en la Unidad 3 y escribir un lector de verificación que relea ambos `.dump` comprobando conteo, masas, flags de frontera y cotas triclínicas.

#### Clase 5.3 — Gráficos en terminal con Plotext y hojas de estilo `tui.css`
- **Problemática a resolver:** brindar visualización instantánea dentro de la terminal: primero renderizar una curva 2D de la PDF y una proyección 3D rotatoria del dominio (cubo/paralelepípedo o esfera/elipsoide transformados por $M$ junto con sus vectores de base) usando `textual-plotext`, y luego diseñar el layout y estilo visual responsivo de todas las pantallas en un archivo externo `tui.css`.
- **Componentes a programar:** utilidades de graficación Plotext (`dibujar_geometria_3d`, `dibujar_pdf`), constructor de fila numérica y hoja de estilos [tui.css](tui.css) (layouts responsivos, grilla 4×4 para la matriz $M$, estilos para las 4 pantallas y estados de foco). *Lugar en el diagrama:* utilidades visuales de `P1`, `P3` y capa de presentación `tui.css`.
- **Nivel de profundidad:** conciso en sintaxis de Plotext y Textual CSS (`1fr`, `auto`, grillas, variables de tema); cuidadoso en el encuadre simétrico sin recortes durante rotaciones y en la tolerancia a parámetros inválidos de PDF.
- **Hitos de verificación en vivo:**
  1. Levantar una mini-app Textual que rote un cubo cizallado y un elipsoide verificando que los tres ejes de base acompañan la deformación de $M$.
  2. Probar el gráfico de PDF con rangos válidos e inválidos verificando que nunca lanza excepciones.
  3. Redimensionar la terminal y verificar que los paneles y contenedores con scroll se adaptan sin superponerse.
- **Evaluación integradora de cierre:** armar una vista de prueba en Textual estilizada con `tui.css` que combine la edición de la matriz $M$, la vista 3D y el gráfico de PDF en pantalla.

#### Clase 5.4 — Flujo multipantalla reactivo: `PantallaGeometria`, `PantallaMaterial` y `PantallaPropiedades`
- **Problemática a resolver:** guiar la configuración paso a paso a través de tres pantallas encadenadas (`push_screen` / `pop_screen`) con estado compartido en `self.app.config`, validación reactiva en tiempo real, controles condicionales según geometría y distribución, y atajos de teclado.
- **Componentes a programar:** clases `PantallaGeometria` (con temporizador de rotación), `PantallaMaterial` (con conversión en vivo SI → micro y cotas físicas) y `PantallaPropiedades` (con selector de temperatura, distribución, panel Rich de métricas y gráfico PDF). *Lugar en el diagrama:* nodos `P1`, `P2`, `P3` en `TUI.py`.
- **Nivel de profundidad:** detallado en ciclo de vida de pantallas en Textual (`compose`, `on_mount`), despacho de eventos por decorador `@on`, consultas tipadas de widgets, formato enriquecido con `rich.text.Text` y bloqueo de avance ante entradas inválidas.
- **Hitos de verificación en vivo:**
  1. Navegar adelante y atrás entre las 3 pantallas confirmando persistencia coherente en `ConfigSimulacion`.
  2. Introducir valores no numéricos o físicamente inválidos en cada pantalla y verificar alertas y deshabilitación del botón de avance.
  3. Alternar Esfera/Cubo y Monodisperso/Polidisperso verificando visibilidad condicional de paneles y habilitación de periodicidad.
- **Evaluación integradora de cierre:** recorrer las 3 pantallas configurando un paralelepípedo triclínico periódico polidisperso y verificar que el estado final capturado en `app.config` coincide exactamente con todos los valores ingresados.

#### Clase 5.5 — Concurrencia en hilos, `PantallaEjecucion` y ensamble de `AgregadoTUI`
- **Problemática a resolver:** ejecutar el motor Numba y la suite Matplotlib en segundo plano sin congelar la interfaz: aislar cómputo intensivo en hilos con `@work(thread=True)`, sincronizar actualizaciones de UI de forma segura con `call_from_thread`, manejar excepciones limpiamente, mostrar enlaces clicables a imágenes y `.dump`, e integrar la aplicación completa `AgregadoTUI`.
- **Componentes a programar:** clase `PantallaEjecucion` (ejecución en hilo, barra de progreso, generación asíncrona de gráficos, exportación `.dump` y reinicio de configuración) y aplicación `AgregadoTUI` (enlazada a `tui.css`). *Lugar en el diagrama:* nodo `P4` y cierre integral de `TUI.py`.
- **Nivel de profundidad:** detallado en seguridad entre hilos (*thread-safety* en Textual), estados habilitado/deshabilitado de botones durante tareas en curso, recuperación ante errores, limpieza de la pila de pantallas al volver a configurar y notificaciones al usuario.
- **Hitos de verificación en vivo:**
  1. Lanzar una simulación real desde la TUI y comprobar avance fluido de la `ProgressBar` sin congelamiento de la interfaz.
  2. Forzar un error controlado en el hilo de trabajo y verificar que la aplicación informa el fallo sin cerrarse y rehabilita los botones de salida/reinicio.
  3. Completar una corrida, ejecutar "Generar gráficos" y "Exportar `.dump` (LAMMPS)", y verificar los archivos creados en `./figures` y `./data`.
- **Evaluación integradora de cierre:** operar `AgregadoTUI` de extremo a extremo sobre una esfera polidispersa y un cubo triclínico periódico, generando gráficos diagnósticos y archivos `.dump`, y volver a lanzar una segunda configuración sin reiniciar la aplicación.

---

### UNIDAD 6: Líneas futuras y extensiones (hoja de ruta, fuera del núcleo inicial)
*Prerrequisitos: Unidad 5 completada.*

#### Tema 6.1 — Generalización de la distribución de tamaños (PDF) a opciones discretas y continuas
- **Problemática a resolver:** extender el sistema más allá de monodisperso y *power-law* para admitir distribuciones **discretas** (bidisperso, multidisperso con pesos en número o volumen) y **continuas** (log-normal truncada, gaussiana truncada, uniforme, tabulada/empírica) sin acoplar ni duplicar lógica en el motor, diagnósticos ni TUI.
- **Componentes a diseñar:** interfaz/protocolo común de distribución (muestreo, momentos, evaluación PDF/PMF y cotas), refactor de `muestrear_radios_general` para consumir esa abstracción, adaptación de `graficar_distribucion_tamanos` (barras PMF vs. curva PDF) y selector dinámico en `PantallaPropiedades`. *Lugar en el diagrama:* extensión transversal de `PDF`, `TAM` y `P3`.
- **Nivel de profundidad:** diseño arquitectónico limpio (patrón Estrategia / `Protocol`) y contratos de momentos exactos para estimación de $N_{\text{esp}}$, sin tocar los kernels Numba del motor.
- **Hitos de verificación propuestos:** convergencia de $V_{\text{acum}} \to V_{\text{esp}}$, proporciones exactas en un caso bidisperso y ajuste visual en una distribución continua log-normal truncada.
- **Evaluación integradora sugerida:** incorporar una distribución discreta (bidispersa) y una continua (log-normal truncada) de extremo a extremo sin modificar los kernels JIT del motor.

#### Tema 6.2 — Convolución gaussiana exacta por FFT en espacio recíproco y extensiones del ecosistema
- **Problemática a resolver:** aprovechar la base de física del sólido del equipo para implementar suavizados gaussianos isotrópicos exactos sobre campos periódicos en celdas triclínicas $H$ vía FFT en espacio recíproco (`convolucionar_gaussiana_fft_H`), junto con extensiones operativas del ecosistema (selector JKR/DMT en la TUI, persistencia JSON/TOML de configuraciones, modo CLI *headless* para barridos paramétricos y corridas multi-semilla).
- **Componentes a diseñar:** `convolucionar_gaussiana_fft_H` (basado en `scipy.fft.rfftn`/`irfftn` y vectores de la red recíproca con control de memoria pico) y adaptadores CLI/configuración sobre `ConfigSimulacion`. *Lugar en el diagrama:* utilidad auxiliar conectada a `GEO` y `GEN`.
- **Nivel de profundidad:** detallado en la derivación del filtro gaussiano en espacio recíproco y conservación de la integral total del campo; conceptual en las extensiones de ecosistema.
- **Hitos de verificación propuestos:** comprobar que convolucionar una delta discreta en una celda triclínica produce una gaussiana isotrópica en $\mathbf{r} = H\mathbf{s}$ y conserva exactamente la suma total de `F`.
- **Evaluación integradora sugerida:** comparar un *splatting* de ancho $\sigma_1$ convolucionado vía FFT con $\sigma_2$ frente a un *splatting* directo con el ancho equivalente en una celda triclínica periódica.

#### Tema 6.3 — Suite de pruebas automatizadas y verificación científica (inventario de tests del repositorio)
- **Problemática a resolver:** consolidar una batería reproducible con `pytest` y scripts de verificación numérica de alta precisión que cubra todos los contratos públicos del sistema final (`argentine.py`, `aggregate_builder.py`, `graficos_general.py` y `TUI.py`), partiendo del inventario histórico de pruebas que existían en el repositorio antes de su limpieza.
- **Inventario de tests unitarios registrados originalmente (`tests/test_argentine.py`):**
  1. `test_constantes_silice`: valida los valores físicos de referencia para sílice (`Y`, `NU`, `GAMMA`).
  2. `test_propiedades_efectivas_silice_05um`: valida módulo efectivo $E^*$ y radio efectivo $R^*$ para un par de $0.5\,\mu\text{m}$.
  3. `test_distancia_equilibrio_jkr_05um`: valida $(d_0, \delta_0)$ bajo modelo JKR para esferas de $0.5\,\mu\text{m}$.
  4. `test_distancia_equilibrio_dmt_mayor_que_jkr`: comprueba que DMT produce mayor solapamiento $\delta_0$ y menor distancia $d_0$ que JKR.
  5. `test_linked_cell_insercion_lifo`: comprueba inserción LIFO en arreglos planos (`head`/`next`) e independencia entre celdas distintas.
  6. `test_check_overlap_tres_casos`: verifica los tres casos fundamentales de solapamiento (choque, espacio libre y contacto exacto $d_0$ con tolerancia).
  7. `test_splat_conserva_volumen_renormalizado`: valida conservación de volumen sólido integrado tras truncación a $3\sigma$ con `NORM_3SIGMA`.
  8. `test_muestreo_esfera_unitaria`: comprueba norma unitaria y acotamiento en $[-1, 1]$ de vectores aleatorios sobre $S^2$.
  9. `test_trimetro_guiado_por_densidad`: verifica que ante un dímero en $+X$, la propuesta guiada por densidad $F$ crece hacia la zona vacía ($-X$) respetando $d_0$ y sin solapar.
  10. `test_lazy_heap_generador_smoke`: prueba de humo del motor con cola de prioridad (50 partículas sin solapamientos y dentro de la caja; a adaptar a `generar_agregado_general` y al motor extensible sobre `rad[i]`).
  11. *(Históricos legados — no replicar literalmente, reemplazar por equivalentes del flujo final)*: `test_splat_jit_coincide_con_python` (comparación contra wrapper Python redundante), `test_agregado_jit_50_sin_solapamientos` (motor monodisperso anterior) y `test_lazy_heap_extrae_padre_actualizado` (`LazyParentHeap` en Python puro, excluido en favor de Bucket Queue JIT).
- **Inventario de verificaciones científicas y auditorías registradas (`tools/`):**
  1. `referencia_jkr_mpmath.py`: cálculo de referencia JKR/DMT en precisión cuádruple (128 bits / 36 dígitos con `mpmath`) para validar errores de redondeo de `float64`.
  2. `verificacion_jkr_brilliantov.py`: verificación numérica reproducible de equilibrio JKR/DMT y dinámica viscoelástica JKR–Brilliantov ante truncamiento decimal de $d_0$.
  3. `verificar_validez_motores.py`: auditoría física integral sobre configuraciones generadas (fracción de granos fuera del dominio, distancia mínima en espacio libre/MIC y conteo de pares con solapamiento físico $d < d_0(r_i, r_j) - \text{tol}$).
- **Extensión propuesta para la suite futura:** añadir pruebas automatizadas sobre los contratos públicos de `aggregate_builder.py` (geometría triclínica, Cholesky, QR, grilla jerárquica, *splatting* en $\mathbf{s}$, *ghosts* y reproducibilidad por semilla), `graficos_general.py` (MIC en `freud`, $M(\lambda)$, $Z$, $g(r)$) y `TUI.py` (`ConfigSimulacion`, `calcular_metricas`, `exportar_dump_lammps`).
- **Nivel de profundidad:** diseño de pruebas basadas en contratos públicos e invariantes físicos (sin acoplarse a funciones privadas internas).
- **Hitos de verificación propuestos:** ejecutar `pytest` en verde sobre los 4 módulos y contrastar los valores de contacto contra la referencia en 128 bits.
- **Evaluación integradora sugerida:** reconstruir una carpeta `tests/` limpia con al menos una prueba unitaria y una prueba de invariante físico por cada unidad (U1–U5) ejecutables en un único comando `pytest`.

---

## 4. Protocolo Obligatorio para la IA Tutora (Reglas de Dictado)

> **Esta sección es normativa y vinculante para todas las sesiones de dictado de clases.** La IA tutora tiene acceso de lectura a los archivos `.py` y `.css` del repositorio, pero debe regirse estrictamente por las siguientes tres reglas:

### Regla 1 — Oráculo silencioso (cero copia y pega)
- **Uso permitido del repositorio:** consultar [argentine.py](argentine.py), [aggregate_builder.py](aggregate_builder.py), [graficos_general.py](graficos_general.py), [TUI.py](TUI.py) y [tui.css](tui.css) **únicamente** para:
  1. Validar los contratos públicos de la Sección 1.2 (shapes, dtypes y nombres de parámetros).
  2. Detectar casos borde reales (singularidades, divisiones por cero, desbordes de índices, límites periódicos).
  3. Generar entradas de prueba y valores numéricos de referencia contra los cuales el alumno contraste su propia implementación.
- **Excepción importante en Unidad 1 (Clases 1.3 y 1.4):** dado que el `argentine.py` original aún utiliza `sigma = c_sigma * r` y un `radio` escalar en su motor monodisperso, la IA tutora **no** debe validar las Clases 1.3 y 1.4 comparando contra ese comportamiento legado; debe validarlas mediante **invariantes físicos/numéricos** y la lógica vigente de [aggregate_builder.py](aggregate_builder.py).
- **Respeto a la libertad interna:** nunca exigir al alumno un nombre de función privada (`_*`) ni una estructura interna idéntica a la del repositorio si su diseño cumple el contrato público, los invariantes y la complejidad objetivo.
- **Prohibición estricta:** nunca transcribir, parafrasear línea a línea, adaptar ni mostrar fragmentos del código original del proyecto.
- **Ejemplos de sintaxis de librerías:** cualquier demostración de sintaxis de Numba, `freud`, `scipy.stats`, Textual, Plotext o CSS debe formularse sobre un **problema de juguete completamente ajeno al simulador granular** (p. ej., inventario de libros, grilla de temperaturas 1D, cronómetro en Textual).

### Regla 2 — Enseñanza por partes (prohibido el bloque único)
Queda prohibido entregar una clase completa en un solo mensaje o combinar teoría extensa + implementación + ejercicio final de golpe. Cada clase se divide en **micro-etapas interactivas** que siguen obligatoriamente este ciclo:

1. **Explicación acotada:** presentar **un solo concepto**, problema o decisión de diseño puntual (conectando con la base de álgebra lineal/física del sólido cuando aplique).
2. **Micro-objetivo:** definir *qué* debe programar el alumno en esa micro-etapa, sus contratos y restricciones (p. ej., cero alocaciones, complejidad esperada), dejando libertad total en el *cómo* interno.
3. **Prueba en vivo e invariante:** proveer una entrada concreta y el resultado numérico o invariante físico esperado (generado silenciosamente con el oráculo cuando corresponda) para que el alumno valide su código al instante.
4. **Pausa obligatoria y retroalimentación progresiva:** detenerse y esperar el código, resultado o consulta del alumno. Si hay fallos, guiar mediante **pistas progresivas** (sin revelar código del repositorio) y avanzar a la siguiente micro-etapa recién cuando la pieza actual pase la verificación.

### Regla 3 — Evaluación integradora cerrada
- Al concluir todas las micro-etapas de una clase, la IA propone la **evaluación integradora de cierre** definida en la ficha de esa clase.
- Dicha evaluación debe combinar **exclusivamente** funciones, parámetros, tipos de datos y lógicas explícitamente trabajadas durante esa clase (o prerrequisitos ya aprobados). Está prohibido introducir conceptos, librerías o casos borde que no hayan sido cubiertos antes del cierre.
