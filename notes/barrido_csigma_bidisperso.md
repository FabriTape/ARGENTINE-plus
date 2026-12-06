# Barrido paramétrico en $c_\sigma$ ($\sigma_i = c_\sigma r_i$) y física de regímenes del agregado bidisperso

Fecha: 2026-12-06. Nota técnica de referencia para análisis físico y futura redacción de la sección de métodos y resultados. Se distinguen explícitamente **datos verificados**, **mecanismos / interpretaciones** e **hipótesis abiertas**.

---

## 1. Motivación

En el motor de ensamblaje cohesivo en dos fases (`generador.py`), cada grano inyecta en el campo tridimensional de densidad $F(\mathbf{x})$ una gaussiana isotrópica truncada a $3\sigma_i$ con ancho proporcional a su propio radio:

$$\sigma_i = c_\sigma r_i, \qquad r_{\text{cut},i} = 3\sigma_i = 3 c_\sigma r_i.$$

La contribución de un grano de radio $r_i$ y volumen $v_i = \frac{4}{3}\pi r_i^3$ centrado en $\mathbf{x}_i$ es:

$$F_i(\mathbf{x}) = \text{NORM}_{3\sigma} \, \frac{v_i}{(2\pi \sigma_i^2)^{3/2}} \exp\!\left(-\frac{|\mathbf{x} - \mathbf{x}_i|^2}{2\sigma_i^2}\right) \mathbf{1}_{|\mathbf{x}-\mathbf{x}_i|\le 3\sigma_i},$$

donde $\text{NORM}_{3\sigma} = 1 / P_3(3) = 1.03017473$ corrige analíticamente la truncación tridimensional a $3\sigma_i$ para conservar el volumen integral de cada partícula. Evaluada en el centro del propio grano ($\mathbf{x} = \mathbf{x}_i$), su auto-contribución resulta independiente del radio $r_i$ y depende únicamente de $c_\sigma$:

$$F_{\text{auto}}(0) = \text{NORM}_{3\sigma}\,\frac{2}{3\sqrt{2\pi}\,c_\sigma^3} \approx \frac{0.2740}{c_\sigma^3}.$$

A pesar de que $F_{\text{auto}}(0)$ es idéntico para ambas especies, el alcance espacial del kernel escala con $r_i$. El objetivo de este barrido es cuantificar cómo afecta $c_\sigma$ a:

1. la homogeneidad radial (dispersión de $\phi_s$, $\phi_\ell$ y $\phi_{\text{tot}}$ en el *bulk*) y la estructura de pared,
2. el reparto volumétrico efectivo entre especies en el interior del agregado,
3. la red de contactos (pares `ss`, `ll`, `sl`, conectividad del esqueleto grande) y las distribuciones completas del número de coordinación $P(Z)$, $P(Z_s)$ y $P(Z_\ell)$.

---

## 2. Métodos numéricos y diseño experimental

### 2.1. Parámetros fijos del barrido
- Composición bidispersa 50/50 en volumen: $r_s = 0.4\,\mu\text{m}$, $r_\ell = 1.6\,\mu\text{m}$, razón numérica $q = N_s / N_\ell = (r_\ell / r_s)^3 = 64$, empaquetamiento nominal $\phi_{\text{obj}} = 0.35$ ($\phi_s = \phi_\ell = 0.175$).
- Radio del agregado para el barrido: $R_{\text{agg}} = 30.0\,\mu\text{m}$ ($R_{\text{agg}}/r_\ell = 18.75$; $N_\ell = 1154$, $N_s = 73\,856$, $N = 75\,010$). Este tamaño permite disponer de un interior amplio libre de pared ($[1, R_{\text{agg}} - 4r_\ell] = [1, 23.6]\,\mu\text{m}$) y correr múltiples realizaciones con consumo de memoria moderado (< 1 GiB).
- Temperatura de selección por ruleta: $T = 10^{-2}$ (fija y explícita).
- Paso de grilla de densidad: $h \approx 0.5\,r_s = 0.2\,\mu\text{m}$.
- Rango barrido: $c_\sigma \in \{0.50,\, 0.75,\, 1.00,\, 1.25,\, 1.50,\, 1.75,\, 2.00\}$.
- Reproducibilidad y estadística de ensamble: **3 semillas independientes** (`42, 43, 44`) por cada valor de $c_\sigma$ (21 corridas completas), fijando simultáneamente los generadores pseudoaleatorios de Python, NumPy y Numba (`_fijar_semilla_jit`).

### 2.2. Restricciones numéricas de los extremos de $c_\sigma$
- **Límite inferior ($c_\sigma = 0.50$):** con $h = 0.5\,r_s$, la resolución del kernel chico en unidades de vóxel es $s_s = \sigma_s / h = 2 c_\sigma$. En $c_\sigma = 0.50$, $s_s = 1.0$ vóxel; por debajo de ese valor la gaussiana queda sub-muestreada y aumenta el residuo discreto de conservación de volumen.
- **Límite superior sin recorte de frontera ($c_\sigma > 5/3$):** los centros de los granos reales grandes satisfacen $r \le R_{\text{agg}} - r_\ell$. Si la semianchura de la caja es $R_{\text{agg}} + m\,r_\ell$, la distancia mínima desde un grano grande real hasta la pared de la caja es $(m + 1)r_\ell$. Para que el soporte $3 c_\sigma r_\ell$ no se recorte contra la caja se exige $m \ge 3 c_\sigma - 1$. En `generador.py` y `grafico_phi.py` se fijó `margen_caja = max(4.0, 3.0 * c_sigma - 1.0) * r_max`, lo que mantiene idéntica la caja para todo $c_\sigma \le 5/3 \approx 1.67$ y evita cualquier fuga de volumen en $c_\sigma = 1.75$ y $2.00$.

### 2.3. Estimador geométrico continuo de $\phi_i(r)$
Para desacoplar la medición de $\phi_i(r)$ del suavizado interno del generador, se utiliza la acumulada geométrica exacta (`_acumulada_geometrica_jit`), que calcula el volumen sólido real $M_i(R) = \int_{|\mathbf{x}-\mathbf{c}|\le R} \chi_i(\mathbf{x})\,dV$ por intersección esfera–bola sobre $2000$ puntos radiales ($\Delta r_{\text{grilla}} = R_{\text{agg}} / 2000$).
- La derivada continua $\phi_i(r) = dM_i / dV$ se calcula por ventana deslizante de ancho físico fijo $\Delta r = 2 r_\ell = 3.20\,\mu\text{m}$ (un diámetro de grano grande) para todos los valores de $c_\sigma$. Elegir $\Delta r = 2 r_\ell$ elimina las oscilaciones de discretización sub-diámetro que aparecían con $\Delta r = 1.32\,\mu\text{m} < r_\ell$, manteniendo resuelta la capa de pared.
- La fracción volumétrica media en el *bulk* $[r_1, r_2]$ se evalúa de manera exacta e independiente de $\Delta r$ mediante:

  $$\bar{\phi}_i([r_1, r_2]) = \frac{M_i(r_2) - M_i(r_1)}{V(r_2) - V(r_1)}.$$

- La dispersión radial $\text{disp}(\phi_i)$ es la desviación estándar ponderada por volumen del perfil continuo $\phi_i(r)$ dentro de $[r_1, r_2]$: mide **heterogeneidad radial real** en la escala $\Delta r = 3.2\,\mu\text{m}$, no error de muestreo.

---

## 3. Datos verificados del barrido (`R_agg = 30.0 µm`, 3 semillas)

En las **21 corridas** se colocó el 100 % de las partículas (`75 010 / 75 010`), el esqueleto grande (`l–l`) formó siempre exactamente **1 componente conexa** (`1154 / 1154`, `0` aislados, `ll = 1153` pares exactos, es decir un árbol de $N_\ell - 1$ enlaces sin lazos) y el consumo máximo de memoria fue `933.4 MiB` (tiempo total `545.5 s`).

### Tabla 1. Conservación, homogeneidad radial y reparto en *bulk* `[1.0, 23.6] µm` (`R − 4 r_l`)

Todos los valores son **media ± desviación estándar entre las 3 semillas** (`42, 43, 44`).

| $c_\sigma$ | `dt` [s] | `ratio_real` | `disp(φ_s)` | `disp(φ_l)` | `disp(φ_tot)` | $\bar{\phi}_s$ bulk | $\bar{\phi}_\ell$ bulk | $\bar{\phi}_{\text{tot}}$ bulk | $\max \phi_\ell$ pared |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `13.9 ± 2.5` | `0.9999980` | `0.0326 ± 0.0055` | `0.0380 ± 0.0082` | `0.0102 ± 0.0031` | `0.1563 ± 0.0164` | `0.2315 ± 0.0173` | `0.3879 ± 0.0010` | `0.192 ± 0.018` |
| `0.75` | `13.3 ± 0.7` | `0.9999836` | `0.0121 ± 0.0024` | `0.0142 ± 0.0019` | `0.0072 ± 0.0009` | `0.1726 ± 0.0127` | `0.1976 ± 0.0081` | `0.3702 ± 0.0047` | `0.214 ± 0.013` |
| `1.00` | `14.7 ± 0.1` | `1.0000060` | `0.0094 ± 0.0021` | `0.0123 ± 0.0010` | **`0.0051 ± 0.0009`** | `0.1766 ± 0.0030` | `0.1892 ± 0.0030` | `0.3659 ± 0.0003` | `0.219 ± 0.006` |
| `1.25` | `18.8 ± 0.1` | `0.9999962` | `0.0071 ± 0.0017` | **`0.0115 ± 0.0014`** | `0.0082 ± 0.0007` | `0.1892 ± 0.0017` | `0.1735 ± 0.0013` | `0.3627 ± 0.0008` | `0.244 ± 0.003` |
| `1.50` | `25.7 ± 2.0` | `1.0000016` | `0.0065 ± 0.0005` | `0.0147 ± 0.0030` | `0.0107 ± 0.0028` | `0.1925 ± 0.0009` | `0.1657 ± 0.0009` | `0.3582 ± 0.0004` | `0.255 ± 0.006` |
| `1.75` | `38.3 ± 0.2` | `0.9999995` | `0.0044 ± 0.0005` | `0.0174 ± 0.0020` | `0.0156 ± 0.0011` | `0.1946 ± 0.0009` | `0.1563 ± 0.0011` | `0.3509 ± 0.0003` | `0.274 ± 0.003` |
| `2.00` | `50.0 ± 0.4` | `1.0000005` | **`0.0033 ± 0.0002`** | `0.0199 ± 0.0012` | `0.0208 ± 0.0009` | `0.1946 ± 0.0004` | `0.1493 ± 0.0005` | `0.3440 ± 0.0002` | `0.287 ± 0.003` |

### Tabla 2. Pares de contacto y estadística del número de coordinación $Z$

| $c_\sigma$ | pares `ss` | pares `sl` | pares `ll` | $\langle Z \rangle$ | $\langle Z_s \rangle$ | $\text{std}(Z_s)$ | $\langle Z_\ell \rangle$ | $\text{std}(Z_\ell)$ | $Z_{\max}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.50` | `73 910 ± 5` | `4 ± 3` | `1153` | `2.0015` | `2.0015` | `1.50` | `2.00 ± 0.00` | `1.55 ± 0.04` | `9.0` |
| `0.75` | `50 406 ± 5253` | `23 479 ± 5254` | `1153` | `2.0007` | `1.6829` | `0.97` | `22.34 ± 4.55` | `13.38 ± 1.75` | `42.7` |
| `1.00` | `42 444 ± 47` | **`31 432 ± 48`** | `1153` | `2.0005` | `1.5750` | `0.78` | **`29.24 ± 0.04`** | `4.63 ± 0.10` | `40.3` |
| `1.25` | `43 711 ± 85` | `30 164 ± 75` | `1153` | `2.0005` | `1.5921` | `0.71` | `28.14 ± 0.07` | `4.66 ± 0.11` | `40.0` |
| `1.50` | `44 257 ± 108` | `29 615 ± 111` | `1153` | `2.0004` | `1.5994` | `0.68` | `27.66 ± 0.10` | `5.13 ± 0.13` | `41.7` |
| `1.75` | `44 644 ± 144` | `29 233 ± 146` | `1153` | `2.0005` | `1.6048` | `0.70` | `27.33 ± 0.13` | `4.76 ± 0.09` | `40.7` |
| `2.00` | `44 964 ± 132` | `28 910 ± 135` | `1153` | `2.0005` | `1.6091` | `0.73` | `27.05 ± 0.12` | `4.43 ± 0.12` | `40.3` |

---

## 4. Física de los tres regímenes en función de $c_\sigma$

### 4.1. Régimen I ($c_\sigma < 2/3$): segregación núcleo–corteza y ruptura del acoplamiento `s–l`

- **Observación (dato):** en $c_\sigma = 0.50$, el acoplamiento entre especies desaparece casi por completo (`sl = 4 ± 3` pares en `75 010` granos; $\langle Z_\ell \rangle = 2.00$). El esqueleto de grandes queda compacto en el núcleo ($\phi_\ell \approx 0.35$ cerca de $r = 5\,\mu\text{m}$, $\bar{\phi}_\ell = 0.2315$ en el *bulk*), mientras los chicos son expulsados hacia las regiones periféricas vacías ($\phi_s$ crece casi linealmente de `0.04` cerca del centro a `0.21` en el borde). Al crecer casi exclusivamente sobre otros chicos, $P(Z_s)$ desarrolla una cola ancha hasta $Z_s = 9$ ($\text{std}(Z_s) = 1.50$).
- **Mecanismo geométrico exacto (hecho matemático del kernel):**
  Dos esferas de igual radio $r_i$ en contacto cohesivo están separadas por $d_{ii} \approx 2 r_i$. Como el soporte del kernel se trunca en $r_{\text{cut},i} = 3 c_\sigma r_i$, un grano aporta densidad en el centro de su vecino de la misma especie **solo si**:

  $$3 c_\sigma r_i > 2 r_i \iff c_\sigma > \frac{2}{3} \approx 0.667.$$

  En cambio, un grano grande ($r_\ell$) y un grano chico ($r_s = r_\ell / 4$) en contacto están separados por $d_{s\ell} \approx r_\ell + r_s = 1.25\,r_\ell$. El kernel del grande sí alcanza el centro del chico siempre que:

  $$3 c_\sigma r_\ell > r_\ell + r_s \iff c_\sigma > \frac{1 + r_s / r_\ell}{3} = \frac{5}{12} \approx 0.417.$$

  Por consiguiente, en el intervalo $\frac{5}{12} < c_\sigma < \frac{2}{3}$ (que contiene a $c_\sigma = 0.50$):
  1. dos vecinos `s–s` en contacto tienen $F_{s\to s}(2 r_s) = 0$: una rama de chicos alejada de los grandes solo ve su auto-pico $F_{\text{auto}}(0)$ en el *min-heap*;
  2. un grano grande con cualquier grano chico pegado (o en regiones densas del esqueleto) o un grano chico pegado a un grande sí recibe cola positiva de los grandes cercanos ($r_{\text{cut},\ell} = 1.5\,r_\ell > 1.25\,r_\ell$), por lo que su densidad en el *heap* es estrictamente mayor que la de una rama `s–s` aislada;
  3. una vez que se nuclea un puñado de chicos en los huecos externos (basta `sl ≈ 4` contactos iniciales), el *min-heap* elige casi exclusivamente padres chicos en el exterior y deja de visitar el esqueleto grande.

### 4.2. Zona de transición ($c_\sigma = 0.75$): coexistencia bimodal en $P(Z_\ell)$

- **Observación (dato):** justo por encima del umbral $2/3$, en $c_\sigma = 0.75$, el histograma $P(Z_\ell)$ exhibe **bimodalidad explícita** (ver `figures/barrido_csigma_pares_Z.png`): una fracción importante de los granos grandes permanece descubierta en un pico agudo en $Z_\ell \approx 2$, mientras otra fracción queda recubierta formando un segundo pico en $Z_\ell \approx 31$. Esto dispara la dispersión interna ($\text{std}(Z_\ell) = 13.38 \pm 1.75$) y la sensibilidad entre realizaciones (`sl` oscila entre `17 451` y `27 090` entre las tres semillas).
- **Interpretación:** en $c_\sigma = 0.75$, el solapamiento `s–s` recién se enciende ($2 r_s / \sigma_s = 8/3 \approx 2.67$, muy cerca del borde de truncación $3\sigma_s$), por lo que el aporte de un vecino `s` sigue siendo débil frente a las fluctuaciones locales del esqueleto grande. El crecimiento oscila entre recubrir grandes y extender ramas `s–s` según la historia aleatoria de cada realización.

### 4.3. Régimen II ($c_\sigma \in [1.00, 1.25]$): recubrimiento unimodal, mínima dispersión y balance 50/50

- **Observación (dato):** a partir de $c_\sigma = 1.00$, el solapamiento entre vecinos iguales pasa a ser robusto ($2 r_i / \sigma_i \le 2$) y la morfología entra en una **meseta estable**:
  - $P(Z_\ell)$ se vuelve estrictamente **unimodal**, centrada en $\langle Z_\ell \rangle \approx 28\text{–}29$ ($\text{std} \approx 4.6$), lo que equivale a $\approx 44\text{–}46\,\%$ del máximo geométrico de empaquetamiento superficial de chicos sobre un grande ($4 (r_\ell / r_s)^2 = 64$).
  - $P(Z_s)$ decae casi exponencialmente y se acota en $Z_s \le 5$ ($\text{std}(Z_s) \approx 0.71\text{–}0.78$).
  - Los pares `sl` alcanzan su máximo en $c_\sigma = 1.00$ (`31 432 ± 48`) y solo bajan levemente en `1.25` (`30 164 ± 75`).
  - **Compromiso de homogeneidad espacial:**
    - $\text{disp}(\phi_{\text{tot}})$ tiene su mínimo global en $c_\sigma = 1.00$ (`0.0051 ± 0.0009`).
    - $\text{disp}(\phi_\ell)$ tiene su mínimo global en $c_\sigma = 1.25$ (`0.0115 ± 0.0014`), mientras $\text{disp}(\phi_s)$ mejora de `0.0094` (`1.00`) a `0.0071` (`1.25`).
    - En el *bulk* $[1, R - 4r_\ell]$, las fracciones $\bar{\phi}_s$ y $\bar{\phi}_\ell$ se **cruzan entre `1.00` (`0.1766 / 0.1892`) y `1.25` (`0.1892 / 0.1735`)**, pasando por el reparto 50/50 nominal alrededor de $c_\sigma \approx 1.12$.
  - La variabilidad entre semillas cae en un orden de magnitud respecto de $c_\sigma \le 0.75$ (p. ej. $\bar{\phi}_s$ y $\bar{\phi}_\ell$ varían menos de `±0.002` entre semillas en `1.25`).

### 4.4. Régimen III ($c_\sigma \ge 1.50$, hasta $2.00$): sobresuavizado y amplificación de la capa de pared

- **Observación (dato):** al aumentar $c_\sigma$ desde `1.25` hasta `2.00`:
  - $\text{disp}(\phi_s)$ continúa disminuyendo monotónicamente hasta `0.0033 ± 0.0002`, pero el esqueleto grande y el total **empeoran**: $\text{disp}(\phi_\ell)$ sube de `0.0115` a `0.0199` y $\text{disp}(\phi_{\text{tot}})$ se cuadruplica respecto de `1.00` (`0.0051` → `0.0208`).
  - El pico de grandes contra la pared (`r ≈ 26–28 µm` en $R = 30$) crece monotónicamente de `0.219` (`c_sigma = 1.00`) a `0.287` (`c_sigma = 2.00`), y por conservación del sólido total el interior se empobrece en grandes ($\bar{\phi}_\ell$ cae hasta `0.1493`) y se enriquece en chicos ($\bar{\phi}_s$ satura en `0.1946`).
  - El tiempo de generación crece aproximadamente como $c_\sigma^3$ (`14.7 s` en `1.00` → `18.8 s` en `1.25` → `25.7 s` en `1.50` → `50.0 s` en `2.00`), dominado por el número de vóxeles $(6 c_\sigma r_i / h)^3$ por cada *splat*.
- **Interpretación física:** cuando $c_\sigma$ es grande ($r_{\text{cut},\ell} = 3 c_\sigma r_\ell = 9.6\,\mu\text{m}$ en $c_\sigma = 2.0$), la superposición de colas gaussianas en el núcleo durante la Fase 1 genera una repulsión de largo alcance que empuja el crecimiento del esqueleto de grandes hacia el borde accesible $r \le R_{\text{agg}} - r_\ell$. Cuanto mayor es $c_\sigma$, más gruesa e intensa resulta esa capa de pared de grandes y más pronunciado es el déficit compensatorio de grandes en el interior.

---

## 5. Elección definitiva para el caso bidisperso (`c_sigma = 1.25`) y verificación a `R_agg = 40.0 µm`

Con base en el barrido anterior se fija **`c_sigma = 1.25`** como valor de producción para el agregado bidisperso (tanto en `generador.py` como en `grafico_phi.py`), porque:

1. minimiza $\text{disp}(\phi_\ell)$ en el *bulk* y mantiene $\text{disp}(\phi_s)$ baja (evitando las oscilaciones internas de `c_sigma = 1.0` vistas en el perfil de chicos),
2. sitúa el reparto del *bulk* cerca del 50/50 nominal sin el vaciamiento severo de grandes ni el pico de pared de $c_\sigma \ge 1.50$,
3. se ubica firmemente dentro de la meseta unimodal de recubrimiento ($P(Z_\ell)$ simétrica sin cola bimodal, $Z_s \le 5$),
4. conserva un costo computacional bajo (~25 % menos tiempo que `c_sigma = 1.50` y sin necesidad de expandir `L_box`).

### Verificación final de cierre (`R_agg = 40.0 µm`, `c_sigma = 1.25`, `T = 1e-2`, `SEED = 42`, $\Delta r = 3.20\,\mu\text{m}$)

- **Rendimiento:** `69.81 s`, pico RSS `1854.5 MiB` (< 2 GiB).
- **Grilla:** `L = 92.8 µm`, `n_vox = 463`, `h = 0.2004 µm`, `s_s = 2.50`, `s_l = 10.00`, `d_cell = 4.8842 >= 3.2000`.
- **Colocación:** `177 710 / 177 710` (100.0 %), `chicas = 174 976`, `grandes = 2734`, `q_col = 64.00`, `ghosts = 1168`.
- **Conservación de volumen:**
  - Real en `F`: `93 815.641 / 93 816.033` → `ratio_real = 0.9999958`.
  - Real + ghosts: `113 855.350 / 113 855.741` → `ratio_total = 0.9999966`.
  - Fracción sólida geométrica dentro de $r < R_{\text{agg}}$: `s = 1.000000`, `l = 1.000000`.
- **Empaquetamiento global:** $\phi = 0.3500$ ($\phi_s = 0.1750$, $\phi_\ell = 0.1750$).
- **Ajustes lineales en `[1.0, 38.4] µm`:**
  - Campo suavizado `F` (`plot_nuevo.png`): $\phi_0 = 0.3595$.
  - Acumulada geométrica (`densidad_por_especie_acum.png`): $\phi_{0,s} = 0.1813$, $\phi_{0,\ell} = 0.1789$, $\phi_{0,\text{tot}} = 0.3602$.
- **Fracción volumétrica exacta en el *bulk* ($\Delta r = 3.20\,\mu\text{m}$):**
  - Corte `R − 2 r_l` (`[1.0, 36.80] µm`): $\phi_s = 0.1797 \pm 0.0100$, $\phi_\ell = 0.1797 \pm 0.0186$, total `0.3594` (reparto 50.0 / 50.0).
  - Corte `R − 4 r_l` (`[1.0, 33.60] µm`): $\phi_s = 0.1847 \pm 0.0047$, $\phi_\ell = 0.1742 \pm 0.0088$, total `0.3590` (oscilación radial menor a `0.009` en ambas especies).
- **Coordinación y conectividad:**
  - $\langle Z \rangle = 2.0003$, $\langle Z_s \rangle = 1.5897$, $\langle Z_\ell \rangle = 28.2787$, $\Sigma Z = 355\,480$ frente a $2(N-1) = 355\,418$ (31 contactos no padre–hijo, 0.017 %).
  - Pares: `ss = 103 159`, `ll = 2733`, `sl = 71 848` ($\langle Z_{\ell\ell}\rangle = 1.9993$, $\langle Z_{s\ell}\rangle_\ell = 26.2794$, $\langle Z_{ss}\rangle = 1.1791$, $\langle Z_{s\ell}\rangle_s = 0.4106$).
  - Conectividad `l–l`: `1` componente conexa (`2734 / 2734`, `0.0000` aislados).
  - Perfil radial $\langle Z_\ell \rangle(r)$ (10 cáscaras): `33.00, 29.61, 28.50, 28.31, 29.24, 28.53, 28.60, 28.60, 28.66, 27.25`.

---

## 6. Hipótesis abiertas y proyección al caso polidisperso continuo

1. **Generalización del umbral $c_\sigma > 2/3$:** el criterio $3 c_\sigma r_i > 2 r_i$ depende solo de la razón geométrica entre el radio de truncación y el diámetro de contacto de partículas iguales; por lo tanto, **debería seguir rigiendo** en el caso polidisperso continuo ($p_N(r) \propto r^{-3}$ en $[r_{\min}, r_{\max}]$) para evitar segregación por tamaño. Queda por verificar si la amplitud óptima en el caso continuo se mantiene cerca de $c_\sigma \approx 1.25$ o se desplaza al desaparecer la brecha discreta entre $r_s$ y $r_\ell$.
2. **Escalamiento de la capa de pared con $R_{\text{agg}}$:** a $c_\sigma = 1.25$, el exceso de chicos en `[1, R − 4 r_l]` pasa de `0.1892 − 0.1735 = +0.0157` en $R = 30$ a `0.1847 − 0.1742 = +0.0105` en $R = 40$, compatible con la hipótesis de un efecto de superficie $\propto 1/R_{\text{agg}}$, pero confirmar su límite asintótico $R_{\text{agg}} \to \infty$ requeriría una prueba con $R_{\text{agg}} \ge 60$ o análisis de subesferas interiores.
3. **Resolución de la ventana $\Delta r$:** en el caso polidisperso continuo, la ventana geométrica $\Delta r = 2 r_{\max}$ ofrece el mismo criterio físico natural para medir perfiles radiales por bandas de radio sin ruido sub-diámetro.

---

## 7. Reproducibilidad

- Entorno: Python `3.13.5`, `numpy 2.5.3`, `numba 0.68.1`, `scipy 1.18.1`, `matplotlib 3.11.2`.
- Comandos:
  ```bash
  python3 tools/barrido_csigma.py
  python3 grafico_phi.py
  ```
- Datos procesados (regenerables):
  - `data/processed/barrido_csigma_R30.csv` (21 corridas individuales)
  - `data/processed/barrido_csigma_R30_resumen.csv` (medias y std por $c_\sigma$)
  - `data/processed/perfil_phi_geo_R40_csig1.25_T0.01_s42.csv`
- Figuras (regenerables):
  - `figures/barrido_csigma_phi.png`
  - `figures/barrido_csigma_pares_Z.png`
  - `figures/densidad_por_especie_acum.png`
  - `figures/plot_nuevo.png`
  - `figures/histograma_Z.png`
