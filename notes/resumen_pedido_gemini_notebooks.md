# Resumen del pedido para Gemini Notebooks

## 1. Cambio de contexto

El proyecto anterior, la eyección de material DART, quedó descartado. La configuración se copió solo porque sus reglas de trabajo y sus habilidades de síntesis y explicación resultaban útiles. El proyecto actual es la **generación computacional de un medio granular polidisperso**.

El reparto es explícito: **el usuario escribe el código**. El asistente no debe entregar el método completo hecho; debe dar las herramientas, los criterios, los chequeos y la revisión crítica para que el usuario pueda programarlo por su cuenta.

## 2. Pedido central

Se pidió leer el archivo local `gemini.txt` y, a partir de él, producir un documento de estudio que permita entender:

1. **La estructura del código**: qué arreglos existen, cómo se organizan, qué representa cada índice y cómo se mantienen juntas las partículas de una misma celda.
2. **El método algorítmico**: qué pasos sigue el llenado de la caja, en qué orden, con qué condiciones de corte y con qué chequeos.
3. **La paralelización**: cómo repartir el trabajo entre hilos sin romper la estructura de datos ni producir condiciones de carrera; cómo mantener los datos contiguos en RAM y por qué eso importa.
4. **Las funciones de los paquetes**: qué hace cada función de NumPy, Numba, `math` y las librerías de persistencia, con entrada y salida.
5. **Ejemplos atómicos**: casos pequeños, verificables a mano, para cada concepto.
6. **Ejercicios integradores**: problemas que conecten varios conceptos a la vez, para que las conexiones las haga el usuario.

## 3. Restricciones explícitas

- **No escribir todo el código del método** para enseñarlo. Se aceptan fragmentos atómicos, pseudocódigo y ejemplos mínimos, pero no la implementación completa.
- **No dar explicaciones cortas ni poco desarrolladas**. Se pide profundidad y rigor.
- **Ignorar los nombres largos de imágenes** del archivo: son fórmulas de LaTeX renderizadas, no contenido a interpretar.
- **Ignorar las referencias al chat de meta** que aparecen en el texto.
- **Revisar la lista de habilidades** y cargar solo las pertinentes para la tarea.
- Mantener el español para notas y discusión; el inglés para entregables formales; APA 7.ª edición para citas.
- Privacidad: procesamiento local, sin subir PDFs ni datos a servicios externos sin confirmación.
- No instalar paquetes sin confirmación previa.

## 4. Fuente analizada y tratamiento

El archivo `gemini.txt` tiene 682 líneas y 28 230 bytes, en UTF-8. Es el transcriptor de una conversación, no un paper ni un PDF. Por eso no corresponde OCR.

El contenido técnico que se quiere entender incluye:

- La grilla de celdas o *cell list*: dividir la caja en celdas de lado $r_{\mathrm{cut}}$ y revisar solo la celda del candidato más sus 26 vecinas.
- La lista enlazada `head`/`next`: cada celda guarda la primera partícula y cada partícula guarda la siguiente de su misma celda.
- El esquema CSR (`cell_start`/`cell_end`): partículas ordenadas por celda para que queden contiguas en memoria.
- El kernel gaussiano truncado a $3\sigma$, evaluado en función de $d^2$ para evitar `sqrt`.
- La evaluación de $M$ candidatos en paralelo con `numba.prange`.
- La inserción secuencial de una sola partícula por paso.
- La reconstrucción periódica de los bloques con `np.argsort`, `np.bincount` y `np.cumsum`.

## 5. Reparto de trabajo y rol

El usuario quiere aprender, no delegar. Por eso:

- El usuario escribe el código y toma las decisiones de física.
- El asistente actúa como **par crítico**: revisa, objeta, señala supuestos y distingue fuente, interpretación e hipótesis.
- El asistente no debe inducir conexiones entre temas: las conexiones las hace el usuario, salvo que las pida explícitamente.
- El asistente debe explicar el vocabulario informático cuando aparece: arreglo, índice, `dtype`, hilo, condición de carrera, caché, JIT, CSR, etc.

## 6. Contenidos que se pidieron, en detalle

### Estructura de datos

- Arreglos pre-alocados: `pos`, `vol`, `rad`, `cell_id`, `head`, `next`, `cell_start`, `cell_end`.
- Contador `n` y suma acumulada `S_n`.
- Diferencia entre una lista de índices por celda y la representación `head`/`next`.
- Diferencia entre `head`/`next` y CSR.
- Cálculo del índice lineal de celda a partir de `(cx, cy, cz)`.
- Condiciones periódicas en $x$ e $y$; ausencia de periodicidad en $z$.
- Corrección de imagen mínima para distancias.

### Método algorítmico

- Generación de $M$ candidatos uniformes.
- Evaluación de $\phi_{\mathrm{local}}$ en cada candidato.
- Elección del candidato de menor densidad.
- Muestreo del volumen y radio de la nueva partícula.
- Control del factor de llenado global $\phi_0$ y tolerancia.
- Chequeo de solapamiento.
- Inserción y actualización de la grilla.
- Reconstrucción periódica de bloques.

### Paralelización y memoria

- Fase de solo lectura paralelizable y fase de escritura secuencial.
- `prange` y escritura en posiciones distintas para evitar carreras.
- Costo de inserción en `head`/`next` frente a costo de inserción en CSR.
- Localidad de memoria, caché y *cache misses*.
- Reordenamiento espacial y su costo.
- Compilación JIT de Numba y su primer llamado lento.
- Diferencia entre paralelizar candidatos y paralelizar inserciones.

### Paquetes

- `numpy`: arreglos, `zeros`, `full`, `argsort`, `bincount`, `cumsum`, `argmin`, generador aleatorio.
- `numba`: `njit`, `njit(parallel=True)`, `prange`.
- `math`: `floor`, `exp`, `sqrt`, `erf`.
- `pandas`/`pyarrow`: escritura de checkpoints en Parquet.

### Ejemplos y ejercicios

- Índice de celda para un punto dado.
- Envoltura periódica de una distancia.
- Distancia al cuadrado con imagen mínima.
- Valor del kernel gaussiano truncado.
- Recorrido de una celda con `head`/`next`, incluida una celda vacía.
- Reconstrucción de `cell_start`/`cell_end` a mano.
- Cálculo de $\phi_{\mathrm{local}}$ para un candidato con pocas partículas.
- Decisión entre reconstruir en cada inserción o cada $N$ inserciones.
- Test para decidir si la ventana de búsqueda alcanza para el solapamiento.
- Regla de reintento cuando todos los candidatos chocan.

## 7. Entregable producido

Se escribió un documento LaTeX en:

`notes/guia_medio_granular_polidisperso.tex`

Incluye:

- Garantía de las 27 celdas y su condición.
- Ejemplos atómicos con números verificados localmente.
- Seudocódigo del flujo, sin implementación completa.
- Tabla de funciones de paquetes con entrada y salida.
- Ejercicios atómicos e integradores.
- Triage crítico de ocho afirmaciones del transcriptor, con veredicto, contraargumento y evidencia que cambiaría el veredicto.
- Registro de reproducibilidad de la sesión.

No se compiló porque `pdflatex` no está disponible en el entorno. Se verificó el balance de llaves y entornos.

## 8. Decisiones abiertas

Estas cosas no están resueltas en la fuente y deben decidirse antes o durante la programación:

- Distribución de volúmenes o radios y su radio máximo $r_{\max}$.
- Si se cumple $2r_{\max} \le r_{\mathrm{cut}}$; si no, la ventana de 27 celdas no alcanza para detectar todos los solapamientos.
- Dimensiones de la caja, factor de llenado objetivo $\phi_0$, número de candidatos $M$, frecuencia de reconstrucción y semilla.
- Política cuando los $M$ candidatos chocan: reintentar, ampliar $M$, aceptar el siguiente mejor o parar.
- Política cuando un grano grande no entra pero uno pequeño sí: el texto para el llenado; puede convenir reintentar con la cola de tamaños.
- Elección entre `head`/`next` y CSR según el costo dominante.
- Instalación de `numba` y `pyarrow`, pendiente de confirmación.

## 9. Síntesis en una frase

El pedido es: **explicar con profundidad la estructura de datos, el método algorítmico, la paralelización y las funciones de paquetes de un generador de medio granular polidisperso, con ejemplos atómicos y ejercicios integradores, para que el usuario pueda escribir el código por su cuenta, sin recibir la implementación completa y sin explicaciones superficiales.**
