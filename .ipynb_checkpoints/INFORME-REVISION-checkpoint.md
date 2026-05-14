# Informe de revisión — `110-s-algebra-lineal.ipynb`

**Notebook revisado:** `jn-clase-con-solucion/110-s-algebra-lineal.ipynb` (24 celdas, español, álgebra lineal aplicada a IA: vectores, matrices, diagonalización, SVD, PCA, transformaciones lineales, manipulación de imágenes).

**Fecha:** 2026-05-14

---

## 1. Resumen ejecutivo

Los cinco hallazgos más importantes:

1. **Error pedagógico crítico en PCA (celda 47):** el texto afirma lo contrario de lo que muestran los datos — los signos están invertidos.
2. **`np.matrix` deprecado** desde NumPy 1.15 — debería usarse `np.array` en todo el notebook.
3. **Errores de punto flotante (`4.4408921e-16`, `0.999...3`) sin contexto didáctico** — el alumno los verá como bugs en vez de como precisión finita esperada.
4. **Sección de SVD solo teórica** — se describe el método pero nunca se implementa con `np.linalg.svd`.
5. **Faltan visualizaciones finales** — especialmente scatter plots de PCA antes/después de la reducción, que es donde el concepto cobra sentido.

El notebook es funcional y la cobertura temática es correcta, pero requiere un repaso pedagógico y técnico antes de usarlo en producción docente.

---

## 2. Errores críticos

Bloquean comprensión o producen resultados engañosos.

### 2.1 PCA — explicación invertida (celda 47, markdown)

La celda explicativa final del ejercicio de PCA sobre prendas de ropa dice:

> *"…al reducir la dimensión les ha dado a los segundos [pantalones] un valor negativo mientras que a los primeros [camisetas] uno positivo."*

Pero el output real de la celda 46 es:

```
[-0.88270426 -2.18386379 -1.65469121  1.92117222  1.63424229  1.16584477]
```

Las primeras 3 filas (camisetas) son **negativas** y las últimas 3 (pantalones) son **positivas** — exactamente lo contrario de lo que afirma el texto.

**Causa raíz:** el signo de los eigenvectores devueltos por `np.linalg.eig` es arbitrario. El texto fue copiado del ejemplo previo de coches/furgonetas (celda 44) donde sí coincidía, sin validar contra el nuevo output.

**Recomendación:** una de dos opciones:

- *Opción A (didáctica):* reescribir el texto en términos neutros: "valores con signo opuesto entre clases; lo importante es la separación, no qué clase queda en cada lado".
- *Opción B (determinista):* fijar el signo del eigenvector dominante (p. ej. `if eig_pairs[0][1][0] < 0: eig_pairs[0] = (eig_pairs[0][0], -eig_pairs[0][1])`) y mantener el texto como está.

### 2.2 Uso de `np.matrix` (celda `ee500834` y siguientes)

`np.matrix` está deprecado desde NumPy 1.15 (2018) y emitirá `PendingDeprecationWarning`. Además, mezcla notación con `np.array` lo que confunde al alumno cuando intenta extrapolar (`A**(-1)` solo funciona en `np.matrix`, en `np.array` significa potencia elemento a elemento).

**Recomendación:** reemplazar todo `np.matrix(...)` por `np.array(...)` y usar `np.linalg.inv(A)` consistentemente. Sustituir `A @ B` para producto matricial (operador moderno) y reservar `A * B` para producto elemento a elemento.

### 2.3 Errores de punto flotante sin explicación

Aparecen valores como `4.4408921e-16` en la diagonal de `A @ A_inv` (celda 9909b02f) y `0.9999999999999993` en pruebas de inversa (celda fd7d2f6e). Un alumno sin experiencia los percibirá como bugs.

**Recomendación:** añadir una celda corta titulada *"Una nota sobre precisión numérica"* explicando IEEE 754, y usar `np.allclose(A @ A_inv, np.eye(n))` o `np.round(..., 10)` en los chequeos de igualdad.

### 2.4 SVD presentado solo teóricamente (celda `6e3ba73a`)

La sección describe matemáticamente $A = U \Sigma V^T$ pero nunca se implementa. Además, el procedimiento descrito ("calcular $A^T A$, hallar eigenvalores...") es uno de los caminos para entender SVD pero no es lo que hace `np.linalg.svd`.

**Recomendación:** añadir una celda de código con:

```python
U, S, Vt = np.linalg.svd(A)
# interpretación: U eigenvectores izquierdos, S valores singulares, Vt^T eigenvectores derechos
# verificación: np.allclose(A, U @ np.diag(S) @ Vt)
```

Y una aplicación corta: compresión de imagen reconstruyendo con solo los `k` mayores valores singulares — encaja con la sección de imágenes anterior.

### 2.5 Ejercicio de videojuegos con predicciones implausibles (celdas `0a3f5fcc`–`fd7d2f6e`)

El modelo predice ventas alrededor de 1000 y 600 unidades, cuando el dataset de entrenamiento tiene un máximo cercano a 500. El notebook no comenta este desajuste.

**Recomendación:** añadir un párrafo de análisis crítico: "¿Por qué la predicción excede el rango observado? ¿Qué supuestos del modelo lineal fallan aquí?". Esto refuerza pensamiento crítico, no solo mecánica.

---

## 3. Pedagogía y didáctica

### 3.1 Faltan visualizaciones en los momentos clave

- **PCA (celdas 43, 46):** solo `print(X_pca)`. Falta `plt.scatter(X_pca, np.zeros_like(X_pca), c=labels)` que muestre la separación en 1D — es el "momento aha" del concepto.
- **Rotación/escalado de vectores:** los resultados se imprimen como arrays. Falta `plt.quiver` mostrando el vector antes y después de la transformación.
- **Rotación de imagen:** el notebook compara `affine_transform`, `scipy.ndimage.rotate` y `cv2.warpAffine` sin mostrar las tres salidas lado a lado — esa comparación visual es la lección.

### 3.2 Falta motivar cada tema con su uso en IA/ML

El notebook salta de teoría a código sin un puente del tipo:

> *"Antes de ver autovalores, ¿para qué los necesita alguien que entrena redes? Aparecen en: PCA (compresión de features), análisis de estabilidad de gradientes, normalización espectral, kernels..."*

Una frase de 1-2 líneas por sección al inicio aumentaría la retención.

### 3.3 Ejercicio de aerolínea — solución frágil

La solución usa `np.argmax(...) + 1` para identificar el agente con más reservas. Esto:

- depende de un orden implícito (agente 1 = índice 0, etc.) que el lector debe inferir,
- se rompe si se reordena el dataset.

**Recomendación:** definir `agentes = ["Agente A", "Agente B", "Agente C"]` y usar `agentes[np.argmax(...)]`.

### 3.4 Comparación de métodos de rotación sin guía

Tres librerías para rotar (`scipy.affine_transform`, `scipy.ndimage.rotate`, `cv2.warpAffine`) sin tabla comparativa de cuándo usar cuál (interpolación, manejo de bordes, eficiencia).

**Recomendación:** tabla markdown con columnas *Método / Mejor para / Limitaciones*.

### 3.5 Falta de cierre por sección

Cada bloque termina abruptamente. Conviene cerrar con un resumen tipo:

> *"En esta sección viste: producto escalar (mide alineación), norma (mide tamaño), producto vectorial (genera perpendicular). En la próxima sección estos aparecerán como bloques de…"*

---

## 4. Calidad de código

### 4.1 Importaciones dispersas

Algunas se hacen al inicio, otras aparecen tarde (`from cv2 import warpAffine`, `math.radians`). Consolidar todo en una primera celda mejora reproducibilidad y permite ver dependencias de un vistazo.

### 4.2 `math.radians` redundante

`math` solo se usa para `radians`. Reemplazar por `np.deg2rad` y eliminar el import elimina una dependencia conceptual.

### 4.3 Funciones sin docstring ni tipos

`load_image`, `rgb_to_grayscale` y similares no documentan entrada/salida.

```python
def rgb_to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convierte una imagen RGB (H, W, 3) a escala de grises (H, W) usando pesos perceptuales."""
    ...
```

### 4.4 Ordenamiento manual de eigenvectores

```python
eig_pairs = [(np.abs(eigenvalues[i]), eigenvectors[:,i]) for i in range(len(eigenvalues))]
eig_pairs.sort(key=lambda x: x[0], reverse=True)
```

Es más idiomático:

```python
idx = np.argsort(np.abs(eigenvalues))[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]
```

### 4.5 Comentarios comentados sin justificación

Aparecen `#print(green_channel)`, `#print(blue_channel)` en celda 3182195f. O se eliminan o se convierten en explicación ("descomentar para inspeccionar el canal").

---

## 5. Reproducibilidad y portabilidad

### 5.1 Paths relativos

`"image-sample.png"` e `"image-exercise.png"` asumen `cwd` igual al directorio del notebook. Falla si se ejecuta desde Jupyter Lab en otra carpeta.

**Recomendación:**

```python
from pathlib import Path
DATA_DIR = Path.cwd()  # o Path(__file__).parent en script
img = Image.open(DATA_DIR / "image-sample.png")
```

O incluso descargar la imagen desde una URL fija al ejecutar la primera vez.

### 5.2 Semillas aleatorias

No hay aleatoriedad explícita actualmente, pero conviene establecer `np.random.seed(42)` como costumbre antes de cualquier ejercicio que se extienda con datos generados.

### 5.3 Versiones de librerías

El `pip install` inicial no fija versiones. Añadir `requirements.txt` con versiones mínimas conocidas:

```
numpy>=1.24
scipy>=1.10
opencv-python>=4.8
pillow>=10.0
scikit-learn>=1.3
matplotlib>=3.7
```

### 5.4 Entorno

Falta nota sobre versión de Python esperada (3.10+ recomendado).

---

## 6. Estructura y formato

### 6.1 Falta tabla de contenidos

Notebook de 24 celdas sin índice clickeable al inicio. Añadir markdown con anclas:

```markdown
## Contenido
1. [Setup](#setup)
2. [Vectores](#vectores)
3. [Matrices](#matrices)
4. [Manipulación de imágenes](#imagenes)
5. [Diagonalización](#diagonalizacion)
6. [SVD](#svd)
7. [PCA](#pca)
```

### 6.2 Inconsistencia tipográfica

- Faltan tildes: `"Multiplicacion por Escalar"`, `"Calculo de la matriz"`, `"Obtencion"`.
- Jerarquía de headings mezclada (saltos `##` → `####` sin pasar por `###`).
- Algunas listas usan `-`, otras `*`; conviene uniformar.

### 6.3 Sin diferenciación visual de ejercicios

Los enunciados de ejercicio quedan visualmente indistinguibles de la teoría. Sugerencia: empezar cada uno con un bloque destacado:

```markdown
> **📝 Ejercicio 1 — Reservas de aerolínea**
>
> Dada la matriz $M$ con reservas por agente...
```

### 6.4 No hay cierre del notebook

La última celda termina sin un "Resumen final" ni una sección de "Para profundizar" con referencias (3Blue1Brown, libros de Strang, etc.).

---

## 7. Plan de reestructuración sugerido

Si se va a rehacer el notebook desde cero, la siguiente arquitectura corrige todos los puntos anteriores:

1. **Portada**
   - Título, autor, fecha, versión.
   - Objetivos de aprendizaje en bullets.
   - Tabla de contenidos con anclas.
   - Prerequisitos (Python básico, NumPy básico).

2. **Setup centralizado**
   - Todos los imports en una celda.
   - Configuración global de matplotlib (`plt.rcParams['figure.figsize'] = (8, 6)`).
   - `np.random.seed(42)`.
   - Función utilitaria `load_image(name)` que usa `pathlib`.
   - Verificación de versiones mínimas.

3. **Por cada tema, plantilla fija:**
   - **Motivación** (1-2 líneas): ¿para qué sirve en IA/ML?
   - **Teoría** (markdown breve con LaTeX).
   - **Ejemplo trabajado** (código + visualización obligatoria).
   - **Ejercicio** (bloque destacado).
   - **Solución** (en celda colapsable o en sección posterior).
   - **Resumen de la sección** (3-4 bullets).

4. **Visualización obligatoria por sección**
   - Vectores: `plt.quiver` en 2D.
   - Operaciones con matrices: heatmap con `plt.imshow`.
   - PCA: scatter plot del espacio reducido coloreado por clase.
   - Imágenes: comparación lado a lado antes/después.

5. **Sección SVD ampliada**
   - Teoría existente + implementación con `np.linalg.svd` + aplicación práctica (compresión de imagen con $k$ valores singulares y comparación visual de tamaño/calidad).

6. **Apéndices**
   - `requirements.txt`.
   - Nota sobre precisión numérica.
   - Lecturas adicionales y referencias.
   - Glosario de notación matemática usada.

7. **Quiz final**
   - 5-10 preguntas conceptuales con respuestas plegables.

---

## 8. Lista de cambios mínimos prioritarios

Si solo se puede dedicar 1-2 horas, el orden recomendado es:

| # | Cambio | Esfuerzo | Impacto |
|---|--------|----------|---------|
| 1 | Corregir texto del PCA invertido (celda 47) | 2 min | Alto |
| 2 | Reemplazar `np.matrix` por `np.array` | 10 min | Medio-alto |
| 3 | Añadir scatter plot a las dos secciones de PCA | 20 min | Alto |
| 4 | Implementar SVD con `np.linalg.svd` + ejemplo | 30 min | Medio |
| 5 | Consolidar imports y usar `pathlib` para imágenes | 15 min | Medio |
| 6 | Añadir nota didáctica sobre punto flotante | 10 min | Medio |
| 7 | Etiquetar agentes con strings en ejercicio aerolínea | 5 min | Bajo |
| 8 | Añadir tabla de contenidos al inicio | 10 min | Bajo-medio |

Total: ≈ 1h 40min para una mejora sustancial sin reestructuración total.
