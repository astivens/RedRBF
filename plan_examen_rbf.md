# Plan de Trabajo — Examen Práctico: Red Neuronal RBF

**Asignatura:** Inteligencia Artificial  
**Tipo:** Actividad grupal (máx. 3 estudiantes)  
**Fecha de entrega:** 12 de mayo de 2026  
**Modalidad:** Aplicativo funcional en Python

---

## Resumen del Problema

Implementar una Red Neuronal de Funciones de Base Radial (RBF) para resolver tres problemas de clasificación supervisada usando datasets distintos. El aplicativo debe cubrir el ciclo completo: carga de datos → estadística → entrenamiento → simulación → métricas → gráficas.

---

## Datasets Disponibles

| Archivo | Nombre interno | Variables de entrada | Clases | Total de datos |
|---|---|---|---|---|
| `dataset_rbf_1.json` | clasificacion_2_clases_grande | x1, x2, x3, x4 | 0, 1 | 1000 (500/clase) |
| `dataset_rbf_2.json` | clasificacion_3_clases_grande | x1, x2, x3 | 0, 1, 2 | 1050 (350/clase) |
| `dataset_rbf_3.json` | clasificacion_4_clases_grande | x1, x2, x3, x4 | 0, 1, 2, 3 | 1200 (300/clase) |

---

## Fases del Proyecto

### Fase 1 — Carga y Preprocesamiento de Datos

**Pasos del examen cubiertos:** 1, 2

**Tareas:**
- Leer los 3 archivos JSON y convertirlos a DataFrames de pandas
- Separar columnas de entrada (`input`) y salida (`output`)
- Verificar integridad: valores nulos, tipos de datos, balance de clases
- Imprimir resumen de cada dataset (shape, clases, conteo por clase)

**Salida esperada:** 3 DataFrames limpios listos para procesar

---

### Fase 2 — Estadística Descriptiva y Particionamiento

**Pasos del examen cubiertos:** 3, 4

**Tareas:**
- Calcular estadística descriptiva por variable: media, desviación estándar, mínimo, máximo, mediana
- Generar tabla de estadísticas y exportarla como CSV
- Dividir cada dataset con el esquema **80% entrenamiento / 10% validación / 10% prueba**
- Aplicar `stratify` para mantener proporción de clases en cada split

**Fórmulas utilizadas:**

Media: \[\mu = \frac{1}{N} \sum_{i=1}^{N} x_i\]

Desviación estándar: \[\sigma = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2}\]

**Salida esperada:** CSVs de estadísticas + arrays de train/val/test para cada dataset

---

### Fase 3 — Implementación de la Clase RBF

**Pasos del examen cubiertos:** 5, 6

**Tareas:**
- Crear la clase `RBFNetwork` reutilizable para los 3 datasets
- Implementar el algoritmo exactamente como los apuntes de clase

**Algoritmo interno de la clase:**

1. **Inicializar centros radiales** con valores aleatorios en el rango `[min, max]` de los datos de entrenamiento. Cada centro tiene tantos valores como variables de entrada.

2. **Calcular distancia euclidiana** entre cada patrón de entrada y cada centro radial:
\[D = \sqrt{\sum_{j=1}^{n}(X_j - R_j)^2}\]

3. **Aplicar función de activación RBF:**
\[FA(\Omega) = \Omega^2 \cdot \ln(\Omega)\]
   > Nota: si Ω = 0, FA = 0 (caso límite matemático)

4. **Construir la matriz de interpolación A** (dimensión: patrones × (centros + 1), donde la primera columna es el sesgo Xo = 1)

5. **Resolver el sistema lineal** para encontrar los pesos:
\[A \cdot W = Y \quad \Rightarrow \quad W = A \backslash Y\]
   Implementado con `numpy.linalg.lstsq` (mínimos cuadrados, soporta sistemas sobredeterminados)

6. **Simulación:** calcular salida aproximada \(YR = A \cdot W\) y calcular error por patrón \(EL = YD - YR\)

7. **Error general:**
\[EG = \frac{\sum |EL|}{N_{patrones}}\]

**Manejo de multiclase:**  
Para los datasets de 3 y 4 clases se aplica estrategia **One-vs-Rest (OvR)**: se entrena una red RBF independiente por cada clase (clase k = 1, resto = 0). La predicción final es la clase con mayor salida.

**Parámetros configurables por el usuario:**
- Número de centros radiales (neuronas en capa oculta)
- Error de aproximación óptimo (umbral de parada)
- Número máximo de iteraciones de reentrenamiento

---

### Fase 4 — Entrenamiento, Simulación y Ajuste Iterativo

**Pasos del examen cubiertos:** 6, 7, 10

**Tareas:**
- Entrenar la red RBF sobre el set de entrenamiento
- Evaluar el EG sobre el set de **validación** al final de cada entrenamiento
- Aplicar criterio de parada:
  - Si `EG ≤ error_optimo` → la red **converge**, se detiene el entrenamiento
  - Si `EG > error_optimo` → **aumentar** el número de centros radiales y re-entrenar
- Registrar en una lista: `[iteración, n_centros, EG]` para graficar la convergencia

**Configuración inicial sugerida:**

| Dataset | Centros iniciales | Error óptimo |
|---|---|---|
| 2 clases | 2 | 0.10 |
| 3 clases | 3 | 0.10 |
| 4 clases | 4 | 0.10 |

**Salida esperada:** Modelo entrenado + historial de EG por iteración

---

### Fase 5 — Métricas de Evaluación y Gráficas

**Pasos del examen cubiertos:** 8, 9

#### Métricas (calculadas sobre el set de test)

Para cada dataset se calculan las siguientes métricas a partir de la **matriz de confusión**:

- **Exactitud (Accuracy):** \[Acc = \frac{TP + TN}{TP + TN + FP + FN}\]
- **Precisión (Precision):** \[P = \frac{TP}{TP + FP}\]
- **Sensibilidad (Recall):** \[S = \frac{TP}{TP + FN}\]
- **F1-Score:** \[F1 = 2 \cdot \frac{P \cdot S}{P + S}\]

Para multiclase se reportan estas métricas con promedio **macro** y **weighted**.

#### Gráficas requeridas

1. **YR vs YD por patrón** — Comparación de salida real de la red vs salida deseada, para visualizar el ajuste del modelo en el set de test
2. **EG vs Error óptimo por iteración** — Curva de convergencia que muestra cómo el error general disminuye al aumentar los centros radiales
3. **Matriz de confusión** — Heatmap con los resultados de clasificación sobre el set de test

**Salida esperada:** 3 gráficas PNG por dataset + tabla de métricas impresa en consola

---

## Estructura de Archivos del Proyecto

```
proyecto_rbf/
├── datasets/
│   ├── dataset_rbf_1.json     # 2 clases
│   ├── dataset_rbf_2.json     # 3 clases
│   └── dataset_rbf_3.json     # 4 clases
├── output/
│   ├── estadisticas_ds1.csv
│   ├── estadisticas_ds2.csv
│   ├── estadisticas_ds3.csv
│   ├── graficas_ds1/
│   ├── graficas_ds2/
│   └── graficas_ds3/
├── rbf_network.py             # Clase RBFNetwork reutilizable
└── main.py                    # Pipeline completo (ejecuta las 5 fases)
```

---

## Orden de Implementación

```
Fase 1 (Carga)
    ↓
Fase 2 (Estadística + Split)
    ↓
Fase 3 (Clase RBF)
    ↓
Fase 4 (Entrenamiento iterativo)
    ↓
Fase 5 (Métricas + Gráficas)
```

Cada fase produce artefactos (DataFrames, arrays, archivos CSV/PNG) que son consumidos por la siguiente. El pipeline completo se ejecuta desde `main.py` con un único comando:

```bash
python main.py
```

---

## Librerías Python Requeridas

| Librería | Uso |
|---|---|
| `numpy` | Álgebra lineal, distancias, `lstsq` |
| `pandas` | Manejo de DataFrames y estadísticas |
| `scikit-learn` | Train/test split, métricas, matriz de confusión |
| `matplotlib` / `plotly` | Gráficas de resultados |
| `json` | Lectura de los archivos de datos |

---

## Criterios de Éxito

- [ ] Los 3 datasets se cargan y procesan sin errores
- [ ] La estadística descriptiva está completa para todas las variables
- [ ] El particionamiento respeta la proporción de clases (stratify)
- [ ] La red RBF converge (EG ≤ error_optimo) en al menos 2 iteraciones
- [ ] Se calculan las 5 métricas requeridas para los 3 datasets
- [ ] Se generan las gráficas YR vs YD, curva de convergencia y matriz de confusión
- [ ] El código corre con `python main.py` sin intervención manual

