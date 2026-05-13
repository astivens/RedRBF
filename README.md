# 🧠 Proyecto Red Neuronal RBF - Instrucciones de Uso

Este proyecto implementa una Red Neuronal de Funciones de Base Radial (RBF) para la clasificación de datasets. El sistema procesa automáticamente la carga de datos, el cálculo de estadísticas, el entrenamiento iterativo y la generación de métricas y gráficas.

## 🚀 Opción 1: Ejecución con Docker (Recomendado)
Esta es la opción más sencilla ya que no requiere instalar Python ni librerías en tu sistema.

### Requisitos
- Tener instalado **Docker Desktop** para Windows. [Descargar aquí](https://www.docker.com/products/docker-desktop/).

### Pasos para ejecutar
1. Abre una terminal (PowerShell o CMD) en la carpeta del proyecto.
2. Ejecuta el siguiente comando:
   ```bash
   docker compose up --build
   ```
3. El sistema construirá la imagen, ejecutará el pipeline completo y se detendrá automáticamente al finalizar.
4. Los resultados (CSVs y gráficas) aparecerán en la carpeta `output/`.

---

## 🐍 Opción 2: Ejecución Local con Python
Si prefieres no usar Docker, puedes ejecutarlo directamente en Windows.

### Requisitos
- **Python 3.10 o superior** instalado.
- Asegúrate de marcar la opción **"Add Python to PATH"** durante la instalación.

### Pasos para ejecutar
1. Abre una terminal en la carpeta del proyecto.
2. Instala las librerías necesarias:
   ```bash
   pip install numpy pandas scikit-learn matplotlib
   ```
3. Ejecuta el programa principal:
   ```bash
   python main.py
   ```
4. Los resultados aparecerán en la carpeta `output/`.

## 📂 Estructura de Salida
Al finalizar, encontrarás lo siguiente en la carpeta `output/`:
- `estadisticas_ds1.csv`, `estadisticas_ds2.csv`, `estadisticas_ds3.csv`: Tablas con la media, std, min, max y mediana de cada dataset.
- `graficas_ds1/`, `graficas_ds2/`, `graficas_ds3/`: Carpetas con las gráficas de convergencia, matriz de confusión y comparativa YR vs YD.

## 🛠️ Detalles Técnicos
- **Algoritmo**: RBF con activación $\Omega^2 \ln(\Omega)$.
- **Estrategia**: One-vs-Rest (OvR) para clasificación multiclase.
- **Validación**: Split estratificado 80/10/10.
- **Criterio de Parada**: Error General (EG) $\le 0.10$ en el conjunto de validación.
# RedRBF
