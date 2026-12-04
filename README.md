# Detector de Infracciones de Tránsito con CNN (RA-CV)

## Descripción de la problemática y de la aplicación

Las infracciones de tránsito en zonas urbanas —como pasarse la luz roja del semáforo, ignorar señales de alto (Stop) o invadir pasos peatonales— representan un riesgo constante para peatones y conductores. La supervisión manual mediante cámaras o agentes resulta costosa y propensa a errores humanos.

**Aplicación desarrollada:** Se implementó una aplicación web en **Flask** que utiliza una **Red Neuronal Convolucional (CNN)** entrenada en TensorFlow/Keras para clasificar imágenes de tráfico en cuatro categorías:
1. `stop_violation` — Saltarse la señal de Stop.
2. `red_light_violation` — Pasarse el semáforo en rojo.
3. `crosswalk_violation` — Invasión de paso peatonal.
4. `normal` — Tráfico normal (sin infracción).

El usuario puede subir una imagen desde el navegador y obtener al instante el diagnóstico, el nivel de confianza y el desglose de probabilidades por clase, además de visualizar las predicciones en tiempo real en la consola del servidor.

---

## Herramientas, librerías y Frameworks empleados

| Herramienta / Librería | Versión | Uso en el proyecto |
| :--- | :--- | :--- |
| **Python** | 3.11+ / 3.14 | Lenguaje principal para procesamiento de datos, entrenamiento y servidor web. |
| **TensorFlow / Keras** | >= 2.15.0 | Diseño, entrenamiento, evaluación y exportación (`.keras`) de la Red Neuronal Convolucional. |
| **NumPy** | >= 1.26.0 | Manipulación de arreglos numéricos y tensores de imágenes. |
| **Pillow (PIL)** | >= 10.0.0 | Carga, conversión a RGB y redimensionamiento de imágenes a `224x224`. |
| **Matplotlib** | >= 3.8.0 | Generación de gráficas de pérdida (*loss*), precisión (*accuracy*), matriz de confusión y diagrama de la CNN. |
| **scikit-learn** | >= 1.4.0 | Cálculo del reporte de clasificación y matriz de confusión en el conjunto de prueba. |
| **Flask** | >= 3.0.0 | Desarrollo del servidor web y API `/predict` para utilizar el modelo desde el navegador. |
| **Jupyter Notebook** | — | Documentación y ejecución interactiva del flujo completo de entrenamiento (`train_cnn.ipynb`). |

---

## Descripción del modelo CNN

### Cantidad de datos de entrenamiento, validación y pruebas
Las imágenes fueron preprocesadas a formato RGB de `224x224` píxeles y divididas en tres conjuntos independientes:
- **Entrenamiento (`train`):** 2,086 imágenes (`crosswalk_violation`: 788, `red_light_violation`: 560, `stop_violation`: 560, `normal`: 178).
- **Validación (`val`):** 463 imágenes (`crosswalk_violation`: 216, `red_light_violation`: 120, `stop_violation`: 120, `normal`: 7).
- **Pruebas (`test`):** 510 imágenes no vistas durante el entrenamiento (`crosswalk_violation`: 258, `red_light_violation`: 120, `stop_violation`: 120, `normal`: 12).

### Diseño de la CNN (Diagrama de capas)

```text
  Imagen         Conv2D+BN      MaxPool       Conv2D+BN      MaxPool       Conv2D+BN      MaxPool       Conv2D+BN      MaxPool      GlobalAvgPool    Dense (128)     Salida (4)
                 32 filtros     2x2, s=2      64 filtros     2x2, s=2      128 filtros    2x2, s=2      256 filtros    2x2, s=2
  +-------+      +-------+                    +------+                     +-----+                      +----+
  |       |      |       |+     +------+      |      |+      +-----+       |     |+       +----+        |    |+      +---+          (o)───┐         (o)─┐          (o) crosswalk
  |  RGB  | ───> | ReLU  || ──> |      |+ ──> | ReLU || ───> |     |+ ───> |ReLU || ────> |    |+ ────> |ReLU|| ───> |   | ───┐     (o)───┼───────> (o)─┼────────> (o) normal
  |       |      |  3x3  ||     |      ||     | 3x3  ||      |     ||      | 3x3 ||       |    ||       |3x3 ||      |256| ───┼───> (o)───┼───────> (o)─┼────────> (o) red_light
  +-------+      +-------+|     +------+|     +------+|      +-----+|      +-----+|       +----+|       +----+|      +---+ ───┘     (o)───┘         (o)─┘          (o) stop
                  +-------+      +------+      +------+       +-----+       +-----+        +----+        +----+       ...            ...             ...
 224x224x3       224x224x32     112x112x32    112x112x64     56x56x64      56x56x128      28x28x128     28x28x256    14x14x256       256           ReLU          Softmax
(150,528)                                                                                                                                         Dropout(0.3)
```

La arquitectura secuencial (`traffic_violation_cnn`) recibe imágenes RGB de `224 x 224 x 3` (**150,528 valores de entrada** correspondientes a los píxeles en los 3 canales de color) y está compuesta por:

1. **Preprocesamiento y Data Augmentation:**
   - `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.1)` y `RandomContrast(0.1)`.
   - `Rescaling(1/255)` para normalizar los píxeles al rango `[0, 1]`.
2. **Bloques Convolucionales (Extracción de características):**
   - **Bloque 1:** `Conv2D(32 filtros, kernel=3x3, stride=1, padding="same", activación="ReLU")` → `BatchNormalization` → `MaxPooling2D(pool=2x2, stride=2)` → salida `112 x 112 x 32`.
   - **Bloque 2:** `Conv2D(64 filtros, kernel=3x3, stride=1, padding="same", activación="ReLU")` → `BatchNormalization` → `MaxPooling2D(pool=2x2, stride=2)` → salida `56 x 56 x 64`.
   - **Bloque 3:** `Conv2D(128 filtros, kernel=3x3, stride=1, padding="same", activación="ReLU")` → `BatchNormalization` → `MaxPooling2D(pool=2x2, stride=2)` → salida `28 x 28 x 128`.
   - **Bloque 4:** `Conv2D(256 filtros, kernel=3x3, stride=1, padding="same", activación="ReLU")` → `BatchNormalization` → `MaxPooling2D(pool=2x2, stride=2)` → salida `14 x 14 x 256`.
3. **Clasificador (Capas Densas):**
   - `GlobalAveragePooling2D`: reduce los mapas de `14 x 14 x 256` a un vector de **256 neuronas**.
   - `Dropout(0.4)` para evitar sobreajuste.
   - `Dense(128 neuronas, activación="ReLU")` → `Dropout(0.3)`.
   - **Capa de salida:** `Dense(4 neuronas, activación="Softmax")` que entrega la probabilidad para cada clase (`crosswalk_violation`, `normal`, `red_light_violation`, `stop_violation`).

### Épocas de entrenamiento
Se configuró un máximo de **25 épocas** con optimizador `Adam` (`lr=1e-3`) y función de pérdida `categorical_crossentropy`, utilizando `EarlyStopping` (paciencia de 5 épocas monitoreando `val_loss`) y `ReduceLROnPlateau` para detener el entrenamiento automáticamente en el punto óptimo de menor error sin sobreajuste.
