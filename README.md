# Detector de Infracciones de Tránsito con CNN (RA-CV)

## 3.1 Descripción de la problemática y de la aplicación

Las infracciones de tránsito en zonas urbanas —como pasarse la luz roja del semáforo, ignorar señales de alto (Stop) o invadir pasos peatonales— representan un riesgo constante para peatones y conductores. La supervisión manual mediante cámaras o agentes resulta costosa y propensa a errores humanos.

**Aplicación desarrollada:** Se implementó una aplicación web en **Flask** que utiliza una **Red Neuronal Convolucional (CNN)** entrenada en TensorFlow/Keras para clasificar imágenes de tráfico en cuatro categorías:
1. `stop_violation` — Saltarse la señal de Stop.
2. `red_light_violation` — Pasarse el semáforo en rojo.
3. `crosswalk_violation` — Invasión de paso peatonal.
4. `normal` — Tráfico normal (sin infracción).

El usuario puede subir una imagen desde el navegador y obtener al instante el diagnóstico, el nivel de confianza y el desglose de probabilidades por clase, además de visualizar las predicciones en tiempo real en la consola del servidor.

---

## 3.2 Herramientas, librerías y Frameworks empleados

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

## 3.3 Descripción del modelo CNN

### Cantidad de datos de entrenamiento, validación y pruebas
Las imágenes fueron preprocesadas a formato RGB de `224x224` píxeles y divididas en tres conjuntos independientes:
- **Entrenamiento (`train`):** 2,086 imágenes (`crosswalk_violation`: 788, `red_light_violation`: 560, `stop_violation`: 560, `normal`: 178).
- **Validación (`val`):** 463 imágenes (`crosswalk_violation`: 216, `red_light_violation`: 120, `stop_violation`: 120, `normal`: 7).
- **Pruebas (`test`):** 510 imágenes no vistas durante el entrenamiento (`crosswalk_violation`: 258, `red_light_violation`: 120, `stop_violation`: 120, `normal`: 12).

### Diseño de la CNN (Diagrama de capas)
La arquitectura secuencial (`traffic_violation_cnn`) consta de:
```text
Input (224x224x3)
  └─> Data Augmentation (RandomFlip, RandomRotation, RandomZoom, RandomContrast)
  └─> Rescaling (1/255)
  └─> Conv2D (32 filtros, 3x3, ReLU) -> BatchNormalization -> MaxPooling2D (2x2)
  └─> Conv2D (64 filtros, 3x3, ReLU) -> BatchNormalization -> MaxPooling2D (2x2)
  └─> Conv2D (128 filtros, 3x3, ReLU) -> BatchNormalization -> MaxPooling2D (2x2)
  └─> Conv2D (256 filtros, 3x3, ReLU) -> BatchNormalization -> MaxPooling2D (2x2)
  └─> GlobalAveragePooling2D
  └─> Dropout (0.4) -> Dense (128, ReLU) -> Dropout (0.3)
  └─> Dense (4, Softmax) -> [crosswalk_violation, normal, red_light_violation, stop_violation]
```

### Épocas de entrenamiento
Se configuró un máximo de **25 épocas** con optimizador `Adam` (`lr=1e-3`) y función de pérdida `categorical_crossentropy`, utilizando `EarlyStopping` (paciencia de 5 épocas monitoreando `val_loss`) y `ReduceLROnPlateau` para detener el entrenamiento automáticamente en el punto óptimo de menor error sin sobreajuste.
