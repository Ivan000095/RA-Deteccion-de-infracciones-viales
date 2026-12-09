# Detector de infracciones viales con CNN

## 3.1 Descripción de la problemática y de la aplicación

El proyecto identifica infracciones de tránsito en imágenes urbanas. Se consideran cuatro clases: invasión del paso peatonal, avance con semáforo rojo, no respetar una señal de alto y tráfico normal.

La aplicación web está desarrollada con Flask. El usuario carga una imagen desde el navegador; la aplicación la procesa, ejecuta el modelo TensorFlow/Keras y muestra la clase predicha, su confianza y las probabilidades de las cuatro clases.

## 3.2 Herramientas, librerías y frameworks empleados

Las versiones indicadas son las especificadas en `requirements.txt` (mínimos requeridos).

| Herramienta | Versión | Uso |
| --- | --- | --- |
| Python | 3.11 o posterior | Lenguaje del entrenamiento y la aplicación |
| TensorFlow / Keras | `>=2.15.0` | Construcción, entrenamiento, evaluación, exportación y carga del modelo |
| Jupyter | `>=1.0.0` | Notebook principal de entrenamiento |
| NumPy | `>=1.26.0` | Arreglos de imágenes y probabilidades |
| Pillow | `>=10.0.0` | Lectura, conversión RGB y redimensionamiento de imágenes |
| Matplotlib | `>=3.8.0` | Gráficas de error y precisión por época |
| scikit-learn | `>=1.4.0` | Reporte de clasificación y matriz de confusión |
| Flask | `>=3.0.0` | Servidor web y ruta `/predict` |
| certifi | `>=2024.2.2` | Certificados TLS para las conexiones HTTPS de Python |

## 3.3 Descripción del modelo CNN

### Datos de entrenamiento y prueba

El conjunto procesado contiene imágenes RGB redimensionadas a `260 × 260` y separadas por clase y partición:

| Partición | Paso peatonal | Normal | Semáforo rojo | STOP | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entrenamiento | 331 | 340 | 267 | 364 | 1,302 |
| Validación | 41 | 69 | 24 | 69 | 203 |
| Prueba interna | 40 | 69 | 25 | 69 | 203 |

Las imágenes de `test` no se usan para actualizar los pesos. La evaluación adicional de 12 imágenes externas obtuvo 12/12 etiquetas correctas; ese grupo se utilizó para calibrar el modelo, por lo que no se presenta como una prueba independiente.

### Diseño y creación de la CNN

El diagrama detallado de la CNN base se restauró como referencia principal de las capas convolucionales: cuatro bloques `Conv2D + BatchNormalization + MaxPooling`, seguidos de `GlobalAveragePooling`, capa densa y salida Softmax de cuatro clases.

![Diagrama detallado de la CNN base](docs/diagrama_cnn_detallado.png)

El modelo exportado que utiliza actualmente la aplicación es un ensamble de dos ramas preentrenadas. Su estructura completa está representada por separado en el siguiente diagrama.

El modelo final combina dos ramas convolucionales preentrenadas en ImageNet: EfficientNetV2B2 procesa la imagen a `260 × 260` y MobileNetV2 la procesa a `224 × 224`. Cada rama produce cuatro probabilidades; una capa de promedio genera la predicción final. El diagrama de capas está en [docs/diagrama_cnn.png](docs/diagrama_cnn.png).

El notebook principal, [train_cnn.ipynb](train_cnn.ipynb), carga las particiones, crea las dos ramas, aplica aumento de datos, entrena con pesos por clase y detiene cada fase si la pérdida de validación deja de mejorar. Se usan hasta 8 épocas para entrenar cada cabeza y hasta 8 épocas de ajuste fino, con EarlyStopping.

### Gráficas y evaluación

El notebook genera gráficas de pérdida y precisión por época en `docs/images/`, además del reporte y la matriz de confusión del conjunto de prueba. Las gráficas actuales se incluyen aquí:

![Pérdida por época](docs/images/training_loss.png)

![Precisión por época](docs/images/training_accuracy.png)

![Matriz de confusión](docs/images/confusion_matrix.png)

### Importación y exportación del modelo

El notebook exporta el modelo completo en formato Keras `.keras` a `models/traffic_cnn.keras`. La aplicación carga ese único archivo al iniciar:

```python
def cargar_modelo(ruta_modelo):
    return tf.keras.models.load_model(ruta_modelo)
```

### Funcionamiento de la aplicación

```mermaid
flowchart LR
    A[Usuario carga imagen] --> B[Flask recibe archivo]
    B --> C[Validación y conversión a RGB]
    C --> D[Redimensionamiento a 260 × 260]
    D --> E[Modelo CNN]
    E --> F[Probabilidades por clase]
    F --> G[Resultado y confianza en navegador]
```

La predicción que utiliza la ruta web realiza estos pasos:

```python
def predecir_imagen(modelo, imagen):
    imagen = imagen.convert("RGB").resize((260, 260))
    lote = np.expand_dims(np.asarray(imagen, dtype=np.float32), axis=0)
    probabilidades = modelo.predict(lote, verbose=0)[0]
    indice = int(np.argmax(probabilidades))
    return CLASS_NAMES[indice], probabilidades
```

Para ejecutar la aplicación, instala `requirements.txt` y ejecuta `app.py` desde la raíz del proyecto. La interfaz queda disponible en `http://127.0.0.1:5050`.
