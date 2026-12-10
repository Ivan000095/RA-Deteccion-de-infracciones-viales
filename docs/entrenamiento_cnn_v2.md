# Entrenamiento y evaluación de CNN v2

**Proyecto:** Clasificación de posibles infracciones viales mediante imágenes  
**Responsable del entrenamiento:** Cristian Gabriel Montiel Torres  
**Rama:** `feature/entrenamiento-cnn`  
**Fecha del experimento:** 10 de diciembre de 2026

## 1. Objetivo y alcance

Mejorar el entrenamiento de las CNN EfficientNetV2B2 y MobileNetV2, conservar el ensamble y comparar su exactitud, pérdida, precisión, recall, F1, tamaño y latencia. La aplicación final recibe fotografías; no se contempla procesamiento de video. YOLO11n se utiliza como complemento visual de la clasificación, no como confirmación de una infracción. El piloto local se mantiene separado de la aplicación principal.

## 2. Preparación de datos

Se recuperaron 1,708 imágenes del conjunto anterior, de las cuales 349 eran copias exactas adicionales. Se conservaron 1,359 para revisión. Se recopilaron fuentes complementarias, se aplicaron detecciones YOLO como criterio de prioridad visual y se consolidaron 3,277 candidatas, además de 20 fotografías externas históricas. El inventario registró 2,011 pares perceptualmente similares, 20 grupos con conflictos de categoría y dos candidatas con posible solapamiento externo. Se excluyeron conflictos, coincidencias con pruebas externas, imágenes sin contexto suficiente y duplicados adicionales. Se mantuvieron juntos los grupos de origen conocidos al repartir las particiones.

El ZIP final se llamó `dataset_experimental_20261210_090657.zip`. Contiene `train`, `val`, `test`, `manifest.csv` y `metadata.json`. Todas las 1,278 etiquetas son provisionales. El script seleccionó principalmente candidatas de prioridad alta del dataset anterior, Roboflow y escenas normales de JAAD; no incorporó por defecto fotogramas ambiguos de RunningRedlight, solapamientos geométricos de Crosswalk v2 ni eventos de JAAD/Zenodo sin confirmar.

| Clase | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| crosswalk_violation | 314 | 62 | 60 | 436 |
| normal | 427 | 107 | 88 | 622 |
| red_light_violation | 40 | 9 | 9 | 58 |
| stop_violation | 116 | 24 | 22 | 162 |
| Total | 897 | 202 | 179 | 1278 |

Fuentes consultadas durante la recopilación:

- Dataset anterior proporcionado por un integrante del equipo; procedencia y permisos de algunas imágenes pendientes de comprobar.
- JAAD: https://github.com/ykotseruba/JAAD (rama JAAD_2.0).
- Roboflow Reported: https://universe.roboflow.com/cars-i10ps/reported/dataset/11 (verificar slug exacto con el `data.yaml` local y licencia CC BY 4.0 indicada allí).
- Otras fuentes exploradas, no necesariamente incluidas en el ZIP final: RunningRedlight, Crosswalk académico, PIE (https://github.com/aras62/PIE), Crosswalk v2 y Zenodo (https://zenodo.org/records/14041920).

El manifiesto del ZIP es la referencia para comprobar la procedencia de cada imagen efectivamente seleccionada. Los datos se conservan fuera de Git; entregar el ZIP al equipo por un canal autorizado y registrar su ubicación. No publicar imágenes de procedencia o licencia sin verificar. La independencia entre cámaras o escenas de origen desconocido no está garantizada y el hashing perceptual no detecta todas las similitudes.

## 3. Arquitectura y entrenamiento

Se entrenaron dos clasificadores con pesos iniciales ImageNet, sin la capa de clasificación original. Ambos reciben RGB de 260 × 260 × 3 en float32, rango 0–255. MobileNetV2 redimensiona a 224 × 224 y escala internamente a [-1, 1]; EfficientNetV2B2 conserva 260 × 260 y su preprocesamiento incorporado. Cada rama usa GlobalAveragePooling2D, Dropout 0.30 y Dense de 4 unidades con softmax. El ensamble promedia las probabilidades de ambas ramas con pesos 50/50, sin un tercer entrenamiento.

| Configuración | Valor |
|---|---|
| Entorno | Google Colab, Tesla T4, TensorFlow 2.21.0 |
| Batch | 16 |
| Optimizador | Adam |
| Pérdida | Sparse categorical crossentropy |
| Learning rate de cabecera | 0.0003 |
| Learning rate de fine-tuning | 0.00001 |
| EarlyStopping | paciencia 3, monitor val_loss |
| ReduceLROnPlateau | factor 0.5, paciencia 2 |
| Aumento | contraste 0.10 y brillo 0.07, solo en train |
| Pesos de clase (orden de salida) | 0.7142, 0.5252, 5.6063, 1.9332 |
| Fine-tuning | últimas 30 capas MobileNetV2 / 40 EfficientNetV2B2, excepto BatchNormalization |

El aumento se aplica al pipeline de entrenamiento, fuera de los modelos exportados. Se verificó que con `training=False` no modifica la entrada. Se guardaron los pesos correspondientes a la menor pérdida de validación entre las dos etapas. La corrección de exportación del notebook eliminó la estructura de salida anidada sin cambiar las predicciones de las ramas; conservar la copia corregida descargada de Colab.

| Modelo | Épocas cabecera | Fine-tuning | Total | Accuracy train final | Accuracy val final | Mejor val loss |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 12 | 8 | 20 | 99.11% | 96.53% | 0.1304 |
| EfficientNetV2B2 | 12 | 6 | 18 | 94.98% | 90.59% | 0.2783 |
| Ensamble | — | — | 0 adicionales | — | — | — |

## 4. Evaluación interna

Los tres modelos se evaluaron sobre las mismas 179 imágenes de prueba. Precision, recall y F1 son promedios macro de las cuatro clases.

| Métrica | MobileNetV2 | EfficientNetV2B2 | Ensamble |
|---|---:|---:|---:|
| Accuracy | 97.21% | 93.30% | 94.97% |
| Loss | 0.079828 | 0.184548 | 0.110166 |
| Precision macro | 0.910254 | 0.841741 | 0.867871 |
| Recall macro | 0.918876 | 0.931124 | 0.940972 |
| F1 macro | 0.913928 | 0.869540 | 0.892882 |
| Aciertos / 179 | 174 | 167 | 170 |
| Parámetros | 2263108 | 8775010 | 11038118 |
| Peso (MiB) | 9.194944 | 34.643757 | 43.842231 |

Aciertos por clase (orden de salida): MobileNetV2 60/60, 87/88, 7/9, 20/22; EfficientNetV2B2 59/60, 79/88, 8/9, 21/22; ensamble 60/60, 81/88, 8/9, 21/22. Los reportes CSV de clases y matrices de confusión contienen el detalle de la evaluación.

## 5. Rendimiento

Benchmark sobre 30 imágenes de prueba previamente procesadas, cinco calentamientos y una imagen por inferencia. Se midió la primera ejecución por separado. Los tiempos no incluyen lectura, YOLO, Flask ni interfaz. GPU en Colab (Tesla T4) y CPU en Windows (TensorFlow 2.22.0, ASUS TUF F16); no son el mismo dispositivo.

| Tiempo medio | MobileNetV2 | EfficientNetV2B2 | Ensamble |
|---|---:|---:|---:|
| GPU, tf.function (ms) | 7.535 | 12.241 | 17.264 |
| CPU, tf.function (ms) | 1005.005 | 5622.695 | 6386.593 |
| CPU, predict (ms) | 996.871 | 5786.464 | 6569.822 |
| Primera inferencia GPU (ms) | 1612.709 | 3770.382 | 5385.363 |
| P95 GPU (ms) | 7.862 | 13.194 | 19.313 |

MobileNetV2 es aproximadamente 6.35 veces más rápida que el ensamble en CPU con tf.function y su archivo pesa un 79.03% menos. Se propone como modelo predeterminado experimental, sin eliminar las alternativas.

## 6. Evaluación externa histórica

Veinte fotografías conocidas, cinco por clase. No constituyen una prueba ciega ni una estimación robusta de exactitud real.

| Clase | MobileNetV2 | EfficientNetV2B2 | Ensamble |
|---|---:|---:|---:|
| Peatonal | 5/5 | 5/5 | 5/5 |
| Normal | 1/5 | 0/5 | 0/5 |
| Rojo | 3/5 | 4/5 | 4/5 |
| STOP | 3/5 | 2/5 | 4/5 |
| Total | 12/20 (60%) | 11/20 (55%) | 13/20 (65%) |

El modelo original había obtenido 25% en la evaluación histórica desde la aplicación; el nuevo benchmark usa argmax sin el umbral de la aplicación antigua, por lo que no es una comparación estrictamente equivalente. El principal problema sigue siendo el tráfico normal confundido con infracciones. El resultado interno no equivale a exactitud real de detección de infracciones.

## 7. Experimentos con YOLO y OpenCV

Se evaluaron umbral orientativo de 50% para CNN, YOLO COCO con confianza 25%, y análisis HSV de luces. En MobileNetV2:

| Estrategia | Aciertos | Errores emitidos | Abstenciones | Falsas alertas en 5 normales |
|---|---:|---:|---:|---:|
| CNN original | 12 | 8 | 0 | 4 |
| Solo umbral | 11 | 5 | 4 | 1 |
| CNN + YOLO + umbral | 9 | 5 | 6 | 1 |
| CNN + YOLO + HSV + umbral | 9 | 5 | 6 | 1 |

Los filtros no mejoraron la concordancia global. Se decidió utilizar YOLO como complemento visual, sin cambiar automáticamente la clase CNN. YOLO COCO no distingue colores de semáforo ni incluye la clase paso peatonal. Una fotografía no permite verificar que un vehículo se detuvo antes de una señal STOP ni necesariamente que cruzó una línea durante una fase roja. El sistema es un prototipo académico para posibles infracciones, no una herramienta de sanción.

Las fotografías seleccionadas para exposición son casos de demostración previamente probados, no una evaluación independiente. Se requiere un conjunto nuevo con etiquetas verificadas para medir la generalización.

## 8. Archivos e integración

- `models/traffic_cnn.keras`: modelo original, conservar sin sobrescribir.
- `models/traffic_mobilenetv2.keras`: modelo ligero propuesto.
- `models/traffic_efficientnetv2b2.keras`: alternativa independiente.
- `models/traffic_cnn_v2.keras`: ensamble nuevo.
- `training/train_cnn_v2.ipynb`: notebook final corregido de Colab.
- `training/scripts/`: preparación de datos, auditorías, benchmarks y piloto.
- `training/results/comparativa_v2/`: métricas, gráficas, diagramas y configuración (sin duplicar los modelos).

Contrato de inferencia: RGB 260 × 260, float32, rango [0,255], lote de una imagen. La salida es un tensor (None,4). Orden de clases: `crosswalk_violation`, `normal`, `red_light_violation`, `stop_violation`. No aplicar una segunda normalización. Cargar con `compile=False`, llamar con `training=False` y conservar el modelo en memoria. Ejemplo:

```python
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

model = tf.keras.models.load_model(
    Path('models/traffic_mobilenetv2.keras'), compile=False
)
with Image.open('foto.jpg') as im:
    im = ImageOps.exif_transpose(im).convert('RGB')
    im = im.resize((260, 260), Image.Resampling.LANCZOS)
    x = np.asarray(im, dtype=np.float32)[None, ...]
p = model(x, training=False).numpy()[0]
```

Piloto local separado de `app.py` (PowerShell con el entorno TensorFlow activo):

```powershell
python .\training\scripts\probar_integracion_cnn_yolo.py --models .\models --yolo-python "C:\Proyectos\entorno_yolo\Scripts\python.exe"
```

Requiere Flask, TensorFlow, NumPy y Pillow en el entorno principal, y PyTorch, Ultralytics, OpenCV, Pillow y NumPy en el entorno YOLO. Los pesos YOLO se encuentran por defecto en `~/rf/yolo/yolo11n.pt`; se puede indicar otra ruta con `--weights`. Abrir http://127.0.0.1:5051. Las rutas de entornos son configurables y deben adaptarse a cada equipo. La integración definitiva con Flask, YOLO e interfaz corresponde a Rodrigo. No se modificó `app.py` en esta entrega.

## 9. Reproducibilidad

Con el ZIP experimental disponible localmente en `training/data/processed/`, subirlo a `Mi unidad/CNN_Infracciones_V2/` y ejecutar el notebook final en Colab con GPU. Ajustar la ruta BASE y las épocas si se requiere reproducir el experimento (12 y 8). Conservar `config.json`, `dataset_counts.csv`, `dataset_metadata.json`, historiales, diagramas, matrices de confusión, reportes por clase y `benchmark_images.json`. Para repetir el benchmark Windows usar el script `benchmark_cnn_windows.py` y el argumento `--run` apuntando a una carpeta con los CSV del experimento y una subcarpeta `models` con los tres archivos (la carpeta local original de resultados conserva esta estructura). No se garantiza igualdad bit a bit entre dispositivos o versiones de librerías.
