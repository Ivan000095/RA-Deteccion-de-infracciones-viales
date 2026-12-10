# Detector de posibles infracciones viales con CNN

## 3.1 Problemática y aplicación

El proyecto de Fundamentos de Inteligencia Artificial busca apoyar la revisión de escenas de tránsito mediante fotografías. Una CNN entrenada clasifica la escena en cuatro categorías. YOLO11n, preentrenado, localiza vehículos, peatones, señales de alto y semáforos; OpenCV estima el color de cada semáforo. Flask presenta la predicción original y una decisión contextual que depende de ambos resultados. La presencia de un objeto o una predicción de una categoría no confirma que ocurrió una infracción. El sistema es un prototipo educativo, no una herramienta de sanción automática.

Clases de la CNN, en el orden de sus salidas: `crosswalk_violation`, `normal`, `red_light_violation`, `stop_violation`.

El análisis de video, la cámara y la delimitación manual de pasos peatonales se excluyeron del alcance actual. La CNN puede sugerir la categoría de paso peatonal, pero el detector actual no localiza los cruces.

## 3.2 Herramientas, librerías y frameworks

Los mínimos de instalación están en `requirements.txt`. En las pruebas locales se reportaron Python 3.13, TensorFlow 2.22.0 y PyTorch 2.15.0+cpu; las versiones exactas de las demás librerías deben registrarse desde el entorno de entrega (`python -m pip show flask keras ultralytics opencv-python numpy pillow matplotlib scikit-learn jupyter certifi`).

| Herramienta | Versión mínima declarada | Uso |
|---|---|---|
| Python | 3.11 o posterior, compatible con las dependencias | Lenguaje de la aplicación y entrenamiento |
| TensorFlow / Keras | TensorFlow >=2.15.0; Keras según TensorFlow | Entrenamiento, carga e inferencia CNN |
| Ultralytics | >=8.3.0 | Detección YOLO11n |
| PyTorch | Dependencia de Ultralytics | Motor de ejecución de YOLO |
| OpenCV | >=4.6.0 | Conversión HSV y componentes conectados |
| Flask | >=3.0.0 | Servidor y API HTTP |
| NumPy | >=1.26.0 | Tensores y probabilidades |
| Pillow | >=10.0.0 | Lectura, preparación y anotación de imágenes |
| Matplotlib | >=3.8.0 | Gráficas de entrenamiento |
| scikit-learn | >=1.4.0 | Métricas y matriz de confusión |
| Jupyter | >=1.0.0 | Notebook de entrenamiento |
| certifi | >=2024.2.2 | Certificados HTTPS |

HTML, CSS y JavaScript implementan la interfaz sin frameworks adicionales.

## 3.3 Modelo CNN y funcionamiento

### Datos y entrenamiento: versión 2

El conjunto experimental contiene 1,278 imágenes con etiquetas provisionales, después de revisar duplicados, conflictos de categoría y posibles coincidencias con fotografías externas. Se utilizaron pesos de clase para compensar el desequilibrio. Los detalles de procedencia, preparación y limitaciones están en [docs/entrenamiento_cnn_v2.md](docs/entrenamiento_cnn_v2.md).

| Partición | Paso peatonal | Normal | Semáforo rojo | Alto | Total |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 314 | 427 | 40 | 116 | 897 |
| Validación | 62 | 107 | 9 | 24 | 202 |
| Prueba interna | 60 | 88 | 9 | 22 | 179 |
| Total | 436 | 622 | 58 | 162 | 1278 |

Se entrenaron MobileNetV2 (20 épocas: 12 de cabecera y 8 de ajuste fino) y EfficientNetV2B2 (18 épocas: 12 de cabecera y 6 de ajuste fino) mediante transferencia de aprendizaje, Adam, batch de 16 y sparse categorical crossentropy. El ensamble no requiere entrenamiento adicional. El notebook actualizado es [training/train_cnn_v2.ipynb](training/train_cnn_v2.ipynb); las gráficas, matrices y métricas reportadas se conservan en `training/results/comparativa_v2/`. El dataset se conserva fuera de Git y debe facilitarse por separado según permisos y licencias.

### Arquitectura y comparación de clasificadores

Ambas redes reciben una imagen RGB de 260 × 260 × 3 en float32, rango 0–255. MobileNetV2 redimensiona internamente a 224 × 224 y escala a [-1, 1]; EfficientNetV2B2 usa su preprocesamiento incorporado. Cada rama utiliza GlobalAveragePooling2D, Dropout 0.30 y Dense con cuatro salidas softmax. El ensamble promedia las probabilidades clase por clase con pesos 50/50.

| Modelo v2 | Exactitud interna (179 imágenes) | F1 macro | Exactitud externa histórica (20 imágenes) | Tamaño (MiB) |
|---|---:|---:|---:|---:|
| MobileNetV2 | 97.21 % (174/179) | 0.913928 | 60 % (12/20) | 9.19 |
| EfficientNetV2B2 | 93.30 % (167/179) | 0.869540 | 55 % (11/20) | 34.64 |
| Ensamble | 94.97 % (170/179) | 0.892882 | 65 % (13/20) | 43.84 |

Se seleccionó **MobileNetV2 como clasificador predeterminado** por su menor latencia y tamaño, y por sus resultados internos. Se conserva EfficientNetV2B2 y el ensamble como alternativas. La evaluación externa histórica no es ciega; tampoco permite atribuir la exactitud interna al sistema híbrido ni garantizar generalización. Se requiere una evaluación independiente con etiquetas verificadas.

```mermaid
flowchart TD
    A[Imagen RGB 260 x 260] --> B[MobileNetV2: redimensionar a 224 x 224]
    B --> C[Extracción convolucional de características]
    C --> D[GlobalAveragePooling2D y Dropout]
    D --> E[Dense Softmax: cuatro probabilidades]
```

El archivo `traffic_cnn.keras` conserva el ensamble histórico original. Los nuevos archivos son `traffic_mobilenetv2.keras`, `traffic_efficientnetv2b2.keras` y `traffic_cnn_v2.keras`. El entrenamiento y las gráficas originales no corresponden a las métricas v2.

### Importación y análisis

La aplicación conserva la ruta `/predict`, la función `predict()` y la interfaz del proyecto original. Carga los pesos solo cuando los necesita y los conserva en memoria. No utiliza las rutas experimentales `/analyze` ni `/detect`. `application/app.py`, función `predict()`, llama a `tf.keras.models.load_model(MODEL_PATH, compile=False)` y a `model.predict(arr, verbose=0)`. El tamaño de entrada se obtiene de `model.input_shape` y se utiliza RGB float32 en el rango 0-255, con preprocesamiento interno del modelo.

`application/detector.py`, función `detect_objects()`, carga `YOLO(str(WEIGHTS))` y ejecuta `_model.predict(...)` con `imgsz=640` y confianza mínima 0.45. La función `estimate_light_state()` de `traffic_lights.py` recorta cada semáforo y estima su color mediante HSV; puede devolver un estado no determinado. Se contempla un centro amarillo por sobreexposición dentro de un halo rojo; colores separados similares siguen siendo ambiguos. Es una heurística experimental. `summarize()` combina la categoría sugerida por la CNN con los elementos detectados y determina la evaluación que se muestra como resultado principal. Las probabilidades y la categoría original permanecen intactas. Los umbrales 30 %, 50 % y margen de 10 puntos porcentuales son criterios experimentales, no calibración ni prueba de una infracción.

| Categoría de la CNN | Regla de evaluación contextual |
| --- | --- |
| Semáforo rojo | Vehículos y luz roja estimada: respaldo contextual; luces rojas y verdes/amarillas simultáneas: contexto ambiguo; sin vehículos o sin luz roja: evidencia insuficiente. |
| Señal de alto | Vehículos y señal de alto: respaldo contextual; si falta alguno: evidencia insuficiente. |
| Paso peatonal | No verificable por YOLO, que no localiza pasos peatonales. |
| Normal | Patrón sugerido, no ausencia de infracciones demostrada. |

La confianza inferior al 50 % o un margen inferior a 10 puntos prevalece sobre el respaldo contextual y produce una evaluación incierta (si la CNN ya rechazó la escena, permanece no identificada). El respaldo se refiere a la coexistencia de elementos, no a una asociación espacial o temporal comprobada. No se altera el `argmax`, ni se asigna la categoría normal por ausencia de detecciones. El JSON mantiene los campos originales de la CNN (`class`, `confidence`, `is_violation`, etc.); `is_violation` expresa únicamente una sugerencia neuronal. La decisión integrada está en `assessment.decision`, el respaldo en `assessment.context_support` y `assessment.verified_violation` es siempre `false`.

```mermaid
flowchart TD
    A[Seleccionar fotografía en index.html] --> B[POST /predict]
    B --> C[read_image: validar y convertir RGB]
    C --> D[detect_objects: YOLO]
    D --> E[estimate_light_state: HSV]
    E --> J{Vehículos o señales detectados?}
    J -->|Sí| F[predict: CNN]
    J -->|No| G
    E --> G[summarize: contexto]
    F --> G
    G --> H[annotate y jsonify]
    H --> I[Resultados en navegador]
```

Fragmentos centrales de `predict()` (se omiten validaciones, preparación de la imagen y manejo de errores):

```python
# Detección de objetos y prefiltro.
detections = detect_objects(image)
road_evidence = any(d["class"] != "person" for d in detections)

# Si road_evidence es False, se omite la CNN.

# Cuando se acepta la escena, se ejecuta la CNN seleccionada.
preds = model.predict(arr, verbose=0)[0]
top_idx = int(np.argmax(preds))

# Después de construir el diccionario cnn, se integra el contexto.
assessment = summarize(cnn, detections)
annotated = annotate(image, detections)
```

Cuando YOLO no detecta vehículos ni señales (incluidos semáforos), se omite la CNN y se informa evidencia insuficiente, sin probabilidades inventadas. Se retira el prefiltro auxiliar MobileNetV2 de ImageNet; MobileNetV2 entrenado se utiliza como clasificador predeterminado y también forma parte del ensamble v2. Este filtro puede omitir escenas válidas si YOLO no detecta sus elementos. La CNN analiza la imagen original, no los recuadros dibujados.

### Rendimiento y limitaciones

En las pruebas de Montiel, los tiempos medios de inferencia en CPU con `predict()` fueron 0.997 s para MobileNetV2, 5.786 s para EfficientNetV2B2 y 6.570 s para el ensamble v2. No incluyen YOLO, lectura de imágenes, Flask ni interfaz. En la laptop i5-12450H del desarrollo de la aplicación se observaron tiempos totales de 5.478 y 10.656 s con MobileNetV2, frente a 35.223 y 35.202 s con el ensamble v2 para las mismas dos fotografías. No son garantías de rendimiento. La carga inicial puede incrementar la latencia. Las pruebas externas muestran errores incluso con alta confianza; las reglas contextuales ayudan a expresar incertidumbre, pero no demuestran el comportamiento de los vehículos ni sustituyen una evaluación independiente.

## 3.4 Instalación y uso

Desde la raíz del repositorio en PowerShell, con una instalación funcional de Python compatible:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Comprueba que `models/traffic_mobilenetv2.keras` esté disponible y coloca `yolo11n.pt` dentro de `models/`. Los demás clasificadores se conservan como alternativas. Si falta YOLO, se puede obtener con Ultralytics (requiere internet):

```powershell
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
Move-Item .\yolo11n.pt .\models\yolo11n.pt
```

Iniciar la aplicación:

```powershell
.\.venv\Scripts\python.exe .\application\app.py
```

Abrir http://127.0.0.1:5051, seleccionar una foto JPEG, PNG o WebP y pulsar **Analizar Imagen**. Revisar las probabilidades, objetos, estados de semáforos y observaciones. La primera imagen puede tardar más por la carga de modelos.

Para probar el ensamble v2 como alternativa a MobileNetV2, ejecutar:

```powershell
$env:TRAFFIC_CNN_FILE = "traffic_cnn_v2.keras"
.\.venv\Scripts\python.exe .\application\app.py
```

Para regresar a MobileNetV2, retirar la variable `TRAFFIC_CNN_FILE` (`Remove-Item Env:TRAFFIC_CNN_FILE -ErrorAction SilentlyContinue`) y reiniciar Flask. No se modifica ningún peso al seleccionar un modelo.

Pruebas de la aplicación (las pruebas de integración simulan los modelos; no miden exactitud de IA):

```powershell
Push-Location application
& ..\.venv\Scripts\python.exe -m unittest discover -s tests
Pop-Location
```

### Consideraciones para la entrega académica

La documentación detallada, las métricas y el procedimiento de reproducción del entrenamiento están en [docs/entrenamiento_cnn_v2.md](docs/entrenamiento_cnn_v2.md). Para cerrar la entrega se requiere completar la evaluación independiente con fotografías nuevas y etiquetas verificadas, registrar las versiones exactas del entorno y presentar las gráficas correspondientes al entrenamiento v2. El prototipo no confirma infracciones ni sustituye una revisión humana.
