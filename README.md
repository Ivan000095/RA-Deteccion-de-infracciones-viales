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

### Datos y entrenamiento: versión original

Las cantidades siguientes proceden del README original del proyecto y son una referencia histórica; no se verificó de nuevo el dataset, que no estaba incluido en el ZIP revisado. Deben sustituirse por los resultados reales de la versión final de entrenamiento de Montiel si se utiliza su modelo.

| Partición | Paso peatonal | Normal | Semáforo rojo | Alto | Total |
|---|---:|---:|---:|---:|---:|
| Entrenamiento | 331 | 340 | 267 | 364 | 1302 |
| Validación | 41 | 69 | 24 | 69 | 203 |
| Prueba interna | 40 | 69 | 25 | 69 | 203 |
| Total | 412 | 478 | 316 | 502 | 1708 |

El notebook original define hasta 8 épocas de entrenamiento de cada cabeza y hasta 8 de ajuste fino por rama, con EarlyStopping. Estos son máximos configurados, no un registro de las épocas efectivamente ejecutadas. El grupo externo de 12 imágenes mencionado en el README anterior se usó para calibración y no constituye una prueba independiente. La versión final debe incluir imágenes de prueba diferentes, métricas verificadas, historial de entrenamiento y gráficas de pérdida frente a épocas.

### Diseño del modelo original

La CNN original combina EfficientNetV2B2 (entrada 260 x 260) y MobileNetV2 (224 x 224 dentro del ensamble), ambas con pesos iniciales de ImageNet y cabezas de clasificación de cuatro clases. Cada rama incluye aumento de datos, extracción de características convolucionales, pooling, capas densas, Dropout y salida Softmax. `Average` promedia las cuatro probabilidades de ambas ramas.

```mermaid
flowchart TD
    A[Imagen RGB 260 x 260] --> B[EfficientNetV2B2]
    A --> C[Redimensionar a 224 x 224]
    C --> D[MobileNetV2]
    B --> E[Pooling, capas densas y Softmax]
    D --> F[Pooling, capas densas y Softmax]
    E --> G[Average: cuatro probabilidades]
    F --> G
```

Diagrama original: [docs/diagrama_cnn.png](docs/diagrama_cnn.png). El diagrama de una CNN base anterior no debe confundirse con el ensamble exportado. Las gráficas existentes en `docs/images/` son evidencias previas y deben cotejarse con el modelo y el historial correspondientes antes de la entrega:

- [Pérdida](docs/images/training_loss.png)
- [Exactitud](docs/images/training_accuracy.png)
- [Matriz de confusión](docs/images/confusion_matrix.png)

El notebook de entrenamiento es `train_cnn.ipynb` (debe quedar en `training/` al cerrar la integración). En él, `crear_rama_efficientnet()` y `crear_rama_mobilenet()` construyen las ramas, `entrenar_rama()` usa `model.fit()`, `crear_ensamble()` promedia las salidas y `exportar_modelo()` guarda el archivo `.keras`. La versión original define `guardar_graficas()`; el notebook final debe ejecutarla y guardar la evaluación correspondiente.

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

# Cuando se acepta la escena, se ejecuta la CNN original.
preds = model.predict(arr, verbose=0)[0]
top_idx = int(np.argmax(preds))

# Después de construir el diccionario cnn, se integra el contexto.
assessment = summarize(cnn, detections)
annotated = annotate(image, detections)
```

Cuando YOLO no detecta vehículos ni señales (incluidos semáforos), se omite la CNN y se informa evidencia insuficiente, sin probabilidades inventadas. Se retira el prefiltro auxiliar MobileNetV2 de ImageNet; el MobileNetV2 entrenado del ensamble permanece intacto. Este filtro puede omitir escenas válidas si YOLO no detecta sus elementos. La CNN analiza la imagen original, no los recuadros dibujados.

### Rendimiento y limitaciones

En la laptop de prueba, con i5-12450H y ejecución CPU, la mediana de Keras predict fue aproximadamente 10.6–11.2 s por imagen en varios ensayos; YOLO con modelos en memoria tardó alrededor de 0.06–0.09 s en la fotografía de diagnóstico. Estos son tiempos observados, no garantías de rendimiento. La conversión experimental a TensorFlow Lite no se completó y no es parte de esta versión. Las métricas finales de clasificación y el rendimiento del nuevo modelo están pendientes de la evaluación del entrenamiento de Montiel.

## 3.4 Instalación y uso

Desde la raíz del repositorio en PowerShell, con una instalación funcional de Python compatible:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Coloca `traffic_cnn.keras` y `yolo11n.pt` dentro de `models/`. Si falta YOLO, se puede obtener con Ultralytics (requiere internet):

```powershell
.\.venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
Move-Item .\yolo11n.pt .\models\yolo11n.pt
```

Iniciar la aplicación:

```powershell
.\.venv\Scripts\python.exe .\application\app.py
```

Abrir http://127.0.0.1:5051, seleccionar una foto JPEG, PNG o WebP y pulsar **Analizar Imagen**. Revisar las probabilidades, objetos, estados de semáforos y observaciones. La primera imagen puede tardar más por la carga de modelos.

Para probar un modelo de Montiel sin reemplazar el original, verificar primero que conserva la entrada RGB float32 0–255 y las cuatro clases en el orden indicado. Guardarlo como `models/traffic_cnn_v2.keras` y ejecutar:

```powershell
$env:TRAFFIC_CNN_FILE = "traffic_cnn_v2.keras"
.\.venv\Scripts\python.exe .\application\app.py
```

Para regresar al modelo anterior, retirar la variable `TRAFFIC_CNN_FILE` y reiniciar Flask. No se modifica ningún peso al seleccionar un modelo.

Pruebas de la aplicación (las pruebas de integración simulan los modelos; no miden exactitud de IA):

```powershell
Push-Location application
& ..\.venv\Scripts\python.exe -m unittest discover -s tests
Pop-Location
```

### Pendientes de la entrega académica

Integrar el entrenamiento final sin sobrescribir el modelo original; registrar versiones exactas, número real de imágenes y épocas, gráficas, métricas independientes y diagrama correspondiente; incluir dataset o entregarlo aparte según tamaño y licencia; separar el notebook en `training/` cuando se fusionen las ramas y actualizar sus rutas; preparar presentación PDF coherente con la versión que se entregue. No presentar los datos históricos como resultados del nuevo modelo.
