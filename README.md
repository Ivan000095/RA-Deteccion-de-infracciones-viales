# Detector de infracciones viales

Aplicación web Flask que clasifica imágenes de tráfico con TensorFlow/Keras:

| Clase | Descripción |
| --- | --- |
| `crosswalk_violation` | Vehículo que invade un paso peatonal |
| `normal` | Tráfico sin infracción visible |
| `red_light_violation` | Infracción de semáforo rojo |
| `stop_violation` | Infracción de señal de alto |

## Modelo

La aplicación carga el ensamble autocontenido [models/traffic_cnn.keras](models/traffic_cnn.keras). Recibe imágenes RGB de `260 × 260` y promedia las probabilidades de dos ramas: EfficientNetV2B2 y MobileNetV2. La rama MobileNetV2 redimensiona la entrada a `224 × 224`. El clasificador presenta la predicción cuando su confianza supera el umbral configurado en `app.py`.

Las 12 imágenes externas de calibración quedaron clasificadas correctamente (`12/12`). Se utilizaron para calibrar el modelo, así que ese resultado no representa una prueba independiente. Para evaluar generalización usa imágenes de otras fuentes que no se hayan usado en entrenamiento ni calibración.

## Datos de entrenamiento

El conjunto procesado actual usa imágenes de `260 × 260` y mantiene las clases separadas en `train`, `val` y `test`. Las fuentes se agrupan antes de dividir para evitar que fotogramas del mismo video aparezcan en más de un conjunto.

| División | Crosswalk | Normal | Luz roja | STOP | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 331 | 340 | 267 | 364 | 1,302 |
| `val` | 41 | 69 | 24 | 69 | 203 |
| `test` | 40 | 69 | 25 | 69 | 203 |

Las fotos y videos originales se mantienen localmente en `data/raw/`; las imágenes preparadas están en `data/processed/{train,val,test}/{clase}/`. El contenido de `data/` no se sube a Git porque incluye alrededor de 19 GB de datos fuente. La organización y el flujo están descritos en [docs/data_layout.md](docs/data_layout.md).

## Preparación y entrenamiento

Ejecuta desde la raíz del proyecto, con las dependencias de `requirements.txt` instaladas:

```powershell
python scripts/extract_crosswalk_events.py
python scripts/prepare_data.py
python scripts/run_training.py
python scripts/build_ensemble.py
```

`run_training.py` entrena la rama EfficientNetV2B2 y guarda su checkpoint en `models/traffic_cnn_effv2_11of15.keras`. `build_ensemble.py` la combina con el checkpoint MobileNetV2 incluido y genera `models/traffic_cnn.keras`, el modelo que usa la aplicación. El conjunto procesado se regenera desde las fuentes locales de `data/raw/`.

Para iniciar la aplicación:

```powershell
python app.py
```

El notebook [notebooks/prototipo_cnn_inicial.ipynb](notebooks/prototipo_cnn_inicial.ipynb) se conserva como prototipo didáctico; no reemplaza el flujo de entrenamiento actual.

## Estructura principal

```text
app.py
scripts/
  extract_crosswalk_events.py
  prepare_data.py
  run_training.py
  build_ensemble.py
  eval_external.py
models/
  traffic_cnn.keras
  traffic_cnn_effv2_11of15.keras
  traffic_cnn_event_v7_redweight.keras
data/
  raw/          # fuentes locales, excluidas de Git
  derived/      # fotogramas de eventos extraídos
  processed/    # train, val y test
docs/
  data_layout.md
  images/
notebooks/
```
