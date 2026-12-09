# Organización de imágenes y datos

Los datos fuente viven en `data/raw/`, agrupados primero por clase y luego por origen. Los archivos originales no se modifican durante el preprocesamiento.

```text
data/
  raw/
    crosswalk_violation/
      curated/
        manual/
        web/v2/
        web/v3/
      crosswalk_events/
        annotations/
        videos/
      roboflow_crosswalk_detection_v1/
    normal/
      curated/
        manual/
        web/v2/
        web/v3/
      source_bdd100k_val/
    red_light_violation/
      curated/
        manual/
        web/v2/
        web/v3/
      roboflow_traffic_intel_v1/
      roboflow_traffic_violations_v1/
    stop_violation/
      curated/
        manual/
        web/v2/
        web/v3/
      roboflow_stopsign_v1/
    traffic_violations/
      fetv/
      roboflow_sri_lanka_road_safety_v3/
  derived/
    crosswalk_event_frames/
      video_*/
  processed/
    train/{crosswalk_violation,normal,red_light_violation,stop_violation}/
    val/{crosswalk_violation,normal,red_light_violation,stop_violation}/
    test/{crosswalk_violation,normal,red_light_violation,stop_violation}/
```

`curated/manual/` contiene imágenes seleccionadas y etiquetadas para el proyecto. `curated/web/v2` y `curated/web/v3` conservan por separado los lotes recopilados de la web. `source_bdd100k_val/` es una fuente auxiliar sin filtrar; el preparador no la consume directamente.

## Flujo

1. `scripts/extract_crosswalk_events.py` lee `crosswalk_events/annotations/` y `crosswalk_events/videos/`; guarda imágenes de eventos en `data/derived/crosswalk_event_frames/`, agrupadas por video.
2. `scripts/prepare_data.py` toma las fuentes seleccionadas y construye `data/processed/` a `260 × 260`. Mantiene cada video o imagen fuente dentro de una sola división para reducir filtraciones entre `train`, `val` y `test`.
3. `scripts/run_training.py` y `scripts/build_ensemble.py` entrenan la rama EfficientNetV2B2 y generan el modelo de aplicación junto con MobileNetV2.

El contenido de `data/` se excluye de Git por su tamaño. Los tres checkpoints necesarios para la aplicación y para reconstruir el ensamble sí se versionan en `models/`.
