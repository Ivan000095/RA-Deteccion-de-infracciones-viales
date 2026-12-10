"""Contexto vial y criterios de incertidumbre, sin confirmar infracciones."""
from collections import Counter

# Criterios de visualización experimentales, no calibrados.
MIN_DISPLAY_CONFIDENCE = 50.0
MIN_MARGIN = 10.0
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def summarize(cnn, detections):
    counts = Counter(item["class"] for item in detections)
    vehicles = sum(counts[k] for k in VEHICLES)
    context = {
        "vehicles": vehicles, "pedestrians": counts["person"],
        "stop_signs": counts["stop sign"], "traffic_lights": counts["traffic light"],
    }
    confidence = cnn["confidence"]
    margin = cnn["margin"]
    candidate = cnn["class"]
    if cnn["is_unknown"]:
        title = "Escena no identificada"
        detail = "El clasificador no produjo una categoría aceptada."
        level = "uncertain"
    elif confidence < MIN_DISPLAY_CONFIDENCE or margin < MIN_MARGIN:
        title = "Predicción incierta"
        detail = "La confianza es baja o las dos primeras categorías están demasiado cerca."
        level = "uncertain"
    elif candidate == "normal":
        title = "Patrón de tráfico normal sugerido"
        detail = "La CNN sugiere tráfico normal; esto no demuestra ausencia de infracciones."
        level = "informative"
    else:
        title = "Posible situación vial; requiere verificación"
        detail = "La CNN sugiere una categoría de infracción, no una infracción confirmada."
        level = "review"
    if candidate == "stop_violation":
        evidence = ("YOLO localizó una señal de alto. No sabemos si el vehículo se detuvo."
                    if counts["stop sign"] else "YOLO no localizó una señal de alto; podría estar fuera de vista o no haberse detectado.")
    elif candidate == "red_light_violation":
        evidence = ("YOLO localizó un semáforo. Su color, carril y cruce aún no se verifican."
                    if counts["traffic light"] else "YOLO no localizó un semáforo; esto no demuestra que no exista.")
    elif candidate == "crosswalk_violation":
        evidence = "El detector actual no reconoce el paso peatonal como clase; aún no puede comprobar su ocupación."
    else:
        evidence = "Las detecciones describen el contexto visible, no el comportamiento de los vehículos."
    return {"title": title, "detail": detail, "level": level, "context": context,
            "evidence": evidence, "verified_violation": False,
            "display_threshold": MIN_DISPLAY_CONFIDENCE, "margin_threshold": MIN_MARGIN}
