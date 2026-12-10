"""Evaluación contextual de la CNN con detecciones de YOLO."""
from collections import Counter

# Umbrales experimentales de confianza y diferencia entre las dos mejores clases.
MIN_DISPLAY_CONFIDENCE = 50.0
MIN_MARGIN = 10.0
VEHICLES = {"car", "truck", "bus", "motorcycle", "bicycle"}


def summarize(cnn, detections):
    """Evalúa la categoría de la CNN sin modificar sus probabilidades."""
    counts = Counter(item["class"] for item in detections)
    vehicles = sum(counts[k] for k in VEHICLES)
    context = {
        "vehicles": vehicles, "pedestrians": counts["person"],
        "stop_signs": counts["stop sign"], "traffic_lights": counts["traffic light"],
    }
    lights = Counter(d.get("light", {}).get("state", "unknown")
                     for d in detections if d["class"] == "traffic light")
    context["light_states"] = {k: lights[k] for k in ("red", "yellow", "green", "unknown")}
    confidence = cnn["confidence"]
    margin = cnn["margin"]
    candidate = cnn["class"]

    # YOLO aporta evidencia según la categoría que propone la CNN.
    support = "not_applicable"
    if candidate == "stop_violation":
        if vehicles and counts["stop sign"]:
            support = "supported"
            evidence = "Se detectaron vehículos y una señal de alto. Su presencia es compatible con la categoría, pero no demuestra que un vehículo omitió detenerse ni que la señal le corresponda."
        else:
            support = "insufficient"
            missing = []
            if not vehicles:
                missing.append("vehículos")
            if not counts["stop sign"]:
                missing.append("una señal de alto")
            evidence = "Falta detectar " + " y ".join(missing) + ". Los elementos pueden estar fuera de vista o no haberse detectado."
    elif candidate == "red_light_violation":
        if not vehicles:
            support = "insufficient"
            evidence = "No se detectaron vehículos; falta evidencia para relacionar la luz con un posible cruce."
        elif lights["red"] and (lights["green"] or lights["yellow"]):
            support = "ambiguous"
            evidence = "Se estimaron luces de distintos colores. No se puede asociar cada semáforo con el carril del vehículo."
        elif lights["red"]:
            support = "supported"
            evidence = "Se detectaron vehículos y se estimó una luz roja. Es contexto compatible, pero no se verifica el carril, la línea de alto ni el movimiento."
        else:
            support = "insufficient"
            if lights["green"] or lights["yellow"]:
                evidence = "Se estimaron luces verdes o amarillas, pero no una roja. No hay respaldo visual rojo; esto no descarta una infracción."
            elif counts["traffic light"]:
                evidence = "Se detectó un semáforo, pero no se determinó su color."
            else:
                evidence = "No se detectó un semáforo; podría estar fuera de vista."
    elif candidate == "crosswalk_violation":
        support = "not_verifiable"
        evidence = "YOLO no reconoce el paso peatonal como clase; no puede comprobar si un vehículo lo ocupa."
    else:
        evidence = "Los objetos detectados describen la escena, pero no demuestran el comportamiento de los vehículos."

    # La decisión visible depende de la CNN y del respaldo contextual, no solo del argmax.
    if not cnn.get("evaluated", True):
        decision, level = "insufficient_context", "uncertain"
        support = "insufficient"
        title = "Evidencia contextual insuficiente"
        detail = "Se omitió la CNN porque YOLO no detectó vehículos ni señales."
        evidence = "La ausencia de detecciones no demuestra que no exista una infracción."
    elif cnn["is_unknown"]:
        decision, level = "unidentified", "uncertain"
        title = "Escena no identificada"
        detail = "El clasificador no produjo una categoría aceptada."
    elif confidence < MIN_DISPLAY_CONFIDENCE or margin < MIN_MARGIN:
        decision, level = "uncertain", "uncertain"
        title = "Predicción incierta"
        detail = "La confianza es baja o las dos primeras categorías están demasiado cerca. El contexto no sustituye la confianza de la CNN."
    elif candidate == "normal":
        decision, level = "normal_suggested", "informative"
        title = "Patrón de tráfico normal sugerido"
        detail = "La CNN sugiere tráfico normal; esto no demuestra ausencia de infracciones."
    elif support == "supported":
        decision, level = "context_supported", "review"
        title = "Posible infracción con respaldo contextual"
        detail = "Los elementos detectados son compatibles con la categoría de la CNN. Se requiere verificar el comportamiento."
    elif support == "ambiguous":
        decision, level = "ambiguous_context", "uncertain"
        title = "Contexto ambiguo: requiere revisión"
        detail = "No se puede relacionar de forma fiable la predicción con los elementos detectados."
    elif support == "not_verifiable":
        decision, level = "not_verifiable", "uncertain"
        title = "Paso peatonal no verificable"
        detail = "La CNN sugiere esta categoría, pero el detector no permite comprobarla."
    else:
        decision, level = "insufficient_context", "uncertain"
        title = "Evidencia contextual insuficiente"
        detail = "Los elementos detectados no bastan para respaldar la categoría sugerida."

    return {"title": title, "detail": detail, "level": level, "context": context,
            "decision": decision, "context_support": support,
            "evidence": evidence, "verified_violation": False,
            "display_threshold": MIN_DISPLAY_CONFIDENCE, "margin_threshold": MIN_MARGIN}
