"""Estimación experimental del color activo dentro de una detección YOLO.
No es un clasificador neuronal ni comprueba el carril al que aplica la luz.
"""
import cv2
import numpy as np

STATE_LABELS = {"red": "Rojo", "yellow": "Amarillo", "green": "Verde",
                "unknown": "No determinado"}
STATE_COLORS = {"red": "#ef4444", "yellow": "#facc15", "green": "#4ade80",
                "unknown": "#94a3b8"}


def estimate_light_state(image, box):
    """Imagen PIL RGB y caja xyxy, en el mismo sistema de coordenadas."""
    def unknown(reason):
        return {"state": "unknown", "label": STATE_LABELS["unknown"], "reason": reason}

    x1, y1, x2, y2 = (int(v) for v in box)
    x1, x2 = max(0, x1), min(image.width, x2)
    y1, y2 = max(0, y1), min(image.height, y2)
    if x2-x1 < 10 or y2-y1 < 10:
        return unknown("Semáforo demasiado pequeño o recorte inválido.")
    # Recorta únicamente la zona del semáforo detectado.
    roi = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"))
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    # OpenCV: H 0-179, S y V 0-255. Se requieren brillo y saturación.
    bright = (s >= 85) & (v >= 165)
    masks = {"red": ((h <= 12) | (h >= 170)),
             "yellow": ((h >= 15) & (h <= 35)),
             "green": ((h >= 40) & (h <= 100))}
    area = roi.shape[0] * roi.shape[1]
    scores, regions = {}, {}
    for state, hue in masks.items():
        mask = (bright & hue).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best = 0.0
        for i in range(1, n):
            x, y, w, height, pixels = map(int, stats[i])
            fraction = pixels / area
            # Rechazar ruido, manchas diminutas y superficies excesivamente extensas.
            if pixels < 5 or not 0.008 <= fraction <= 0.48:
                continue
            if not 0.30 <= w / height <= 3.3 or pixels / (w * height) < 0.28:
                continue
            component = labels == i
            strength = fraction * float(np.mean(v[component])) / 255
            if strength > best:
                best = strength
                regions[state] = (x, y, w, height, pixels)
        scores[state] = best
    # Una luz roja sobreexpuesta puede tener un centro amarillo dentro del halo rojo.
    if "red" in regions and "yellow" in regions:
        x, y, w, height, pixels = regions["red"]
        a, b, c, d, yellow_pixels = regions["yellow"]
        if (x-1 <= a and y-1 <= b and a+c <= x+w+1 and b+d <= y+height+1
                and pixels >= 0.65 * yellow_pixels):
            scores["red"] += scores["yellow"]
            scores["yellow"] = 0.0
    # Si dos colores separados tienen evidencia similar, no se decide un estado.
    ranked = sorted(scores, key=scores.get, reverse=True)
    first, second = ranked[:2]
    if scores[first] < 0.008:
        return unknown("No se encontró una región luminosa de color suficientemente clara.")
    if scores[second] >= scores[first] * 0.55:
        return unknown("Se encontraron colores activos ambiguos o simultáneos.")
    return {"state": first, "label": STATE_LABELS[first],
            "reason": "Estimación por color HSV dentro del recuadro; no verifica carril ni movimiento."}
