"""Aplicación integrada de clasificación CNN y detección vial YOLO."""
from pathlib import Path
from threading import Lock
import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template
import tensorflow as tf

from detector import (traffic_bp, read_image, UploadError, detection_image,
                      detect_objects, annotate)
from scene_analysis import summarize

app = Flask(__name__)
app.register_blueprint(traffic_bp)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "traffic_cnn.keras"
CONFIDENCE_THRESHOLD = 30.0
CLASS_NAMES = ["crosswalk_violation", "normal", "red_light_violation", "stop_violation"]
CLASS_LABELS_ES = {
    "crosswalk_violation": "Invasión de paso peatonal",
    "normal": "Tráfico normal (Sin infracción)",
    "red_light_violation": "Pasarse el semáforo en rojo",
    "stop_violation": "Saltarse la señal de Stop",
}
TRAFFIC_KEYWORDS = (
    "traffic_light", "street_sign", "parking_meter", "crosswalk",
    "car", "cab", "taxi", "van", "bus", "truck", "pickup", "jeep",
    "limousine", "convertible", "racer", "ambulance", "fire_engine",
    "motorcycle", "scooter", "moped", "bicycle", "tractor", "streetcar",
)
model = None
mobilenet_model = None
cnn_lock = Lock()


def is_traffic_scene(img):
    """Prefiltro original de ImageNet, utilizado si YOLO no aporta contexto vial."""
    global mobilenet_model
    if mobilenet_model is None:
        mobilenet_model = tf.keras.applications.MobileNetV2(weights="imagenet")
    mn_arr = np.expand_dims(np.array(img.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32), axis=0)
    mn_input = tf.keras.applications.mobilenet_v2.preprocess_input(mn_arr)
    mn_preds = mobilenet_model.predict(mn_input, verbose=0)
    top5 = tf.keras.applications.mobilenet_v2.decode_predictions(mn_preds, top=5)[0]
    labels = [label.lower() for _, label, _ in top5]
    return any(kw in lbl for lbl in labels for kw in TRAFFIC_KEYWORDS), labels


def classify_scene(raw_img, road_evidence=False):
    """Clasifica la imagen completa; no utiliza la imagen con recuadros."""
    global model
    with cnn_lock:
        if road_evidence:
            traffic_ok, filter_source = True, "YOLO"
        else:
            traffic_ok, _ = is_traffic_scene(raw_img)
            filter_source = "MobileNetV2 / ImageNet"
        if not traffic_ok:
            return {"class": "unknown", "label": "No se pudo identificar una escena de tráfico",
                    "confidence": 0.0, "margin": 0.0, "is_violation": False,
                    "is_unknown": True, "evaluated": False, "filter_source": filter_source,
                    "probabilities": {}}
        if model is None:
            if not MODEL_PATH.is_file():
                raise FileNotFoundError("Falta models/traffic_cnn.keras.")
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        img_size = (int(model.input_shape[2]), int(model.input_shape[1]))
        img = raw_img.resize(img_size, Image.Resampling.LANCZOS)
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        preds = np.asarray(model.predict(arr, verbose=0)[0], dtype=float)
        if (preds.shape != (len(CLASS_NAMES),) or not np.isfinite(preds).all()
                or (preds < 0).any() or (preds > 1).any()
                or not np.isclose(preds.sum(), 1.0, atol=0.01)):
            raise ValueError("El modelo CNN no cumple el contrato de cuatro probabilidades.")
    top_idx = int(np.argmax(preds))
    top_class = CLASS_NAMES[top_idx]
    confidence = round(float(preds[top_idx]) * 100, 2)
    sorted_probs = np.sort(preds)
    margin = round(float(sorted_probs[-1] - sorted_probs[-2]) * 100, 2)
    unknown = confidence < CONFIDENCE_THRESHOLD
    probabilities = {CLASS_LABELS_ES[cls]: round(float(prob)*100, 2)
                     for cls, prob in zip(CLASS_NAMES, preds)}
    return {"class": "unknown" if unknown else top_class,
            "label": "No identificado" if unknown else CLASS_LABELS_ES[top_class],
            "confidence": confidence, "margin": margin,
            "is_violation": not unknown and top_class != "normal",
            "is_unknown": unknown, "evaluated": True, "filter_source": filter_source,
            "probabilities": probabilities}


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    """API original, mantenida para compatibilidad."""
    try:
        return jsonify(classify_scene(read_image()))
    except UploadError as exc:
        return jsonify(error=str(exc)), exc.status
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 503
    except Exception:
        app.logger.exception("Error al ejecutar CNN")
        return jsonify(error="Error en la CNN. Revisa la terminal."), 500


@app.post("/analyze")
def analyze():
    """Una petición, una imagen, ambos modelos y una evaluación contextual."""
    try:
        raw_img = read_image()
        image = detection_image(raw_img)
        detections = detect_objects(image)
        # Un peatón aislado no basta para omitir el prefiltro original.
        road_evidence = any(d["class"] != "person" for d in detections)
        cnn = classify_scene(raw_img, road_evidence=road_evidence)
        assessment = summarize(cnn, detections)
        return jsonify(cnn=cnn, detections=detections, assessment=assessment,
                       image=annotate(image, detections), width=image.width, height=image.height)
    except UploadError as exc:
        return jsonify(error=str(exc)), exc.status
    except FileNotFoundError as exc:
        return jsonify(error=str(exc)), 503
    except Exception:
        app.logger.exception("Error en análisis integrado")
        return jsonify(error="No se completó el análisis. Revisa la terminal del servidor."), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5050, use_reloader=False)
