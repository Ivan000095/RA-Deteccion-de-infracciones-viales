"""Flask web app for traffic violation detection using the trained CNN."""

from pathlib import Path
import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template, request
import tensorflow as tf

app = Flask(__name__)

MODEL_PATH = Path("models/traffic_cnn.keras")
FALLBACK_MODEL_PATH = Path("models/best_cnn.keras")
IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 30.0

CLASS_NAMES = [
    "crosswalk_violation",
    "normal",
    "red_light_violation",
    "stop_violation",
]

CLASS_LABELS_ES = {
    "crosswalk_violation": "Invasión de paso peatonal",
    "normal": "Tráfico normal (Sin infracción)",
    "red_light_violation": "Pasarse el semáforo en rojo",
    "stop_violation": "Saltarse la señal de Stop",
}

model_file = MODEL_PATH if MODEL_PATH.exists() else FALLBACK_MODEL_PATH
model = tf.keras.models.load_model(model_file)
IMG_SIZE = (int(model.input_shape[1]), int(model.input_shape[2]))
mobilenet_model = tf.keras.applications.MobileNetV2(weights="imagenet")

TRAFFIC_KEYWORDS = (
    "traffic_light", "street_sign", "parking_meter", "crosswalk",
    "car", "cab", "taxi", "van", "bus", "truck", "pickup", "jeep",
    "limousine", "convertible", "racer", "ambulance", "fire_engine",
    "motorcycle", "scooter", "moped", "bicycle", "tractor", "streetcar",
)


def is_traffic_scene(img: Image.Image) -> tuple[bool, list[str]]:
    """Check via ImageNet MobileNetV2 top-5 if the image contains traffic elements."""
    mn_arr = np.expand_dims(np.array(img.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32), axis=0)
    mn_input = tf.keras.applications.mobilenet_v2.preprocess_input(mn_arr)
    mn_preds = mobilenet_model.predict(mn_input, verbose=0)
    top5 = tf.keras.applications.mobilenet_v2.decode_predictions(mn_preds, top=5)[0]
    labels = [label.lower() for _, label, _ in top5]
    matched = any(kw in lbl for lbl in labels for kw in TRAFFIC_KEYWORDS)
    return matched, [f"{label} ({score * 100:.1f}%)" for _, label, score in top5]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No se envió ninguna imagen."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Archivo vacío."}), 400

    try:
        raw_img = Image.open(file.stream).convert("RGB")
        img = raw_img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

        traffic_ok, mn_top5 = is_traffic_scene(raw_img)
        if not traffic_ok:
            print(f"\n[PRE-FILTRO] {file.filename}", flush=True)
            print(f"  -> No identificado (fuera de dominio: {', '.join(mn_top5)})", flush=True)
            return jsonify({
                "class": "unknown",
                "label": "No se pudo identificar una escena de tráfico",
                "confidence": 0.0,
                "is_violation": False,
                "is_unknown": True,
                "probabilities": {lbl: 0.0 for lbl in CLASS_LABELS_ES.values()},
            })

        preds = model.predict(arr, verbose=0)[0]

        top_idx = int(np.argmax(preds))
        top_class = CLASS_NAMES[top_idx]

        probabilities = {
            CLASS_LABELS_ES[cls]: round(float(prob) * 100, 2)
            for cls, prob in zip(CLASS_NAMES, preds)
        }

        label_es = CLASS_LABELS_ES[top_class]
        confidence = round(float(preds[top_idx]) * 100, 2)
        is_unknown = confidence < CONFIDENCE_THRESHOLD

        if is_unknown:
            top_class = "unknown"
            label_es = "No se pudo identificar una escena de tráfico"

        print(f"\n[CNN] {file.filename}", flush=True)
        if is_unknown:
            print(f"  -> No identificado (máx {confidence:.2f}% < {CONFIDENCE_THRESHOLD:.0f}%)", flush=True)
        else:
            print(f"  -> {label_es} ({confidence:.2f}%)", flush=True)
        for cls in CLASS_NAMES:
            lbl = CLASS_LABELS_ES[cls]
            print(f"     - {lbl:<32} {probabilities[lbl]:6.2f}%", flush=True)

        return jsonify({
            "class": top_class,
            "label": label_es,
            "confidence": confidence,
            "is_violation": (not is_unknown) and (top_class != "normal"),
            "is_unknown": is_unknown,
            "probabilities": probabilities,
        })
    except Exception as exc:
        return jsonify({"error": f"Error al procesar la imagen: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5050)
