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
        img = Image.open(file.stream).convert("RGB").resize(IMG_SIZE, Image.Resampling.LANCZOS)
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        preds = model.predict(arr, verbose=0)[0]

        top_idx = int(np.argmax(preds))
        top_class = CLASS_NAMES[top_idx]

        probabilities = {
            CLASS_LABELS_ES[cls]: round(float(prob) * 100, 2)
            for cls, prob in zip(CLASS_NAMES, preds)
        }

        label_es = CLASS_LABELS_ES[top_class]
        confidence = round(float(preds[top_idx]) * 100, 2)
        print(
            f"[CNN] {file.filename} -> {label_es} ({confidence}%) | {probabilities}",
            flush=True,
        )

        return jsonify({
            "class": top_class,
            "label": label_es,
            "confidence": confidence,
            "is_violation": top_class != "normal",
            "probabilities": probabilities,
        })
    except Exception as exc:
        return jsonify({"error": f"Error al procesar la imagen: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5050)
