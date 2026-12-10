"""Aplicación Flask para analizar fotografías de tránsito con la CNN entrenada."""

from pathlib import Path
import os
from time import perf_counter
import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template, request
import tensorflow as tf

from detector import read_image, UploadError, detection_image, detect_objects, annotate, MAX_UPLOAD
from scene_analysis import summarize

app = Flask(__name__)

# Modelo predeterminado seleccionado por su rendimiento.
MODEL_NAME = os.environ.get(
    "TRAFFIC_CNN_FILE",
    "traffic_mobilenetv2.keras"
)
if Path(MODEL_NAME).name != MODEL_NAME or not MODEL_NAME.endswith(".keras"):
    raise ValueError("TRAFFIC_CNN_FILE debe indicar un archivo .keras dentro de models/.")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / MODEL_NAME
IMG_SIZE = (260, 260)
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

# Los modelos se cargan una sola vez, cuando se necesitan.
model = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    global model, IMG_SIZE
    if request.content_length and request.content_length > MAX_UPLOAD + 65536:
        return jsonify({"error": "Imagen demasiado grande (máximo 12 MB)."}), 413
    if "image" not in request.files:
        return jsonify({"error": "No se envió ninguna imagen."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Archivo vacío."}), 400

    try:
        started = perf_counter()
        raw_img = read_image()

        # YOLO detecta objetos y estima los colores antes de clasificar.
        image = detection_image(raw_img)
        t0 = perf_counter()
        detections = detect_objects(image)
        yolo_time = perf_counter() - t0

        t0 = perf_counter()
        # Sin vehículos ni señales detectados, no se ejecuta la CNN.
        road_evidence = any(d["class"] != "person" for d in detections)
        filter_source = "YOLO"
        if not road_evidence:
            print(f"\n[YOLO] {file.filename}: sin elementos viales; CNN omitida.", flush=True)
            cnn = {
                "class": "unknown",
                "label": "CNN no ejecutada: evidencia vial insuficiente",
                "confidence": 0.0,
                "is_violation": False,
                "is_unknown": True,
                "probabilities": {},
                "margin": 0.0,
                "evaluated": False,
            }
        else:
            # Carga el ensamble entrenado, sin volver a entrenarlo.
            if model is None:
                if not MODEL_PATH.is_file():
                    raise FileNotFoundError(f"Falta el modelo {MODEL_PATH.name} en models/.")
                model = tf.keras.models.load_model(MODEL_PATH, compile=False)
                IMG_SIZE = (int(model.input_shape[2]), int(model.input_shape[1]))

            # Convierte la foto original en un tensor RGB para la CNN.
            img = raw_img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
            arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

            # Inferencia original: devuelve las cuatro probabilidades del ensamble.
            preds = model.predict(arr, verbose=0)[0]
            if (preds.shape != (len(CLASS_NAMES),) or not np.isfinite(preds).all()
                    or (preds < 0).any() or (preds > 1).any()
                    or not np.isclose(preds.sum(), 1.0, atol=0.01)):
                raise ValueError("La CNN debe devolver cuatro probabilidades válidas.")

            top_idx = int(np.argmax(preds))
            top_class = CLASS_NAMES[top_idx]

            probabilities = {
                CLASS_LABELS_ES[cls]: round(float(prob) * 100, 2)
                for cls, prob in zip(CLASS_NAMES, preds)
            }

            label_es = CLASS_LABELS_ES[top_class]
            confidence = round(float(preds[top_idx]) * 100, 2)
            is_unknown = confidence < CONFIDENCE_THRESHOLD
            sorted_probs = np.sort(preds)
            margin = round(float(sorted_probs[-1] - sorted_probs[-2]) * 100, 2)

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

            cnn = {
                "class": top_class,
                "label": label_es,
                "confidence": confidence,
                "is_violation": (not is_unknown) and (top_class != "normal"),
                "is_unknown": is_unknown,
                "probabilities": probabilities,
                "margin": margin,
                "evaluated": True,
            }

        cnn_time = perf_counter() - t0
        # Relaciona las predicciones y dibuja los objetos; no confirma infracciones.
        cnn["filter_source"] = filter_source
        assessment = summarize(cnn, detections)
        annotated = annotate(image, detections)
        return jsonify({**cnn, "assessment": assessment, "detections": detections,
                        "image": annotated, "model_file": MODEL_PATH.name,
                        "timing": {"yolo": round(yolo_time, 3), "cnn": round(cnn_time, 3),
                                   "total": round(perf_counter() - started, 3)}})
    except UploadError as exc:
        return jsonify({"error": str(exc)}), exc.status
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Error al procesar la imagen")
        return jsonify({"error": "Error al procesar la imagen. Revisa la terminal."}), 500


if __name__ == "__main__":
    # Un análisis a la vez; evita recargar los modelos durante el desarrollo.
    app.run(debug=False, host="127.0.0.1", port=5051, use_reloader=False, threaded=False)
