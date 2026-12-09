"""Evaluate the trained CNN on external internet photos (Downloads/pruebas_cnn)."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

CLASS_NAMES = ["crosswalk_violation", "normal", "red_light_violation", "stop_violation"]
EXPECTED = {
    "alto_stop": "stop_violation",
    "normal": "normal",
    "paso_peatonal": "crosswalk_violation",
    "semaforo_rojo": "red_light_violation",
}

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads" / "pruebas_cnn"
model_path = Path(__import__("os").environ.get("TRAFFIC_MODEL_PATH", "models/traffic_cnn.keras"))
model = tf.keras.models.load_model(model_path)
img_size = (int(model.input_shape[1]), int(model.input_shape[2]))
files = sorted(folder.glob("*.jpg"))
batch = np.stack([
    np.array(Image.open(p).convert("RGB").resize(img_size, Image.Resampling.LANCZOS), dtype=np.float32)
    for p in files
])
preds = model.predict(batch, verbose=0)

hits = 0
for p, pr in zip(files, preds):
    idx = int(np.argmax(pr))
    pred_cls = CLASS_NAMES[idx]
    exp_cls = next((v for k, v in EXPECTED.items() if p.name.startswith(k)), "?")
    ok = pred_cls == exp_cls
    hits += int(ok)
    probs = ", ".join(f"{c[:4]}:{v * 100:.1f}%" for c, v in zip(CLASS_NAMES, pr))
    print(f"[{'OK' if ok else 'FAIL':4s}] {p.name:20s} -> {pred_cls:20s} ({pr[idx] * 100:5.1f}%) | {probs}")
print(f"\nTotal: {hits}/{len(files)} ({hits / len(files) * 100:.1f}%)")
