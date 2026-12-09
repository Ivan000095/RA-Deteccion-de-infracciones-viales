"""Build a single-file Keras multi-backbone CNN ensemble (EfficientNetV2B2 260x260 + MobileNetV2 224x224)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

CLASS_NAMES = ["crosswalk_violation", "normal", "red_light_violation", "stop_violation"]


def main() -> None:
    m_eff = keras.models.load_model("models/traffic_cnn_effv2_11of15.keras")
    m_mn = keras.models.load_model("models/traffic_cnn_event_v7_redweight.keras")
    m_eff.name = "branch_efficientnetv2b2"
    m_mn.name = "branch_mobilenetv2"

    inputs = layers.Input(shape=(260, 260, 3), name="traffic_image")
    out_eff = m_eff(inputs)
    x_224 = layers.Resizing(224, 224, interpolation="bilinear", name="resize_224")(inputs)
    out_mn = m_mn(x_224)
    outputs = layers.Average(name="ensemble_avg")([out_eff, out_mn])

    ensemble = keras.Model(inputs, outputs, name="traffic_violation_cnn_ensemble")
    ensemble.compile(loss="categorical_crossentropy", metrics=["accuracy"])
    ensemble.save("models/traffic_cnn.keras")
    print("Saved single-file ensemble to models/traffic_cnn.keras", flush=True)

    # Reload from disk to verify serialization & evaluate on data/processed/test
    reloaded = keras.models.load_model("models/traffic_cnn.keras")
    test_ds = keras.utils.image_dataset_from_directory(
        Path("data/processed/test"),
        image_size=(260, 260),
        batch_size=32,
        shuffle=False,
        label_mode="categorical",
    )
    y_true = np.argmax(np.concatenate([y.numpy() for _, y in test_ds], axis=0), axis=1)
    y_pred_probs = reloaded.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc = float(np.mean(y_pred == y_true))
    print(f"\nEnsemble Test Accuracy (data/processed/test): {acc:.4%}", flush=True)
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES), flush=True)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", xticks_rotation=25)
    plt.title("Matriz de Confusión - Ensamble CNN (Conjunto de Prueba)")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
