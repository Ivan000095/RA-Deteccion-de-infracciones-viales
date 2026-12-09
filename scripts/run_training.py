"""Train the EfficientNetV2B2 branch used by the final ensemble."""

import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

DATA_DIR = Path("data/processed")
IMG_SIZE = (260, 260)
BATCH_SIZE = 24
SEED = int(os.environ.get("TRAFFIC_SEED", "42"))
MODEL_OUTPUT = os.environ.get("TRAFFIC_MODEL_OUTPUT", "models/traffic_cnn_effv2_11of15.keras")


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)
    os.makedirs("models", exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED, label_mode="categorical"
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val", image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED, label_mode="categorical"
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False, label_mode="categorical"
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print("Clases:", class_names, flush=True)

    y_train_labels = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in train_ds], axis=0)
    weights = compute_class_weight("balanced", classes=np.unique(y_train_labels), y=y_train_labels)
    class_weight_dict = {i: float(w) for i, w in enumerate(weights)}
    print("Pesos por clase:", class_weight_dict, flush=True)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(2000, seed=SEED).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom((-0.18, 0.12)),
        layers.RandomContrast(0.18),
        layers.RandomBrightness(0.12),
    ], name="data_augmentation")

    base_model = keras.applications.EfficientNetV2B2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = data_augmentation(inputs)
    feat = base_model(x)
    gap = layers.GlobalAveragePooling2D()(feat)
    gmp = layers.GlobalMaxPooling2D()(feat)
    x = layers.Concatenate()([gap, gmp])
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(192, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="traffic_violation_cnn")

    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=loss_fn, metrics=["accuracy"])

    callbacks_p1 = [
        keras.callbacks.ModelCheckpoint(MODEL_OUTPUT, monitor="val_loss", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    print("\n--- Fase 1: Entrenamiento del clasificador (EfficientNetV2B2) ---", flush=True)
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=5, class_weight=class_weight_dict, callbacks=callbacks_p1, verbose=2
    )

    print("\n--- Fase 2: Fine-tuning (top 70 capas, BatchNormalization congelado) ---", flush=True)
    base_model.trainable = True
    for layer in base_model.layers[:-70]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=3e-5), loss=loss_fn, metrics=["accuracy"])
    callbacks_p2 = [
        keras.callbacks.ModelCheckpoint(MODEL_OUTPUT, monitor="val_loss", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
    ]

    history_fine = model.fit(
        train_ds, validation_data=val_ds, epochs=6, class_weight=class_weight_dict, callbacks=callbacks_p2, verbose=2
    )

    model.save(MODEL_OUTPUT)
    print(f"Saved {MODEL_OUTPUT}", flush=True)

    total_loss = history.history["loss"] + history_fine.history["loss"]
    total_val_loss = history.history["val_loss"] + history_fine.history["val_loss"]
    total_acc = history.history["accuracy"] + history_fine.history["accuracy"]
    total_val_acc = history.history["val_accuracy"] + history_fine.history["val_accuracy"]

    plt.figure(figsize=(8, 5))
    plt.xlabel("# Epoca")
    plt.ylabel("Magnitud de pérdida")
    plt.plot(total_loss, label="Entrenamiento (loss)")
    plt.plot(total_val_loss, label="Validación (val_loss)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/training_loss.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.xlabel("# Epoca")
    plt.ylabel("Precisión (Accuracy)")
    plt.plot(total_acc, label="Entrenamiento (accuracy)")
    plt.plot(total_val_acc, label="Validación (val_accuracy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/training_accuracy.png", dpi=150)
    plt.close()

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4%}", flush=True)

    y_true_idx = np.argmax(np.concatenate([y.numpy() for _, y in test_ds], axis=0), axis=1)
    y_pred_idx = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    print("\nReporte de clasificación (Test):\n", classification_report(y_true_idx, y_pred_idx, target_names=class_names), flush=True)

    cm = confusion_matrix(y_true_idx, y_pred_idx)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(ax=ax, cmap="Blues", xticks_rotation=25)
    plt.title("Matriz de Confusión (Conjunto de Prueba)")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
