"""
Training script for production-ready gait classification.

Usage (local or Colab):
    python train.py --dataset_dir ./gait_dataset
"""

from __future__ import annotations

import argparse
import os
import warnings

# Set TensorFlow logging BEFORE importing tensorflow modules.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from preprocessing import (
    PreprocessConfig,
    build_dataset,
    compute_class_weights,
    save_label_encoder,
    split_dataset,
)
from model import build_gait_lstm_model

warnings.filterwarnings(
    "ignore",
    message="SymbolDatabase.GetPrototype\\(\\) is deprecated",
    category=UserWarning,
)


def plot_confusion_matrix(cm: np.ndarray, class_names: np.ndarray) -> None:
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an LSTM model for gait classification.")
    parser.add_argument("--dataset_dir", type=str, default="./gait_dataset", help="Path to dataset root")
    parser.add_argument("--sequence_length", type=int, default=40, help="Frames per sample sequence")
    parser.add_argument("--frame_skip", type=int, default=2, help="Process every Nth frame")
    parser.add_argument(
        "--use_legs_only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use only lower-body landmarks/features (recommended).",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--model_out", type=str, default="gait_lstm_model.h5", help="Output model path")
    parser.add_argument(
        "--label_encoder_out",
        type=str,
        default="label_encoder.pkl",
        help="Output label encoder path",
    )
    args = parser.parse_args()

    config = PreprocessConfig(
        sequence_length=args.sequence_length,
        frame_skip=args.frame_skip,
        use_legs_only=args.use_legs_only,
    )

    print("Building dataset from videos...")
    X, y_onehot, encoder = build_dataset(args.dataset_dir, config)
    print(f"Samples: {len(X)}, Sequence shape: {X.shape[1:]}, Classes: {list(encoder.classes_)}")

    X_train, X_test, y_train, y_test = split_dataset(X, y_onehot, config)
    class_weights = compute_class_weights(y_train)

    num_features = X.shape[2]
    num_classes = y_onehot.shape[1]
    model = build_gait_lstm_model(config.sequence_length, num_features, num_classes)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1),
        ModelCheckpoint(filepath=args.model_out, monitor="val_accuracy", save_best_only=True, mode="max"),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure final model artifact exists even if last epoch isn't best.
    if not os.path.exists(args.model_out):
        model.save(args.model_out)

    save_label_encoder(encoder, args.label_encoder_out)
    print(f"Saved model to: {args.model_out}")
    print(f"Saved label encoder to: {args.label_encoder_out}")

    # Evaluation
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")

    y_true = np.argmax(y_test, axis=1)
    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=encoder.classes_))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)
    plot_confusion_matrix(cm, encoder.classes_)

    # Optional: quick learning curves.
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Val")
    plt.title("Accuracy")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Val")
    plt.title("Loss")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
