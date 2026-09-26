"""
Model definition for pose-sequence gait classification.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM


def build_gait_lstm_model(sequence_length: int, num_features: int, num_classes: int) -> tf.keras.Model:
    """
    Architecture requested:
    - Input (sequence_length, num_features)
    - LSTM(128)
    - Dropout
    - LSTM(64)
    - Dense
    - Softmax output
    """
    model = Sequential(
        [
            Input(shape=(sequence_length, num_features)),
            LSTM(128, return_sequences=True),
            Dropout(0.3),
            LSTM(64),
            Dense(64, activation="relu"),
            Dropout(0.3),
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
