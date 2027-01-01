"""Study CNN–GRU. The historical interface receives exactly zero future-weather values."""
import os
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
HORIZON=12



def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

def shared_station_attention(x, prefix):
    """Temporal attention over historical sequence states."""
    scores = layers.Dense(64, activation="tanh", name=f"{prefix}_attention_hidden")(x)
    scores = layers.Dense(1, name=f"{prefix}_attention_score")(scores)
    alpha = layers.Softmax(axis=1, name=f"{prefix}_temporal_attention")(scores)
    return layers.Lambda(
        lambda q: tf.reduce_sum(q[0] * q[1], axis=1),
        name=f"{prefix}_attention_context",
    )([x, alpha])

def build_model(model_name: str, lookback: int, n_features: int, n_future: int):
    sequence = keras.Input((lookback, n_features), name="sequence")
    last_scaled = keras.Input((1,), name="last_scaled")
    future_weather = keras.Input((HORIZON, n_future), name="future_weather")

    # Shared station feature attention / feature gate.
    feature_weights = layers.Dense(
        n_features, activation="sigmoid", name=f"{model_name}_feature_attention"
    )(sequence)
    x = layers.Multiply(name=f"{model_name}_feature_gate")([sequence, feature_weights])

    if model_name == "CNN-GRU":
        x = layers.Conv1D(96, 3, padding="causal", activation="swish", name="cnn_backbone")(x)
        x = layers.GRU(96, return_sequences=True, unroll=True, name="gru_backbone")(x)
    else:
        raise ValueError(model_name)

    x = layers.LayerNormalization(name=f"{model_name}_sequence_norm")(x)
    context = shared_station_attention(x, model_name)

    # Zero-valued placeholder branch retained for the architecture match.
    weather = layers.Conv1D(
        48, 3, padding="causal", activation="swish",
        name=f"{model_name}_weather_encoder",
    )(future_weather)
    weather_scores = layers.Dense(1, name=f"{model_name}_weather_score")(weather)
    weather_alpha = layers.Softmax(axis=1, name=f"{model_name}_weather_attention")(weather_scores)
    weather_context = layers.Lambda(
        lambda q: tf.reduce_sum(q[0] * q[1], axis=1),
        name=f"{model_name}_weather_context",
    )([weather, weather_alpha])

    # Shared residual forecast head.
    z = layers.Concatenate(name=f"{model_name}_fusion")([
        context, last_scaled, weather_context
    ])
    z = layers.Dense(160, activation="swish", name=f"{model_name}_dense_1")(z)
    z = layers.Dropout(0.20, name=f"{model_name}_dropout")(z)
    z = layers.Dense(96, activation="swish", name=f"{model_name}_dense_2")(z)
    delta = layers.Dense(
        HORIZON, kernel_initializer="zeros", bias_initializer="zeros",
        name=f"{model_name}_residual_forecast",
    )(z)

    model = keras.Model(
        [sequence, last_scaled, future_weather], delta,
        name=f"Station_Attention_{model_name.replace('-', '_')}",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(5e-4, clipnorm=1.0),
        loss="mse",
        metrics=["mae"],
    )
    return model
