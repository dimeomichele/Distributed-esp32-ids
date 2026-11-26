"""Export a Keras model for distributed inference across an ESP32 and server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf

FEATURE_ORDER = [
    "flow_duration",
    "packet_count",
    "bytes_per_sec",
    "packets_per_sec",
    "pkt_len_mean",
    "pkt_len_std",
    "iat_mean",
    "iat_std",
]


def get_dense_layers(model):
    layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
    if not layers:
        raise RuntimeError("No Dense layers found in the model.")
    return layers


def activation_name(layer):
    act = layer.activation
    return "linear" if act is None else act.__name__


def print_model_architecture(model):
    print("\nDense layers:")
    for i, layer in enumerate(get_dense_layers(model)):
        print(f"  {i}: {layer.name}, units={layer.units}, activation={activation_name(layer)}")
    print()


def validate_model(model, dense_layers):
    if len(dense_layers) != 3:
        raise RuntimeError(f"The model must contain exactly 3 Dense layers. Found: {len(dense_layers)}")

    first, second, output = dense_layers
    first_w = first.get_weights()[0]
    if first_w.shape[0] != len(FEATURE_ORDER):
        raise RuntimeError(
            f"Unexpected number of features. The model requires {first_w.shape[0]} inputs, "
            f"but FEATURE_ORDER contains {len(FEATURE_ORDER)} features."
        )
    if second.get_weights()[0].shape[0] != first.units:
        raise RuntimeError("Incompatible dimensions between the first and second Dense layers.")
    if output.get_weights()[0].shape[0] != second.units:
        raise RuntimeError("Incompatible dimensions between the second Dense layer and the output.")

    for layer, expected in zip((first, second, output), ("relu", "relu", "softmax")):
        if activation_name(layer) != expected:
            raise RuntimeError(f"The {layer.name} layer must use {expected}. Found: {activation_name(layer)}")

    print("Architecture validated:")
    print(f"  Input:  {first_w.shape[0]}")
    print(f"  Edge:   Dense({first.units}, ReLU)")
    print(f"          Dense({second.units}, ReLU)")
    print(f"  Server: Dense({output.units}, Softmax)")
    return {
        "input_features": first_w.shape[0],
        "edge_hidden_1": first.units,
        "edge_output": second.units,
        "num_classes": output.units,
    }


def validate_scaler(scaler):
    for attr in ("mean_", "scale_"):
        if not hasattr(scaler, attr):
            raise RuntimeError(f"The scaler does not contain {attr}. It does not appear to be a valid StandardScaler.")

    mean = np.asarray(scaler.mean_, dtype=np.float32)
    scale = np.asarray(scaler.scale_, dtype=np.float32)

    if len(mean) != len(FEATURE_ORDER):
        raise RuntimeError(f"The scaler contains {len(mean)} features, but {len(FEATURE_ORDER)} are expected.")
    if len(scale) != len(FEATURE_ORDER):
        raise RuntimeError(f"The scaler contains {len(scale)} scale values, but {len(FEATURE_ORDER)} are expected.")
    if not np.all(np.isfinite(mean)):
        raise RuntimeError("The scaler's mean_ contains invalid values.")
    if not np.all(np.isfinite(scale)):
        raise RuntimeError("The scaler's scale_ contains invalid values.")
    if np.any(scale == 0):
        raise RuntimeError("The scaler contains at least one scale value equal to zero.")
    return mean, scale


def build_edge_model(model, scaler, dense_layers):
    first, second = dense_layers[:2]
    first_kernel, first_bias = [np.asarray(v, dtype=np.float32) for v in first.get_weights()]
    second_kernel, second_bias = [np.asarray(v, dtype=np.float32) for v in second.get_weights()]
    mean, scale = validate_scaler(scaler)

    scaled_kernel = first_kernel / scale[:, np.newaxis]
    scaled_bias = first_bias - np.sum((mean / scale)[:, np.newaxis] * first_kernel, axis=0)

    inputs = tf.keras.Input(shape=(len(FEATURE_ORDER),), dtype=tf.float32, name="features")
    x = tf.keras.layers.Dense(first.units, activation="relu", name="edge_dense_1")(inputs)
    x = tf.keras.layers.Dense(second.units, activation="relu", name="edge_dense_2")(x)
    edge_model = tf.keras.Model(inputs, x, name="ids_edge_model")
    edge_model.layers[1].set_weights([scaled_kernel, scaled_bias])
    edge_model.layers[2].set_weights([second_kernel, second_bias])
    return edge_model


def build_server_model(dense_layers):
    output_layer = dense_layers[2]
    output_kernel, output_bias = [np.asarray(v, dtype=np.float32) for v in output_layer.get_weights()]
    inputs = tf.keras.Input(shape=(output_kernel.shape[0],), dtype=tf.float32, name="edge_activations")
    outputs = tf.keras.layers.Dense(output_layer.units, activation="softmax", name="server_dense")(inputs)
    server_model = tf.keras.Model(inputs, outputs, name="ids_server_model")
    server_model.layers[1].set_weights([output_kernel, output_bias])
    return server_model


def convert_to_tflite(model, output_path):
    print(f"\nConverting: {model.name}")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = []
    tflite_model = converter.convert()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tflite_model)
    print(f"Saved: {path} ({len(tflite_model):,} bytes)")
    return tflite_model


def validate_tflite_models(edge_tflite_path, server_tflite_path, input_size, edge_output_size):
    print("\nValidating TFLite models...")

    def inspect(path):
        interpreter = tf.lite.Interpreter(model_path=str(path))
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
        return inp, out

    edge_in, edge_out = inspect(edge_tflite_path)
    server_in, server_out = inspect(server_tflite_path)

    print("Edge TFLite:")
    print(f"  input : {edge_in['shape']}")
    print(f"  output: {edge_out['shape']}")
    print("\nServer TFLite:")
    print(f"  input : {server_in['shape']}")
    print(f"  output: {server_out['shape']}")

    if int(edge_in["shape"][-1]) != input_size:
        raise RuntimeError("Edge model input is incompatible.")
    if int(edge_out["shape"][-1]) != edge_output_size:
        raise RuntimeError("Edge model output is incompatible.")
    if int(server_in["shape"][-1]) != edge_output_size:
        raise RuntimeError("Server model input is incompatible with the edge model output.")

    return {
        "edge_input_shape": edge_in["shape"].tolist(),
        "edge_output_shape": edge_out["shape"].tolist(),
        "server_input_shape": server_in["shape"].tolist(),
        "server_output_shape": server_out["shape"].tolist(),
    }


def save_metadata(output_path, architecture, tflite_shapes, model_path, scaler_path):
    metadata = {
        "project": "ESP32 WiFi Intrusion Detection System",
        "feature_order": FEATURE_ORDER,
        "original_model": str(model_path),
        "scaler": str(scaler_path),
        "architecture": {
            "input_features": architecture["input_features"],
            "edge": [
                {"type": "Dense", "units": architecture["edge_hidden_1"], "activation": "relu"},
                {"type": "Dense", "units": architecture["edge_output"], "activation": "relu"},
            ],
            "server": [{"type": "Dense", "units": architecture["num_classes"], "activation": "softmax"}],
        },
        "split": {
            "edge_input": architecture["input_features"],
            "edge_output": architecture["edge_output"],
            "server_input": architecture["edge_output"],
            "server_output": architecture["num_classes"],
        },
        "tflite_shapes": tflite_shapes,
    }
    path = Path(output_path)
    path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    print(f"\nSaved metadata: {path}")


def main():
    parser = argparse.ArgumentParser(description="Export the Keras IDS model as two TensorFlow Lite models: ESP32 edge + server.")
    parser.add_argument("--model", required=True, help="Path to the Keras model (.keras)")
    parser.add_argument("--scaler", required=True, help="Path to the StandardScaler (.joblib)")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    args = parser.parse_args()

    model_path = Path(args.model)
    scaler_path = Path(args.scaler)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    print_model_architecture(model)

    dense = get_dense_layers(model)
    architecture = validate_model(model, dense)

    print(f"\nLoading scaler: {scaler_path}")
    scaler = joblib.load(scaler_path)
    validate_scaler(scaler)
    print("Scaler validated.")

    print("\nBuilding EDGE model...")
    edge_model = build_edge_model(model, scaler, dense)
    print(f"EDGE model: {architecture['input_features']} -> {architecture['edge_hidden_1']} -> {architecture['edge_output']}")

    print("\nBuilding SERVER model...")
    server_model = build_server_model(dense)
    print(f"SERVER model: {architecture['edge_output']} -> {architecture['num_classes']}")

    edge_keras_path = output_dir / "split_edge.keras"
    server_keras_path = output_dir / "split_server.keras"
    edge_model.save(edge_keras_path)
    server_model.save(server_keras_path)
    print(f"\nSaved: {edge_keras_path}")
    print(f"Saved: {server_keras_path}")

    edge_tflite_path = output_dir / "split_edge.tflite"
    server_tflite_path = output_dir / "split_server.tflite"
    convert_to_tflite(edge_model, edge_tflite_path)
    convert_to_tflite(server_model, server_tflite_path)

    tflite_shapes = validate_tflite_models(
        edge_tflite_path,
        server_tflite_path,
        architecture["input_features"],
        architecture["edge_output"],
    )
    save_metadata(output_dir / "split_metadata.json", architecture, tflite_shapes, model_path, scaler_path)

    print("\n" + "=" * 60)
    print("SPLIT EXPORT COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"\nArchitecture: {architecture['input_features']} -> {architecture['edge_hidden_1']} -> {architecture['edge_output']} -> {architecture['num_classes']}")
    print(f"ESP32: {architecture['input_features']} -> {architecture['edge_hidden_1']} -> {architecture['edge_output']}")
    print(f"Server: {architecture['edge_output']} -> {architecture['num_classes']}")
    print("\nGenerated files:")
    for p in (edge_tflite_path, server_tflite_path, output_dir / "split_metadata.json"):
        print(f"  {p}")
    print("\nAdditional debug files:")
    for p in (edge_keras_path, server_keras_path):
        print(f"  {p}")
    print("\nThe ESP32 receives the 8 original features.")
    print("The StandardScaler is embedded in the first Dense layer.")
    print(f"The ESP32 outputs {architecture['edge_output']} activations.")
    print(
        "The server performs the final "
        f"{architecture['edge_output']} -> {architecture['num_classes']} "
        "Softmax classification."
    )


if __name__ == "__main__":
    main()
