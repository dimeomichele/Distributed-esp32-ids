
import numpy as np
import tensorflow as tf
import joblib

MODEL_PATH = "ml/model.keras"
SCALER_PATH = "ml/scaler.joblib"
EDGE_PATH = "ml/split/split_edge.tflite"
SERVER_PATH = "ml/split/split_server.tflite"

N_SAMPLES = 1000
TOLERANCE = 1e-4

print("Loading original model and scaler...")

model = tf.keras.models.load_model(
    MODEL_PATH, compile=False
)
scaler = joblib.load(SCALER_PATH)

print("Loading TFLite models...")

edge = tf.lite.Interpreter(model_path=EDGE_PATH)
edge.allocate_tensors()
edge_in = edge.get_input_details()[0]
edge_out = edge.get_output_details()[0]

server = tf.lite.Interpreter(model_path=SERVER_PATH)
server.allocate_tensors()
server_in = server.get_input_details()[0]
server_out = server.get_output_details()[0]

# Generate random samples and compare predictions.
rng = np.random.default_rng(42)
X_raw = (
    rng.normal(size=(N_SAMPLES, len(scaler.mean_)))
    * scaler.scale_
    + scaler.mean_
).astype(np.float32)

# Original Pipeline: scaling + completemodel.
X_scaled = scaler.transform(X_raw).astype(np.float32)
original_probs = model.predict(X_scaled, verbose=0)

# Pipeline distributed: edge -> server.
split_probs = []

for sample in X_raw:
    edge.set_tensor(
        edge_in["index"], sample.reshape(1, -1)
    )
    edge.invoke()

    activations = edge.get_tensor(edge_out["index"])

    server.set_tensor(
        server_in["index"], activations
    )
    server.invoke()

    probs = server.get_tensor(server_out["index"])
    split_probs.append(probs[0])

split_probs = np.asarray(split_probs)

# Probability differences and class agreement.
max_diff = float(
    np.max(np.abs(original_probs - split_probs))
)
mean_diff = float(
    np.mean(np.abs(original_probs - split_probs))
)

original_classes = np.argmax(original_probs, axis=1)
split_classes = np.argmax(split_probs, axis=1)

same_classes = int(
    np.sum(original_classes == split_classes)
)

print("\n===== EQUIVALENCE TEST =====")
print(f"Samples tested: {N_SAMPLES}")
print(f"Maximum probability difference: {max_diff:.8f}")
print(f"Mean probability difference:    {mean_diff:.8f}")
print(f"Identical predicted classes:    {same_classes}/{N_SAMPLES}")

if max_diff <= TOLERANCE and same_classes == N_SAMPLES:
    print("\nPASS: original and split models are equivalent.")
else:
    print("\nFAIL: inspect the differences before proceeding.")
    raise SystemExit(1)
