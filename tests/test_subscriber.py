import importlib.util
from pathlib import Path

import numpy as np
import pytest

from subscriber import ids_subscriber

TRAIN_PATH = Path(__file__).resolve().parents[1] / "ml" / "train.py"
SPEC = importlib.util.spec_from_file_location("ml_train", TRAIN_PATH)
ml_train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ml_train)


class FakeInterpreter:
    def __init__(self, model_path):
        self.tensors = {}
        self.input_details = [
            {"dtype": np.float32, "shape": np.array([1, 3]), "index": 0}
        ]
        self.output_details = [
            {"dtype": np.float32, "shape": np.array([1, 2]), "index": 1}
        ]

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return self.input_details

    def get_output_details(self):
        return self.output_details

    def set_tensor(self, index, value):
        self.tensors[index] = value

    def invoke(self):
        pass

    def get_tensor(self, index):
        return np.array([[0.25, 0.75]], dtype=np.float32)


def build_test_model(tmp_path, monkeypatch):
    model_path = tmp_path / "server.tflite"
    model_path.touch()
    monkeypatch.setattr(
        ids_subscriber.tf.lite,
        "Interpreter",
        lambda model_path: FakeInterpreter(model_path),
    )
    return ids_subscriber.TFLiteServerModel(str(model_path))


def test_tflite_server_model_predicts_class_and_confidence(tmp_path, monkeypatch):
    model = build_test_model(tmp_path, monkeypatch)

    class_index, confidence, probabilities = model.predict([1.0, 2.0, 3.0])

    assert class_index == 1
    assert confidence == pytest.approx(0.75)
    assert np.allclose(probabilities, [0.25, 0.75])


def test_tflite_server_model_rejects_wrong_input_size(tmp_path, monkeypatch):
    model = build_test_model(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="Expected 3 activation values"):
        model.predict([1.0, 2.0])


def test_tflite_server_model_rejects_non_finite_values(tmp_path, monkeypatch):
    model = build_test_model(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="NaN or infinite"):
        model.predict([1.0, np.nan, 3.0])


def test_normalize_label_handles_web_attack_mojibake():
    assert ml_train.normalize_label("Web Attack ï¿½ Brute Force") == "Web Attack - Brute Force"
    assert ml_train.normalize_label("Web Attack ï¿½ XSS") == "Web Attack - XSS"
    assert ml_train.normalize_label("Web Attack ï¿½ Sql Injection") == "Web Attack - SQL Injection"
