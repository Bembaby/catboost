import json
import os
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as ort
from catboost import CatBoostClassifier, CatBoostRegressor

x = np.array([[0, 1, np.nan], [1, 1, 4], [2, 1, 3], [3, 1, 1], [4, 1, 0], [5, 1, 2], [6, 1, 5], [7, 1, 3]], dtype=np.float32)
y = np.array([0, 1, 1, 0, 0, 1, 1, 0])
driver = os.path.abspath(sys.argv[1])
print("ONNX", onnx.__version__, "ONNX Runtime", ort.__version__, flush=True)

def export(model, modern):
    model.save_model("tiny.cbm")
    subprocess.run([driver, "tiny.cbm", "tiny.onnx", json.dumps({"onnx_use_tree_ensemble": modern})], check=True)
    graph = onnx.load("tiny.onnx")
    onnx.checker.check_model(graph, full_check=modern)
    nodes = [n.op_type for n in graph.graph.node]
    assert ("TreeEnsemble" in nodes) == modern
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    return session

def compare(model, modern):
    session = export(model, modern)
    if not modern:
        model.save_model("upstream.onnx", format="onnx")
        upstream = onnx.load("upstream.onnx")
        onnx.checker.check_model(upstream)
        upstream_session = ort.InferenceSession(upstream.SerializeToString(), providers=["CPUExecutionProvider"])
    for rows in (x[:1], x):
        out = session.run(None, {"features": rows})
        if isinstance(model, CatBoostClassifier):
            if modern:
                np.testing.assert_array_equal(out[0], model.predict(rows))
            else:
                expected_labels, expected_prob = upstream_session.run(None, {"features": rows})
                np.testing.assert_array_equal(out[0], expected_labels)
                assert out[1] == expected_prob
                if not np.array_equal(expected_labels, model.predict(rows)):
                    print("Legacy label differs from native on both upstream and the branch:", list(expected_labels), list(model.predict(rows)), flush=True)
            np.testing.assert_allclose([[d[k] for k in model.classes_] for d in out[1]], model.predict_proba(rows), atol=1e-6)
        else:
            assert out[0].shape == (len(rows), 1)
            np.testing.assert_allclose(out[0].ravel(), model.predict(rows), atol=1e-5)

for nan_mode in ["Min", "Max"]:
    for target in ["regression", "default", "integer", "string"]:
        params = dict(iterations=7, depth=3, thread_count=1, verbose=False, nan_mode=nan_mode)
        if target == "regression":
            model = CatBoostRegressor(**params).fit(x, [2, 7, 6, 0, 1, 4, 9, 5])
        else:
            labels = np.array([0, 1] if target == "default" else [-8, 17] if target == "integer" else ["left", "right"])
            model = CatBoostClassifier(**params).fit(x, labels[y])
        compare(model, False)
        compare(model, True)
        model.set_scale_and_bias(1.75, -0.125)
        if target != "regression":
            model.set_probability_threshold(0.6)
        compare(model, True)
        print(nan_mode, target, "legacy and modern parity", flush=True)

model = CatBoostClassifier(iterations=2, depth=0, verbose=False, thread_count=1).fit(x, y.astype(bool))
for threshold in [0.0, 0.5, 1.0]:
    model.set_probability_threshold(threshold)
    compare(model, True)
print("depth-zero trees, boolean labels, threshold ties and endpoints passed", flush=True)
