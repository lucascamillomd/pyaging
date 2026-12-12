"""Check dependency loading in fresh interpreters, independent of test collection."""

import subprocess
import sys


def test_dependencies_load_on_first_use():
    code = """
import sys
import pyaging as pya

assert {"pp", "pred", "predict", "preprocess"} <= set(dir(pya))
assert {"anndata", "torch", "numpy", "sklearn", "huggingface_hub"}.isdisjoint(sys.modules)
assert callable(pya.data.download_example_data)
assert {"anndata", "torch", "sklearn"}.isdisjoint(sys.modules)
assert pya.pp is pya.preprocess
assert {"torch", "sklearn"}.isdisjoint(sys.modules)
import pandas as pd
frame = pd.DataFrame({"x": [1.0, None], "y": [2.0, 3.0]})
assert pya.pp.df_to_adata(frame, imputer_strategy="constant", verbose=False).X[1, 0] == 0
assert "sklearn" not in sys.modules
assert pya.pred is pya.predict
assert callable(pya.pred.predict_age)
assert "sklearn" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
