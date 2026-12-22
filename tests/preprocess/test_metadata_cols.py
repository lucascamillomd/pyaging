"""metadata_cols accepts a single name or any list-like of names."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pyaging
from pyaging.preprocess import df_to_adata

FRAME = pd.DataFrame(
    {"cg1": [0.1, 0.2], "sex": ["F", "M"], "tissue": ["blood", "saliva"]},
    index=["s1", "s2"],
)


@pytest.mark.parametrize(
    ("metadata_cols", "expected"),
    [
        ("sex", ["sex"]),
        (("sex", "tissue"), ["sex", "tissue"]),
        (pd.Index(["tissue", "sex"]), ["tissue", "sex"]),
        (np.array(["sex", "tissue"]), ["sex", "tissue"]),
        (["sex", "tissue"], ["sex", "tissue"]),
    ],
)
def test_metadata_cols_accepts_a_name_or_list_like(metadata_cols, expected):
    adata = df_to_adata(FRAME[["cg1", *expected]], metadata_cols=metadata_cols, verbose=False)
    assert adata.obs.columns.tolist() == expected
    assert adata.var_names.tolist() == ["cg1"]
    assert adata.obs["sex"].tolist() == ["F", "M"]


@pytest.mark.parametrize("metadata_cols", ["age", ("sex", "age", "batch")])
def test_unknown_metadata_cols_are_named(metadata_cols):
    with pytest.raises(KeyError, match="Metadata columns not found in df: \\['age'"):
        df_to_adata(FRAME, metadata_cols=metadata_cols, verbose=False)


def test_repeated_metadata_col_is_added_once_and_the_result_can_be_saved(tmp_path):
    adata = df_to_adata(FRAME[["cg1", "sex"]], metadata_cols=["sex", "sex"], verbose=False)
    assert adata.obs.columns.tolist() == ["sex"]
    adata.write_h5ad(tmp_path / "result.h5ad")


def test_readme_quickstart_moves_the_example_metadata_out_of_the_features():
    """The README's df_to_adata call must accept the columns of its example dataset."""
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text()
    call = re.search(r"^adata = pya\.pp\.df_to_adata\(df.*\)$", readme, flags=re.MULTILINE).group()
    # GSE139307 carries these text columns next to its CpGs.
    df = pd.DataFrame(
        {"dataset": "GSE139307", "tissue_type": "whole_blood", "gender": ["F", "M"], "cg00000029": [0.1, 0.2]},
        index=["s1", "s2"],
    )
    namespace = {"pya": pyaging, "df": df}
    exec(call, namespace)
    assert namespace["adata"].var_names.tolist() == ["cg00000029"]
