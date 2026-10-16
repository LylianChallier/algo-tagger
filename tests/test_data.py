import ast

import pandas as pd

from tagger.data import binarize_tags, clean_latex, frame_from_records, normalize_codes


def test_clean_latex():
    out = clean_latex("$$$1 \\le n \\le 2 \\cdot 10^5$$$")
    assert "$$$" not in out and "<=" in out and "*" in out


def test_clean_latex_handles_missing():
    assert clean_latex(None) == "" and clean_latex(float("nan")) == ""


def test_python2_print_is_converted():
    (code,) = normalize_codes(["x = input()\nprint x\n"])
    ast.parse(code)


def test_binarize_with_fixed_vocabulary():
    df = pd.DataFrame({"tags": [["dp", "math"], ["unknown"]]})
    Y, tags = binarize_tags(df, ["dp", "math"])
    assert tags == ["dp", "math"] and Y.tolist() == [[1, 1], [0, 0]]


def test_frame_tolerates_missing_fields():
    df = frame_from_records(
        [{"prob_desc_description": "hello", "source_code": "print(1)"}]
    )
    assert df["tags"].iloc[0] == [] and df["statement"].iloc[0] == "hello"
