import ast
import json

import pandas as pd

from tagger.data import (
    binarize_tags,
    clean_latex,
    frame_from_records,
    normalize_codes,
    read_ids,
    read_records,
)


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


def test_read_records_by_ids(tmp_path):
    for i, uid in enumerate(["aaa", "bbb", "ccc"]):
        (tmp_path / f"sample_{i}.json").write_text(json.dumps({"src_uid": uid}))
    ids_file = tmp_path / "ids.txt"
    # un src_uid et un nom de fichier, avec une ligne vide
    ids_file.write_text("aaa\nsample_2.json\n\n")
    ids = read_ids(ids_file)
    assert [r["src_uid"] for r in read_records(tmp_path, ids)] == ["aaa", "ccc"]
    assert [r["src_uid"] for r in read_records(tmp_path, ids, exclude=True)] == ["bbb"]
