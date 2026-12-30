"""One reader for dates, numbers and yes/no answers, shared by every command."""

import json

import numpy as np
import pandas as pd
import pytest

from natex.data.parse import read_value, typed_frame
from natex.intake.analyst import study
from natex.survey.registry import DeclaredInputs


def _messy(n=60):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "opened": pd.date_range("2019-01-15", periods=n, freq="MS").strftime("%d %b %Y"),
        "closed": pd.date_range("2020-01-15", periods=n, freq="MS"),
        "price": [f"${1000 + 10 * i:,}" for i in range(n)],
        "member": rng.choice(["Yes", "No"], n),
        "arm": rng.choice([1, 2], n),
        "city": rng.choice(["Oslo", "Bern"], n),
        "age_range": rng.choice(["10-12", "13-15"], n),
        "score": rng.normal(size=n),
    })


def test_dates_numbers_and_answers_become_numbers_and_names_stay():
    df = _messy()
    out, read_as = typed_frame(df)
    assert read_as == {"opened": "date", "closed": "date", "price": "number", "member": "yes/no",
                       "arm": "yes/no"}
    assert out["closed"].iloc[12] - out["closed"].iloc[0] == pytest.approx(1.0, abs=0.01)
    assert out["price"].iloc[1] == 1010.0
    assert set(out["member"]) == {0.0, 1.0} == set(out["arm"])
    assert (out["arm"] == (df["arm"] == 2)).all()
    for name in ("city", "age_range", "score"):
        pd.testing.assert_series_equal(out[name], df[name])
    again, nothing = typed_frame(out)
    pd.testing.assert_frame_equal(again, out)
    assert nothing == {}


def test_missing_cells_stay_missing():
    df = pd.DataFrame({"d": ["2020-01-01", None, "2021-01-01"], "a": ["yes", None, "no"],
                       "b": pd.array([True, None, False], dtype="boolean"), "x": ["1,000", "", "3"]})
    out, _ = typed_frame(df)
    assert out["d"].isna().tolist() == out["a"].isna().tolist() == [False, True, False]
    assert out["b"].isna().tolist() == [False, True, False]
    assert out["x"].isna().tolist() == [False, True, False]


def test_values_are_read_like_columns():
    assert read_value("2022") == 2022.0 and read_value(3) == 3.0
    assert read_value("2020-07-02") == pytest.approx(2020.5)
    assert read_value("2023Q2") == pytest.approx(2023.0 + 90 / 365)
    with pytest.raises(ValueError, match="neither a number nor a date"):
        read_value("soon")


def test_declared_dates_are_accepted():
    d = DeclaredInputs(cutoffs={"opened": "2020-07-02", "score": [0.5, "1.5"]},
                       thresholds={"price": "1200"}, t0="2020-07-02")
    assert d.cutoffs["opened"] == (pytest.approx(2020.5),)
    assert d.cutoffs["score"] == (0.5, 1.5)
    assert d.thresholds["price"] == (1200.0,)
    assert d.t0 == pytest.approx(2020.5)


def test_study_reads_dates_and_a_saved_report_replays(tmp_path):
    df = _messy()
    csv = tmp_path / "messy.csv"
    df.to_csv(csv, index=False)
    rep = study(csv, rng=np.random.default_rng(0), out=tmp_path)
    kinds = {c.name: c for c in rep.profile.columns}
    assert kinds["opened"].is_numeric and kinds["opened"].is_time_like
    assert kinds["member"].is_binary and kinds["arm"].is_binary
    assert rep.read_as["opened"] == "date"
    saved = json.loads((tmp_path / "intake_report.json").read_text())
    assert saved["read_as"] == rep.read_as
    assert rep.load(tmp_path / "intake_report.json").read_as == rep.read_as
