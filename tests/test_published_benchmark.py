"""The benchmark on published tables, offline: unpacking, one table, and the summary."""

import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "run_published.py"


@pytest.fixture
def bench(monkeypatch):
    spec = importlib.util.spec_from_file_location("run_published", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


def _tar(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as t:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            t.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


@pytest.mark.parametrize("pack", [_zip, _tar])
def test_only_csv_files_leave_an_archive_and_never_their_folder(bench, pack):
    files = {"pkg/data/a.csv": b"x\n1\n", "../../b.csv": b"y\n2\n", "pkg/run.py": b"boom",
             "pkg/tests/results/c.csv": b"z\n3\n"}
    assert dict(bench._csv_files(pack(files))) == {"a.csv": b"x\n1\n", "b.csv": b"y\n2\n"}


def test_an_effect_is_found_blind_and_with_a_hint(bench, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    margin = rng.uniform(-50, 50, 1200)
    df = pd.DataFrame({"margin": margin, "vote": 40 + 0.2 * margin + 8 * (margin >= 0)
                       + rng.normal(0, 5, 1200)})
    (tmp_path / "pkg").mkdir()
    df.to_csv(tmp_path / "pkg" / "senate.csv", index=False)
    effect = bench.Published(
        "senate",
        "8 points",
        "nobody",
        bench._is("rd", "vote", near=(-1, 1), sign=1),
        {"at": [("margin", 0, "winning")]},
    )
    monkeypatch.setattr(bench, "PUBLISHED", (effect,))
    out = pd.DataFrame(bench.report(tmp_path / "pkg" / "senate.csv", seed=0))
    assert set(out["named"]) == {"", "at"} and out["effect"].iloc[0] == pytest.approx(8, abs=2)
    text = bench.summary(out)
    assert text.count("strong: ") == 2 and "not found" not in text and "1 tables" in text
    # the wrong sign is another effect
    monkeypatch.setattr(
        bench, "PUBLISHED", (bench.Published("senate", "x", "y", bench._is("rd", "vote", sign=-1)),)
    )
    assert "not found" in bench.summary(
        pd.DataFrame(bench.report(tmp_path / "pkg" / "senate.csv", seed=0))
    )


def test_a_size_that_is_not_the_published_one_is_said(bench, monkeypatch):
    """20.8 hours of training with an interval from 15.8 to 25.9 are not the 34 of the paper."""
    for size, said in ((34, ", but 34 was published"), (21, "")):
        monkeypatch.setattr(bench, "PUBLISHED", (bench.Published(
            "jobtraining", "34 hours", "nobody", None, size={"hrsemp": size}),))
        out = pd.DataFrame([{
            "package": "p", "table": "jobtraining", "named": "", "questions": 1, "grade": "strong",
            "published": 0, "seen": "lead", "target": "hrsemp", "effect": 20.8, "low": 15.8,
            "high": 25.9, "unit": ""}])
        assert f"strong: hrsemp 20.8 [15.8, 25.9]{said} |" in bench.summary(out)
