"""Columns about the table itself are told from columns about the world by their names."""

import pandas as pd
import pytest

from natex.data.records import NOTE, PRECISION, record_columns


def _kinds(*names: str, **values) -> dict[str, str]:
    df = pd.DataFrame({n: values.get(n, ["a", "b"]) for n in names})
    return {n: kind for n, (kind, _) in record_columns(df).items()}


@pytest.mark.parametrize("name", [
    "Notes", "Training compute notes", "Source URL", "Link", "Log viewer", "Last modified",
    "Date added", "source_file", "Training compute estimation method", "Source 3",
    "Source for the price", "question_id", "Exclude from graph view", "Abstract",
])
def test_notes_links_and_sources_describe_the_row(name):
    assert _kinds("year", "score", name) == {name: NOTE}


@pytest.mark.parametrize("name", [
    "Accuracy Standard Error", "stderr", "90% CI high (USD)", "ci90_low", "ci_hi", "p-value",
    "Upper bound (%)", "Plotted date 90% range (low)", "H100e (95th percentile)", "se",
    "ERROR BARS for 90% interval", "sampling_weight", "fnlwgt",
])
def test_errors_intervals_and_weights_say_how_exact_a_number_is(name):
    assert _kinds("year", "score", name) == {name: PRECISION}


@pytest.mark.parametrize("name", [
    "birth weight", "energy source", "High", "low", "Error rate (%)", "Calibration Error",
    "Units recorded by China", "90th percentile researcher (USD per day)", "Education: High school",
    "Income three-way: Lower Income", "Rank", "GPT-5 (high)", "Harness version", "Max OP/s",
    "waste", "unlinked", "std", "Sebastian", "confidence",
])
def test_columns_about_the_world_are_left_alone(name):
    # "std" says how much something scatters, so it is about a number
    assert _kinds("year", "score", name) == ({name: PRECISION} if name == "std" else {})


def test_a_low_and_a_high_end_need_the_number_between_them():
    ends = ["Cost (low)", "Cost (high)"]
    assert _kinds("Cost", *ends) == dict.fromkeys(ends, PRECISION)
    assert _kinds("Cost (median)", *ends) == dict.fromkeys(ends, PRECISION)
    assert _kinds("price", "Low", "High") == {}  # the lowest and the highest price of a day
    assert _kinds("Low (USD)", "High (USD)", "Estimate (USD)") == dict.fromkeys(
        ["Low (USD)", "High (USD)"], PRECISION)


def test_a_spread_belongs_to_a_column_beside_it():
    assert _kinds("Accuracy", "Accuracy SE", "Overall std dev", "Overall mean") == {
        "Accuracy SE": PRECISION, "Overall std dev": PRECISION}
    assert _kinds("Region", "Sales SE") == {}  # sales in the south-east


def test_confidence_is_a_note_when_its_values_say_how_sure_somebody_was():
    df = pd.DataFrame({"Confidence": ["Confident", "Likely", "Speculative", None],
                       "confidence": [0.4, 0.8, 0.1, 0.3]})
    assert {n: k for n, (k, _) in record_columns(df).items()} == {"Confidence": NOTE}


def test_two_columns_of_one_name_are_no_problem():
    df = pd.DataFrame([[1, "x", "y"], [2, "z", "w"]], columns=["a", "Notes", "Notes"])
    assert set(record_columns(df)) == {"Notes"}
    assert record_columns(pd.DataFrame({1: [1, 2], "": [3, 4]})) == {}
