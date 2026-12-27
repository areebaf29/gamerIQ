"""The rule functions that label the synthetic dataset and drive the UI text.

app.py builds a Flask app at import time but does no I/O there, so the helpers
can be imported and checked without a database or a running server.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import (addiction_label, calc_productivity_drop, cluster_of,
                 fit_clusters, generate_dataset)


def test_professional_players_are_assumed_to_have_no_productivity_drop():
    assert calc_productivity_drop("Professional", 10, 3) == 0


def test_the_drop_is_zero_up_to_three_hours_of_playtime():
    for hours in (0, 1, 3):
        assert calc_productivity_drop("Casual", hours, 8) == 0


def test_each_hour_over_three_costs_eight_points():
    assert calc_productivity_drop("Casual", 4, 8) == 8
    assert calc_productivity_drop("Casual", 6, 8) == 24


def test_lost_sleep_adds_seven_points_per_hour_under_six():
    assert calc_productivity_drop("Casual", 3, 5) == 7
    assert calc_productivity_drop("Casual", 3, 4) == 14
    assert calc_productivity_drop("Casual", 3, 6) == 0     # exactly six is fine


def test_the_drop_is_capped_at_one_hundred():
    assert calc_productivity_drop("Hardcore", 20, 2) == 100


def test_the_drop_is_never_negative():
    assert calc_productivity_drop("Casual", 0, 12) >= 0


def test_seven_hours_of_playtime_is_high_risk():
    assert addiction_label(7, 8, 1, 0) == "High"


def test_five_hours_with_short_sleep_is_high_risk():
    assert addiction_label(5, 5.9, 1, 0) == "High"
    assert addiction_label(5, 6.0, 1, 0) == "Low"     # sleep is fine, rage is low


def test_five_hours_with_high_rage_is_high_risk():
    assert addiction_label(5, 8, 7, 0) == "High"
    assert addiction_label(5, 8, 6, 0) == "Low"


def test_a_large_productivity_drop_alone_marks_high_risk():
    assert addiction_label(1, 9, 1, 50) == "High"
    assert addiction_label(1, 9, 1, 49) == "Low"


def test_clusters_are_fitted_and_named_by_mean_playtime():
    df = generate_dataset(500)
    km, mapping = fit_clusters(df)
    assert sorted(mapping.values()) == ["Balanced", "High Engagement", "Low Engagement"]
    means = {mapping[c]: float(km.cluster_centers_[c][0]) for c in mapping}
    assert means["Low Engagement"] < means["Balanced"] < means["High Engagement"]
    assert cluster_of(km, mapping, 1.0, 8.0) == "Low Engagement"
    assert cluster_of(km, mapping, 15.0, 6.0) == "High Engagement"


def test_the_generated_dataset_has_the_documented_shape_and_labels():
    df = generate_dataset(500)
    assert list(df.columns) == ["playtime", "sleep", "gaming_days", "rage_level",
                                "productivity_drop", "addiction", "player_type"]
    # Rows whose playtime + sleep exceed a 24-hour day are dropped.
    assert 0 < len(df) <= 500
    assert set(df["addiction"]) == {"High", "Low"}
    assert set(df["player_type"]) <= {"Casual", "Competitive", "Hardcore"}


def test_generated_rows_respect_the_24_hour_day():
    df = generate_dataset(500)
    assert (df["playtime"] + df["sleep"] <= 24).all()


def test_the_generator_is_deterministic():
    a = generate_dataset(200)
    b = generate_dataset(200)
    assert a.equals(b)
