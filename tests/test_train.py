"""Check that training and tuning never look ahead in time."""

import pandas as pd
import pytest

from src.train import split_by_year, time_folds

SEASONS = pd.DataFrame({"year": [2016, 2017, 2017, 2018, 2019, 2020, 2024]})


def test_split_by_year():
    train, test = split_by_year(SEASONS)
    assert train["year"].max() == 2019
    assert test["year"].min() == 2020


def test_time_folds_train_only_on_earlier_years():
    train, _ = split_by_year(SEASONS)
    folds = list(time_folds(train, n_folds=2))
    assert [later["year"].unique().tolist() for _, later in folds] == [[2018], [2019]]
    assert all(earlier["year"].max() < later["year"].min() for earlier, later in folds)


def test_time_folds_refuses_test_years():
    with pytest.raises(ValueError):
        list(time_folds(SEASONS))
