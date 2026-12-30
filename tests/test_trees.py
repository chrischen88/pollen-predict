"""Check which seasons are used for the tree target."""

import pandas as pd

from src.trees import select_tree_seasons


def test_keeps_only_usable_tree_seasons_with_a_location():
    starts = pd.DataFrame(
        {
            "site": ["A", "A", "A", "NOWHERE"],
            "state": "XX",
            "pollen_type": ["GroupedTrees", "GroupedTrees", "GroupedWeeds", "GroupedTrees"],
            "year": [2018, 2019, 2019, 2019],
            "usable": [True, False, True, True],
        }
    )
    pollen = pd.DataFrame({"site": ["A", "A"], "state": "XX", "zip": "01234"})
    result = select_tree_seasons(starts, pollen)
    assert result["year"].tolist() == [2018]
    assert result["zip"].tolist() == ["01234"]
