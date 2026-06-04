"""Python-native bundled datasets."""

from __future__ import annotations

from importlib.resources import files

import pandas as pd


def grn_params_100() -> pd.DataFrame:
    """Load the MVP Python-native 100-gene example GRN."""
    path = files("scmultisim.data").joinpath("GRN_params_100.csv")
    return pd.read_csv(path)
