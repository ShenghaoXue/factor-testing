"""Collect the actual research family before computing any adjusted p-values."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from .inference import bhy


@dataclass(frozen=True)
class Hypothesis:
    diagnostic: str
    factor_name: str
    version: str
    horizon: int
    model: str = ""
    basis: str = ""
    portfolio_leg: str = ""


FamilyKey = Callable[[Hypothesis], str]


def default_family(test: Hypothesis, mode: str) -> str:
    if mode == "individual":
        return repr(test)
    name = test.diagnostic
    if name == "portfolio":
        name = f"portfolio/{test.basis}/{test.portfolio_leg}"
    elif mode == "combined":
        name = "ic_and_slopes"
    if mode == "by_horizon":
        name += f"/{test.horizon}"
    return name


def adjust_families(tables, config, family_key: FamilyKey | None = None):
    """Attach corrections by reference. Keep planned but missing tests in the count."""
    families = defaultdict(list)
    for diagnostic, table in tables.items():
        for key, row in table.items():
            test = Hypothesis(
                diagnostic,
                *key[:3],
                **(
                    {"basis": key[3], "portfolio_leg": key[4]}
                    if diagnostic == "portfolio"
                    else {"model": key[3]}
                    if diagnostic == "fama_macbeth"
                    else {}
                ),
            )
            if not row.get("primary_model", True):
                row.update(
                    family_id=None,
                    family_size=0,
                    alpha=config.alpha,
                    bhy_pvalue=float("nan"),
                    bhy_reject=False,
                )
                continue
            label = (
                family_key(test)
                if family_key is not None
                else default_family(test, config.family_mode)
            )
            if not isinstance(label, str) or not label.strip():
                raise ValueError("family_key must return a nonempty string for each hypothesis")
            families[label].append(row)
    for label, rows in families.items():
        p = pd.Series([row["nw_pvalue"] for row in rows], dtype=float)
        adjusted = bhy(p, config.alpha)
        for row, result in zip(rows, adjusted.itertuples(), strict=True):
            row.update(
                family_id=label,
                family_size=len(rows),
                alpha=config.alpha,
                bhy_pvalue=result.bhy_pvalue,
                bhy_reject=result.bhy_reject,
            )
