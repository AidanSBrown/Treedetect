"""Stage 6 — the Markov community model: composition and raw rates per Z* band (community_table), the optional
canopy-opening recruitment, and the annual transition matrix. The same functions reproduce the paper's
markov_community_table.csv and markov_transition_matrix.csv byte for byte from its inputs (checked outside the
test suite, since those inputs are not distributed)."""

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

from Treedetect.sites import DATUMS, SALMAX
from Treedetect.treetrack import (
    build_combined_transitions,
    build_survival_panel,
    canopy_opening_recruitment,
    community_table,
    convert_wide_to_long,
    track_trees,
    transition_matrix,
)


def _hand_case():
    """One site, one band (Z* 1.0-1.25), latest flight 2021: 4 canopy trees, 2 shrubs, 2 snags (8 stems).
    Panel: 10 one-year Alive intervals with 1 death; 4 two-year Dead intervals with 1 fall (8 snag-years)."""
    heights = [20, 20, 20, 20, 5, 5, 20, 20]
    labels = ["Alive"] * 6 + ["Dead"] * 2
    comb = pd.DataFrame({"site_id": "aa", "tree_id": [f"t{i}" for i in range(8)], "year": 2021,
                         "label": labels, "canopy_height": heights, "veg_class": ["tree"] * 4 + ["shrub"] * 2 + ["tree"] * 2,
                         "z_elevation": 1.1})
    alive = pd.DataFrame({"site_id": "aa", "z_elevation": 1.1, "start_state": "Alive", "interval_length": 1,
                          "mortality_event": [1] + [0] * 9, "fall_event": 0})
    dead = pd.DataFrame({"site_id": "aa", "z_elevation": 1.1, "start_state": "Dead", "interval_length": 2,
                         "mortality_event": 0, "fall_event": [1, 0, 0, 0]})
    return comb, pd.concat([alive, dead], ignore_index=True)


def test_community_table_by_hand():
    comb, panel = _hand_case()
    t = community_table(comb, panel, min_stems=1, min_exposure=1, fall_min_exposure=1, pooled=False)
    assert len(t) == 1
    r = t.iloc[0]
    assert (r.site_id, r.z_mid, r.z_lo, r.z_hi, r.n_stems) == ("aa", 1.125, 1.0, 1.25, 8)
    assert (r.f_canopy, r.f_shrub, r.f_snag, r.f_alive) == (0.5, 0.25, 0.25, 0.75)
    assert r.m_hazard == pytest.approx(0.1) and r.raw_m_exp == 10                   # 1 death / 10 tree-years
    assert r.mort_prob_annual == pytest.approx(1 - np.exp(-0.1))
    assert r.fall_hazard == pytest.approx(0.125) and r.fall_basis == "per-band"     # 1 fall / 8 snag-years
    assert r.fall_prob_annual == pytest.approx(1 - np.exp(-0.125))
    assert "salinity" not in t.columns


def test_thresholds_blank_rates_and_fall_back_to_the_site_rate():
    comb, panel = _hand_case()
    t = community_table(comb, panel, min_stems=1, min_exposure=11, fall_min_exposure=9, pooled=False,
                        salinity={"aa": 7.0})
    r = t.iloc[0]
    assert np.isnan(r.m_hazard) and np.isnan(r.mort_prob_annual)                    # 10 tree-years < 11
    assert r.fall_basis == "site-flat" and r.fall_hazard == pytest.approx(0.125)     # 8 snag-years < 9
    assert r.salinity == 7.0
    assert community_table(comb, panel, min_stems=9, pooled=False).empty             # 8 stems < 9
    assert transition_matrix(t).empty                                                # no mortality rate: band skipped


@pytest.fixture(scope="module")
def example_tables(tmp_path_factory):
    d = tmp_path_factory.mktemp("tracked")
    files = {y: str(REPO / "examples" / "data" / f"mn_{y}_full.csv") for y in (2021, 2022, 2023)}
    convert_wide_to_long(track_trees("mn", files)).to_csv(d / "mn_tracked_trees.csv", index=False)
    comb = build_combined_transitions(str(d), DATUMS, SALMAX)
    panel = build_survival_panel(comb)
    return comb, panel


def test_example_data_tables_are_consistent(example_tables):
    comb, panel = example_tables
    t = community_table(comb, panel, sites=["mn"])
    assert t.site_id.tolist() == ["mn"] * (len(t) // 2) + ["ALL"] * (len(t) // 2)      # each site, then the pooled rows
    mn, pooled = t[t.site_id == "mn"].reset_index(drop=True), t[t.site_id == "ALL"].reset_index(drop=True)
    pd.testing.assert_frame_equal(mn.drop(columns="site_id"), pooled.drop(columns="site_id"))   # one site: ALL == mn
    assert np.allclose(mn[["f_canopy", "f_shrub", "f_snag"]].sum(axis=1), 1.0)
    probs = mn[["mort_prob_annual", "fall_prob_annual"]].stack().dropna()   # pandas 3 keeps NaN in stack()
    assert ((probs >= 0) & (probs <= 1)).all()
    assert (mn.n_stems >= 20).all() and mn.m_hazard.notna().sum() == 4   # bands with >= 100 tree-years
    assert mn.m_hazard.dropna().round(4).tolist() == [0.0539, 0.0283, 0.0077, 0.0183]


def test_recruitment_is_optional_and_shapes_the_matrix(example_tables):
    comb, panel = example_tables
    t = community_table(comb, panel, sites=["mn"], pooled=False)
    m = transition_matrix(t)
    assert set(m.kind) == {"markov"} and "External" not in set(m.from_state)
    sums = m.groupby(["z_mid", "from_state"]).annual_prob.sum()
    assert np.allclose(sums, 1.0)                                           # every state's row is a distribution
    rt = canopy_opening_recruitment(t)
    assert {"recruit_rate", "recruit_maint", "sft_velocity"} <= set(rt.columns) and "recruit_rate" not in t.columns
    assert (rt.recruit_rate >= 0).all() and rt.sft_velocity.nunique() == 1 and rt.sft_velocity.iloc[0] > 0
    assert rt.recruit_rate.idxmax() not in (rt.index[0], rt.index[-1])      # peaks mid-gradient, not at either end
    mr = transition_matrix(rt)
    src = mr[mr.kind == "source"]
    assert (src.from_state == "External").all() and (src.to_state == "Shrub").all()
    assert len(src) == rt.m_hazard.notna().sum()
