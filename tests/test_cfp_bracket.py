import copy
import json
from pathlib import Path

import pytest

from cfb_predictor.playoffs.cfp import load_bracket

REAL = Path(__file__).resolve().parents[1] / "data" / "playoffs" / "cfp_2026.json"
RAW = json.loads(REAL.read_text())
FBS = set(RAW["seeds"])


def write(tmp_path, data):
    p = tmp_path / "b.json"
    p.write_text(json.dumps(data))
    return p


def test_real_file_loads():
    b = load_bracket(REAL, FBS)
    assert b["season"] == 2026 and len(b["seeds"]) == 12 and len(b["games"]) == 11
    assert sorted({g["round"] for g in b["games"]}) == [1, 2, 3, 4]


def test_unknown_team_rejected(tmp_path):
    with pytest.raises(ValueError, match="Miami"):
        load_bracket(REAL, FBS - {"Miami"})


def test_bad_reference_rejected(tmp_path):
    data = copy.deepcopy(RAW)
    data["games"][4]["b"] = "W:NOPE"
    with pytest.raises(ValueError, match="NOPE"):
        load_bracket(write(tmp_path, data), FBS)


def test_bad_site_rejected(tmp_path):
    data = copy.deepcopy(RAW)
    data["games"][0]["site"] = "home"
    with pytest.raises(ValueError, match="site"):
        load_bracket(write(tmp_path, data), FBS)


def test_bad_winner_rejected(tmp_path):
    data = copy.deepcopy(RAW)
    data["games"][0]["winner"] = "Georgia"  # not in BYU v Indiana
    with pytest.raises(ValueError, match="Georgia"):
        load_bracket(write(tmp_path, data), FBS)


def test_winner_from_earlier_game_accepted(tmp_path):
    data = copy.deepcopy(RAW)
    data["games"][0]["winner"] = "Indiana"
    data["games"][6]["winner"] = "Indiana"  # QF-Peach: Georgia v W:R1-8v9
    assert load_bracket(write(tmp_path, data), FBS)["games"][6]["winner"] == "Indiana"
