"""external_test/rule_g.py: rule g of docs/external_test_spec.md applied
without changing a frozen file. Written before the code.

Hand-worked:
  The code table. The frozen table has codes 4431 (planting, management) and
    4310 (not management). With codes 6101 and 4344 under rule g the table
    gains two rows, both counted as management, in the rule's own category;
    the frozen rows are unchanged. A code already in the table is refused.
  The inserted category. A script with one line "MANAGEMENT_CODES = {" gains
    one line after it naming the rule's category and its codes; a script
    with no such line, or with two, is refused.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_test"))
import rule_g  # noqa: E402


def test_code_table_by_hand():
    frozen = pd.DataFrame({"activity_code": ["4431", "4310"], "activity": ["Plant Trees", "Survey"],
                           "category": ["planting", "not management"], "counts_as": ["management", "not management"],
                           "records": ["640", "3"], "records_counted_as_management": ["640", "0"]})
    out = rule_g.code_table(frozen, {"6101": "Wildlife Habitat Prescribed fire", "4344": "Vegetative Competition Survey"})
    assert out.iloc[:2].equals(frozen)
    added = out.iloc[2:]
    assert added["activity_code"].tolist() == ["4344", "6101"]
    assert (added["counts_as"] == "management").all()
    assert (added["category"] == rule_g.CATEGORY).all()
    assert out.loc[out["counts_as"] == "management", "activity_code"].tolist() == ["4431", "4344", "6101"]
    with pytest.raises(SystemExit):
        rule_g.code_table(frozen, {"4310": "Survey"})


def test_inserted_category_by_hand():
    src = 'A = 1\nMANAGEMENT_CODES = {\n    "planting": ["4431"],\n}\n'
    out = rule_g.insert_category(src, ["6101", "4344"])
    assert out == ('A = 1\nMANAGEMENT_CODES = {\n    "' + rule_g.CATEGORY + '": ["4344", "6101"],\n'
                   '    "planting": ["4431"],\n}\n')
    ns = {}
    exec(out, ns)
    assert ns["MANAGEMENT_CODES"][rule_g.CATEGORY] == ["4344", "6101"] and ns["MANAGEMENT_CODES"]["planting"] == ["4431"]
    with pytest.raises(SystemExit):
        rule_g.insert_category("A = 1\n", ["6101"])
    with pytest.raises(SystemExit):
        rule_g.insert_category(src + src, ["6101"])


def test_fire_family_code_by_hand():
    """Amendment 3a. Code 1116 joins the fire family: in the code table it gets
    the family's category and counts as fire, so it is neither management
    nor in the rule-g rows; in the areas script's text it is added to the
    one FACTS_FIRE_CODES line, and the burn codes' line is untouched."""
    frozen = pd.DataFrame({"activity_code": ["4431", "1117"], "activity": ["Plant Trees", "Wildfire"],
                           "category": ["planting", rule_g.FIRE_CATEGORY], "counts_as": ["management", "fire"],
                           "records": ["640", "2"], "records_counted_as_management": ["640", "0"]})
    out = rule_g.code_table(frozen, {"6101": "Wildlife Habitat Prescribed fire"}, {"1116": "Wildland Fire Use"})
    row = out.set_index("activity_code").loc["1116"]
    assert row["category"] == rule_g.FIRE_CATEGORY == "fire (in the combined perimeter layer)" and row["counts_as"] == "fire"
    assert out.loc[out["counts_as"] == "management", "activity_code"].tolist() == ["4431", "6101"]
    with pytest.raises(SystemExit):
        rule_g.code_table(frozen, {"1116": "x"}, {"1116": "Wildland Fire Use"})
    src = 'FACTS_FIRE_CODES = ["1111", "1117"]\nFACTS_BURN_CODES = ["1111"]\n'
    new = rule_g.insert_fire_codes(src, ["1116"])
    assert new == 'FACTS_FIRE_CODES = ["1111", "1117", "1116"]\nFACTS_BURN_CODES = ["1111"]\n'
    assert rule_g.insert_fire_codes(src, []) == src
    with pytest.raises(SystemExit):
        rule_g.insert_fire_codes("A = 1\n", ["1116"])
    with pytest.raises(SystemExit):
        rule_g.insert_fire_codes(src, ["1117"])
