"""Rule g of docs/external_test_spec.md, applied without changing a frozen
file: "A management code with no rule is treated as management (the point is
censored), and the code is logged."

The frozen pipeline stops on a FACTS activity code that its code table does
not list (docs/freeze.md, "Things that stop a run"). Two frozen scripts hold
the codes:
  extract/prepare_sampling_areas.py  lists the codes in its own text and only
      reports the table (it applies no management); an unlisted code stops it;
  extract/sample_points.py  reads which codes count as management from the
      frozen table data/interim/facts_management_codes.csv and sets each
      point's management date from them.
This wrapper runs both scripts' own code, with the run's fire list and run
folder exactly as run_external.py sets them, and two things added for the
codes rule g names:
  areas   one category line, CATEGORY with the codes, inserted into the
          areas script's text in memory before it runs (insert_category);
          the script file is not changed and must equal the frozen tag's;
  points  the points script run unmodified, with the code-table path it reads
          pointed at a copy in the run folder: the frozen table plus one row
          per code, counted as management (code_table).
Amendment 3a: a code named with --fire-codes (1116, Wildland Fire Use) joins the
fire family instead: it is added to the areas script's FACTS_FIRE_CODES line in
memory and to the run's code table as a fire code, so it is neither management
nor, like 1117 to 1119, part of the perimeter layer (insert_fire_codes).
The codes, their names, the inserted line and both checks are written to
<run>/rule_g.json. As in run_external.py, the frozen files are verified
before, and the project's other data folders must be unchanged after.

Usage: .venv/bin/python external_test/rule_g.py --fires LIST.csv --out data/results_external/NAME --codes 6101,4344 [--fire-codes 1116]
Then:  .venv/bin/python run_external.py --fires LIST.csv --out data/results_external/NAME --from medians
"""
import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_test"))
sys.path.insert(0, str(ROOT))
TAG = "frozen-for-external-test"
CATEGORY = "no rule: treated as management (external test, rule g)"
FIRE_CATEGORY = "fire (in the combined perimeter layer)"     # the fire family's category in the frozen table
FIRE_LINE = "FACTS_FIRE_CODES = ["
ANCHOR = "MANAGEMENT_CODES = {\n"
AREAS, POINTS = ROOT / "extract" / "prepare_sampling_areas.py", ROOT / "extract" / "sample_points.py"
FACTS_GDB, FACTS_LAYER = ROOT / "data" / "external" / "facts" / "Actv_CommonAttribute_PL_Region05.gdb", "Actv_CommonAttribute_PL"


def code_table(frozen, names, fire_names=None):
    """The frozen code table plus one row per rule-g code (code -> activity
    name), counted as management, and one per fire-family code (amendment 3a),
    in the family's category and counted as fire. A code the table already
    lists, or named twice, is refused."""
    fire_names = fire_names or {}
    clash = sorted((set(names) | set(fire_names)) & set(frozen["activity_code"])) + sorted(set(names) & set(fire_names))
    if clash:
        raise SystemExit(f"STOP: these codes already have a rule, or are named twice: {clash}")
    added = pd.DataFrame({"activity_code": sorted(names), "activity": [names[c] for c in sorted(names)],
                          "category": CATEGORY, "counts_as": "management", "records": "",
                          "records_counted_as_management": ""})
    fire = pd.DataFrame({"activity_code": sorted(fire_names), "activity": [fire_names[c] for c in sorted(fire_names)],
                         "category": FIRE_CATEGORY, "counts_as": "fire", "records": "",
                         "records_counted_as_management": ""})
    return pd.concat([frozen, added[frozen.columns], fire[frozen.columns]], ignore_index=True)


def insert_fire_codes(source, codes):
    """The areas script's text with the codes added to its single
    FACTS_FIRE_CODES line (amendment 3a). The burn codes' line, which decides
    what joins the perimeter layer, is not touched."""
    if not codes:
        return source
    lines = source.split("\n")
    hits = [i for i, line in enumerate(lines) if line.startswith(FIRE_LINE)]
    if len(hits) != 1:
        raise SystemExit("STOP: the areas script does not have exactly one FACTS_FIRE_CODES line")
    have = json.loads(lines[hits[0]][len(FIRE_LINE) - 1:])
    if set(have) & set(codes):
        raise SystemExit(f"STOP: already fire codes: {sorted(set(have) & set(codes))}")
    lines[hits[0]] = FIRE_LINE[:-1] + json.dumps(have + list(codes))
    return "\n".join(lines)


def insert_category(source, codes):
    """The areas script's text with one line added after its single
    "MANAGEMENT_CODES = {" line: the rule's category and its codes."""
    if source.count(ANCHOR) != 1:
        raise SystemExit("STOP: the areas script does not have exactly one MANAGEMENT_CODES line")
    line = f'    "{CATEGORY}": {json.dumps(sorted(codes))},\n'
    return source.replace(ANCHOR, ANCHOR + line)


def same_as_tag(path):
    """Whether a tracked file's content equals the frozen tag's."""
    rel = str(path.relative_to(ROOT))
    here = subprocess.run(["git", "hash-object", rel], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    there = subprocess.run(["git", "rev-parse", f"{TAG}:{rel}"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return bool(here) and here == there


def child(step, codes, table, fire_codes=()):
    """Run one frozen script inside this process (called in a subprocess)."""
    if step == "areas":
        source = insert_fire_codes(insert_category(AREAS.read_text(), codes), list(fire_codes))
        sys.argv = [str(AREAS)]
        exec(compile(source, str(AREAS), "exec"), {"__name__": "__main__", "__file__": str(AREAS)})
    else:
        sys.path.insert(0, str(ROOT / "extract"))
        import pipeline_paths as pp
        pp.FACTS_CODES_CSV = Path(table)
        sys.argv = [str(POINTS)]
        runpy.run_path(str(POINTS), run_name="__main__")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--fires")
    parser.add_argument("--out")
    parser.add_argument("--codes", required=True)
    parser.add_argument("--fire-codes", default="")
    parser.add_argument("--child", choices=("areas", "points"))
    parser.add_argument("--table")
    args = parser.parse_args(argv)
    codes = sorted(args.codes.split(","))
    fire_codes = sorted(c for c in args.fire_codes.split(",") if c)
    if args.child:
        return child(args.child, codes, args.table, fire_codes)

    import frozen_pipeline as fp
    import run_external as rx
    out = fp.check_out(args.out)
    fp.verify_frozen()
    for script in (AREAS, POINTS):
        if not same_as_tag(script):
            raise SystemExit(f"STOP: {script.relative_to(ROOT)} differs from the tag {TAG}")
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.fires).resolve() != (out / "fires.csv").resolve():
        shutil.copyfile(args.fires, out / "fires.csv")
    import pyogrio
    t = pyogrio.read_dataframe(FACTS_GDB, layer=FACTS_LAYER, columns=["ACTIVITY_CODE", "ACTIVITY"], read_geometry=False,
                               where=f"ACTIVITY_CODE IN ({', '.join(map(repr, codes + fire_codes))})")
    names = t.groupby("ACTIVITY_CODE")["ACTIVITY"].agg(lambda s: "; ".join(sorted(set(s.dropna()))))
    missing = sorted(set(codes + fire_codes) - set(names.index))
    if missing:
        raise SystemExit(f"STOP: codes not in the FACTS layer: {missing}")
    frozen = pd.read_csv(fp.ROOT / "data" / "interim" / "facts_management_codes.csv", dtype=str, keep_default_na=False)
    table = out / "interim" / "facts_management_codes_rule_g.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    code_table(frozen, names[codes].to_dict(), names[fire_codes].to_dict()).to_csv(table, index=False)
    env = {**os.environ, "PIPELINE_OUT": str(out), "PIPELINE_FIRES": str(out / "fires.csv"),
           "RESULTS_DIR": str(out / "results"), "FIGURES_DIR": str(out / "figures")}
    before = rx.snapshot()
    record = {"rule": "g", "codes": names[codes].to_dict(), "category": CATEGORY,
              "fire_family_codes_amendment_3a": names[fire_codes].to_dict(),
              "inserted_line_in_the_areas_script_text": f'    "{CATEGORY}": {json.dumps(codes)},',
              "code_table": str(table.relative_to(ROOT)), "scripts_equal_the_frozen_tag": True,
              "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
              "steps": []}
    for step in ("areas", "points"):
        rx.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", step, "--codes", ",".join(codes),
                "--fire-codes", ",".join(fire_codes),
                "--table", table], env, out / "run_log.txt")
        record["steps"].append(step)
    after = rx.snapshot()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    record["outside_the_run_folder_changed"] = changed
    record["written"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    (out / "rule_g.json").write_text(json.dumps(record, indent=1) + "\n")
    if changed:
        raise SystemExit(f"STOP: {len(changed)} file(s) outside the run folder changed: {changed[:5]}")
    print(f"rule g applied to {len(codes)} codes; areas and points done; nothing outside {out.relative_to(ROOT)} changed")


if __name__ == "__main__":
    main()
