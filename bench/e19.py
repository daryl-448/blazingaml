# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pyyaml"]
# ///
"""E19 (SPEC v3 §5, P16): the hillclimb's lever. It measures an attempt with E17's frozen cell runner
(harness 7e419b5: idle window, memory gate, foreign-load sampler, `blz measure --reps 5`, chunk 2^20),
judges it against the incumbent with §5.1's rules, keeps the decision log, and writes E19.

  uv run --python 3.12 bench/e19.py measure ID [--set dev|primary|all] [CELL ...]
  uv run --python 3.12 bench/e19.py judge ID
  uv run --python 3.12 bench/e19.py keep ID --hypothesis H --change C --verification V [--note N]
  uv run --python 3.12 bench/e19.py rebase ID --hypothesis H --change C --verification V [--note N]
  uv run --python 3.12 bench/e19.py reject ID --hypothesis H --change C --verification V --note WHY
  uv run --python 3.12 bench/e19.py status
  uv run --python 3.12 bench/e19.py report       # results/e19_hillclimb_local.{json,md}

State lives in build/p16/ (gitignored): decision.tsv (§5.5: one row per attempt), incumbent.json
(starts as results/p15_baseline_local.json, moves on `keep`), attempts/ID/ (cells.json, measure.json,
logs). Sets: dev = HI-Small both profiles and TransXion on cpu (about 1 min, a screen only);
primary = the two HI-Medium cpu cells (about 14 min); all = the nine §5.2 workloads (about 22 min).

`measure` builds build/rel-cuda first (before the idle wait, so no build overlaps a timing run) and
records the tree of the code that goes into blz (CODE below); a tree that changed during the run voids
it. `judge` reads only records. Per cell: rc 0, 0 errors, measured idle, the baseline's triggers, and
every block's row hash equal to the baseline's, else INVALID. A cell is faster when its median beats
the incumbent's by more than the incumbent's min-to-max spread, slower when it trails it by more than
that spread, and regressed when its median exceeds the baseline's max by more than 5 % (§5.1). Only
a regression blocks a keep, as §5.1 has it. The verdict: INVALID; REGRESSED; KEEP when all nine
workloads were measured, none regressed and a primary cell is faster; otherwise SCREEN-FASTER,
SCREEN-NOISE or NOISE. `keep` needs KEEP and a committed HEAD whose code tree is the measured one, then
moves the incumbent; `rebase` does the same for a re-measure of committed code that changed without an
attempt (a subtraction, or the same code later in the session), and needs each cell's measured tree to
be the one committed at the HEAD that cell's run recorded, both primary cells, every measured cell valid
and none regressed
instead of KEEP, and moves only the cells it measured (each
cell's `from` names its record); `reject` logs a reverted attempt. None edits the tree. BLZ_P16_STATE moves the
state directory, to test judge, keep and status on copied records.
"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import e17 as E17  # noqa: E402
import p15_preflight as PF  # noqa: E402

STATE = Path(os.environ.get("BLZ_P16_STATE", ROOT / "build" / "p16"))
LOG = STATE / "decision.tsv"
INCUMBENT = STATE / "incumbent.json"
BASELINE = ROOT / "results" / "p15_baseline_local.json"
OUT = ROOT / "results" / "e19_hillclimb_local.json"
CODE = ["src", "include", "patterns", "configs", "cmake", "CMakeLists.txt", "CMakePresets.json"]
CELLS = [c for c, _ in E17.WORKLOADS]
PRIMARY = CELLS[:2]
SETS = {"dev": ["hi_small/clean_default/cpu", "hi_small/clean_wc_hi_small/cpu", "transxion/clean_default/cpu"],
        "primary": PRIMARY, "all": CELLS}
TARGET = 4.0  # §5.2 predicate 1: at least 4x lower M on both primary workloads
SEEDED = ["H1", "H2", "H3", "H4"]  # §5.2 predicate 2
COLUMNS = ["id", "hypothesis", "change", "before", "after", "delta", "verification", "verdict", "note"]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def code_tree(rev=None):
    """A hash of the CODE paths' git trees, at rev or, with rev None, in the working tree (untracked
    files included, ignored ones not)."""
    if rev is None:
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "GIT_INDEX_FILE": str(Path(d) / "index")}
            subprocess.run(["git", "read-tree", "HEAD"], cwd=ROOT, env=env, check=True)
            subprocess.run(["git", "add", "-A", "--", *CODE], cwd=ROOT, env=env, check=True)
            rev = subprocess.run(["git", "write-tree"], cwd=ROOT, env=env, capture_output=True, text=True,
                                 check=True).stdout.strip()
    return hashlib.sha256(git("ls-tree", rev, "--", *CODE).encode()).hexdigest()


def baseline():
    return PF.load(BASELINE, None)["workloads"]


def incumbent():
    inc = PF.load(INCUMBENT, None)
    if inc is None:
        b = PF.load(BASELINE, None)
        inc = {"id": "baseline", "commit": b["harness_commit"], "since": b["frozen_at"],
               "cells": {c: {"m_seconds": w["m_seconds"], "block_hash": w["block_hash"], "from": "baseline"}
                         for c, w in b["workloads"].items()}}
        STATE.mkdir(parents=True, exist_ok=True)
        PF.save(INCUMBENT, inc)
    return inc


def attempt_dir(aid):
    if not aid.replace("-", "").replace("_", "").isalnum():
        sys.exit(f"attempt id {aid!r}: letters, digits, - and _ only")
    return STATE / "attempts" / aid


# ---- measure -------------------------------------------------------------------------------------

def measure(aid, cells):
    d = attempt_dir(aid)
    d.mkdir(parents=True, exist_ok=True)
    tree = code_tree()
    build = subprocess.run(["cmake", "--build", "build/rel-cuda"], cwd=ROOT, capture_output=True, text=True)
    if build.returncode != 0:
        sys.exit("cmake --build build/rel-cuda failed:\n" + build.stdout[-3000:] + build.stderr[-3000:])
    meta = PF.load(d / "attempt.json", {})
    if meta.get("code_tree") not in (None, tree):
        sys.exit(f"attempt {aid} was measured on another code tree; use a new attempt id")
    meta.update({"id": aid, "head": git("rev-parse", "HEAD"), "code_tree": tree})
    PF.save(d / "attempt.json", meta)
    mode = SimpleNamespace(work=d, reps=E17.REPS, triggers="all", measure_json=d / "measure.json")
    pf = PF.load(E17.PREFLIGHT, None)
    for cell in cells:
        recs = PF.load(d / "cells.json", {})
        r = recs.get(cell, {})
        if r.get("rc") == 0 and r.get("idle"):
            print(f"{cell}: recorded in attempt {aid}", flush=True)
            continue
        recs[cell] = E17.run_cell(mode, cell, pf)
        PF.save(d / "cells.json", recs)
        if code_tree() != tree:
            recs[cell]["void"] = "the code tree changed during the run"
            PF.save(d / "cells.json", recs)
            sys.exit(f"{cell}: the code tree changed during the run; the record is void")
        if recs[cell]["rc"] not in (0, None):
            sys.exit(f"{cell} failed (rc {recs[cell]['rc']}), see {recs[cell]['log']}")
    return judge(aid)


# ---- judge ---------------------------------------------------------------------------------------

def results(aid):
    d = attempt_dir(aid)
    recs, meas, pf = PF.load(d / "cells.json", {}), PF.load(d / "measure.json", {}), PF.load(E17.PREFLIGHT, None)
    mode = SimpleNamespace(work=d)
    return {c: E17.cell_result(mode, c, r, meas, pf) for c, r in recs.items()
            if r.get("rc") is not None and "void" not in r and "capacity" not in r}


def judge_cells(aid):
    base, inc = baseline(), incumbent()["cells"]
    out = {}
    for c, r in results(aid).items():
        b, i = base[c], inc[c]
        bad = []
        if r.get("failed") or r.get("errors"):
            bad.append(f"rc {r.get('rc')}, errors {r.get('errors')}")
        elif not r["idle"]["idle"]:
            bad.append("not measured in an idle window")
        else:
            if r["triggers"] != b["triggers"]:
                bad.append(f"triggers {r['triggers']} != baseline {b['triggers']}")
            diff = sorted(k for k in set(b["block_hash"]) | set(r["block_hash"])
                          if b["block_hash"].get(k) != r["block_hash"].get(k))
            if diff:
                bad.append(f"row hash differs from the baseline on {', '.join(diff)}")
        if bad:
            out[c] = {"state": "invalid", "why": "; ".join(bad)}
            continue
        m, im = r["m_seconds"], i["m_seconds"]
        spread = im["max"] - im["min"]
        state = ("regressed" if m["median"] > 1.05 * b["m_seconds"]["max"]
                 else "faster" if m["median"] < im["median"] - spread
                 else "slower" if m["median"] > im["median"] + spread else "noise")
        out[c] = {"state": state, "median": m["median"], "min": m["min"], "max": m["max"],
                  "incumbent": im["median"], "baseline": b["m_seconds"]["median"],
                  "vs_incumbent_pct": round(100 * (m["median"] / im["median"] - 1), 1),
                  "x_baseline": round(b["m_seconds"]["median"] / m["median"], 2),
                  "block_median_seconds": r["block_median_seconds"], "index_build_seconds": r["index_build_seconds"],
                  "foreign_pct_mean": r["foreign_load"].get("foreign_pct_mean")}
    return out


def verdict(cells):
    states = {c: v["state"] for c, v in cells.items()}
    if not states:
        return "UNMEASURED"
    if "invalid" in states.values():
        return "INVALID"
    if "regressed" in states.values():
        return "REGRESSED"
    faster = any(states.get(c) == "faster" for c in PRIMARY)
    if set(CELLS) <= set(states):
        return "KEEP" if faster else "NOISE"
    if any(s == "faster" for s in states.values()):
        return "SCREEN-FASTER"
    return "SCREEN-NOISE"


def judge(aid):
    cells = judge_cells(aid)
    print(f"attempt {aid} against incumbent {incumbent()['id']}:")
    for c in CELLS:
        v = cells.get(c)
        if v is None:
            print(f"  {c:38s} not measured")
        elif v["state"] == "invalid":
            print(f"  {c:38s} INVALID: {v['why']}")
        else:
            print(f"  {c:38s} {v['state']:9s} {v['median']:8.3f} s [{v['min']:.3f}, {v['max']:.3f}]  incumbent "
                  f"{v['incumbent']:.3f} ({v['vs_incumbent_pct']:+.1f} %)  {v['x_baseline']}x baseline")
    v = verdict(cells)
    print(f"verdict: {v}")
    return 0 if v not in ("INVALID", "REGRESSED") else 1


# ---- the decision log ----------------------------------------------------------------------------

def rows():
    if not LOG.exists():
        return []
    with open(LOG, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def append(row):
    STATE.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, delimiter="\t")
        if new:
            w.writeheader()
        w.writerow({k: str(row.get(k, "")).replace("\t", " ").replace("\n", " ") for k in COLUMNS})


def primary_text(cells, key):
    return " / ".join(f"{cells[c][key]:.3f}" if c in cells and key in cells[c] else "—" for c in PRIMARY)


def log_attempt(aid, a, verdict_word):
    if any(r["id"] == aid for r in rows()):
        sys.exit(f"attempt {aid} is already in {LOG}")
    cells = judge_cells(aid)
    delta = " / ".join(f"{cells[c]['vs_incumbent_pct']:+.1f} %" if c in cells and "vs_incumbent_pct" in cells[c]
                       else "—" for c in PRIMARY)
    append({"id": aid, "hypothesis": a.hypothesis, "change": a.change, "before": primary_text(cells, "incumbent"),
            "after": primary_text(cells, "median"), "delta": delta, "verification": a.verification,
            "verdict": verdict_word, "note": f"{verdict(cells)}; {a.note or ''}".strip("; ")})
    return cells


def keep(aid, a, rebase=False):
    if any(r["id"] == aid for r in rows()):
        sys.exit(f"attempt {aid} is already in {LOG}")
    cells = judge_cells(aid)
    v = verdict(cells)
    if rebase and (v in ("INVALID", "REGRESSED") or set(PRIMARY) - set(cells)):
        sys.exit(f"attempt {aid}'s verdict is {v} on {sorted(cells)}: a rebase needs both primary cells, "
                 "every measured cell valid and none regressed")
    if not rebase and v != "KEEP":
        sys.exit(f"attempt {aid}'s verdict is {v}, not KEEP: run `judge {aid}`")
    if git("status", "--porcelain", "--", *CODE):
        sys.exit("the code paths have uncommitted changes: commit the measured change first")
    meta = PF.load(attempt_dir(aid) / "attempt.json", None)
    if code_tree("HEAD") != meta["code_tree"]:
        sys.exit(f"HEAD's code tree is not the one attempt {aid} measured: measure the committed code")
    if rebase:
        meas = PF.load(attempt_dir(aid) / "measure.json", {})
        for c in cells:
            ds, prof, be = c.split("/")
            sha = meas[ds][prof][be]["env"]["git"]["sha"]
            if code_tree(sha) != meta["code_tree"]:
                sys.exit(f"{c} of attempt {aid} measured code that was not committed at {sha[:7]}: a candidate "
                         "needs `keep`")
    log_attempt(aid, a, "rebased" if rebase else "kept")
    inc = incumbent()
    res = results(aid)
    for c in cells:
        inc["cells"][c] = {"m_seconds": res[c]["m_seconds"], "block_hash": res[c]["block_hash"], "from": aid}
    inc.update({"id": aid, "commit": git("rev-parse", "HEAD"), "since": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    PF.save(INCUMBENT, inc)
    print(f"incumbent -> {aid} at {inc['commit'][:7]}")
    return 0


def reject(aid, a):
    log_attempt(aid, a, "reverted")
    print(f"logged {aid} as reverted; restore the code paths yourself (`git checkout -- <files>`, delete new files)")
    return 0


# ---- status and report ---------------------------------------------------------------------------

def summary():
    base, inc = baseline(), incumbent()
    log = rows()
    wl = {}
    for c in CELLS:
        b, i = base[c]["m_seconds"], inc["cells"][c]["m_seconds"]
        wl[c] = {"baseline": b, "incumbent": i, "x_baseline": round(b["median"] / i["median"], 2),
                 "regressed": i["median"] > 1.05 * b["max"], "from": inc["cells"][c]["from"]}
    tried = {h: [r["id"] for r in log if r["hypothesis"].split()[0].rstrip(":,") == h] for h in SEEDED}
    pred = {"4x_on_both_primary": all(wl[c]["x_baseline"] >= TARGET for c in PRIMARY),
            "H1_H4_attempted_or_ruled_out": all(tried.values()),
            "no_guard_regressed": not any(w["regressed"] for w in wl.values()),
            "every_kept_change_verified": "check by hand: the verification column of each kept row"}
    return {"incumbent": {k: inc[k] for k in ("id", "commit", "since")}, "workloads": wl, "seeded_attempts": tried,
            "attempts": len(log), "kept": sum(r["verdict"] == "kept" for r in log), "predicate": pred}


def status():
    s = summary()
    print(f"incumbent {s['incumbent']['id']} at {s['incumbent']['commit'][:7]}; {s['attempts']} attempts, {s['kept']} kept")
    for c, w in s["workloads"].items():
        print(f"  {c:38s} {w['baseline']['median']:8.3f} -> {w['incumbent']['median']:8.3f} s  {w['x_baseline']}x"
              f"{'  REGRESSED' if w['regressed'] else ''}  ({w['from']})")
    for k, v in s["predicate"].items():
        print(f"  {k}: {v}")
    print(f"  seeded attempts: {s['seeded_attempts']}")
    return 0


def report():
    s = summary()
    s.update({"experiment": "E19", "spec": "SPEC v3 §5, §8", "machine": "local", "baseline": E17.rel(BASELINE),
              "decision_log": rows()})
    PF.save(OUT, s)
    L = ["# E19: hillclimb, baseline and incumbent M per workload (SPEC v3 §5, §8)", "",
         f"Incumbent `{s['incumbent']['id']}` at {s['incumbent']['commit'][:7]}; {s['attempts']} attempts, {s['kept']} kept. "
         f"Baseline: `{s['baseline']}`. M is §5.1's (median of 5; min and max).", "",
         "| Workload | Baseline M | Incumbent M | min | max | × baseline | From |", "|---|---:|---:|---:|---:|---:|---|"]
    for c, w in s["workloads"].items():
        i = w["incumbent"]
        L.append(f"| {c} | {w['baseline']['median']:.3f} s | {i['median']:.3f} s | {i['min']:.3f} | {i['max']:.3f} | "
                 f"{w['x_baseline']}{' (regressed)' if w['regressed'] else ''} | {w['from']} |")
    L += ["", "## Stop predicate (§5.2)", ""] + [f"- {k}: {v}" for k, v in s["predicate"].items()]
    L += ["", "## Decision log", "", "| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    L += ["| " + " | ".join(r[k].replace("|", "\\|") for k in COLUMNS) + " |" for r in s["decision_log"]]
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"-> {E17.rel(OUT)}, {E17.rel(OUT.with_suffix('.md'))}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["measure", "judge", "keep", "rebase", "reject", "status", "report"])
    ap.add_argument("id", nargs="?")
    ap.add_argument("cells", nargs="*")
    ap.add_argument("--set", choices=sorted(SETS))
    for k in ("hypothesis", "change", "verification", "note"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args()
    if a.phase in ("measure", "judge", "keep", "rebase", "reject") and not a.id:
        sys.exit(f"{a.phase} needs an attempt id")
    if a.phase in ("keep", "rebase", "reject") and not (a.hypothesis and a.change and a.verification):
        sys.exit(f"{a.phase} needs --hypothesis, --change and --verification")
    if a.phase == "reject" and not a.note:
        sys.exit("reject needs --note: why the attempt was reverted")
    if a.phase == "measure":
        cells = a.cells or SETS.get(a.set or "dev")
        if set(cells) - set(CELLS):
            sys.exit(f"unknown cells {sorted(set(cells) - set(CELLS))}; cells: {', '.join(CELLS)}")
        return measure(a.id, cells)
    return {"judge": lambda: judge(a.id), "keep": lambda: keep(a.id, a), "rebase": lambda: keep(a.id, a, rebase=True),
            "reject": lambda: reject(a.id, a),
            "status": status, "report": report}[a.phase]()


if __name__ == "__main__":
    sys.exit(main())
