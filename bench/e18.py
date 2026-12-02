# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "xgboost>=3.4,<3.5", "pyyaml"]
# ///
"""E18 (SPEC v3 §6.4, §8): the classifier on one new dataset. The recipe is chosen on the
validation split only, by a ladder fixed here before any fit, then frozen and committed, and the
test split is scored once.

  uv run --python 3.12 bench/e18.py mine DATASET      # blz mine (cpu) of D, W and A, every row
  uv run --python 3.12 bench/e18.py select DATASET    # the validation ladder; resumes from its cache
  uv run --python 3.12 bench/e18.py freeze DATASET    # configs/e18_<dataset>_frozen.yaml, to commit
  uv run --python 3.12 bench/e18.py test DATASET --score-test   # once, on the committed freeze
  uv run --python 3.12 bench/e18.py report DATASET    # results/e18_<dataset>.md from its .json
  ... --smoke   # mine and fit the prefix [0, SMOKE_ROWS) under build/e18_smoke/ (fit 3/4, val 1/4)

DATASET is hi_medium, li_small or transxion. The splits are the .blzg's (`blz prepare`, §6.3).

Feature sources (features/e18/<dataset>/<profile>/, `blz mine --backend cpu`, every row; mining
reads no label): D = clean_default, W = the dataset's long windows (clean_wc_hi_medium,
clean_wc_li_small; TransXion uses clean_wc_hi_small, as P15 did), A = clean_all. Every fit has the
base columns of the DG-2 ladder's carried recipe (V2 P8, as E16): v1 ids `src_id`, `dst_id` and
raw S2 (Amount Sent, Sent Currency, Amount Received, Received Currency, Payment Format).

Feature sets: base; D (base + D's fan_in, fan_out, deg_in, deg_out, sg, sg_ord, tcyc); W (base +
W's seven); A (base + A's twelve pattern blocks: D's seven at D's windows plus lcyc, tchain, gs,
fan_oneway_out, fan_total); WX (base + W's seven + A's five extras); +vs (the incumbent's columns
plus A's vertex statistics, 52 float columns).
XGBoost: R0 = configs/xgb_default.yaml (spw 1, depth 6, 100 rounds, eta 0.3); S5 = R0 with
scale_pos_weight 5; X7 = spw 5, depth 10, 500 rounds (the DG-2 ladder's carried settings).

The ladder (8 fits of §6.4's 12; nothing is added after a result is seen):
  1 base/R0, the first incumbent   2 D/R0   3 W/R0   4 A/R0   5 WX/R0
  6 incumbent's columns +vs / incumbent's XGBoost   7 incumbent's columns / S5
  8 incumbent's columns / X7
Each rung is fit on the fit rows and scored on the validation rows (F1 x100 at threshold 0.5).
V2 D-19's rule: a rung replaces the incumbent when its F1 is at least 2.0 points higher, or within
0.1 points with fewer columns. A rung whose estimated peak RSS is over RSS_CAP_MIB (E18_RSS_CAP_MIB,
6,144 by default; P15's model: about 1 GiB plus 2.43 B per fit or validation cell) is recorded as a
capacity limit and not fitted; it counts as no fit.

Each fit saves its booster (UBJSON) and its validation scores under features/e18/<dataset>/fits/,
so `test` scores the frozen booster itself, with no refit. Validation and test are scored the same
way: inplace_predict on float32 batches. `freeze` needs the finished ladder and records the
incumbent's ordered column names. `freeze` and `test` re-score the validation rows with the
incumbent's booster on today's columns and require its saved validation scores bit for bit and its
recorded metrics. Only `test` reads a test label, and it refuses to run unless
configs/e18_<dataset>_frozen.yaml equals HEAD's copy, names the finished ladder's incumbent fit
(rung, booster, digest, fit key) and its columns, and no test score or started scoring
(features/e18/<dataset>/TEST_STARTED, created atomically before the first test label is read and
never removed) exists.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import xgboost as xgb
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "dg2"))
import ladder as Lad  # noqa: E402

ROOT = Lad.ROOT
BLZ = "build/rel-cuda/blz"
SMOKE_ROWS = 100_000
F32_MAX = float(np.finfo(np.float32).max)
PREDICT_ROWS = 1 << 20
RSS_CAP_MIB = int(os.environ.get("E18_RSS_CAP_MIB", 6144))
RSS_FIXED_MIB, RSS_BYTES_PER_CELL = 1024, 2.43  # P15's preflight (D-91), conservative on the fixed part
FIT_VERSION = 1  # bump when a fit's inputs change in a way the key below does not see

DATASETS = {
    "hi_medium": {"name": "HI-Medium", "graph": "data/hi_medium.blzg", "W": "clean_wc_hi_medium",
                  "paper": {"xgb_only": 10.4, "fan_deg_cyc_sg": 51.1}},
    "li_small": {"name": "LI-Small", "graph": "data/li_small.blzg", "W": "clean_wc_li_small",
                 "paper": {"xgb_only": 10.1, "fan_deg_cyc_sg": 18.4}},
    "transxion": {"name": "TransXion", "graph": "data/transxion.blzg", "W": "clean_wc_hi_small", "paper": None},
}
SEVEN = ["fan_in", "fan_out", "deg_in", "deg_out", "sg", "sg_ord", "tcyc"]
EXTRAS = ["lcyc", "tchain", "gs", "fan_oneway_out", "fan_total"]
BASE = {"ids": "v1", "raw": "S2", "base_score": None}
FEATURE_SETS = {
    "base": [],
    "D": [("D", b) for b in SEVEN],
    "W": [("W", b) for b in SEVEN],
    "A": [("A", b) for b in SEVEN + EXTRAS],
    "WX": [("W", b) for b in SEVEN] + [("A", b) for b in EXTRAS],
}
XGB = {"R0": {}, "S5": {"scale_pos_weight": 5},
       "X7": {"scale_pos_weight": 5, "max_depth": 10, "num_boost_round": 500}}
LADDER = [  # (rung, features, xgb); "inc" is the incumbent's, "inc+vs" adds A's vstats to its columns
    ("1", "base", "R0"), ("2", "D", "R0"), ("3", "W", "R0"), ("4", "A", "R0"), ("5", "WX", "R0"),
    ("6", "inc+vs", "inc"), ("7", "inc", "S5"), ("8", "inc", "X7"),
]
FIT_BUDGET = 12  # SPEC v3 §6.4 step 1
ADOPT_POINTS, TIE_POINTS = 2.0, 0.1  # V2 D-19


class Run:
    """One dataset (or its smoke prefix): graph, splits, folders and the result file."""

    def __init__(self, dataset, smoke):
        self.ds, self.smoke = dataset, smoke
        self.info = DATASETS[dataset]
        self.graph = self.info["graph"]
        self.g = g = Lad.Blzg(str(ROOT / self.graph))
        sp = g.splits()
        if smoke:
            self.rows = (0, SMOKE_ROWS)
            cut = SMOKE_ROWS * 3 // 4
            self.splits = {"fit": (0, cut), "val": (cut, SMOKE_ROWS)}
            self.feat = ROOT / "build/e18_smoke" / dataset
            self.out = self.feat / "result.json"
            self.frozen = self.feat / "frozen.yaml"
            self._test = None
        else:
            self.rows = (0, g.m)
            self.splits = {"fit": sp["fit"], "val": sp["val"]}
            self.feat = ROOT / "features/e18" / dataset
            self.out = ROOT / f"results/e18_{dataset}.json"
            self.frozen = ROOT / f"configs/e18_{dataset}_frozen.yaml"
            self._test = sp["test"]
        self.profiles = {"D": "clean_default", "W": self.info["W"], "A": "clean_all"}

    def doc(self):
        return json.loads(self.out.read_text()) if self.out.exists() else {}

    def write(self, doc):
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        tmp.replace(self.out)


class Data(Lad.Data):
    """Lad.Data on this run's graph and fit/validation rows (Lad.Data itself is HI-Small's)."""

    def __init__(self, run):
        self.g = run.g
        self.csv_sha256 = run.g.csv_sha256
        self.splits = dict(run.splits)
        self._mgnn = None


class Source:
    """A `blz mine` folder: its manifest, and rows of a block read with pread (not mapped, so they do
    not count towards this process's RSS); the last range read is cached per block."""

    def __init__(self, run, key):
        self.dir = run.feat / run.profiles[key]
        m = json.loads((self.dir / "features.json").read_text())
        t = m["triggers"]
        if Lad.csv_sha256_of(m) != run.g.csv_sha256 or (t["first"], t["last"]) != run.rows or t.get("sampled"):
            raise SystemExit(f"{self.dir}: not rows [{run.rows[0]:,}, {run.rows[1]:,}) of {run.graph}")
        if Path(m["config"]).stem != run.profiles[key]:
            raise SystemExit(f"{self.dir}: mined from {m['config']}, not {run.profiles[key]}")
        self.first, self.meta, self.blocks, self._cache = t["first"], m, {}, {}
        for name, b in m["blocks"].items():
            arr = np.load(self.dir / b["file"], mmap_mode="r")
            if arr.ndim != 2 or arr.shape != (t["last"] - t["first"], len(b["columns"])) or not arr.flags.c_contiguous:
                raise SystemExit(f"{self.dir}/{b['file']}: shape {arr.shape} does not match the manifest")
            self.blocks[name] = {"path": self.dir / b["file"], "offset": arr.offset, "dtype": arr.dtype,
                                 "columns": b["columns"], "hash": b.get("output_fnv1a")}
            del arr

    def rows(self, name, a, b):
        hit = self._cache.get(name)
        if hit and hit[0] == (a, b):
            return hit[1]
        blk = self.blocks[name]
        nc, size = len(blk["columns"]), blk["dtype"].itemsize
        n = (b - a) * nc * size
        buf = bytearray(n)
        view, got = memoryview(buf), 0
        fd = os.open(blk["path"], os.O_RDONLY)
        try:
            while got < n:
                k = os.preadv(fd, [view[got:]], blk["offset"] + (a - self.first) * nc * size + got)
                if k <= 0:
                    raise SystemExit(f"{blk['path']}: short read")
                got += k
        finally:
            os.close(fd)
        x = np.frombuffer(buf, dtype=blk["dtype"]).reshape(b - a, nc)
        if name == "vstats":  # XGBoost reads float32: clip as E16 does; NaN stays missing
            x = np.clip(x, -F32_MAX, F32_MAX)
        self._cache[name] = ((a, b), x)
        return x


# ---------------------------------------------------------------------------------------------
# mine

def mine(run):
    run.feat.mkdir(parents=True, exist_ok=True)
    rows = ["--triggers", f"range:{run.rows[0]}:{run.rows[1]}"] if run.smoke else []
    doc = run.doc()
    for key, prof in run.profiles.items():
        out = run.feat / prof
        if (out / "features.json").exists():
            Source(run, key)  # an existing folder must be this run's rows of this profile
            print(f"{key} {prof}: mined already", flush=True)
            continue
        cmd = [BLZ, "mine", "--graph", run.graph, "--profile", f"configs/profiles/{prof}.yaml", "--backend", "cpu",
               "--out", str(out.relative_to(ROOT))] + rows
        log = run.feat / f"mine_{prof}.log"
        up = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
        print("+", " ".join(cmd), f"({up})", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            rc = subprocess.run(["/usr/bin/time", "-v"] + cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            raise SystemExit(f"mine {prof}: exit {rc}, see {log}")
        text = log.read_text()
        rss = int(next(ln.split(":")[1] for ln in text.splitlines() if "Maximum resident set size" in ln))
        m = json.loads((out / "features.json").read_text())
        rec = {"profile": prof, "wall_s": round(time.time() - t0, 1), "peak_rss_mb": round(rss / 1024),
               "load_before": up, "git": m.get("git"), "blocks": {b: v.get("output_fnv1a") for b, v in m["blocks"].items()},
               "bytes": sum(p.stat().st_size for p in out.glob("*.npy"))}
        doc.setdefault("mining", {})[key] = rec
        run.write(doc)
        print(f"{key} {prof}: {rec['wall_s']} s, peak RSS {rec['peak_rss_mb']} MiB, {rec['bytes'] / 2**30:.2f} GiB", flush=True)


# ---------------------------------------------------------------------------------------------
# select

def columns(data, sources, feats):
    """(name, getter(a, b)) for the base columns and then each (source, block) of `feats`."""
    cols = Lad.recipe_columns(data, BASE)
    for key, b in feats:
        src = sources[key]
        cols += [(f"{key}:{c}", (lambda a, z, s=src, b=b, j=j: s.rows(b, a, z)[:, j]))
                 for j, c in enumerate(src.blocks[b]["columns"])]
    names = [c for c, _ in cols]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate columns in {names}")
    return cols


def xgb_params(xgb_id):
    recipe = dict(BASE, xgb=XGB[xgb_id])
    params, rounds, threshold, batch_rows = Lad.xgb_setup(recipe)
    return params, rounds, threshold, batch_rows


def score(bst, cols, a, b):
    """Scores of rows [a, b): inplace_predict on float32 batches (validation and test alike)."""
    out = np.empty(b - a, dtype=np.float32)
    for i in range(a, b, PREDICT_ROWS):
        j = min(i + PREDICT_ROWS, b)
        X = np.empty((j - i, len(cols)), dtype=np.float32)
        for k, (_, get) in enumerate(cols):
            X[:, k] = get(i, j)
        out[i - a:j - a] = bst.inplace_predict(X, validate_features=False)
    return out


def fit_key(run, sources, feats, xgb_id):
    blocks = [[k, b, sources[k].blocks[b]["hash"]] for k, b in feats]
    spec = {"v": FIT_VERSION, "base": BASE, "blocks": blocks, "xgb": XGB[xgb_id], "splits": run.splits,
            "xgb_config": Lad.file_sha256(ROOT / Lad.XGB_CONFIG), "csv": run.g.csv_sha256, "xgboost": xgb.__version__}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def estimate_rss_mib(run, ncols):
    (fa, fb), (va, vb) = run.splits["fit"], run.splits["val"]
    return round(RSS_FIXED_MIB + RSS_BYTES_PER_CELL * (fb - fa + vb - va) * ncols / 2**20)


def fit(run, data, sources, rung, feats, xgb_id, cache):
    """One rung: fit on the fit rows, score the validation rows; cached by its inputs' key."""
    key = fit_key(run, sources, feats, xgb_id)
    fits = run.feat / "fits"
    model, scores = fits / f"r{rung}_{key}.ubj", fits / f"r{rung}_{key}_val.npy"
    hit = cache.get(rung)
    if hit and hit["key"] == key and model.exists() and scores.exists():
        print(f"rung {rung}: cached, F1 {hit['metrics']['f1_x100']:.2f}", flush=True)
        return hit
    fits.mkdir(parents=True, exist_ok=True)
    cols = columns(data, sources, feats)
    names = [c for c, _ in cols]
    params, rounds, threshold, batch_rows = xgb_params(xgb_id)
    up = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    print(f"rung {rung}: {len(names)} columns, xgb {xgb_id} ({up})", flush=True)
    Lad.reset_peak_rss()
    t0 = time.time()
    (fa, fb), (va, vb) = run.splits["fit"], run.splits["val"]
    dfit = xgb.QuantileDMatrix(Lad.Batches(cols, fa, fb, data.labels("fit"), batch_rows),
                               max_bin=params["max_bin"], nthread=params["nthread"])
    t1 = time.time()
    bst = xgb.train(params, dfit, num_boost_round=rounds)
    t2 = time.time()
    del dfit
    s = score(bst, cols, va, vb)
    met = Lad.metrics(s, data.labels("val"), threshold)
    bst.save_model(model)
    np.save(scores, s)
    gain = {}
    for k, v in bst.get_score(importance_type="total_gain").items():
        n = names[int(k[1:])]
        blk = "base" if ":" not in n else n.split(":")[0] + ":" + n.split(":")[1].split("[")[0]
        if n.startswith("A:vs_"):
            blk = "A:vstats"
        gain[blk] = gain.get(blk, 0.0) + v
    tot = sum(gain.values()) or 1.0
    rec = {"key": key, "metrics": met, "columns": len(names), "model": str(model.relative_to(ROOT)),
           "model_sha256": Lad.file_sha256(model), "val_scores": str(scores.relative_to(ROOT)),
           "gain_share": {b: round(v / tot, 4) for b, v in sorted(gain.items(), key=lambda x: -x[1])},
           "base_score_resolved": Lad.resolved_base_score(bst.save_config()),
           "seconds": {"matrix": round(t1 - t0, 1), "train": round(t2 - t1, 1), "score": round(time.time() - t2, 1)},
           "peak_rss_mb": round(Lad.own_peak_rss_mb()), "load_before": up}
    print(f"rung {rung}: F1 {met['f1_x100']:.2f} P {met['precision']:.3f} R {met['recall']:.3f} "
          f"PR-AUC {met['pr_auc']:.3f}, {sum(rec['seconds'].values()):.0f} s, peak RSS {rec['peak_rss_mb']} MiB", flush=True)
    return rec


def select(run):
    doc = run.doc()
    if doc.get("test"):
        raise SystemExit(f"{run.out}: the test split is scored; the ladder is closed (§6.4 step 4)")
    if doc.get("frozen"):
        raise SystemExit(f"{run.out}: frozen; delete the freeze by hand to rerun the ladder")
    sources = {k: Source(run, k) for k in run.profiles}
    data = Data(run)
    cache = {r["rung"]: r for r in doc.get("ladder", []) if "key" in r}
    doc.pop("fits", None)  # set again only when the ladder ends (finished())
    ladder, inc, fits = [], None, 0
    for rung, fset, xgb_id in LADDER:
        if fset == "inc":
            feats = inc["feats"]
        elif fset == "inc+vs":
            feats = inc["feats"] + [("A", "vstats")]
        else:
            feats = FEATURE_SETS[fset]
        xid = inc["xgb"] if xgb_id == "inc" else xgb_id
        label = {"inc": f"{inc['set'] if inc else ''}", "inc+vs": f"{inc['set'] if inc else ''}+vs"}.get(fset, fset)
        ncols = len(columns(data, sources, feats))
        row = {"rung": rung, "set": label, "xgb": xid, "feats": feats, "columns": ncols,
               "rss_estimate_mib": estimate_rss_mib(run, ncols)}
        if row["rss_estimate_mib"] > RSS_CAP_MIB:
            row.update(status="capacity", note=f"estimated peak RSS {row['rss_estimate_mib']:,} MiB > cap {RSS_CAP_MIB:,} MiB")
            print(f"rung {rung} {label}/{xid}: {row['note']}, not fitted", flush=True)
            ladder.append(row)
            continue
        fits += 1
        if fits > FIT_BUDGET:
            raise SystemExit("over §6.4's 12 fits")
        rec = fit(run, data, sources, rung, feats, xid, cache)
        row.update({k: v for k, v in rec.items()})
        f1 = rec["metrics"]["f1_x100"]
        if inc is None:
            adopt, why = True, "first incumbent"
        else:
            d = f1 - inc["metrics"]["f1_x100"]
            row["delta_f1"] = round(d, 2)
            if d >= ADOPT_POINTS:
                adopt, why = True, f"+{d:.2f} >= {ADOPT_POINTS}"
            elif abs(d) <= TIE_POINTS and ncols < inc["columns"]:
                adopt, why = True, f"{d:+.2f} within {TIE_POINTS}, fewer columns"
            else:
                adopt, why = False, f"{d:+.2f} < {ADOPT_POINTS}"
        row.update(status="adopted" if adopt else "kept incumbent", why=why,
                   incumbent_before=inc["rung"] if inc else None)
        if adopt:
            inc = row
        ladder.append(row)
        doc.update(ladder=ladder + [], incumbent=inc["rung"])
        write_header(run, doc, data)
        run.write(doc)
    doc.update(ladder=ladder, incumbent=inc["rung"], fits=fits)
    write_header(run, doc, data)
    run.write(doc)
    print(f"incumbent: rung {inc['rung']} {inc['set']}/{inc['xgb']}, validation F1 {inc['metrics']['f1_x100']:.2f} "
          f"({fits} fits)", flush=True)
    report(run)


def write_header(run, doc, data):
    pos = {p: int(data.labels(p).sum()) for p in ("fit", "val")}
    doc.update(dataset=run.ds, name=run.info["name"], smoke=run.smoke, graph=run.graph, csv_sha256=run.g.csv_sha256,
               splits={p: {"rows": list(run.splits[p]), "positives": pos[p]} for p in ("fit", "val")},
               rule={"adopt_points": ADOPT_POINTS, "tie_points": TIE_POINTS, "budget": FIT_BUDGET,
                     "rss_cap_mib": RSS_CAP_MIB, "ladder": [list(r) for r in LADDER]},
               base=BASE, xgb_settings=XGB, xgboost=xgb.__version__, git=Lad.git_info(), machine=Lad.machine())


# ---------------------------------------------------------------------------------------------
# freeze and test

def freeze(run):
    doc = run.doc()
    if not doc.get("incumbent") or doc.get("frozen"):
        raise SystemExit(f"{run.out}: nothing to freeze, or frozen already")
    if not finished(doc):
        raise SystemExit(f"{run.out}: the ladder did not finish; run `select` to its end first")
    inc = next(r for r in doc["ladder"] if r["rung"] == doc["incumbent"])
    if Lad.file_sha256(ROOT / inc["model"]) != inc["model_sha256"]:
        raise SystemExit(f"{inc['model']}: changed since its fit")
    data = Data(run)
    cols = columns(data, {k: Source(run, k) for k in run.profiles}, [tuple(f) for f in inc["feats"]])
    reproduce(run, data, inc, cols)
    names = [c for c, _ in cols]
    rec = {"dataset": run.ds, "frozen": date.today().isoformat(), "rung": inc["rung"], "set": inc["set"],
           "xgb": inc["xgb"], "xgb_settings": XGB[inc["xgb"]], "base": BASE,
           "blocks": [[k, b, run.profiles[k]] for k, b in inc["feats"]], "columns": inc["columns"], "column_names": names,
           "validation": inc["metrics"], "model": inc["model"], "model_sha256": inc["model_sha256"],
           "fit_key": inc["key"], "ladder_git": doc["git"]}
    run.frozen.write_text("# E18 frozen recipe (SPEC v3 §6.4 step 2), written by bench/e18.py freeze before any\n"
                          "# test label is read. Commit it; `test` scores this booster once.\n"
                          + yaml.safe_dump(rec, sort_keys=False, width=200))
    doc["frozen"] = {"file": str(run.frozen.relative_to(ROOT)), "rung": inc["rung"], "date": rec["frozen"]}
    run.write(doc)
    print(f"froze rung {inc['rung']} -> {run.frozen.relative_to(ROOT)}; commit it before `test`")


def reproduce(run, data, inc, cols):
    """The incumbent's booster on today's columns gives its saved validation scores bit for bit, and
    they give its recorded metrics. That catches a reorder or a changed payload of columns that
    differ on some validation row, not a swap of columns equal on every validation row (LI-Small's
    W:sg[8,10) and W:sg_ord[8,10) are); the fit records hold no column names (D-122). Reads
    validation labels only."""
    bst = xgb.Booster(model_file=str(ROOT / inc["model"]))
    if bst.num_features() != len(cols):
        raise SystemExit("the booster's feature count is not the columns'")
    va, vb = run.splits["val"]
    s = score(bst, cols, va, vb)
    threshold = Lad.xgb_setup(dict(BASE, xgb=XGB[inc["xgb"]]))[2]
    if not np.array_equal(s, np.load(ROOT / inc["val_scores"])) or \
            Lad.metrics(s, data.labels("val"), threshold) != inc["metrics"]:
        raise SystemExit("the incumbent's booster on today's columns does not reproduce its validation scores")
    return bst


def finished(doc):
    """Every rung of LADDER is in the ledger, in order, and select wrote its fit count at the end."""
    return [r["rung"] for r in doc.get("ladder", [])] == [r[0] for r in LADDER] and "fits" in doc


def committed_bytes(path):
    """The file's bytes when they equal HEAD's copy of it, else None."""
    head = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{path.relative_to(ROOT)}"], capture_output=True)
    if head.returncode or not path.exists():
        return None
    data = path.read_bytes()
    return data if data == head.stdout else None


def test(run, score_test):
    if not score_test:
        raise SystemExit("`test` scores the test split, once: pass --score-test")
    if run.smoke:
        raise SystemExit("the smoke run has no test split")
    doc = run.doc()
    started = run.feat / "TEST_STARTED"
    if doc.get("test") or started.exists():
        raise SystemExit(f"{run.out}: the test split is scored already, or a scoring started ({started}); §6.4 step 4")
    frozen = committed_bytes(run.frozen)
    if frozen is None:
        raise SystemExit(f"{run.frozen.relative_to(ROOT)}: missing, or not committed unchanged at HEAD")
    fr = yaml.safe_load(frozen)
    if not finished(doc):
        raise SystemExit(f"{run.out}: the ladder did not finish")
    inc = next(r for r in doc["ladder"] if r["rung"] == doc["incumbent"])
    if (fr["rung"], fr["model"], fr["model_sha256"], fr["fit_key"]) != (inc["rung"], inc["model"], inc["model_sha256"], inc["key"]) \
            or doc.get("frozen", {}).get("rung") != fr["rung"]:
        raise SystemExit("the freeze is not the finished ladder's incumbent")
    model = ROOT / fr["model"]
    if Lad.file_sha256(model) != fr["model_sha256"]:
        raise SystemExit(f"{model}: not the frozen booster")
    sources = {k: Source(run, k) for k in run.profiles}
    feats = [(k, b) for k, b, _ in fr["blocks"]]
    for k, b, prof in fr["blocks"]:
        if run.profiles[k] != prof:
            raise SystemExit(f"{k}: frozen on {prof}, now {run.profiles[k]}")
    data = Data(run)
    if fit_key(run, sources, feats, fr["xgb"]) != fr["fit_key"]:
        raise SystemExit("the mined blocks or the fit's inputs changed since the freeze")
    cols = columns(data, sources, feats)
    if [c for c, _ in cols] != fr["column_names"]:
        raise SystemExit("the columns changed since the freeze")
    bst = reproduce(run, data, inc, cols)
    # The reservation: made atomically before any test label is read, and never removed, so an
    # interrupted or concurrent second run refuses; what to do then is the user's decision.
    os.close(os.open(started, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    a, b = run._test
    t0 = time.time()
    s = score(bst, cols, a, b)
    threshold = Lad.xgb_setup(dict(BASE, xgb=XGB[fr["xgb"]]))[2]
    y = np.asarray(run.g.label[a:b], dtype=np.float32)
    met = Lad.metrics(s, y, threshold)
    np.save(run.feat / "fits" / "test_scores.npy", s)
    doc["test"] = {"rung": fr["rung"], "rows": [a, b], "positives": int(y.sum()), "metrics": met,
                   "scores": str((run.feat / "fits" / "test_scores.npy").relative_to(ROOT)),
                   "seconds": round(time.time() - t0, 1), "git": Lad.git_info(), "date": date.today().isoformat()}
    run.write(doc)
    print(f"TEST {run.info['name']}: F1 {met['f1_x100']:.2f} P {met['precision']:.3f} R {met['recall']:.3f} "
          f"PR-AUC {met['pr_auc']:.3f}", flush=True)
    report(run)


# ---------------------------------------------------------------------------------------------
# report

def report(run):
    doc = run.doc()
    L = [f"# E18: {run.info['name']}, classifier selected on validation (SPEC v3 §6.4, §8)", ""]
    sp = doc.get("splits", {})
    L.append(f"git {doc.get('git', {}).get('sha', '?')[:7]}{' (smoke prefix)' if run.smoke else ''}. "
             + ", ".join(f"{p} rows [{v['rows'][0]:,}, {v['rows'][1]:,}) with {v['positives']:,} positives"
                         for p, v in sp.items()) + ".")
    L += ["", "Ladder fixed before any fit (bench/e18.py): V2 D-19's rule, adopt at +2.0 F1, ties within 0.1 to fewer "
          f"columns; {doc.get('fits', '?')} of 12 fits; RSS cap {doc.get('rule', {}).get('rss_cap_mib', RSS_CAP_MIB):,} MiB.", ""]
    if doc.get("mining"):
        L += ["| Source | Profile | Wall | Peak RSS | Size |", "|---|---|---:|---:|---:|"]
        for k, v in doc["mining"].items():
            L.append(f"| {k} | {v['profile']} | {v['wall_s']} s | {v['peak_rss_mb']:,} MiB | {v['bytes'] / 2**30:.2f} GiB |")
        L.append("")
    L += ["| Rung | Features | XGBoost | Columns | Val F1 | Precision | Recall | PR-AUC | Δ | Decision | Fit s | Peak RSS |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in doc.get("ladder", []):
        if r["status"] == "capacity":
            L.append(f"| {r['rung']} | {r['set']} | {r['xgb']} | {r['columns']} | — | — | — | — | — | capacity: {r['note']} | — | — |")
            continue
        m = r["metrics"]
        L.append(f"| {r['rung']} | {r['set']} | {r['xgb']} | {r['columns']} | {m['f1_x100']:.2f} | {m['precision']:.3f} | "
                 f"{m['recall']:.3f} | {m['pr_auc']:.3f} | {r.get('delta_f1', '—')} | {r['status']} ({r['why']}) | "
                 f"{sum(r['seconds'].values()):.0f} | {r['peak_rss_mb']:,} MiB |")
    if doc.get("incumbent"):
        inc = next(r for r in doc["ladder"] if r["rung"] == doc["incumbent"])
        top = ", ".join(f"{b} {v:.0%}" for b, v in list(inc["gain_share"].items())[:6])
        L += ["", f"Incumbent: rung {inc['rung']} ({inc['set']}/{inc['xgb']}), validation F1 {inc['metrics']['f1_x100']:.2f}. "
              f"Gain share: {top}."]
    if doc.get("frozen"):
        L.append(f"Frozen in `{doc['frozen']['file']}` on {doc['frozen']['date']}.")
    if doc.get("test"):
        t, m = doc["test"], doc["test"]["metrics"]
        L += ["", f"**Test (scored once, rung {t['rung']}):** F1 {m['f1_x100']:.2f}, precision {m['precision']:.3f}, "
              f"recall {m['recall']:.3f}, PR-AUC {m['pr_auc']:.3f} on rows [{t['rows'][0]:,}, {t['rows'][1]:,}) "
              f"with {t['positives']:,} positives."]
        if run.info["paper"]:
            p = run.info["paper"]
            L.append(f"The paper's Table 2: XGB only {p['xgb_only']}, Fan+Degree+Cycle+SG {p['fan_deg_cyc_sg']}.")
    md = run.out.with_suffix(".md")
    md.write_text("\n".join(L) + "\n")
    print(f"-> {md.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["mine", "select", "freeze", "test", "report"])
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--smoke", action="store_true", help=f"the prefix [0, {SMOKE_ROWS:,}) under build/e18_smoke/")
    ap.add_argument("--score-test", action="store_true", help="test: required; the split is scored once")
    a = ap.parse_args()
    run = Run(a.dataset, a.smoke)
    {"mine": mine, "select": select, "freeze": freeze, "report": report}.get(a.phase, lambda r: test(r, a.score_test))(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
