# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "xgboost>=3.4,<3.5", "pyyaml"]
# ///
"""The DG-2 ladder's shared pieces (SPEC v2 §4), as E16 (bench/e16.py) and the P15 preflight
(bench/p15_preflight.py, and through it E17 and E19) use them: HI-Small's graph and splits, feature
folders, a recipe's columns, and an XGBoost fit on the fit rows scored on the validation rows.
Test rows are never read: labels and features are sliced to the fit and validation ranges only.

The ladder's runner and its feature passes (R4's and R5's `blz mine` of the DG-2 profiles, R6's
and R7's tools/gfp) were deleted at SPEC v3 D-108. DG-2 closed at V2 P8; its record is
results/dg2_ledger.json, which bench/dg2/ledger.py renders.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xgboost as xgb
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blzg import Blzg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GRAPH = "data/hi_small.blzg"
BLZ = "build/rel/blz"
XGB_CONFIG = "configs/xgb_default.yaml"
# R0's features: v1_default on the CPU backend, all rows (P7, AC-V2-0).
V1_FEATURES = "features/p7_cpu_default"
V1_PROFILE = "configs/profiles/v1_default.yaml"
V1_PROFILE_ID = "b21580d6e129821a"
V1_FNV1A = {"fan_in": 10768036772042710147, "fan_out": 904878896487262018, "deg_in": 3321375241280117763,
            "deg_out": 3341707662053112211, "sg": 18124683238158106329, "tcyc": 7737672036140136160}
BLOCK_ORDER = ["fan_in", "fan_out", "deg_in", "deg_out", "tcyc", "sg"]  # SPEC §10.1: the Table 2 order
MGNN_TS_OFFSET = 10  # F9: seconds since the first row's midnight (2022/09/01) minus 10 s
SMOKE_SPLITS = {"fit": (0, 1_000_000), "val": (2_000_000, 3_000_000)}
RAW = {"S1": ["Timestamp", "Amount Sent", "Sent Currency", "Amount Received", "Received Currency", "Payment Format"]}
RAW["S2"] = RAW["S1"][1:]


def csv_sha256_of(meta):
    """The CSV a feature folder was mined from: blz mine's run key, or the manifest of blz vstats and
    tools/gfp. A .blzg of any version over that CSV has the same columns (SPEC v3 D-70), so the CSV's
    hash, not the .blzg file's, says whether a folder belongs to a graph (D-89)."""
    return meta["run"]["csv_sha256"] if "run" in meta else meta["csv_sha256"]


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info():
    run = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def machine():
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "?")
    mem = next(int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.startswith("MemTotal"))
    return f"local ({platform.node()}, {cpu}, {os.cpu_count()} threads, {mem // 1024} MB)"


# ---------------------------------------------------------------------------------------------
# Peak RSS of this process.

def reset_peak_rss():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")  # resets VmHWM (Linux >= 4.0)
    except OSError:
        pass


def own_peak_rss_mb():
    for ln in open("/proc/self/status"):
        if ln.startswith("VmHWM:"):
            return int(ln.split()[1]) / 1024
    return float("nan")


# ---------------------------------------------------------------------------------------------
# Data: the graph, the splits, the encodings of R1 and R3, and feature directories.

class Data:
    def __init__(self, smoke):
        self.g = g = Blzg(str(ROOT / GRAPH))
        self.blzg_sha256 = file_sha256(ROOT / GRAPH)
        self.csv_sha256 = g.csv_sha256
        sp = g.splits()
        if sp["fit"] != (0, 3_047_216) or sp["val"] != (3_047_216, 4_062_676):  # SPEC v2 §3.3
            raise SystemExit(f"unexpected splits {sp}")
        self.splits = SMOKE_SPLITS if smoke else {"fit": sp["fit"], "val": sp["val"]}
        self._mgnn = None

    def labels(self, part):
        a, b = self.splits[part]
        return np.asarray(self.g.label[a:b], dtype=np.float32)

    def mgnn(self):
        """F9: Multi-GNN's codes. Accounts: key = bank string + account string, one dictionary, by
        first appearance in file order, the source before the destination within a row.
        Currencies: one dictionary for both columns, Receiving Currency before Payment Currency
        within a row. Payment Format: its own dictionary. All in file order (file_row)."""
        if self._mgnn is None:
            g = self.g
            keys = [b + a for b, a in zip(g.strings("node_bank"), g.strings("node_account"))]
            if len(set(keys)) != g.n:  # P7: the concatenated key gives D-2's 515,088 nodes
                raise SystemExit("bank + account keys are not one-to-one with the nodes")
            order = np.argsort(g.file_row, kind="stable")
            if not np.array_equal(g.file_row[order], np.arange(g.m, dtype=np.uint32)):
                raise SystemExit("file_row is not a permutation")

            def first_appearance(seq, size):
                uniq, first = np.unique(seq, return_index=True)
                code = np.full(size, np.iinfo(np.uint32).max, dtype=np.uint32)
                code[uniq[np.argsort(first)]] = np.arange(len(uniq), dtype=np.uint32)
                return code

            acc = np.empty(2 * g.m, dtype=np.uint32)
            acc[0::2], acc[1::2] = g.src[order], g.dst[order]
            ccy = np.empty(2 * g.m, dtype=np.uint8)
            ccy[0::2], ccy[1::2] = g.recv_ccy[order], g.pay_ccy[order]
            self._mgnn = {"acc": first_appearance(acc, g.n), "ccy": first_appearance(ccy, 256),
                          "fmt": first_appearance(g.format[order], 256)}
            if (self._mgnn["acc"] == np.iinfo(np.uint32).max).any():
                raise SystemExit("a node never appears")
            # Multi-GNN writes amounts with '%f' (6 decimals) and reads them back.
            for name, col in (("paid", g.amount_paid), ("received", g.amount_received)):
                self._mgnn[name] = np.array([float("%f" % v) for v in col.tolist()])
            self._mgnn["amounts_changed_by_%f"] = int((self._mgnn["paid"] != g.amount_paid).sum()
                                                      + (self._mgnn["received"] != g.amount_received).sum())
        return self._mgnn


class Features:
    """A feature directory written by `blz mine` (manifest_version 2) or tools/gfp/dg2_features.py."""

    def __init__(self, data, d):
        self.dir = ROOT / d
        self.meta = json.loads((self.dir / "features.json").read_text())
        m = self.meta
        if m.get("producer") == "tools/gfp/dg2_features.py":
            self.source, self.first, self.last = "gfp", m["rows"]["first"], m["rows"]["last"]
            self.gfp_recipe = m["gfp_recipe"]["id"]
            self.profile_id = None
        else:
            t, edges = m["triggers"], m.get("edges", data.g.m)  # edges < m: blz mine --edges (R5)
            if t.get("sampled") or t["first"] != 0 or t["last"] != edges:
                raise SystemExit(f"{d}: not a mining of every row of its graph ({t}, edges {edges})")
            self.source, self.first, self.last = "profile", 0, edges
            self.profile_id, self.gfp_recipe = m["profile"]["id"], None
        if m.get("smoke_stand_in") is None and csv_sha256_of(m) != data.csv_sha256:
            raise SystemExit(f"{d}: mined from another CSV")
        self.blocks, self._cache = {}, {}
        for name, b in m["blocks"].items():
            arr = np.load(self.dir / b["file"], mmap_mode="r")  # header only; rows are read with pread
            if arr.shape[0] != self.last - self.first or arr.shape[1] != len(b["columns"]) or arr.ndim != 2 \
                    or not arr.flags.c_contiguous:
                raise SystemExit(f"{d}/{b['file']}: shape {arr.shape} does not match the manifest")
            self.blocks[name] = (self.dir / b["file"], arr.offset, arr.dtype, arr.shape[1], b["columns"])
            del arr

    def rows(self, name, a, b):
        """Rows for eids [a, b) of block `name`, read with pread (not mapped, so they do not count
        towards this process's RSS); the last range read is cached per block."""
        hit = self._cache.get(name)
        if hit and hit[0] == (a, b):
            return hit[1]
        path, off, dt, nc, _ = self.blocks[name]
        lo = a - self.first
        n = (b - a) * nc * dt.itemsize
        fd = os.open(path, os.O_RDONLY)
        try:
            buf = bytearray(n)
            view, got = memoryview(buf), 0
            while got < n:
                k = os.preadv(fd, [view[got:]], off + lo * nc * dt.itemsize + got)
                if k <= 0:
                    raise SystemExit(f"{path}: short read")
                got += k
        finally:
            os.close(fd)
        out = np.frombuffer(buf, dtype=dt).reshape(b - a, nc)
        self._cache[name] = ((a, b), out)
        return out

    def columns(self, name):
        cols = self.blocks[name][4]
        return [(c, (lambda a, b, j=j: self.rows(name, a, b)[:, j])) for j, c in enumerate(cols)]

    def covers(self, a, b):
        return self.first <= a and b <= self.last


def recipe_columns(data, recipe, set_name):
    """The (name, getter(a, b)) columns of `recipe` for set xgb_only or all (§4.4, §4.5 step 3):
    ids, raw columns and vertex statistics form the base; `all` adds the pattern blocks in
    v1's order (§10.1), then lcyc (R7 F2)."""
    g = data.g
    ids = recipe["ids"]
    if ids in ("v1", "I3"):
        cols = [("src_id", lambda a, b: g.src[a:b]), ("dst_id", lambda a, b: g.dst[a:b])]
    else:
        acc = data.mgnn()["acc"]
        cols = [("from_id", lambda a, b: acc[g.src[a:b]]), ("to_id", lambda a, b: acc[g.dst[a:b]])]
    if ids == "I2":
        cols.append(("EdgeID", lambda a, b: g.file_row[a:b]))
    if ids == "I3":
        cols.append(("eid", lambda a, b: np.arange(a, b)))
    if recipe["raw"]:
        mg = data.mgnn()
        raw = {"Timestamp": lambda a, b: g.ts[a:b].astype(np.int64) + MGNN_TS_OFFSET,
               "Amount Sent": lambda a, b: mg["paid"][a:b],
               "Sent Currency": lambda a, b: mg["ccy"][g.pay_ccy[a:b]],
               "Amount Received": lambda a, b: mg["received"][a:b],
               "Received Currency": lambda a, b: mg["ccy"][g.recv_ccy[a:b]],
               "Payment Format": lambda a, b: mg["fmt"][g.format[a:b]]}
        cols += [(n, raw[n]) for n in RAW[recipe["raw"]]]
    fam = recipe.get("family")
    if fam and fam["id"] == "F1":
        cols += Features(data, fam["dir"]).columns("vstats")
    if set_name == "all":
        f = Features(data, recipe["features"]["dir"])
        for b in BLOCK_ORDER:
            cols += f.columns(b)
        if fam and fam["id"] == "F2":
            cols += Features(data, fam["dir"]).columns("lcyc")
    names = [c for c, _ in cols]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate column names in {names}")
    return cols


# ---------------------------------------------------------------------------------------------
# A fit: XGBoost on fit rows, scored on validation rows.

class Batches(xgb.DataIter):
    def __init__(self, cols, a, b, label, rows):
        self.cols, self.a, self.b, self.label, self.rows, self.it = cols, a, b, label, rows, a
        super().__init__()

    def next(self, input_data):
        if self.it >= self.b:
            return False
        j = min(self.it + self.rows, self.b)
        X = np.empty((j - self.it, len(self.cols)), dtype=np.float32)
        for k, (_, get) in enumerate(self.cols):
            X[:, k] = get(self.it, j)
        input_data(data=X, label=self.label[self.it - self.a:j - self.a])
        self.it = j
        return True

    def reset(self):
        self.it = self.a


def metrics(score, y, threshold):
    """As src/ml/metrics.cpp (SPEC §10.3): confusion at score > threshold, F1, precision, recall,
    and PR-AUC as average precision with tied scores forming one step."""
    pred, pos = score > threshold, y != 0
    tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
    fn, tn = int((~pred & pos).sum()), int((~pred & ~pos).sum())
    pp, ap = tp + fp, tp + fn
    order = np.argsort(-score, kind="stable")
    s, hit = score[order], pos[order].astype(np.int64)
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]  # the end of each tie group
    hits = np.cumsum(hit)[last]
    rec = hits / ap if ap else np.zeros(len(last))
    prec = hits / (last + 1)
    pr_auc = float(np.sum(np.diff(np.r_[0.0, rec]) * prec)) if ap else 0.0
    return {"f1_x100": 100.0 * (2 * tp / (pp + ap) if pp + ap else 0.0), "precision": tp / pp if pp else 0.0,
            "recall": tp / ap if ap else 0.0, "pr_auc": pr_auc, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def xgb_setup(recipe):
    cfg = yaml.safe_load((ROOT / XGB_CONFIG).read_text())
    params = dict(cfg["params"])
    params["nthread"] = os.cpu_count()
    if recipe.get("base_score") is not None:
        params["base_score"] = recipe["base_score"]
    rounds = cfg["num_boost_round"]
    for k, v in recipe["xgb"].items():
        if k == "num_boost_round":
            rounds = v
        else:
            params[k] = v
    return params, rounds, cfg["threshold"], cfg["batch_rows"]


def resolved_base_score(config_json):
    v = json.loads(config_json)["learner"]["learner_model_param"]["base_score"]
    return float(v.strip("[]").split(",")[0]) if isinstance(v, str) else float(v)


def fit(data, recipe, set_name, cols=None):
    """Trains on data.splits["fit"] and scores data.splits["val"]. cols: the (name, getter)
    columns, for sets other than xgb_only and all (E8, bench/dg2/e8.py at 3f7b780); default recipe_columns()."""
    cols = recipe_columns(data, recipe, set_name) if cols is None else cols
    params, rounds, threshold, batch_rows = xgb_setup(recipe)
    (fa, fb), (va, vb) = data.splits["fit"], data.splits["val"]
    dirs = ([recipe["features"]["dir"]] if set_name != "xgb_only" else []) + \
        ([recipe["family"]["dir"]] if recipe.get("family") else [])
    for d in dirs:
        f = Features(data, d)
        if not (f.covers(fa, fb) and f.covers(va, vb)):
            raise SystemExit(f"{d} does not cover the fit and validation rows")
    yf, yv = data.labels("fit"), data.labels("val")
    t0 = time.time()
    dfit = xgb.QuantileDMatrix(Batches(cols, fa, fb, yf, batch_rows), max_bin=params["max_bin"],
                               nthread=params["nthread"])
    dval = xgb.QuantileDMatrix(Batches(cols, va, vb, yv, batch_rows), ref=dfit, nthread=params["nthread"])
    t_mat = time.time() - t0
    bst = xgb.train(params, dfit, num_boost_round=rounds)
    t_train = time.time() - t0 - t_mat
    score = bst.predict(dval)
    met = metrics(score, yv, threshold)
    cfg_json = bst.save_config()
    gain = bst.get_score(importance_type="gain")
    names = [c for c, _ in cols]
    top = sorted(((v, names[int(k[1:])]) for k, v in gain.items()), reverse=True)[:10]
    total_gain = {names[int(k[1:])]: v for k, v in bst.get_score(importance_type="total_gain").items()}
    return {"columns": {"names": names, "count": len(names)}, "validation": met,
            "rows": {"fit": [fa, fb], "val": [va, vb], "fit_positives": int(yf.sum()), "val_positives": int(yv.sum())},
            "xgb": {"version": xgb.__version__, "params": params, "num_boost_round": rounds, "threshold": threshold,
                    "batch_rows": batch_rows, "base_score_resolved": resolved_base_score(cfg_json),
                    "config": cfg_json},
            "top_gain": [[n, round(v, 3)] for v, n in top], "total_gain": total_gain,
            **({"raw_amounts_changed_by_%f": data.mgnn()["amounts_changed_by_%f"]} if recipe["raw"] else {}),
            "seconds": {"matrices": round(t_mat, 2), "train": round(t_train, 2)}}


def r0_recipe():
    return {"ids": "v1", "base_score": None, "raw": None,
            "features": {"dir": V1_FEATURES, "source": "profile", "profile": V1_PROFILE,
                         "profile_id": V1_PROFILE_ID},
            "family": None, "xgb": {"scale_pos_weight": 1, "max_depth": 6, "num_boost_round": 100}}
