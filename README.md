# BlazingAML

A replication of *BlazingAML: High-Throughput Anti-Money Laundering via Multi-Stage Graph Mining*
(Ye et al., arXiv:2604.12241, 2026). The paper ships no code, so this is a from-scratch version.

It reads a stream of bank transactions and mines, for every transaction, how many laundering-like
patterns it closes inside a time window: fan-in and fan-out, degree, scatter-gather and temporal
cycles, among others. Those counts become features for an XGBoost classifier.

- **`blz`**: a C++20 runtime with a CPU backend (OpenMP), a CUDA backend and a plain reference
  oracle that is written straight from the rules.
- **`blzc`**: a compiler that turns each pattern spec (`patterns/clean/*.yaml`) into C++ and
  CUDA at build time.

## Results

Test F1 ×100, each test split scored once after the recipe was frozen:

| Dataset | Ours | Paper |
|---|---|---|
| HI-Small (v2) | 63.1 | 46.6 |
| HI-Medium | 48.73 | 51.1 |
| LI-Small | 10.36 | 18.4 |
| TransXion | 39.66 | – |

The splits differ from the paper's. We fit on the first 60 %, select on the next 20 % and test on
the last 20 %. The paper fits on 80 % and gives neither its windows nor its classifier settings.
The gaps are recorded, not chased.

Mining speed on HI-Medium (31.9 M transactions, CPU, Ryzen 5 3600): 35.0 s → 2.67 s with
the default windows (13.1×), and 124.8 s → 7.99 s with long windows (15.6×). Both are measured
against v3's own starting point.

## Build and run

You need CMake ≥ 3.28 and a C++20 compiler. CUDA is optional. Other dependencies, XGBoost among
them, are fetched at configure time.

```sh
cmake --preset rel-cuda && cmake --build --preset rel-cuda   # or `rel` without a GPU
ctest --preset rel-cuda                                      # the fast test gate

blz=build/rel-cuda/blz
$blz prepare --dataset configs/datasets/hi_small.yaml --out data/hi_small.blzg
$blz mine --graph data/hi_small.blzg --profile configs/profiles/clean_default.yaml \
          --backend cpu --out features/hi_small
```

The datasets are not in git. Put the IBM AML CSVs (Kaggle: "IBM Transactions for Anti Money
Laundering") and TransXion in `dataset/`. `blz prepare` checks each one against the counts pinned
in `configs/datasets/`. The `bench/` scripts run with `uv run --python 3.12`.

## Verification

Every speed-up has to give exactly the reference oracle's rows. Four layers check that:

- **Lean 4 proofs** that the algorithmic shortcuts give the same answer as the rule
  (`verify/algorithms.sh`; 55 theorems).
- **Exhaustive checks** against the oracle on every small graph within a bound, on four builds
  (`verify/codegen.sh`).
- **Property tests** (RapidCheck) on graphs past that bound.
- **Mutation tests**: 73 broken proofs and 57 one-line bugs planted in the C++, each one caught
  (`verify/mutants.py`).

`bench/e20.py run` runs all of it in about 2 h. The latest pass is in
`results/e20_verification.md`.

## Where things are

| Path | What |
|---|---|
| `BlazingAML.md` | The paper, digested, with replication notes |
| `SPEC.md`, `SPEC_V2.md`, `SPEC_V3.md` | The plans for v1, v2 and v3, each with its decision log. Start with v3 |
| `src/`, `include/blz/` | Runtime, compiler, backends, oracle |
| `patterns/clean/`, `configs/profiles/` | Pattern specs and the block sets that mine them |
| `bench/` | Experiment scripts (E16–E20 for v3) |
| `verify/` | Proofs, bounded checks, mutants |
| `results/` | Every recorded result |

## Status

v3 is done (2026-12-02): every acceptance criterion holds, and all three new test splits are
spent. Leftover ideas and nits are listed at the end of `SPEC_V3.md` §7, P17.
