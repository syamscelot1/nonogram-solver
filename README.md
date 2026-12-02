# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/syamscelot1/nonogram-solver/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/syamscelot1/nonogram-solver/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver written from scratch in TypeScript for the
[make.fun nonogram solver bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202)
($150, closes 4 Dec 2026 20:00 WITA).

## How it works

1. **Exact line propagation** — forward/backward DP per line, to a fixed point.
2. **Probing** — every unknown cell is tried both ways; a value that contradicts
   is ruled out, and deductions common to both trials are kept. A pass is
   abandoned when it barely settles cells (gain counted in cells set, not
   events), with an early exit when 800 tried cells settle nothing.
3. **Cell DFS** — depth-first search over the most-constrained line (FILLED
   first) when probing leaves ≤ 300 unknowns, with incremental propagation.
4. **Row DFS** — for dense puzzles where propagation settles almost nothing,
   rows are built top-down, each pattern sampled conditioned on the column
   automata (every column must stay completable in the rows that remain).
5. **Loopy belief propagation (BP) over line DFA factors** — factor-to-variable
   messages are the total weight of the line's placements consistent with a
   cell's value, weighted by the other factor's messages (forward/backward DP
   over the clue's blocks, damped 0.5).
6. **Decimation** — cells with |marginal − 0.5| ≥ 0.49 are fixed in batches,
   with propagation after each batch; on contradiction the batch is undone,
   its cells blocked, and BP re-run. A **checkpoint scan** re-tries earlier
   decimation rounds when the final grid fails, so one wrong confident fix
   cannot poison the whole solve.
7. **Repair finisher (min-conflicts)** — single-cell flips over free cells
   reduce the exact DP min-flips cost of the violated lines, plus a 1-/2-flip
   finisher over the worst violated lines' cells.

All budgets are counts of work (line solves / DFS nodes / BP sweeps), never
wall time. Randomness comes only from a xoshiro128\*\* stream seeded from the
puzzle's own clues (sha256), so two executions on the same set write
byte-identical outputs.

## Verified results (official kit scorer)

| Set | Score | Solved |
|---|---|---|
| Practice (kit) | 1,000,000 / 1,000,000 | i001–i010 (10/10) |
| Fresh set A | 900,000 / 1,000,000 | 9/10 |
| Fresh set B | 900,000 / 1,000,000 | 9/10 |
| Fresh set C | 1,000,000 / 1,000,000 | 10/10 |

House baseline (line-guess 1.0.0) scores 200,000 on the practice set.
Runtime: ~21–33 s for all 10 instances on 1 CPU (limit: 60 s wall).
Determinism verified: two full runs byte-identical.

## Run

```sh
node /bot/main.ts
```

Reads `/input/<id>/puzzle.txt`, writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row). Locally:

```sh
MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts
```

Node 22, type-stripping only (erasable syntax). Single file, no dependencies.

## License

MIT — see [LICENSE](LICENSE).
