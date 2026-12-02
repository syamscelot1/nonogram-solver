// Nonogram solver — entry for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (written from scratch for this bounty):
//   1. Exact line propagation (forward/backward DP per line) to a fixed point.
//   2. Probing: try every unknown cell both ways; a value that contradicts is ruled out.
//      Probing is abandoned when a full pass barely moves (the dense random puzzles).
//   3. Depth-first search over the most constrained line, for puzzles probing leaves
//      nearly solved (small/medium instances).
//   4. Belief propagation over line DFA factors + decimation for the dense
//      60-70 puzzles (v4): fix the most confident cells in batches, propagate
//      after each batch; then probe, min-conflicts repair, and a BP-guided DFS
//      on the decimated grid.
//   5. (v5) Checkpoint scan: decimation snapshots the grid after each round.
//      A confident-but-wrong BP fix can poison the final grid (proven UNSAT),
//      while an earlier checkpoint is still SAT. If the tail fails on the
//      final grid, scan checkpoints last->first with probe + repair, plus an
//      exact DFS when repair gets close (bestCost <= 8); return the first
//      checkpoint the tail solves. Bounded (<= 8 checkpoints, work-count
//      budgets only). This solves practice i008 (checkpoint 36 of 40) and
//      freshB i009 (checkpoint 35 of 40, via DFS).
//   6. Row DFS over the column automata as a last lottery ticket (see v3).
//
// Determinism: every budget is a count of work (line solves, DFS nodes, row
// DFS nodes). The only randomness comes from a xoshiro128** stream seeded from
// the puzzle's own clues (sha256). No wall clock, no environment, no
// Math.random — two executions on the same set write byte-identical outputs.
//
// Run: node /bot/main.ts  (reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt)
// Local: MAKEFUN_INPUT_DIR=... MAKEFUN_OUTPUT_DIR=... node main.ts
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Scratch buffers shared by the hot DP routines (solveLine, bpFactorUpdate,
// lineCost). All callers are sequential (no reentrancy), and every routine
// fully overwrites the range it reads, except for the slots zeroed explicitly
// below (a fresh allocation would read 0 there).
const SL_EB = new Int32Array(129);
const SL_FB = new Int32Array(129);
const SL_FWD = new Uint8Array(65 * 129);
const SL_BWD = new Uint8Array(65 * 130);
const SL_CE = new Uint8Array(128);
const SL_FM = new Int32Array(129);
const BP_FWD = new Float64Array(65 * 129);
const BP_BWD = new Float64Array(65 * 130);
const LC_PREV = new Float64Array(129);
const LC_CUR = new Float64Array(129);

// ---------------------------------------------------------------------------
// Seeded RNG: xoshiro128** (Blackman & Vigna), seeded from sha256 of a string.
// ---------------------------------------------------------------------------
class Rng {
  a: number;
  b: number;
  c: number;
  d: number;
  constructor(seedText: string) {
    const h = createHash('sha256').update(seedText).digest();
    this.a = h.readUInt32BE(0) | 0;
    this.b = h.readUInt32BE(4) | 0;
    this.c = h.readUInt32BE(8) | 0;
    this.d = h.readUInt32BE(12) | 0;
    if ((this.a | this.b | this.c | this.d) === 0) this.d = 0x9e3779b9;
  }
  static rotl(x: number, k: number): number {
    return (x << k) | (x >>> (32 - k));
  }
  u32(): number {
    const result = Math.imul(Rng.rotl(Math.imul(this.b, 5), 7), 9) >>> 0;
    const t = this.b << 9;
    const c = this.c ^ this.a;
    const d = this.d ^ this.b;
    this.b = this.b ^ c;
    this.a = this.a ^ d;
    this.c = c ^ t;
    this.d = Rng.rotl(d, 11);
    return result;
  }
  /** Uniform in [0, 1). */
  float(): number {
    return this.u32() / 4294967296;
  }
  /** Uniform integer in [0, n). */
  int(n: number): number {
    return (this.float() * n) | 0;
  }
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving: one line against its clue, every consistent placement
// weighed. Writes into `out` the cells all placements agree on; returns false
// when no placement fits (contradiction).
// ---------------------------------------------------------------------------
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  // Prefix counts of EMPTY / FILLED, for O(1) "no empty/filled in [a,b)" tests.
  const emptyBefore = SL_EB;
  const filledBefore = SL_FB;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  // fwd[j * (L+1) + i]: first j blocks fit inside [0, i).
  const W1 = L + 1;
  const fwd = SL_FWD;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    fwd[j * W1] = 0; // column i=0 is read (i=1 case) but never written below
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * (L+2) + i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  const bwd = SL_BWD;
  // The bwd j-loop below writes indices [0..L-1] of each row but READS index
  // L (the i=L-1 case); a fresh allocation reads 0 there, so zero it.
  for (let j = 0; j <= k; j++) bwd[j * W2 + L] = 0;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  // Cells that may be empty: some split j has fwd[j][c] and bwd[j][c+1].
  const canEmpty = SL_CE;
  for (let c = 0; c < L; c++) canEmpty[c] = 0; // FILLED cells skip the write below
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cells that may be filled: covered by some valid placement of some block.
  const fillMark = SL_FM;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point on a grid (changed in place).
// work counts line solves; stops at `budget` with status 'stuck'.
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction';

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells: ArrayLike<number>): number[] => {
    const out: number[] = [];
    let r = 0;
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === FILLED) r++;
      else if (r > 0) {
        out.push(r);
        r = 0;
      }
    }
    if (r > 0) out.push(r);
    return out;
  };
  for (let y = 0; y < H; y++)
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number,
  dirtyRows?: Uint8Array,
  dirtyCols?: Uint8Array,
): { status: PropStatus; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Probing: line solving, then each unknown cell tried both ways. A value that
// contradicts is ruled out; the cells both trials agree on are set. Stops when
// a full pass sets fewer than `minGain` cells (probing is not paying off) or
// when the work budget runs out.
// ---------------------------------------------------------------------------
function probe(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number,
): { status: PropStatus; work: number; gained: number } {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let gained = 0;
  let r = propagate(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work, gained };
  // A pass is worth continuing only while it actually settles cells. The
  // gain is counted in CELLS SET, not in changed events (one trial can set
  // many cells at once, and one event can set none that matter).
  for (let moved = true; moved; ) {
    moved = false;
    const unknownBefore = countUnknown(grid);
    const minGain = Math.max(4, Math.floor(unknownBefore * 0.002));
    let tried = 0;
    let passChanged = 0;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      tried++;
      // Early exit: on a dense puzzle the first pass tries thousands of cells
      // and settles nothing; stop paying for the rest of the pass.
      if (tried > 800 && passChanged === 0) break;
      const y = (cell / W) | 0;
      const x = cell % W;
      const tryOne = (value: number): { grid: Int8Array; status: PropStatus; work: number } => {
        const g = grid.slice();
        g[cell] = value;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const rr = propagate(puzzle, g, Math.max(0, budget - work), dr, dc);
        return { grid: g, status: rr.status, work: rr.work };
      };
      const a = tryOne(FILLED);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work, gained: gained + (unknownBefore - countUnknown(grid)) };
      }
      if (work > budget) return { status: 'stuck', work, gained };
      const b = tryOne(EMPTY);
      work += b.work;
      if (work > budget) return { status: 'stuck', work, gained };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work, gained: gained + (unknownBefore - countUnknown(grid)) };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction')
        return { status: 'contradiction', work, gained };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, Math.max(0, budget - work));
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work, gained: gained + (unknownBefore - countUnknown(grid)) };
        }
      }
      if (changed) {
        moved = true;
        passChanged++;
      }
    }
    const passGain = unknownBefore - countUnknown(grid);
    gained += passGain;
    if (passGain < minGain) break;
  }
  return { status: 'stuck', work, gained };
}

// ---------------------------------------------------------------------------
// Depth-first search: propagate, then branch on the first unknown cell of the
// line (row or column) with the fewest unknown cells. Node budget in line
// solves. Deterministic: FILLED tried before EMPTY.
// ---------------------------------------------------------------------------
function branchCell(puzzle: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++)
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++)
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function dfs(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number,
): { solution: Int8Array | null; work: number; complete: boolean } {
  const { width: W, height: H } = puzzle;
  let work = 0;
  let out = false;
  let solution: Int8Array | null = null;
  // Incremental propagation: the parent grid is already at a fixed point, so
  // a child only needs its branched cell's row and column re-solved (changes
  // cascade via the dirty flags). This makes each node ~10-50x cheaper than
  // a full re-propagation, so the same work budget explores far more nodes.
  const visit = (g: Int8Array, dr?: Uint8Array, dc?: Uint8Array): void => {
    if (out || solution) return;
    const r = propagate(puzzle, g, Math.max(0, budget - work), dr, dc);
    work += r.work;
    if (work > budget) {
      out = true;
      return;
    }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') {
      solution = g;
      return;
    }
    const cell = branchCell(puzzle, g);
    const y = (cell / W) | 0;
    const x = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const gg = g.slice();
      gg[cell] = v;
      const dr2 = new Uint8Array(H);
      dr2[y] = 1;
      const dc2 = new Uint8Array(W);
      dc2[x] = 1;
      visit(gg, dr2, dc2);
      if (out || solution) return;
    }
  };
  visit(grid);
  return { solution, work, complete: !out };
}

// ---------------------------------------------------------------------------
// Row DFS: build the grid row by row, sampling each row's pattern conditioned
// on the column automata (a column state is (blockIndex, runLength) packed as
// j*128+s). A row pattern is only tried if every column stays completable in
// the rows that remain. This is a cheap lottery ticket for dense puzzles where
// line propagation settles almost nothing: most random row patterns are
// jointly infeasible, so the tree usually dies quickly, but a deep run can
// still find a full grid. The node budget is a work count, never wall time.
// ---------------------------------------------------------------------------

// Column automaton transition. state = blockIndex * 128 + runLength.
// Returns the next state, or -1 if the value cannot be placed.
// v6 fix: s === 127 is a sentinel meaning "previous block just completed,
// next cell MUST be empty". The old code returned to (j+1, 0) on block
// completion, which is indistinguishable from "between blocks" and wrongly
// accepted adjacent blocks (e.g. cells [1,1] for clue [1,1]).
function colTrans(clue: number[], state: number, value: number): number {
  const j = (state / 128) | 0;
  const s = state % 128;
  const k = clue.length;
  if (value === 1) {
    if (s === 127) return -1;
    if (j >= k) return -1;
    if (s === 0) {
      if (clue[j] === 1) return (j + 1) * 128 + 127;
      return j * 128 + 1;
    }
    if (s + 1 === clue[j]) return (j + 1) * 128 + 127;
    return j * 128 + s + 1;
  }
  if (s === 127) return j * 128;
  if (s > 0) return -1;
  return state;
}

// Minimum number of cells still needed to complete this column from `state`.
function colRemaining(clue: number[], state: number): number {
  const j = (state / 128) | 0;
  const s = state % 128;
  const k = clue.length;
  let need = 0;
  if (s === 127) {
    // separator pending: needed only if another block follows
    if (j < k) need += 1 + clue[j];
  } else if (s > 0) need += clue[j] - s;
  else if (j < k) need += clue[j];
  for (let t = j + 1; t < k; t++) need += 1 + clue[t];
  return need;
}

// Sample a row pattern uniformly among the patterns that satisfy `clue` and
// respect `allowed` (bitmask per cell: 1 = may be 0, 2 = may be 1). Returns
// null when no such pattern exists.
function sampleRowPattern(
  clue: number[],
  length: number,
  allowed: Int8Array,
  rng: Rng,
): Int8Array | null {
  const k = clue.length;
  const L = length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = BP_FWD;
  const bwd = BP_BWD;
  const can0 = (i: number): boolean => (allowed[i] & 1) !== 0;
  const can1 = (i: number): boolean => (allowed[i] & 2) !== 0;
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = can0(i - 1) ? fwd[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    fwd[j * W1] = 0; // column i=0 is read (i=1 case) but never written below
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = can0(i - 1) ? fwd[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0) {
        let blockOk = true;
        for (let t = s; t < i; t++) if (!can1(t)) { blockOk = false; break; }
        if (blockOk) {
          if (j === 1) v += fwd[s];
          else if (s >= 1 && can0(s - 1)) v += fwd[(j - 1) * W1 + s - 1];
        }
      }
      fwd[j * W1 + i] = v;
    }
  }
  if (fwd[k * W1 + L] <= 0) return null;
  for (let i = 0; i <= L; i++) {
    let ok = true;
    for (let t = i; t < L; t++) if (!can0(t)) { ok = false; break; }
    bwd[k * W2 + i] = ok ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L; i >= 0; i--) {
      let v = can0(i) ? bwd[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L) {
        let blockOk = true;
        for (let t = i; t < e; t++) if (!can1(t)) { blockOk = false; break; }
        if (blockOk) {
          if (j === k - 1) v += bwd[k * W2 + e];
          else if (e < L && can0(e)) v += bwd[(j + 1) * W2 + e + 1];
        }
      }
      bwd[j * W2 + i] = v;
    }
  }
  const pat = new Int8Array(L);
  let pos = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const cands: Array<[number, number]> = [];
    let tot = 0;
    for (let s = j === 0 ? 0 : pos + 1; s + len <= L; s++) {
      let preOk = true;
      for (let t = pos; t < s; t++) if (!can0(t)) { preOk = false; break; }
      if (!preOk) continue;
      let blockOk = true;
      for (let t = s; t < s + len; t++) if (!can1(t)) { blockOk = false; break; }
      if (!blockOk) continue;
      const e = s + len;
      let w: number;
      if (j === k - 1) w = bwd[k * W2 + e];
      else w = e < L && can0(e) ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (w > 0) { cands.push([s, w]); tot += w; }
    }
    if (cands.length === 0) return null;
    let pick = rng.float() * tot;
    let s = cands[0][0];
    for (const [cs, w] of cands) {
      pick -= w;
      if (pick <= 0) { s = cs; break; }
      s = cs;
    }
    for (let t = s; t < s + len; t++) pat[t] = 1;
    pos = s + len;
  }
  return pat;
}

const ROW_DFS_PATTERNS = 6;

function rowDfs(
  puzzle: Puzzle,
  rng: Rng,
  nodeBudget: number,
): { solution: Int8Array | null; nodes: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const colState = new Int16Array(W);
  const allowed = new Int8Array(W);
  const grid = new Int8Array(W * H);
  let nodes = 0;
  let out = false;

  const dfsRow = (y: number): boolean => {
    if (++nodes > nodeBudget) { out = true; return false; }
    if (y === H) {
      // v6: a column is complete when all blocks are done; s === 127 (block
      // just completed, separator pending) is also complete at the last row
      // since no trailing separator is needed.
      for (let x = 0; x < W; x++) {
        const st = colState[x];
        const jj = (st / 128) | 0;
        const ss = st % 128;
        if (jj !== cols[x].length || (ss !== 0 && ss !== 127)) return false;
      }
      return true;
    }
    const remAfter = H - y - 1;
    for (let x = 0; x < W; x++) {
      let m = 0;
      for (const v of [0, 1]) {
        const ns = colTrans(cols[x], colState[x], v);
        if (ns >= 0 && colRemaining(cols[x], ns) <= remAfter) m |= v === 0 ? 1 : 2;
      }
      allowed[x] = m;
      if (m === 0) return false;
    }
    const seen = new Set<string>();
    const pats: Int8Array[] = [];
    for (let tries = 0; tries < ROW_DFS_PATTERNS * 2 && pats.length < ROW_DFS_PATTERNS; tries++) {
      const p = sampleRowPattern(rows[y], W, allowed, rng);
      if (!p) return false;
      const key = p.join('');
      if (!seen.has(key)) { seen.add(key); pats.push(p); }
    }
    const saved = colState.slice();
    for (const p of pats) {
      colState.set(saved);
      let ok = true;
      for (let x = 0; x < W; x++) {
        const ns = colTrans(cols[x], colState[x], p[x]);
        if (ns < 0 || colRemaining(cols[x], ns) > remAfter) { ok = false; break; }
        colState[x] = ns;
        grid[y * W + x] = p[x];
      }
      if (!ok) continue;
      if (dfsRow(y + 1)) return true;
      if (out) return false;
    }
    colState.set(saved);
    return false;
  };

  const solved = dfsRow(0);
  return { solution: solved ? grid : null, nodes };
}

// ---------------------------------------------------------------------------
// Belief propagation (v4): loopy BP over line DFA factors + decimation.
// Each cell has two factors (its row, its column). A factor-to-variable
// message is the total weight of the line's placements consistent with the
// cell's value, weighted by the other factor's messages (forward/backward DP
// over the clue's blocks). Marginals are the product of both messages.
// Deterministic: fixed sweep counts, no clock, no Math.random.
// ---------------------------------------------------------------------------

interface BpState {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  rowMsg: Float64Array; // (y*W+x)*2 + v : row factor -> cell
  colMsg: Float64Array; // (y*W+x)*2 + v : col factor -> cell
  fixed: Int8Array; // -1 unfixed, else 0/1
  sweeps: number; // work counter
}

function bpInit(puzzle: Puzzle, grid: Int8Array): BpState {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const rowMsg = new Float64Array(N * 2).fill(0.5);
  const colMsg = new Float64Array(N * 2).fill(0.5);
  const fixed = new Int8Array(N).fill(-1);
  for (let i = 0; i < N; i++) {
    if (grid[i] === FILLED) fixed[i] = 1;
    else if (grid[i] === EMPTY) fixed[i] = 0;
  }
  return { W, H, rows, cols, rowMsg, colMsg, fixed, sweeps: 0 };
}

// One line factor update. q0/q1: var->factor weights (length L). Writes
// factor->var messages into out0/out1. Returns false when the line is
// infeasible given the weights (contradiction).
function bpFactorUpdate(
  L: number,
  clue: number[],
  q0: Float64Array,
  q1: Float64Array,
  out0: Float64Array,
  out1: Float64Array,
): boolean {
  const k = clue.length;
  const W1 = L + 1;
  const fwd = BP_FWD;
  const bwd = BP_BWD;
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1]! * q0[i - 1]!;
  for (let j = 1; j <= k; j++) {
    fwd[j * W1] = 0; // column i=0 is read (i=1 case) but never written below
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1]! * q0[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        let block = 1;
        for (let t = s; t < i; t++) block *= q1[t]!;
        const left = j === 1 ? fwd[s]! : s >= 1 ? fwd[(j - 1) * W1 + s - 1]! * q0[s - 1]! : 0;
        v += left * block;
      }
      fwd[j * W1 + i] = v;
    }
    let mx = 0;
    for (let i = 0; i <= L; i++) mx = Math.max(mx, fwd[j * W1 + i]!);
    if (mx > 0 && mx < 1e-120) {
      for (let jj = 0; jj <= j; jj++) for (let i = 0; i <= L; i++) fwd[jj * W1 + i]! *= 1e120;
    }
  }
  if (!(fwd[k * W1 + L]! > 0)) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) {
    let v = 1;
    for (let t = i; t < L; t++) v *= q0[t]!;
    bwd[k * W2 + i] = v;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L; i >= 0; i--) {
      let v = i < L ? q0[i]! * bwd[j * W2 + i + 1]! : 0;
      const e = i + len;
      if (e <= L) {
        let block = 1;
        for (let t = i; t < e; t++) block *= q1[t]!;
        const right = j === k - 1 ? bwd[k * W2 + e]! : e < L ? q0[e]! * bwd[(j + 1) * W2 + e + 1]! : 0;
        v += block * right;
      }
      bwd[j * W2 + i] = v;
    }
    let mx = 0;
    for (let i = 0; i <= L; i++) mx = Math.max(mx, bwd[j * W2 + i]!);
    if (mx > 0 && mx < 1e-120) {
      for (let jj = j; jj <= k; jj++) for (let i = 0; i <= L; i++) bwd[jj * W2 + i]! *= 1e120;
    }
  }
  for (let i = 0; i < L; i++) {
    let m0 = 0;
    for (let j = 0; j <= k; j++) m0 += fwd[j * W1 + i]! * bwd[j * W2 + i + 1]!;
    let m1 = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = Math.max(0, i - len + 1); s <= i && s + len <= L; s++) {
        const e = s + len;
        const left = j === 0 ? fwd[s]! : s >= 1 ? fwd[j * W1 + s - 1]! * q0[s - 1]! : 0;
        if (left === 0) continue;
        let block = 1;
        for (let t = s; t < e; t++) if (t !== i) block *= q1[t]!;
        const right = j === k - 1 ? bwd[k * W2 + e]! : e < L ? q0[e]! * bwd[(j + 1) * W2 + e + 1]! : 0;
        m1 += left * block * right;
      }
    }
    out0[i] = m0;
    out1[i] = m1;
  }
  return true;
}

const BP_DAMP = 0.5;
const bpQ0 = new Float64Array(128);
const bpQ1 = new Float64Array(128);
const bpO0 = new Float64Array(128);
const bpO1 = new Float64Array(128);

function bpSweep(bp: BpState): boolean {
  const { W, H, rows, cols, rowMsg, colMsg, fixed } = bp;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const c = y * W + x;
      if (fixed[c]! >= 0) {
        bpQ0[x] = fixed[c] === 0 ? 1 : 0;
        bpQ1[x] = fixed[c] === 1 ? 1 : 0;
      } else {
        bpQ0[x] = colMsg[c * 2]!;
        bpQ1[x] = colMsg[c * 2 + 1]!;
      }
    }
    if (!bpFactorUpdate(W, rows[y]!, bpQ0, bpQ1, bpO0, bpO1)) return false;
    for (let x = 0; x < W; x++) {
      const c = y * W + x;
      const s = bpO0[x]! + bpO1[x]!;
      const n0 = s > 0 ? bpO0[x]! / s : 0.5;
      const n1 = s > 0 ? bpO1[x]! / s : 0.5;
      rowMsg[c * 2] = (1 - BP_DAMP) * n0 + BP_DAMP * rowMsg[c * 2]!;
      rowMsg[c * 2 + 1] = (1 - BP_DAMP) * n1 + BP_DAMP * rowMsg[c * 2 + 1]!;
      const t = rowMsg[c * 2]! + rowMsg[c * 2 + 1]!;
      rowMsg[c * 2] = rowMsg[c * 2]! / t;
      rowMsg[c * 2 + 1] = rowMsg[c * 2 + 1]! / t;
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      const c = y * W + x;
      if (fixed[c]! >= 0) {
        bpQ0[y] = fixed[c] === 0 ? 1 : 0;
        bpQ1[y] = fixed[c] === 1 ? 1 : 0;
      } else {
        bpQ0[y] = rowMsg[c * 2]!;
        bpQ1[y] = rowMsg[c * 2 + 1]!;
      }
    }
    if (!bpFactorUpdate(H, cols[x]!, bpQ0, bpQ1, bpO0, bpO1)) return false;
    for (let y = 0; y < H; y++) {
      const c = y * W + x;
      const s = bpO0[y]! + bpO1[y]!;
      const n0 = s > 0 ? bpO0[y]! / s : 0.5;
      const n1 = s > 0 ? bpO1[y]! / s : 0.5;
      colMsg[c * 2] = (1 - BP_DAMP) * n0 + BP_DAMP * colMsg[c * 2]!;
      colMsg[c * 2 + 1] = (1 - BP_DAMP) * n1 + BP_DAMP * colMsg[c * 2 + 1]!;
      const t = colMsg[c * 2]! + colMsg[c * 2 + 1]!;
      colMsg[c * 2] = colMsg[c * 2]! / t;
      colMsg[c * 2 + 1] = colMsg[c * 2 + 1]! / t;
    }
  }
  bp.sweeps++;
  return true;
}

function bpMarginals(bp: BpState, out: Float64Array): void {
  const { rowMsg, colMsg, fixed } = bp;
  const N = fixed.length;
  for (let c = 0; c < N; c++) {
    if (fixed[c]! >= 0) {
      out[c] = fixed[c]!;
      continue;
    }
    const a = rowMsg[c * 2 + 1]! * colMsg[c * 2 + 1]!;
    const b = rowMsg[c * 2]! * colMsg[c * 2]!;
    out[c] = a + b > 0 ? a / (a + b) : 0.5;
  }
}

function bpRun(bp: BpState, maxSweeps: number, tol: number): boolean {
  const N = bp.fixed.length;
  const prev = new Float64Array(N);
  bpMarginals(bp, prev);
  for (let s = 0; s < maxSweeps; s++) {
    if (!bpSweep(bp)) return false;
    const m = new Float64Array(N);
    bpMarginals(bp, m);
    let delta = 0;
    for (let c = 0; c < N; c++) delta = Math.max(delta, Math.abs(m[c]! - prev[c]!));
    prev.set(m);
    if (delta < tol) return true;
  }
  return true;
}

// Decimation: fix the most confident cells in batches, propagate after each
// batch. On contradiction the batch is undone (grid snapshot restored) and
// its cells are blocked from future BP fixing. Returns the (possibly
// partially fixed) grid and the last marginals. Never guesses: only cells
// with |marginal - 0.5| >= 0.49 are fixed here.
function bpDecimate(
  puzzle: Puzzle,
  grid: Int8Array,
  sweepBudget: { used: number; max: number },
  maxRounds: number,
  blockedIn?: Uint8Array,
): { grid: Int8Array; marginals: Float64Array; status: string; rounds: number; fixConf: Float32Array; checkpoints: Int8Array[] } {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const bp = bpInit(puzzle, grid);
  const marginals = new Float64Array(N);
  bpRun(bp, 120, 1e-4);
  sweepBudget.used += bp.sweeps;
  bpMarginals(bp, marginals);
  const blocked = blockedIn ? blockedIn.slice() : new Uint8Array(N);
  // v5: snapshot the grid after each successful round. If the final grid is
  // poisoned by a wrong confident fix, an earlier checkpoint is still SAT and
  // its tail can solve it (practice i008: checkpoint 36 of 40 solves via
  // repair, while 37-39 do not — the wrong fix entered in round 37).
  const checkpoints: Int8Array[] = [];
  // Confidence (|marginal - 0.5|) at the moment BP fixed each cell; -1 when
  // the cell was never BP-fixed (it was already known, or propagation set it).
  const fixConf = new Float32Array(N).fill(-1);
  let rounds = 0;
  const sweepStart = sweepBudget.used;
  for (; rounds < maxRounds; rounds++) {
    if (sweepBudget.used >= sweepBudget.max) break;
    void sweepStart;
    // collect confident, unblocked, unfixed cells, most confident first
    const cand: Array<[number, number]> = [];
    for (let c = 0; c < N; c++) {
      if (bp.fixed[c]! >= 0 || blocked[c] === 1) continue;
      const conf = Math.abs(marginals[c]! - 0.5);
      if (conf >= 0.49) cand.push([conf, c]);
    }
    if (cand.length === 0) break;
    cand.sort((a, b) => b[0]! - a[0]! || a[1]! - b[1]!);
    const veryConf = cand[0]![0]! >= 0.499;
    const batchSize = veryConf ? 100 : 25;
    const batch = cand.slice(0, batchSize).map((e) => e[1]!);
    const snapshot = grid.slice();
    for (const c of batch) {
      const v = marginals[c]! >= 0.5 ? 1 : 0;
      bp.fixed[c] = v;
      grid[c] = v === 1 ? FILLED : EMPTY;
      fixConf[c] = Math.abs(marginals[c]! - 0.5);
    }
    const pr = propagate(puzzle, grid, 20000);
    if (pr.status === 'solved') return { grid, marginals, status: 'solved', rounds: rounds + 1, fixConf, checkpoints };
    if (pr.status === 'contradiction') {
      // undo the whole batch and block its cells from BP fixing
      grid.set(snapshot);
      for (const c of batch) {
        bp.fixed[c] = -1;
        blocked[c] = 1;
        fixConf[c] = -1;
      }
      // messages carry the undone fix; restart them clean and re-run BP
      bp.rowMsg.fill(0.5);
      bp.colMsg.fill(0.5);
      // re-apply the surviving fixed cells (grid now holds them)
      for (let i = 0; i < N; i++) {
        if (grid[i] === FILLED) bp.fixed[i] = 1;
        else if (grid[i] === EMPTY) bp.fixed[i] = 0;
        else bp.fixed[i] = -1;
      }
      const before = bp.sweeps;
      bpRun(bp, 120, 1e-4);
      sweepBudget.used += bp.sweeps - before;
      bpMarginals(bp, marginals);
      continue;
    }
    checkpoints.push(grid.slice());
    const before = bp.sweeps;
    bpRun(bp, 10, 2e-3);
    sweepBudget.used += bp.sweeps - before;
    bpMarginals(bp, marginals);
  }
  return { grid, marginals, status: 'stuck', rounds, fixConf, checkpoints };
}

// DFS tail: branch on the unfixed cell with the highest BP confidence,
// trying its likelier value first. Backtracks, so wrong marginals only cost
// time. Node budget in line solves (work count).
function dfsBp(
  puzzle: Puzzle,
  grid: Int8Array,
  marginals: Float64Array,
  budget: number,
): { solution: Int8Array | null; work: number; complete: boolean } {
  let work = 0;
  let out = false;
  let solution: Int8Array | null = null;
  const { width: W, height: H } = puzzle;
  const N = grid.length;
  const visit = (g: Int8Array, dr?: Uint8Array, dc?: Uint8Array): void => {
    if (out || solution) return;
    const r = propagate(puzzle, g, Math.max(0, budget - work), dr, dc);
    work += r.work;
    if (work > budget) {
      out = true;
      return;
    }
    if (r.status === 'contradiction') return;
    if (r.status === 'solved') {
      solution = g;
      return;
    }
    let best = -1;
    let bestConf = -1;
    for (let c = 0; c < N; c++) {
      if (g[c] !== UNKNOWN) continue;
      const conf = Math.abs(marginals[c]! - 0.5);
      if (conf > bestConf) {
        bestConf = conf;
        best = c;
      }
    }
    if (best < 0) return;
    const first = marginals[best]! >= 0.5 ? FILLED : EMPTY;
    const y = (best / W) | 0;
    const x = best % W;
    for (const v of [first, first === FILLED ? EMPTY : FILLED]) {
      const gg = g.slice();
      gg[best] = v;
      const dr2 = new Uint8Array(H);
      dr2[y] = 1;
      const dc2 = new Uint8Array(W);
      dc2[x] = 1;
      visit(gg, dr2, dc2);
      if (out || solution) return;
    }
  };
  visit(grid);
  return { solution, work, complete: !out };
}


// ---------------------------------------------------------------------------
// Repair finisher (v4): min-conflicts over the free cells of a decimated
// grid. The grid is completed by BP argmax, then single-cell flips (free
// cells only) reduce the exact DP min-flips cost of the violated lines.
// Deterministic: fixed move cap, fixed tie-breaks, tabu list by work count.
// ---------------------------------------------------------------------------

function lineCost(cells: Int8Array, clue: number[]): number {
  const L = cells.length;
  const k = clue.length;
  const INF = 1e9;
  let prev = LC_PREV;
  let cur = LC_CUR;
  for (let i = 0; i <= L; i++) prev[i] = i === 0 ? 0 : prev[i - 1]! + (cells[i - 1] === 1 ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    cur[0] = INF;
    for (let i = 1; i <= L; i++) {
      let best = cur[i - 1]! + (cells[i - 1] === 1 ? 1 : 0);
      const st = i - len;
      if (st >= 0) {
        let block = 0;
        for (let t = st; t < i; t++) if (cells[t] === 0) block++;
        let left: number;
        if (j === 1) {
          left = 0;
          for (let t = 0; t < st; t++) if (cells[t] === 1) left++;
        } else {
          left = st >= 1 ? prev[st - 1]! + (cells[st - 1] === 1 ? 1 : 0) : INF;
        }
        if (left < INF) best = Math.min(best, left + block);
      }
      cur[i] = best;
    }
    const tmp = prev;
    prev = cur;
    cur = tmp;
  }
  return prev[L]! >= INF ? INF : prev[L]!;
}

const REPAIR_MAX_MOVES = 8000;

function repair(
  puzzle: Puzzle,
  partial: Int8Array,
  marginals: Float64Array,
): { grid: Int8Array | null; startCost: number; bestCost: number; moves: number; bestGrid: Int8Array } {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const grid = new Int8Array(N);
  const free = new Uint8Array(N);
  for (let c = 0; c < N; c++) {
    if (partial[c] === FILLED) grid[c] = 1;
    else if (partial[c] === EMPTY) grid[c] = 0;
    else {
      free[c] = 1;
      grid[c] = marginals[c]! >= 0.5 ? 1 : 0;
    }
  }
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);
  let total = 0;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const lineCostRow = (y: number): number => {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x]!;
    return lineCost(rowBuf, rows[y]!);
  };
  const lineCostCol = (x: number): number => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    return lineCost(colBuf, cols[x]!);
  };
  for (let y = 0; y < H; y++) {
    rowCost[y] = lineCostRow(y);
    total += rowCost[y]!;
  }
  for (let x = 0; x < W; x++) {
    colCost[x] = lineCostCol(x);
    total += colCost[x]!;
  }
  const startCost = total;
  // A grid this far from a solution is not a repair job (BP failed to
  // converge); local flips cannot cross that gap. Bail out immediately.
  if (startCost > 100) return { grid: null, startCost, bestCost: total, moves: 0, bestGrid: grid.slice() };
  let bestCost = total;
  let bestGrid = grid.slice();
  if (total === 0) {
    return verify(puzzle, grid)
      ? { grid, startCost, bestCost, moves: 0, bestGrid: grid.slice() }
      : { grid: null, startCost, bestCost, moves: 0, bestGrid: grid.slice() };
  }
  const tabu = new Int32Array(N).fill(-1000000);
  let moves = 0;
  let sinceBest = 0;
  for (; moves < REPAIR_MAX_MOVES; moves++) {
    if (total === 0) break;
    // violated lines, worst first (rows before cols on ties)
    const violated: Array<[number, boolean, number]> = [];
    for (let y = 0; y < H; y++) if (rowCost[y]! > 0) violated.push([rowCost[y]!, true, y]);
    for (let x = 0; x < W; x++) if (colCost[x]! > 0) violated.push([colCost[x]!, false, x]);
    if (violated.length === 0) break;
    violated.sort((a, b) => b[0]! - a[0]! || (a[1]! === b[1]! ? a[2]! - b[2]! : a[1]! ? -1 : 1));
    // best free-cell flip across violated lines, worst line first
    let bestCell = -1;
    let bestDelta = Infinity;
    const tryCell = (c: number): void => {
      if (tabu[c]! > moves - 8) return;
      const y = (c / W) | 0;
      const x = c % W;
      grid[c] = grid[c] === 1 ? 0 : 1;
      const d = (lineCostRow(y) - rowCost[y]!) + (lineCostCol(x) - colCost[x]!);
      grid[c] = grid[c] === 1 ? 0 : 1;
      if (d < bestDelta) {
        bestDelta = d;
        bestCell = c;
      }
    };
    // first pass: free cells only (the uncertain ones); second pass: any
    // cell in a violated line (can correct a wrongly decimated cell)
    for (let pass = 0; pass < 2 && bestCell < 0; pass++) {
      for (const [, isRow, lineIdx] of violated) {
        if (isRow) {
          for (let x = 0; x < W; x++) {
            const c = lineIdx * W + x;
            if (pass === 1 || free[c] === 1) tryCell(c);
          }
        } else {
          for (let y = 0; y < H; y++) {
            const c = y * W + lineIdx;
            if (pass === 1 || free[c] === 1) tryCell(c);
          }
        }
        if (bestCell >= 0) break;
      }
    }
    if (bestCell < 0) break; // no flippable cell in any violated line
    const y = (bestCell / W) | 0;
    const x = bestCell % W;
    grid[bestCell] = grid[bestCell] === 1 ? 0 : 1;
    rowCost[y] = lineCostRow(y);
    colCost[x] = lineCostCol(x);
    total += bestDelta;
    tabu[bestCell] = moves;
    if (total < bestCost) {
      bestCost = total;
      bestGrid = grid.slice();
      sinceBest = 0;
      if (total === 0) break;
    } else if (++sinceBest > 300) {
      break;
    }
  }
  if (bestCost === 0 && verify(puzzle, bestGrid)) {
    return { grid: bestGrid, startCost, bestCost, moves, bestGrid };
  }
  // Pair-flip finisher: stuck at a small cost, try every 1- and 2-cell flip
  // among the cells of the worst violated lines (a coordinated move the
  // single-flip walk cannot see).
  if (bestCost > 0 && bestCost <= 8) {
    grid.set(bestGrid);
    total = bestCost;
    for (let y = 0; y < H; y++) rowCost[y] = lineCostRow(y);
    for (let x = 0; x < W; x++) colCost[x] = lineCostCol(x);
    const totalWith = (cells: number[]): number => {
      const savedR = new Map<number, number>();
      const savedC = new Map<number, number>();
      for (const c of cells) {
        const y = (c / W) | 0;
        const x = c % W;
        if (!savedR.has(y)) savedR.set(y, rowCost[y]!);
        if (!savedC.has(x)) savedC.set(x, colCost[x]!);
        grid[c] = grid[c] === 1 ? 0 : 1;
      }
      let t = total;
      for (const [y, oldV] of savedR) t += lineCostRow(y) - oldV;
      for (const [x, oldV] of savedC) t += lineCostCol(x) - oldV;
      for (const c of cells) grid[c] = grid[c] === 1 ? 0 : 1;
      return t;
    };
    const violated: Array<[number, boolean, number]> = [];
    for (let y = 0; y < H; y++) if (rowCost[y]! > 0) violated.push([rowCost[y]!, true, y]);
    for (let x = 0; x < W; x++) if (colCost[x]! > 0) violated.push([colCost[x]!, false, x]);
    violated.sort((a, b) => b[0]! - a[0]! || (a[1]! === b[1]! ? a[2]! - b[2]! : a[1]! ? -1 : 1));
    const candSet = new Set<number>();
    for (const [, isRow, lineIdx] of violated.slice(0, 4)) {
      if (isRow) for (let x = 0; x < W; x++) candSet.add(lineIdx * W + x);
      else for (let y = 0; y < H; y++) candSet.add(y * W + lineIdx);
    }
    const cand = [...candSet].slice(0, 250);
    const applyAndVerify = (cells: number[]): Int8Array | null => {
      for (const c of cells) grid[c] = grid[c] === 1 ? 0 : 1;
      const ok = verify(puzzle, grid);
      if (!ok) for (const c of cells) grid[c] = grid[c] === 1 ? 0 : 1;
      return ok ? grid.slice() : null;
    };
    for (const c of cand) {
      if (totalWith([c]) === 0) {
        const g = applyAndVerify([c]);
        if (g) return { grid: g, startCost, bestCost: 0, moves, bestGrid: g };
      }
    }
    for (let i = 0; i < cand.length; i++) {
      for (let j = i + 1; j < cand.length; j++) {
        if (totalWith([cand[i]!, cand[j]!]) === 0) {
          const g = applyAndVerify([cand[i]!, cand[j]!]);
          if (g) return { grid: g, startCost, bestCost: 0, moves, bestGrid: g };
        }
      }
    }
  }
  return { grid: null, startCost, bestCost, moves, bestGrid };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: exact phases first, row DFS when they stall.
// ---------------------------------------------------------------------------
const PROBE_BUDGET = 150000;
const DFS_BUDGET = 500000;
const ROW_DFS_NODES = 30000;
// BP work budgets (counts, never wall time): global across the set's 10
// puzzles, plus a per-puzzle cap so one bad puzzle cannot starve the rest.
const BP_SWEEP_BUDGET = { used: 0, max: 2000 };
const BP_SWEEPS_PER_PUZZLE = 550;
const DFS_BP_BUDGET = 40000;

function solvePuzzle(puzzle: Puzzle, seedText: string): { grid: Int8Array; solved: boolean; note: string } {
  const { width: W, height: H } = puzzle;
  const grid = new Int8Array(W * H);
  const pr = propagate(puzzle, grid, 20000);
  if (pr.status === 'solved') return { grid, solved: true, note: `line ${pr.work}` };
  if (pr.status === 'contradiction') return { grid, solved: false, note: 'contradiction' };

  const pb = probe(puzzle, grid, PROBE_BUDGET);
  if (pb.status === 'solved') return { grid, solved: true, note: `probe ${pb.work}` };
  if (pb.status === 'contradiction') return { grid, solved: false, note: 'contradiction' };

  const unknown = countUnknown(grid);
  if (unknown <= 300) {
    const d = dfs(puzzle, grid, DFS_BUDGET);
    if (d.solution) return { grid: d.solution, solved: true, note: `dfs ${d.work}` };
  }

  // Belief propagation + decimation for the dense puzzles the exact phases
  // cannot finish. Bounded by a per-puzzle sweep cap and the global budget.
  if (BP_SWEEP_BUDGET.used < BP_SWEEP_BUDGET.max) {
    const finishBp = (
      dec: ReturnType<typeof bpDecimate>,
    ): { solved: boolean; grid?: Int8Array; note?: string; repairBestCost: number } => {
      if (dec.status === 'solved') return { solved: true, grid: dec.grid, note: `bpdec ${dec.rounds} rounds`, repairBestCost: 0 };
      let unk2 = countUnknown(dec.grid);
      // The decimated grid is far more constrained than the raw one, so exact
      // probing (useless before BP) can now settle cells BP left ambiguous.
      let repairBestCost = Infinity;
      if (unk2 > 0 && unk2 <= 500) {
        const pb2 = probe(puzzle, dec.grid, 50000);
        if (pb2.status === 'solved') return { solved: true, grid: dec.grid, note: `bpprobe ${pb2.work}`, repairBestCost: 0 };
        unk2 = countUnknown(dec.grid);
      }
      if (unk2 > 0) {
        const rp = repair(puzzle, dec.grid, dec.marginals);
        repairBestCost = rp.bestCost;
        if (rp.grid) return { solved: true, grid: rp.grid, note: `repair ${rp.moves} moves`, repairBestCost };
      }
      if (unk2 > 0 && unk2 <= 300) {
        const d2 = dfs(puzzle, dec.grid, 60000);
        if (d2.solution) return { solved: true, grid: d2.solution, note: `bpdfs-exact ${d2.work}`, repairBestCost };
      }
      if (unk2 > 0 && unk2 <= 500) {
          const db = dfsBp(puzzle, dec.grid, dec.marginals, DFS_BP_BUDGET);
        if (db.solution) return { solved: true, grid: db.solution, note: `bpdfs ${db.work}`, repairBestCost };
      }
      return { solved: false, repairBestCost };
    };
    const runDecimate = (blocked?: Uint8Array): ReturnType<typeof bpDecimate> => {
      const before = BP_SWEEP_BUDGET.used;
      const saveMax = BP_SWEEP_BUDGET.max;
      BP_SWEEP_BUDGET.max = Math.min(saveMax, before + BP_SWEEPS_PER_PUZZLE);
      const dec = bpDecimate(puzzle, grid, BP_SWEEP_BUDGET, 40, blocked);
      BP_SWEEP_BUDGET.max = saveMax;
      return dec;
    };
    let dec = runDecimate();
    let fin = finishBp(dec);
    if (fin.solved) return { grid: fin.grid!, solved: true, note: fin.note! };
    // v5: checkpoint scan. The decimated grid may be poisoned by a wrong
    // confident BP fix; an earlier checkpoint (fewer fixes) is still SAT.
    // Scan last->first; per checkpoint run probe + repair, and an exact DFS
    // (30k) only when repair gets close (bestCost <= 8) — that is the
    // frozen-BP signature (practice i008: repair solves ckpt 36; freshB
    // i009: DFS solves ckpt 35). Non-converging puzzles have a huge repair
    // cost, so the DFS is skipped there and the scan stays cheap. Bounded:
    // at most 8 checkpoints, every budget a work count (deterministic).
    const cps = dec.checkpoints;
    const scanMax = Math.min(8, cps.length);
    for (let si = 0; si < scanMax; si++) {
      const ci = cps.length - 1 - si;
      const g = cps[ci]!.slice();
      let unk = countUnknown(g);
      if (unk > 0 && unk <= 500) {
        const pb = probe(puzzle, g, 50000);
        if (pb.status === 'solved') return { grid: g, solved: true, note: `ckpt-scan${ci} probe` };
        unk = countUnknown(g);
      }
      if (unk > 0) {
        const rp = repair(puzzle, g, dec.marginals);
        if (rp.grid) return { grid: rp.grid, solved: true, note: `ckpt-scan${ci} repair` };
        if (rp.bestCost <= 8 && unk <= 300) {
          const d2 = dfs(puzzle, g, 30000);
          if (d2.solution) return { grid: d2.solution, solved: true, note: `ckpt-scan${ci} dfs ${d2.work}` };
        }
      }
    }
    // NOTE: a "retry" that blocks the 40 lowest-confidence BP-fixed cells and
    // re-runs decimation was tried and REMOVED: it never solved a puzzle in
    // 2 attempts (practice i008, freshB i009) and cost ~10-15 s per failure.
    // The wrong fix is evidently not among the lowest-confidence fixes.
  }

  // Dense puzzle: row DFS over the column automata. The unsolved exact grid is
  // a valid-format fallback, but the row DFS builds its own grid from scratch,
  // so return its solution when it finds one. v6: verify it first — the
  // automaton used to be unsound, so never trust a rowDfs grid unchecked.
  const rng = new Rng(seedText);
  const r1 = rowDfs(puzzle, rng, ROW_DFS_NODES);
  if (r1.solution && verify(puzzle, r1.solution)) return { grid: r1.solution, solved: true, note: `rowdfs ${r1.nodes} nodes` };
  const rng2 = new Rng(seedText + '|2');
  const r2 = rowDfs(puzzle, rng2, ROW_DFS_NODES);
  if (r2.solution && verify(puzzle, r2.solution)) return { grid: r2.solution, solved: true, note: `rowdfs2 ${r2.nodes} nodes` };
  return { grid, solved: false, note: `rowdfs ${r1.nodes + r2.nodes} nodes, unsolved` };
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set.
// ---------------------------------------------------------------------------
function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = puzzle;
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
for (const id of ids) {
  let text: string;
  try {
    text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const puzzle = parsePuzzle(text);
  const r = solvePuzzle(puzzle, id + '|' + text);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, r.grid));
}
