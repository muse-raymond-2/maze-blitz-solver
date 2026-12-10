#!/usr/bin/env python3
"""64-Maze Blitz solver: shortest 4-directional path in each maze.

Batch format: line 1 is T (1..64); each maze starts with "R C", then R
rows of '.', '#', 'S', 'E'. One output line per maze: the minimum number
of 4-directional steps from 'S' to 'E', or -1 when unreachable.

I/O contract (grader): a fresh run of `python3 -P -s /bot/main.py` is
handed one case file /input/<id>.in and must write /output/<id>.out.
When no /input case files exist (local sample check), stdin is read and
stdout is written instead, so `python3 main.py < sample.txt` works too.

Algorithm: whole-grid bitset BFS. The grid is one Python int (one bit
per cell, one guard bit per row so horizontal shifts cannot wrap), so a
whole BFS layer expands with a few big-int shifts/ands. An open 120x120
maze costs ~240 layers of cheap integer ops instead of ~14k per-cell
visits. Corridor mazes are the one shape where that wastes work (a
hair-thin frontier still pays a full-width integer step per layer), so
if the frontier is still tiny after 128 layers the maze restarts under
a plain per-cell BFS on a wall-padded grid, which walks corridors in
~1 step per cell. Pure stdlib, deterministic, nothing on stderr.
"""

import os
import sys
from collections import deque

# '.' 'S' 'E' -> open (bit 1), '#' -> wall (bit 0). int(b'101', 2) makes
# the leftmost char the most significant bit, so column j is bit C-1-j.
_TRANS = bytes.maketrans(b".SE#", b"1110")
# Same mapping for the padded-grid BFS: open -> 0, wall -> 1.
_TRANS01 = bytes.maketrans(b".SE#", b"\x00\x00\x00\x01")

# Layers of bitset BFS before giving up on a hair-thin frontier.
_CORRIDOR_LAYERS = 128
_CORRIDOR_WIDTH = 4


def solve_deque(rows, sr, sc, er, ec, n_rows, width):
    """Plain per-cell BFS on a wall-padded grid; fast on corridors."""
    stride = width + 2
    blocked = bytearray(b"\x01" * ((n_rows + 2) * stride))
    for r, row in enumerate(rows):
        base = (r + 1) * stride + 1
        blocked[base:base + width] = row.translate(_TRANS01)
    start = (sr + 1) * stride + (sc + 1)
    target = (er + 1) * stride + (ec + 1)
    dist = [-1] * ((n_rows + 2) * stride)
    dist[start] = 0
    q = deque([start])
    while q:
        idx = q.popleft()
        d = dist[idx] + 1
        nxt = idx - 1
        if not blocked[nxt] and dist[nxt] < 0:
            if nxt == target:
                return d
            dist[nxt] = d
            q.append(nxt)
        nxt = idx + 1
        if not blocked[nxt] and dist[nxt] < 0:
            if nxt == target:
                return d
            dist[nxt] = d
            q.append(nxt)
        nxt = idx - stride
        if not blocked[nxt] and dist[nxt] < 0:
            if nxt == target:
                return d
            dist[nxt] = d
            q.append(nxt)
        nxt = idx + stride
        if not blocked[nxt] and dist[nxt] < 0:
            if nxt == target:
                return d
            dist[nxt] = d
            q.append(nxt)
    return -1


def solve_one(rows, sr, sc, er, ec, n_rows, width):
    """Bitset BFS distance from (sr, sc) to (er, ec); -1 if unreachable."""
    stride = width + 1  # one guard bit per row, stops horizontal wrap
    open_mask = 0
    for r, row in enumerate(rows):
        open_mask |= int(row.translate(_TRANS), 2) << ((n_rows - 1 - r) * stride)
    # Cell (r, c) is bit (width-1-c) + (n_rows-1-r)*stride: right is >> 1,
    # left << 1, down >> stride, up << stride; guard bits stay 0 in open.
    start = 1 << ((width - 1 - sc) + (n_rows - 1 - sr) * stride)
    target = 1 << ((width - 1 - ec) + (n_rows - 1 - er) * stride)
    visited = start
    frontier = start
    dist = 0
    while frontier:
        dist += 1
        nxt = ((frontier >> 1) | (frontier << 1)
               | (frontier >> stride) | (frontier << stride))
        nxt &= open_mask
        nxt &= ~visited
        # First layer that touches E is the shortest path (plain BFS).
        # Bitset layers are numbered from S, so this is the true distance.
        if nxt & target:
            return dist
        visited |= nxt
        frontier = nxt
        if dist == _CORRIDOR_LAYERS and frontier.bit_count() <= _CORRIDOR_WIDTH:
            return solve_deque(rows, sr, sc, er, ec, n_rows, width)
    return -1


def solve_all(data):
    """Parse the whole batch and return the list of answer lines."""
    lines = data.split(b"\n")
    n = len(lines)
    i = 0

    def next_line():
        nonlocal i
        while i < n and lines[i].strip() == b"":
            i += 1
        if i >= n:
            return None
        line = lines[i]
        i += 1
        return line

    first = next_line()
    if first is None:
        return []
    t = int(first)
    out = []
    append = out.append
    for _ in range(t):
        header = next_line()
        if header is None:
            break
        parts = header.split()
        rows_n = int(parts[0])
        width = int(parts[1])
        rows = []
        sr = sc = er = ec = -1
        for k in range(rows_n):
            row = lines[i] if i < n else b""
            i += 1
            if row.endswith(b"\r"):
                row = row[:-1]
            rows.append(row)
            s = row.find(b"S")
            if s >= 0:
                sr, sc = k, s
            e = row.find(b"E")
            if e >= 0:
                er, ec = k, e
        if sr < 0 or er < 0:
            append("-1")
        elif sr == er and sc == ec:
            append("0")
        else:
            append(str(solve_one(rows, sr, sc, er, ec, rows_n, width)))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    cases = [nm for nm in names if nm.endswith(".in")]
    if cases:
        for nm in cases:
            with open(os.path.join(in_dir, nm), "rb") as fh:
                data = fh.read()
            answers = solve_all(data)
            out_path = os.path.join(out_dir, nm[:-3] + ".out")
            with open(out_path, "w") as fh:
                fh.write("\n".join(answers))
                if answers:
                    fh.write("\n")
            # Grader reads /output as another user: files must be 0644.
            os.chmod(out_path, 0o644)
    else:
        answers = solve_all(sys.stdin.buffer.read())
        sys.stdout.write("\n".join(answers))
        if answers:
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
