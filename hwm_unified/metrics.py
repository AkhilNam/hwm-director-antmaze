"""Section 9.5 metrics that need more than closed-loop success.

- geodesic shortest reachable path length (for path efficiency)
- subgoal validity: is a proposed subgoal inside the offline data support G_D(h)?
- dataset coverage per maze cell (for OOD sensitivity)
- parameter counts per component (for compute cost)
"""
import heapq

import numpy as np
import torch


class Geodesic:
    """Shortest open-space path lengths on a fine grid, walls inflated by `margin` m.

    Uses only maze.maze_map, maze.maze_size_scaling and maze.cell_rowcol_to_xy, so it works for both the
    gymnasium-robotics and the original D4RL coordinate conventions.
    """

    def __init__(self, maze, res=0.25, margin=0.4):
        self.res = res
        grid = np.asarray([[c == 1 for c in row] for row in maze.maze_map])
        s = maze.maze_size_scaling
        centers = {(r, c): np.asarray(maze.cell_rowcol_to_xy(np.array([r, c])), float)
                   for r in range(grid.shape[0]) for c in range(grid.shape[1])}
        allc = np.stack(list(centers.values()))
        self.xmin, self.ymin = allc.min(0) - s / 2
        xmax, ymax = allc.max(0) + s / 2
        nx, ny = int(round((xmax - self.xmin) / res)), int(round((ymax - self.ymin) / res))
        X, Y = np.meshgrid(self.xmin + (np.arange(nx) + 0.5) * res, self.ymin + (np.arange(ny) + 0.5) * res)
        free = np.ones_like(X, bool)
        for (r, c), (cx, cy) in centers.items():
            if grid[r, c]:
                free &= ~((np.abs(X - cx) < s / 2 + margin) & (np.abs(Y - cy) < s / 2 + margin))
        self.free = free   # indexed [iy, ix], y increasing with iy
        self._cache = {}

    def _cell(self, xy):
        j = int(np.clip((xy[0] - self.xmin) / self.res, 0, self.free.shape[1] - 1))
        i = int(np.clip((xy[1] - self.ymin) / self.res, 0, self.free.shape[0] - 1))
        if not self.free[i, j]:  # snap to the nearest free cell
            fi, fj = np.nonzero(self.free)
            k = np.argmin((fi - i) ** 2 + (fj - j) ** 2)
            i, j = int(fi[k]), int(fj[k])
        return i, j

    def field(self, goal_xy):
        key = tuple(np.round(goal_xy, 2))
        if key not in self._cache:
            dist = np.full(self.free.shape, np.inf)
            start = self._cell(goal_xy)
            dist[start] = 0.0
            heap = [(0.0, start)]
            steps = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
                     (-1, -1, 2 ** .5), (-1, 1, 2 ** .5), (1, -1, 2 ** .5), (1, 1, 2 ** .5)]
            while heap:
                d, (i, j) = heapq.heappop(heap)
                if d > dist[i, j]:
                    continue
                for di, dj, w in steps:
                    a, b = i + di, j + dj
                    if 0 <= a < dist.shape[0] and 0 <= b < dist.shape[1] and self.free[a, b]:
                        nd = d + w * self.res
                        if nd < dist[a, b]:
                            dist[a, b] = nd
                            heapq.heappush(heap, (nd, (a, b)))
            self._cache[key] = dist
        return self._cache[key]

    def distance(self, xy, goal_xy):
        return float(self.field(goal_xy)[self._cell(xy)])


class SubgoalSupport:
    """G_D(h): K-step futures in the data from states within `radius` of the current position.

    A subgoal is valid if it lies within `tol` m of some such future (Section 9.2, Eq. 53).
    """

    def __init__(self, data, K, radius=1.0, tol=0.5, max_pairs=300_000, seed=0):
        idx = data.high_idx
        if len(idx) > max_pairs:
            g = torch.Generator(device=idx.device).manual_seed(seed)
            idx = idx[torch.randperm(len(idx), generator=g, device=idx.device)[:max_pairs]]
        self.now = data.raw[idx, :2].float()
        self.future = data.raw[idx + K, :2].float()
        self.radius, self.tol = radius, tol

    @torch.no_grad()
    def check(self, xy, subgoal_xy):
        """xy, subgoal_xy: (n, 2) arrays. Returns per-decision validity and distance to support."""
        xy = torch.as_tensor(np.asarray(xy, np.float32), device=self.now.device)
        sg = torch.as_tensor(np.asarray(subgoal_xy, np.float32), device=self.now.device)
        out_ok, out_d = [], []
        for a, b in zip(xy.split(256), sg.split(256)):
            near = torch.cdist(a, self.now) < self.radius             # (n, P)
            d = torch.cdist(b, self.future)                            # (n, P)
            d = torch.where(near, d, torch.full_like(d, float('inf'))).min(1).values
            out_ok.append(d < self.tol)
            out_d.append(d)
        ok, d = torch.cat(out_ok).cpu().numpy(), torch.cat(out_d).cpu().numpy()
        return ok, d


def cell_coverage(data, maze):
    """Dataset states per maze cell (row, col) -> count."""
    xy = data.raw[:, :2].cpu().numpy()
    cells = np.stack([maze.cell_xy_to_rowcol(p) for p in xy[::10]])
    cov = {}
    for r, c in map(tuple, cells):
        cov[(int(r), int(c))] = cov.get((int(r), int(c)), 0) + 10
    return cov


def parameter_counts(agent):
    n = lambda m: sum(p.numel() for p in m.parameters())
    low = agent.low
    out = {
        'shared_total': n(low) - n(low.target_value) - n(low.xy_probe)
                        - (n(low.target_phi) if low.target_phi is not None else 0),
        'shared': {'phi': n(low.phi), 'value': n(low.value), 'worker': n(low.worker), 'f_L': n(low.low_dynamics)},
    }
    for name, hl in agent.highs():
        out[f'{name}_high'] = n(hl)
        out[f'{name}_high_parts'] = {k: n(m) for k, m in hl.named_children()}
    return out
