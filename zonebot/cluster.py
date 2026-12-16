"""가벼운 가중치 DBSCAN (scikit-learn 대체, numpy만 사용).

격자(셀 크기 = eps)로 이웃 후보를 좁혀 계산하므로 메모리가 표본 수에 비례한다.
핵심점: 반경 eps 안 이웃(자기 포함) 가중치 합 >= min_weight
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


def dbscan(xy: np.ndarray, eps: float, min_weight: float, weights: np.ndarray | None = None) -> np.ndarray:
    n = len(xy)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return labels
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    cells = np.floor(xy / eps).astype(np.int64)
    grid: dict[tuple, list[int]] = defaultdict(list)
    for i, (cx, cy) in enumerate(cells):
        grid[(cx, cy)].append(i)
    grid_arr = {k: np.array(v) for k, v in grid.items()}

    eps2 = eps * eps
    neigh: list[np.ndarray] = [None] * n  # type: ignore[list-item]
    for (cx, cy), idx in grid_arr.items():
        cand = np.concatenate([grid_arr[k] for k in
                               ((cx + dx, cy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                               if k in grid_arr])
        d2 = ((xy[idx, None, :] - xy[None, cand, :]) ** 2).sum(-1)
        for row, i in enumerate(idx):
            neigh[i] = cand[d2[row] <= eps2]
    core = np.array([w[nb].sum() >= min_weight for nb in neigh])

    cid = 0
    for i in range(n):
        if not core[i] or labels[i] != -1:
            continue
        labels[i] = cid
        q = deque([i])
        while q:
            j = q.popleft()
            if not core[j]:
                continue
            for k in neigh[j]:
                if labels[k] == -1:
                    labels[k] = cid
                    if core[k]:
                        q.append(k)
        cid += 1
    return labels
