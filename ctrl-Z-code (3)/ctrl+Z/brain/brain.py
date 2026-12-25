"""Member 3: exploration, localization, coordination.

1. Coverage: world ko cells mein baanto; har agent ko alag un-dekha cell do.
2. Localization: har reading ek ray hai (position + direction). Mukhtalif jagahon
   ki rays jahan milti hain, wahan object hai (least squares).
3. Coordination: rays, dekhe hue cells aur reports sab agents mein shared hain.
"""
import math
from itertools import product

import numpy as np

from contracts import Goal, Report

CELL = 10.0        # coverage cell size
SEEN = 9.0         # itne faasle tak cell "dekha hua"
MAX_RAYS = 400     # memory limit
MAX_AGE = 40       # purani rays hata do (moving objects)
MATCH = math.cos(math.radians(14))   # ray aur point ka max angle
MIN_SUPPORT = 8    # report se pehle kitni rays
SAME = 7.0         # is se qareeb estimate = wahi object
MAX_TRIES = 3      # ek ilaqe mein zyada se zyada itni rejected reports


def solve(rays):
    """Woh point jo sab rays ke sab se qareeb ho."""
    a, b = np.zeros((3, 3)), np.zeros(3)
    for p, d, w, _ in rays:
        m = w * (np.eye(3) - np.outer(d, d))
        a += m
        b += m @ p
    if np.linalg.eigvalsh(a)[0] < 0.03 * sum(r[2] for r in rays):
        return None            # rays taqreeban parallel hain
    return np.linalg.solve(a, b)


def points_at(ray, x):
    v = x - ray[0]
    n = np.linalg.norm(v)
    return n < 1.0 or float(v @ ray[1]) / n > MATCH


class Brain:
    def __init__(self):
        self.rays = []          # (position, direction, weight, time)
        self.reported = []
        self.seen = set()
        self.target = {}        # agent_id -> goal point
        self.rejected = []      # reject hui reports ki jagahein

    # ---------- Oracle ka jawab ----------
    def feedback(self, estimate, accepted):
        """Report reject ho to us jagah ko dobara dhoondne do (zyada se zyada 3 dafa)."""
        if accepted:
            return
        x = np.array(estimate, float)
        self.rejected.append(x)
        if sum(np.linalg.norm(x - y) < SAME for y in self.rejected) < MAX_TRIES:
            self.reported = [y for y in self.reported if np.linalg.norm(x - y) >= 1.0]

    # ---------- localization ----------
    def _add_readings(self, ob):
        pos = np.array(ob.own_position, float)
        for r in ob.sensor_readings:
            d = np.array(r.estimated_direction, float)
            n = np.linalg.norm(d)
            if n == 0 or r.confidence < 0.3:
                continue
            ray = (pos, d / n, r.confidence, ob.timestamp)
            if not any(points_at(ray, x) for x in self.reported):
                self.rays.append(ray)

    def _group(self, x):
        """Woh sab rays jo x ki taraf ishara karti hain (numpy se ek saath)."""
        v = x - self._pos
        n = np.linalg.norm(v, axis=1)
        dot = np.einsum("ij,ij->i", v, self._dir)
        return np.flatnonzero((n < 1.0) | (dot > MATCH * n))

    def _best_cluster(self):
        best, best_x = [], None
        if not self.rays:
            return best, best_x
        self._pos = np.array([r[0] for r in self.rays])
        self._dir = np.array([r[1] for r in self.rays])
        recent = self.rays[-60:]
        for i, r1 in enumerate(recent):
            for r2 in recent[i + 1::3]:
                if np.linalg.norm(r1[0] - r2[0]) < 3:
                    continue
                x = solve([r1, r2])
                if x is None or not (points_at(r1, x) and points_at(r2, x)):
                    continue
                index = self._group(x)
                if len(index) > len(best):
                    best, best_x = index, x
        return [self.rays[i] for i in best], best_x

    def _localize(self, dims):
        group, x = self._best_cluster()
        if len(group) < MIN_SUPPORT:
            return None
        for _ in range(3):                      # estimate refine karo
            new = solve(group)
            if new is None:
                return None
            x = new
            group = [self.rays[i] for i in self._group(x)]
            if len(group) < MIN_SUPPORT:
                return None
        spread = max(np.linalg.norm(group[0][0] - r[0]) for r in group)
        inside = all(-1 <= v <= m + 1 for v, m in zip(x, dims))
        if spread < 6 or not inside:
            return None
        self.rays = [r for r in self.rays if not points_at(r, x)]
        if any(np.linalg.norm(x - y) < SAME for y in self.reported):
            return None
        if any(np.linalg.norm(x - y) < 1.0 for y in self.rejected):
            return None              # yeh andaza pehle hi reject ho chuka
        self.reported.append(x)
        return tuple(round(float(np.clip(v, 0, m)), 2) for v, m in zip(x, dims))

    # ---------- exploration ----------
    def _cells(self, dims):
        axes = [[min(m, CELL * (i + 0.5)) for i in range(math.ceil(m / CELL))]
                for m in (dims[0], dims[2])]
        height = min(dims[1] * 0.25, 5.0)
        return [(x, height, z) for x, z in product(*axes)]

    def _explore(self, agent_id, ob, taken):
        cells = self._cells(ob.world_dimensions)
        old = self.target.get(agent_id)
        if old and old[0] not in self.seen and old[1] < 15:
            self.target[agent_id] = (old[0], old[1] + 1)   # 15 step tak koshish
            return old[0]
        if old and old[0] not in self.seen:
            self.seen.add(old[0])                          # pohanch nahi sake
        free = [c for c in cells if c not in self.seen and
                all(math.dist(c, t) >= CELL * 1.5 for t in taken)]
        free = free or [c for c in cells if c not in self.seen]
        if not free:
            self.seen.clear()                              # dobara dhoondo
            free = cells
        goal = min(free, key=lambda c: math.dist(c, ob.own_position))
        self.target[agent_id] = (goal, 0)
        return goal

    # ---------- main ----------
    def decide(self, observations: dict):
        goals, reports, taken = [], [], []
        items = sorted(observations.items())
        for _, ob in items:
            self._add_readings(ob)
            for c in self._cells(ob.world_dimensions):
                if math.dist(c, ob.own_position) < SEEN:
                    self.seen.add(c)
        now = max(ob.timestamp for _, ob in items)
        self.rays = [r for r in self.rays if now - r[3] <= MAX_AGE][-MAX_RAYS:]

        estimate = self._localize(items[0][1].world_dimensions)
        if estimate:
            reports.append(Report(items[0][0], estimate))

        # sab se strong naye signal wala ek agent us object ko track karega
        tracker, best = None, 0.0
        for agent_id, ob in items:
            for r in ob.sensor_readings:
                ray = (np.array(ob.own_position, float), np.array(r.estimated_direction, float))
                score = r.signal_strength * r.confidence
                if score > best and not any(points_at(ray, x) for x in self.reported):
                    tracker, best, d = agent_id, score, ray[1]

        for agent_id, ob in items:
            if agent_id == tracker:
                # thora tircha chalo taky rays alag angle se milein
                side = 1 if (ob.timestamp // 6) % 2 else -1
                move = (d[0] - side * d[2], d[1], d[2] + side * d[0])
                point = tuple(float(np.clip(p + 4 * v, 0, m)) for p, v, m in
                              zip(ob.own_position, move, ob.world_dimensions))
                goals.append(Goal(agent_id, point, "track"))
            else:
                point = self._explore(agent_id, ob, taken)
                goals.append(Goal(agent_id, point, "explore"))
            taken.append(point)
        return goals, reports
