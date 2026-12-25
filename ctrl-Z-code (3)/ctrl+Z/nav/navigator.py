"""Member 2: navigation aur safety.

1. Obstacle memory: dekhi hui boxes yaad rakho; jo box hat gayi (moving), bhula do.
2. Threat memory: threat signal = direction + strength. Is se khatre ki
   andazan jagah nikalte hain aur kuch steps tak yaad rakhte hain.
3. 3D A*: grid par sasta aur mehfooz raasta. Khatre ke qareeb ke cells mehange hain.
   Har step par dobara plan hota hai, is liye badalti duniya sambhal leta hai.

Sirf Observation use hoti hai; koi hidden position nahi.
"""
import heapq
import math
from itertools import product

from contracts import Goal, Vec3

MAX_STEP = 5.0        # asal Oracle ki limit instructor se confirm karein
RES = 2.0             # grid cell ka size
MARGIN = 0.6          # obstacle se itna door
SURE_RANGE = 14.0     # itne qareeb ki box observation mein zaroor honi chahiye
THREAT_RANGE = 22.0   # strength -> faasla ka andaza (SDK demo jaisa)
DANGER = 12.0         # is radius ke andar raasta mehanga
DEADLY = 7.0          # is radius se bilkul door raho
THREAT_AGE = 30       # itne steps baad khatra bhool jao (defender chalta hai)
MERGE = 6.0           # is se qareeb andaze = wahi defender
MAX_NODES = 6000      # computation limit (ek A* search)

MOVES = [(m, math.hypot(*m)) for m in product((-1, 0, 1), repeat=3) if any(m)]


def key(box):
    return tuple(box["center"]), tuple(box["size"])


class Navigator:
    def __init__(self):
        self.obstacles = set()   # (center, size)
        self.seen_range = 0.0    # server ne ab tak kitni door ki box dikhayi
        self.threats = []        # {"p": point, "w": wazan, "t": time}
        self.obs = {}
        self.last = {}           # agent_id -> (purani position, maangi hui position)
        self.max_step = MAX_STEP
        self.failed = 0
        self.now = 0
        self._cache = {}         # cell -> (blocked, extra cost), har step saaf
        self._solid = set()      # band grid points (RES/2 spacing), cell ke liye
        self._thin = set()       # band grid points, edge ke beech wale point ke liye
        self._built = None

    # ---------- maloomat ----------
    def update(self, observations: dict):
        self.obs.update(observations)
        self._cache = {}
        self.now = max(o.timestamp for o in observations.values())
        for agent_id, ob in observations.items():
            self._check_last_move(agent_id, ob)
            seen = {key(box) for box in ob.nearby_obstacles}
            self.seen_range = max([self.seen_range] + [math.dist(c, ob.own_position) for c, _ in seen])
            sure = min(SURE_RANGE, self.seen_range)
            # ghost hatao: qareeb ki yaad wali box ab nazar nahi aati to woh hil gayi
            self.obstacles = {b for b in self.obstacles
                              if b in seen or math.dist(b[0], ob.own_position) > sure}
            self.obstacles |= seen
        for ob in observations.values():
            for signal in ob.threat_signals:
                self._add_threat(ob.own_position, signal)
        self.threats = [t for t in self.threats if self.now - t["t"] <= THREAT_AGE]

    def _check_last_move(self, agent_id, ob):
        """Server ne move na maani ho (lambi limit?) to chhote qadam lo."""
        if agent_id not in self.last:
            return
        old, wanted = self.last.pop(agent_id)
        if math.dist(old, wanted) > 0.5 and math.dist(old, ob.own_position) < 1e-6:
            self.failed += 1
            if self.failed >= 3:
                self.max_step, self.failed = max(1.0, self.max_step * 0.7), 0
        else:
            self.failed = 0

    def _add_threat(self, pos, signal):
        d = signal.estimated_direction
        n = math.hypot(*d)
        if n == 0:
            return
        dist = (1 - signal.signal_strength) * THREAT_RANGE
        point = tuple(p + dist * v / n for p, v in zip(pos, d))
        w = signal.confidence / (1 + dist / 5)        # qareeb ka andaza zyada sahi
        for t in self.threats:
            if math.dist(t["p"], point) < MERGE:
                a = w / (w + t["w"])
                t["p"] = tuple((1 - a) * x + a * y for x, y in zip(t["p"], point))
                t["w"], t["t"] = min(3.0, t["w"] + w), self.now
                return
        self.threats.append({"p": point, "w": w, "t": self.now})

    # ---------- geometry ----------
    def _blocked(self, p: Vec3, dims: Vec3, margin=MARGIN) -> bool:
        if any(v < 0 or v > limit for v, limit in zip(p, dims)):
            return True
        return any(all(abs(p[i] - c[i]) <= s[i] / 2 + margin for i in range(3))
                   for c, s in self.obstacles)

    def _clear(self, a, b, dims, margin=MARGIN):
        """Kya a se b tak seedhi line khali hai?"""
        n = max(1, math.ceil(math.dist(a, b) / 0.4))
        return not any(self._blocked(tuple(a[i] + (b[i] - a[i]) * k / n for i in range(3)),
                                     dims, margin) for k in range(1, n + 1))

    def _danger(self, p):
        """0 = mehfooz; jitna khatre ke qareeb utna bara number."""
        total = 0.0
        for t in self.threats:
            d = math.dist(p, t["p"])
            if d < DANGER:
                total += (DANGER - d) / DANGER * min(1.0, t["w"] * 2)
                if d < DEADLY:
                    total += 5.0 * (DEADLY - d) / DEADLY
        return total

    # ---------- A* ----------
    def _occupied(self, margin):
        """Boxes ko ek dafa half-grid points mein badlo: A* mein check bohat tez."""
        half, points = RES / 2, set()
        for c, size in self.obstacles:
            ranges = [range(math.ceil((c[i] - size[i] / 2 - margin) / half),
                            math.floor((c[i] + size[i] / 2 + margin) / half) + 1)
                      for i in range(3)]
            points.update(product(*ranges))
        return points

    def _node(self, cell, dims):
        if cell not in self._cache:
            p = tuple(c * RES for c in cell)
            blocked = (any(v < 0 or v > m for v, m in zip(p, dims))
                       or (2 * cell[0], 2 * cell[1], 2 * cell[2]) in self._solid)
            self._cache[cell] = (blocked, 0.0 if blocked else 4.0 * self._danger(p))
        return self._cache[cell]

    def _plan(self, pos, target, dims):
        """pos se target tak points ki list (target na mile to sab se qareeb tak)."""
        start = tuple(round(v / RES) for v in pos)
        goal = tuple(v / RES for v in target)
        if self._built != self.obstacles:
            self._built = set(self.obstacles)
            self._solid, self._thin = self._occupied(MARGIN), self._occupied(0.2)
        # manzil kisi box ke andar ho to qareeb pohanchna kaafi hai
        enough = 3.0 if self._blocked(target, dims) else 1.0
        queue = [(math.dist(start, goal), 0.0, start)]
        cost, parent = {start: 0.0}, {}
        best, best_h, expanded = start, math.dist(start, goal), 0
        while queue and expanded < MAX_NODES:
            _, g, cell = heapq.heappop(queue)
            if g > cost[cell]:
                continue
            expanded += 1
            h = math.dist(cell, goal)
            if h < best_h:
                best, best_h = cell, h
            if h <= enough:
                break
            for move, length in MOVES:
                nxt = (cell[0] + move[0], cell[1] + move[1], cell[2] + move[2])
                blocked, extra = self._node(nxt, dims)
                middle = (cell[0] + nxt[0], cell[1] + nxt[1], cell[2] + nxt[2])
                if blocked or middle in self._thin:    # line box ka kona na kaate
                    continue
                new = g + length * (1 + extra)
                if new < cost.get(nxt, math.inf):
                    cost[nxt], parent[nxt] = new, cell
                    heapq.heappush(queue, (new + math.dist(nxt, goal), new, nxt))
        path = []
        while best != start:
            path.append(tuple(c * RES for c in best))
            best = parent[best]
        path.reverse()
        if best_h <= 1.0 and not self._blocked(target, dims):
            path.append(tuple(target))
        return path

    # ---------- main ----------
    def next_position(self, agent_id: str, goal: Goal) -> Vec3:
        ob = self.obs[agent_id]
        pos, dims = ob.own_position, ob.world_dimensions
        if self._danger(pos) > 0.6:
            choice = self._escape(pos, goal.target, dims)
        else:
            choice = self._follow(pos, self._plan(pos, goal.target, dims), dims)
        choice = tuple(float(min(max(v, 0.0), m)) for v, m in zip(choice, dims))
        self.last[agent_id] = (pos, choice)
        return choice

    def _follow(self, pos, path, dims):
        """Raaste par sab se aage wala point jo ek qadam mein seedha aur mehfooz ho."""
        choice = pos
        for point in path:
            dist = math.dist(pos, point)
            if dist > self.max_step:
                if choice == pos:       # pehla point hi door: line par chhota qadam
                    point = tuple(a + (b - a) * self.max_step / dist for a, b in zip(pos, point))
                    return point if self._clear(pos, point, dims, 0.1) else pos
                break
            margin = MARGIN if choice != pos else 0.1
            if self._clear(pos, point, dims, margin) and self._danger(point) <= 0.6:
                choice = point
            elif choice == pos and self._clear(pos, point, dims, 0.1):
                return point
        return choice

    def _escape(self, pos, target, dims):
        """Khatre ke andar: sab se mehfooz qadam (manzil ki taraf thora jhukao)."""
        options = [pos]
        for move, length in MOVES:
            p = tuple(pos[i] + self.max_step * move[i] / length for i in range(3))
            if self._clear(pos, p, dims, 0.2):
                options.append(p)
        return min(options, key=lambda p: self._danger(p) + 0.01 * math.dist(p, target))
