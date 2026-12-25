"""Member 1: Oracle connection, apni random-map simulation, metrics.

SimWorld ka interface DemoOracle jaisa hai, is liye main.py dono ko ek hi
tarah chalata hai. Coordinates (x, y, z), y = height.
Hidden cheezein (objects, defenders) sirf sim/ ke andar hain; brain/ aur nav/
ko sirf Observation milti hai.
"""
import csv
import json
import math
import random
import time
from pathlib import Path

from abdullah_unknown_world import (Agent, DemoOracle, Observation, OracleClient,
                                    OracleConnectionError, OracleRequestError,
                                    OracleTimeoutError,
                                    SensorReading, StepResult, ThreatSignal)
from abdullah_unknown_world.config import load_config

# Har difficulty ki settings
LEVELS = {
    "easy":   dict(buildings=4,  walls=1, restricted=1, hazards=1, movers=1,
                   static=3, moving=1, speed=0.2, noise=0.08, dropout=0.02, false=0.0),
    "medium": dict(buildings=7,  walls=2, restricted=1, hazards=2, movers=2,
                   static=3, moving=2, speed=0.3, noise=0.12, dropout=0.08, false=0.02),
    "hard":   dict(buildings=10, walls=3, restricted=2, hazards=3, movers=3,
                   static=4, moving=2, speed=0.4, noise=0.18, dropout=0.15, false=0.05),
}

MAX_MOVE = 6.0           # ek step mein max faasla (DemoOracle jaisa)
MAX_AGENTS = 4
SENSOR_RANGE = 18.0      # object ka signal yahan tak
THREAT_RANGE = 22.0      # defender ka signal yahan tak
KILL_RANGE = 2.5         # defender ke itne qareeb = agent destroyed
HAZARD_DRAIN = 2.0       # hazard ke andar har step battery nuqsan
OBSTACLE_RANGE = 15.0    # itne qareeb ki obstacles observation mein aati hain
FOUND_RADIUS = 3.0       # report itni qareeb ho to accept (hamara andaza)


# ---------- chhote geometry helpers ----------
def inside(p, box, margin=0.0):
    """Kya point p box ke andar hai?"""
    return all(abs(p[i] - box["center"][i]) <= box["size"][i] / 2 + margin for i in range(3))


def box_distance(p, box):
    """Point se box ki satah tak faasla (andar ho to 0)."""
    return math.hypot(*(max(0.0, abs(p[i] - box["center"][i]) - box["size"][i] / 2)
                        for i in range(3)))


def segment(a, b, spacing=0.25):
    """a se b tak raaste ke points (a shamil nahi)."""
    n = max(1, math.ceil(math.dist(a, b) / spacing))
    return (tuple(a[i] + (b[i] - a[i]) * k / n for i in range(3)) for k in range(1, n + 1))


def ground_box(x, z, width, height, depth):
    """Zameen par khara box."""
    return {"center": [x, height / 2, z], "size": [width, height, depth]}


class SimWorld:
    dimensions = (60.0, 20.0, 60.0)

    def __init__(self, *, max_steps=300, seed=1, difficulty="medium"):
        if difficulty not in LEVELS:
            raise ValueError(f"difficulty in {tuple(LEVELS)} mein se honi chahiye")
        self.max_steps = max_steps
        self.seed = seed
        self.difficulty = difficulty
        self.cfg = LEVELS[difficulty]
        self.active = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.active = False

    # ================= public interface =================
    def reset(self):
        """Seed se naya random map banao. Same seed = same map."""
        # alag generators: agents ke harkat karne se map ya objects ka raasta na badle
        self.map_rng = random.Random(f"{self.seed}-map")
        self.motion_rng = random.Random(f"{self.seed}-motion")
        self.noise_rng = random.Random(f"{self.seed}-noise")
        self.agents = {}
        self.tick = 0
        self.api_requests = 1
        self.sensor_requests = 0
        self.messages = 0
        self.collisions = 0
        self.visited = set()
        self.finished = False
        self.active = True
        self._build_map()
        return {"episode_id": f"sim-{self.seed}", "world_dimensions": self.dimensions,
                "max_steps": self.max_steps, "stage_number": 1, "stage_count": 1,
                "difficulty": self.difficulty, "demo": True}

    def register_agents(self, count):
        """Agents x=0 wali deewar par khare hote hain."""
        self._check_active()
        if count < 1 or len(self.agents) + count > MAX_AGENTS:
            raise ValueError(f"1 se {MAX_AGENTS} agents tak")
        self.api_requests += 1
        new = []
        for _ in range(count):
            n = len(self.agents)
            agent_id = f"sim-agent-{n + 1}"
            self.agents[agent_id] = {"position": (0.0, 0.0, n * 15.0),
                                     "battery": 100.0, "destroyed": False}
            self._mark_visited(self.agents[agent_id]["position"])
            new.append(Agent(agent_id))
        return tuple(new)

    def step(self, actions=(), observe_agent_ids=()):
        """Ek request: duniya aage badhao, actions lagao, observations do."""
        self._check_active()
        self.api_requests += 1
        states = []
        if actions:
            next_tick = max(a.timestamp for a in actions)
            if next_tick > self.max_steps:
                raise ValueError("Step limit khatam ho gayi.")
            if next_tick > self.tick:
                self.tick = next_tick
                self._move_world()
            states = [self._apply(a) for a in actions]
            self._engage()
            for state, a in zip(states, actions):
                agent = self.agents[a.agent_id]
                state.update(battery=round(agent["battery"], 2),
                             active=not agent["destroyed"], destroyed=agent["destroyed"])
        return StepResult(tuple(states), tuple(self.observe(i) for i in observe_agent_ids))

    def observe(self, agent_id):
        """Sirf noisy, qareeb ki maloomat. Koi hidden position nahi."""
        self._check_active()
        self.sensor_requests += 1
        agent = self.agents[agent_id]
        pos = agent["position"]
        readings, threats = [], []
        if not agent["destroyed"]:
            readings = self._sense_objects(pos)
            threats = self._sense_threats(pos)
        nearby = tuple({"center": list(b["center"]), "size": list(b["size"])}
                       for b in self._solids() if box_distance(pos, b) <= OBSTACLE_RANGE)
        return Observation(
            agent_id=agent_id, timestamp=self.tick, own_position=pos,
            world_dimensions=self.dimensions, nearby_obstacles=nearby,
            sensor_readings=tuple(readings), battery=round(agent["battery"], 2),
            episode_done=self._done(), threat_signals=tuple(threats),
            agent_destroyed=agent["destroyed"])

    def report_discovery(self, agent_id, estimate):
        """Estimate kisi naye object ke FOUND_RADIUS ke andar ho to accept."""
        self._check_active()
        self.api_requests += 1
        if self.agents[agent_id]["destroyed"]:
            return {"accepted": False, "distance_error": None, "message": "agent destroyed"}
        left = [o for o in self.objects if not o["found"]]
        if not left:
            return {"accepted": False, "distance_error": None, "message": "sab mil chuke"}
        best = min(left, key=lambda o: math.dist(o["position"], estimate))
        error = math.dist(best["position"], estimate)
        if error <= FOUND_RADIUS:
            best["found"] = True
        return {"accepted": error <= FOUND_RADIUS, "distance_error": round(error, 2),
                "message": "discovered" if error <= FOUND_RADIUS else "koi object qareeb nahi"}

    def communicate(self, sender_id, payload):
        self._check_active()
        self.api_requests += 1
        self.messages += 1
        return {"accepted": True, "timestamp": self.tick, "messages_used": self.messages}

    def status(self):
        lost = sum(a["destroyed"] for a in self.agents.values())
        return {
            "timestamp": self.tick, "registered_agents": len(self.agents),
            "discovered_count": sum(o["found"] for o in self.objects),
            "total_beacons": len(self.objects), "episode_done": self._done(),
            "finished": self.finished, "api_requests": self.api_requests,
            "sensor_requests": self.sensor_requests,
            "communication_messages": self.messages, "visited_cells": len(self.visited),
            "active_agents": len(self.agents) - lost, "destroyed_agents": lost,
            "collisions": self.collisions, "demo": True,
        }

    def finish(self):
        self.finished = True
        return {**self.status(), "finished": True, "campaign_complete": True}

    # ================= map banana =================
    def _build_map(self):
        rng, cfg = self.map_rng, self.cfg
        width, _, depth = self.dimensions

        # buildings aur patli walls; x < 10 khali rehta hai (start area)
        self.buildings = []
        for _ in range(cfg["buildings"]):
            w, d = rng.uniform(3, 8), rng.uniform(3, 8)
            self.buildings.append(ground_box(
                rng.uniform(10 + w / 2, width - w / 2), rng.uniform(d / 2, depth - d / 2),
                w, rng.uniform(4, 14), d))
        for _ in range(cfg["walls"]):
            w, d = rng.uniform(10, 18), 1.0
            if rng.random() < 0.5:
                w, d = d, w
            self.buildings.append(ground_box(
                rng.uniform(10 + w / 2, width - w / 2), rng.uniform(d / 2, depth - d / 2),
                w, rng.uniform(4, 9), d))

        # restricted regions: poori height tak mana, obstacle ki tarah dikhte hain
        self.restricted = [ground_box(rng.uniform(15, 55), rng.uniform(5, 55),
                                      rng.uniform(5, 8), self.dimensions[1], rng.uniform(5, 8))
                           for _ in range(cfg["restricted"])]

        # hazards: andar jaane se battery kam hoti hai
        self.hazards = [{"position": (rng.uniform(15, 55), 0.0, rng.uniform(5, 55)),
                         "radius": rng.uniform(3, 5)} for _ in range(cfg["hazards"])]

        # moving obstacles: do points ke beech aage peeche
        self.movers = []
        for _ in range(cfg["movers"]):
            start = [rng.uniform(15, 45), 2.0, rng.uniform(10, 50)]
            axis = rng.choice((0, 2))
            self.movers.append({"center": start, "size": [3.0, 4.0, 3.0], "axis": axis,
                                "origin": start[axis], "velocity": rng.choice((-0.5, 0.5))})

        # defenders: ek fixed, ek mobile (waypoints ke beech patrol); start se door
        def far_point():
            while True:                      # building ke andar nahi
                p = (rng.uniform(25, 55), 0.0, rng.uniform(5, 55))
                if not any(inside(p, b, 1.0) for b in self.buildings):
                    return p

        mobile_start = far_point()
        self.defenders = [
            {"position": far_point(), "mobile": False},
            {"position": mobile_start, "mobile": True,
             "waypoints": [far_point(), far_point(), mobile_start], "next": 0},
        ]

        # hidden objects: kisi box ke andar nahi, ek doosre se door
        self.objects = []
        for index in range(cfg["static"] + cfg["moving"]):
            for _ in range(1000):
                p = (rng.uniform(8, 56), rng.uniform(1, 6), rng.uniform(4, 56))
                if (not any(inside(p, b, 1.0) for b in self._solids())
                        and all(math.dist(p, o["position"]) > 10 for o in self.objects)
                        and all(math.dist(p, d["position"]) > 8 for d in self.defenders)):
                    break
            else:
                raise RuntimeError("Object ke liye jagah nahi mili; seed badlein.")
            moving = index >= cfg["static"]
            angle = rng.uniform(0, math.tau)
            speed = cfg["speed"] if moving else 0.0
            self.objects.append({"position": p, "moving": moving, "found": False,
                                 "velocity": (speed * math.cos(angle), speed * math.sin(angle))})

    def _solids(self):
        """Jin ke andar agent nahi ja sakta."""
        return self.buildings + self.restricted + self.movers

    # ================= har step ki harkat =================
    def _move_world(self):
        # moving obstacles (agent ke upar nahi chadhte, ruk kar palat jate hain)
        for m in self.movers:
            axis = m["axis"]
            new = list(m["center"])
            new[axis] += m["velocity"]
            blocked = any(inside(a["position"], {"center": new, "size": m["size"]}, 0.5)
                          for a in self.agents.values())
            if blocked or abs(new[axis] - m["origin"]) > 8 or not 2 <= new[axis] <= 58:
                m["velocity"] = -m["velocity"]
            else:
                m["center"] = new

        # moving objects: seedha chalte hain, takraye to nayi direction
        for o in self.objects:
            if not o["moving"]:
                continue
            x, y, z = o["position"]
            vx, vz = o["velocity"]
            new = (x + vx, y, z + vz)
            if (not 2 <= new[0] <= 58 or not 2 <= new[2] <= 58
                    or any(inside(new, b, 0.5) for b in self._solids())):
                angle = self.motion_rng.uniform(0, math.tau)
                speed = math.hypot(vx, vz)
                o["velocity"] = (speed * math.cos(angle), speed * math.sin(angle))
            else:
                o["position"] = new

        # mobile defender patrol
        for d in self.defenders:
            if not d["mobile"]:
                continue
            goal = d["waypoints"][d["next"]]
            dist = math.dist(d["position"], goal)
            if dist < 0.8:
                d["position"] = goal
                d["next"] = (d["next"] + 1) % len(d["waypoints"])
            else:
                d["position"] = tuple(p + 0.8 * (g - p) / dist
                                      for p, g in zip(d["position"], goal))

    def _apply(self, action):
        """Move lagao. Ghalat move crash nahi karta: reject hota hai aur gina jata hai."""
        agent = self.agents[action.agent_id]
        target = tuple(float(v) for v in action.position)
        start = agent["position"]
        legal = (not agent["destroyed"] and agent["battery"] > 0 and len(target) == 3
                 and all(0 <= v <= m for v, m in zip(target, self.dimensions))
                 and math.dist(start, target) <= MAX_MOVE + 1e-9)
        if legal and any(inside(p, b) for p in segment(start, target) for b in self._solids()):
            self.collisions += 1
            legal = False
        if legal:
            agent["position"] = target
            agent["battery"] = max(0.0, agent["battery"] - math.dist(start, target) * 0.015)
            self._mark_visited(target)
        return {"accepted": legal}

    def _engage(self):
        """Defender aur hazard ka asar."""
        for agent in self.agents.values():
            if agent["destroyed"]:
                continue
            pos = agent["position"]
            if any(math.dist(pos, d["position"]) <= KILL_RANGE for d in self.defenders):
                agent["destroyed"] = True
            if any(math.dist(pos, h["position"]) <= h["radius"] for h in self.hazards):
                agent["battery"] = max(0.0, agent["battery"] - HAZARD_DRAIN)

    # ================= sensors =================
    def _noisy(self, pos, target, noise):
        """pos se target ki direction, thori si ghalti ke saath."""
        v = [t - p for p, t in zip(pos, target)]
        n = math.hypot(*v) or 1.0
        v = [x / n + self.noise_rng.uniform(-noise, noise) for x in v]
        n = math.hypot(*v) or 1.0
        return tuple(round(x / n, 3) for x in v)

    def _reading(self, kind, strength, direction, confidence):
        return kind(signal_strength=round(strength, 3), estimated_direction=direction,
                    confidence=round(confidence, 2), timestamp=self.tick)

    def _sense_objects(self, pos):
        cfg, rng, readings = self.cfg, self.noise_rng, []
        for o in self.objects:
            dist = math.dist(pos, o["position"])
            if dist > SENSOR_RANGE or rng.random() < cfg["dropout"]:
                continue
            confidence = 0.7
            if any(inside(p, b) for p in segment(pos, o["position"], 0.5) for b in self.buildings):
                if rng.random() < 0.5:       # building ke peeche: kabhi gayab
                    continue
                confidence = 0.4             # kabhi kamzor
            readings.append(self._reading(
                SensorReading, 1 - dist / SENSOR_RANGE,
                self._noisy(pos, o["position"], cfg["noise"]), confidence))
        if rng.random() < cfg["false"]:      # jhoota signal
            fake = tuple(p + rng.uniform(-1, 1) for p in pos)
            readings.append(self._reading(
                SensorReading, rng.uniform(0.05, 0.3), self._noisy(pos, fake, 0), 0.4))
        return readings

    def _sense_threats(self, pos):
        """Defenders aur hazards dono threat signal dete hain."""
        sources = [(d["position"], THREAT_RANGE) for d in self.defenders]
        sources += [(h["position"], h["radius"] + 6) for h in self.hazards]
        return [self._reading(ThreatSignal, 1 - math.dist(pos, p) / reach,
                              self._noisy(pos, p, 0.2), 0.65)
                for p, reach in sources if math.dist(pos, p) <= reach]

    # ================= helpers =================
    def _mark_visited(self, p):
        self.visited.add(tuple(min(int(v // 10), int(m // 10) - 1)
                               for v, m in zip(p, self.dimensions)))

    def _done(self):
        return (self.tick >= self.max_steps
                or all(o["found"] for o in self.objects)
                or bool(self.agents) and all(a["destroyed"] for a in self.agents.values()))

    def _check_active(self):
        if not self.active or self.finished:
            raise RuntimeError("Pehle reset() call karein (ya run finish ho chuka hai).")


# ================= main.py ke liye functions =================
def make_oracle(mode: str, steps: int, seed: int = 1, difficulty: str = "medium"):
    if mode == "demo":
        return DemoOracle(max_steps=steps, seed=seed)
    if mode == "sim":
        return SimWorld(max_steps=steps, seed=seed, difficulty=difficulty)
    cfg = load_config("config.yaml")
    if any(not v or v.startswith("replace-with") for v in (cfg.base_url, cfg.team_id, cfg.api_key)):
        raise ValueError("config.yaml mein sir ka URL, team ID aur API key likhein.")
    return OracleClient(cfg.base_url, cfg.team_id, cfg.api_key, cfg.timeout)


def send_report(oracle, report):
    """True/False = accepted/rejected; None = jawab nahi (DemoOracle ya error)."""
    if not hasattr(oracle, "report_discovery"):     # DemoOracle
        return None
    try:
        return bool(oracle.report_discovery(report.agent_id, report.estimate)["accepted"])
    except (OracleRequestError, OracleTimeoutError, OracleConnectionError) as error:
        print("Report reject:", error)
        return None


NETWORK_ERRORS = (OracleTimeoutError, OracleConnectionError)


WAITS = (2, 5, 10, 20, 30, 60)     # network toote to itne seconds ruk kar dobara


def patient(call):
    """Sirf un requests ke liye jo dobara bhejna mehfooz hai (reset, observe, status)."""
    for wait in WAITS:
        try:
            return call()
        except NETWORK_ERRORS as error:
            print(f"  {error} {wait}s baad dobara...")
            time.sleep(wait)
    return call()


def register(oracle, count, episode_id, path="agents.json"):
    """Run beech mein ruka ho to wahi agents dobara use karo, naye register na karo."""
    saved = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    if episode_id in saved:
        return saved[episode_id]
    ids = [a.agent_id for a in oracle.register_agents(count)]
    if isinstance(oracle, OracleClient):
        saved[episode_id] = ids
        Path(path).write_text(json.dumps(saved))
    return ids


def send_step(oracle, actions, observe_ids):
    """Ek step = ek request.
    - Internet/timeout: ruk kar sirf observations mangwao (move dobara nahi bhejte,
      ho sakta hai server ne laga diya ho). Kai minute tak koshish.
    - Server batch reject kare: agents ko alag alag bhejo."""
    try:
        return oracle.step(actions, observe_agent_ids=observe_ids)
    except OracleRequestError as error:
        print("Step reject:", error)
        for action in actions:
            try:
                oracle.step([action])
            except (OracleRequestError, *NETWORK_ERRORS) as problem:
                print(f"{action.agent_id}: {problem}")
    except NETWORK_ERRORS as error:
        print("Network masla:", error)
    return patient(lambda: oracle.step(observe_agent_ids=observe_ids))


def save_summary(summary, path="oracle_summary.jsonl"):
    """Server ka har run ka jawab report ke liye mehfooz karo."""
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, default=str) + "\n")


def save_metrics(row: dict, path="results.csv"):
    new = not Path(path).exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)
