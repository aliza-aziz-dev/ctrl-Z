"""Bohat se random maps par tez muqabla (file/graph ke baghair).
    python -m sim.benchmark            # 100 seeds har difficulty
    python -m sim.benchmark 20
"""
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from abdullah_unknown_world import Action

import sim.world
from brain.brain import Brain
from nav.navigator import Navigator
from sim.world import LEVELS, SimWorld


def run(seed, level, agents=3, steps=300):
    world = SimWorld(seed=seed, difficulty=level, max_steps=steps)
    world.reset()
    ids = [a.agent_id for a in world.register_agents(agents)]
    obs = {o.agent_id: o for o in world.step(observe_agent_ids=ids).observations}
    brain, nav = Brain(), Navigator()
    for _ in range(steps):
        alive = {i: o for i, o in obs.items()
                 if not o.agent_destroyed and not o.episode_done and o.battery > 0}
        if not alive:
            break
        nav.update(alive)
        goals, reports = brain.decide(alive)
        for r in reports:
            answer = world.report_discovery(r.agent_id, r.estimate)
            if hasattr(brain, "feedback"):
                brain.feedback(r.estimate, answer["accepted"])
        actions = [Action(g.agent_id, nav.next_position(g.agent_id, g),
                          alive[g.agent_id].timestamp + 1) for g in goals]
        obs.update({o.agent_id: o for o in world.step(actions, list(alive)).observations})
    s = world.status()
    return {"found": s["discovered_count"] / s["total_beacons"],
            "all": s["discovered_count"] == s["total_beacons"],
            "lost": s["destroyed_agents"] / agents, "steps": s["timestamp"],
            "coverage": 100 * len({(c[0], c[2]) for c in world.visited}) / 36,
            "requests": s["api_requests"], "rejected": s["collisions"]}


def stress():
    """Safety test: defender ki maar door tak (sirf is test ke liye)."""
    sim.world.KILL_RANGE = 5.0


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    hard_mode = "stress" in sys.argv
    if hard_mode:
        print("STRESS: defender kill range 5.0")
    print("level    found%  all-found%  lost%  steps  requests  coverage%  collisions")
    for level in LEVELS:
        with ProcessPoolExecutor(initializer=stress if hard_mode else None) as pool:     # CPU ke sab cores
            rows = list(pool.map(partial(run, level=level), range(1, count + 1)))

        def m(key):
            return statistics.mean(r[key] for r in rows)

        print(f"{level:7} {100 * m('found'):6.1f}  {100 * m('all'):9.1f}  {100 * m('lost'):5.1f}"
              f"  {m('steps'):5.0f}  {m('requests'):8.0f}  {m('coverage'):8.1f}  {m('rejected'):9.2f}")


if __name__ == "__main__":
    main()
