"""Run from project folder: python -m brain.test_brain
DemoOracle ki hidden positions sirf yahan error naapne ke liye hain."""
import math

from abdullah_unknown_world import Action, DemoOracle

from brain.brain import Brain
from nav.navigator import Navigator

for seed in range(1, 11):
    with DemoOracle(max_steps=300, seed=seed) as o:
        o.reset()
        ids = [a.agent_id for a in o.register_agents(3)]
        obs = {x.agent_id: x for x in o.step(observe_agent_ids=ids).observations}
        brain, nav, found = Brain(), Navigator(), []
        for _ in range(300):
            alive = {i: x for i, x in obs.items() if not x.agent_destroyed and not x.episode_done}
            if not alive:
                break
            nav.update(alive)
            goals, reports = brain.decide(alive)
            found += [r.estimate for r in reports]
            acts = [Action(g.agent_id, nav.next_position(g.agent_id, g), alive[g.agent_id].timestamp + 1)
                    for g in goals]
            obs.update({x.agent_id: x for x in o.step(acts, list(alive)).observations})
        errors = [min(math.dist(e, b) for e in found) if found else 999 for b in o._beacons]
        print(f"seed {seed}: reports={len(found)} found(<3 units)={sum(e < 3 for e in errors)}/4 "
              f"false={sum(min(math.dist(e, b) for b in o._beacons) >= 3 for e in found)}")
