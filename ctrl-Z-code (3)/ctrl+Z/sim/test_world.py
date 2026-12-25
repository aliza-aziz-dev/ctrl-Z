"""python -m pytest sim"""
import math

from abdullah_unknown_world import Action, OracleRequestError

from sim.world import LEVELS, SimWorld, inside, send_step


def start(seed=1, level="medium", agents=3):
    world = SimWorld(seed=seed, difficulty=level)
    world.reset()
    ids = [a.agent_id for a in world.register_agents(agents)]
    return world, ids


def layout(world):
    return world.buildings, [o["position"] for o in world.objects], world.defenders


def test_same_seed_same_map_different_seed_different_map():
    assert layout(start(5)[0]) == layout(start(5)[0])
    assert layout(start(5)[0]) != layout(start(6)[0])


def test_many_maps_are_valid():
    for level in LEVELS:
        for seed in range(200):
            world, _ = start(seed, level, agents=4)
            for o in world.objects:
                assert not any(inside(o["position"], b) for b in world._solids())
            for a in world.agents.values():
                assert not any(inside(a["position"], b) for b in world._solids())


def test_one_step_is_one_request():
    world, ids = start()
    before = world.status()["api_requests"]
    world.step([Action(i, (1.0, 0.0, 15.0 * n), 1) for n, i in enumerate(ids)], ids)
    assert world.status()["api_requests"] == before + 1


def test_illegal_moves_are_rejected_without_crash():
    world, ids = start()
    result = world.step([Action(ids[0], (50.0, 0.0, 0.0), 1)])    # bohat door
    assert not result.states[0]["accepted"]
    assert world.agents[ids[0]]["position"] == (0.0, 0.0, 0.0)


def test_report_accepts_once():
    world, ids = start()
    target = world.objects[0]["position"]
    assert world.report_discovery(ids[0], target)["accepted"]
    assert not world.report_discovery(ids[0], target)["accepted"]


def test_defender_destroys_agent():
    world, ids = start()
    x, _, z = world.defenders[0]["position"]
    world.agents[ids[0]]["position"] = (x, 0.0, z)
    world.step([Action(ids[1], world.agents[ids[1]]["position"], 1)])
    assert world.agents[ids[0]]["destroyed"]


def test_observation_has_no_hidden_positions():
    world, ids = start()
    ob = world.observe(ids[0])
    text = repr(ob)
    for o in world.objects:
        assert str(o["position"][0]) not in text
    assert all(abs(math.hypot(*r.estimated_direction) - 1) < 0.01 for r in ob.sensor_readings)


def test_rejected_batch_does_not_crash_the_run():
    """Oracle batch reject kare to baqi agents phir bhi chalein."""
    class Strict:
        def __init__(self):
            self.sent = []

        def step(self, actions=(), observe_agent_ids=()):
            if any(a.agent_id == "bad" for a in actions):
                raise OracleRequestError("illegal move")
            self.sent += [a.agent_id for a in actions]
            return "ok"

    oracle = Strict()
    moves = [Action("bad", (0, 0, 0), 1), Action("good", (1, 0, 0), 1)]
    assert send_step(oracle, moves, ["bad", "good"]) == "ok"
    assert oracle.sent == ["good"]
