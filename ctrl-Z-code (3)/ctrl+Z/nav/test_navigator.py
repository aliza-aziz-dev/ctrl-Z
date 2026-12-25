"""python -m pytest nav"""
import math

from abdullah_unknown_world import Observation, ThreatSignal

from contracts import Goal
from nav.navigator import Navigator


def look(pos, boxes=(), threats=(), tick=0):
    return Observation(agent_id="a", timestamp=tick, own_position=pos,
                       world_dimensions=(60.0, 20.0, 60.0), nearby_obstacles=tuple(boxes),
                       sensor_readings=(), battery=100.0, episode_done=False,
                       threat_signals=tuple(threats))


def drive(nav, pos, target, boxes=(), steps=40):
    path = [pos]
    for tick in range(steps):
        nav.update({"a": look(pos, boxes, tick=tick)})
        pos = nav.next_position("a", Goal("a", target, "explore"))
        path.append(pos)
        if math.dist(pos, target) < 0.5:
            break
    return path


def test_goes_around_a_wall():
    wall = {"center": [20.0, 10.0, 30.0], "size": [2.0, 20.0, 30.0]}
    path = drive(Navigator(), (10.0, 4.0, 30.0), (30.0, 4.0, 30.0), [wall])
    assert math.dist(path[-1], (30.0, 4.0, 30.0)) < 0.5
    for a, b in zip(path, path[1:]):
        assert math.dist(a, b) <= 5.0 + 1e-6
        for k in range(21):
            x, _, z = (a[i] + (b[i] - a[i]) * k / 20 for i in range(3))
            assert not (19 <= x <= 21 and 15 <= z <= 45)


def test_moves_away_from_a_near_threat():
    nav = Navigator()
    threat = ThreatSignal(1 - 4 / 22, (1.0, 0.0, 0.0), 0.65, 0)     # 4 units aage
    nav.update({"a": look((20.0, 5.0, 30.0), threats=[threat])})
    new = nav.next_position("a", Goal("a", (40.0, 5.0, 30.0), "explore"))
    assert math.dist(new, (24.0, 5.0, 30.0)) > 4


def test_moved_obstacle_is_forgotten():
    nav = Navigator()
    box = {"center": [15.0, 2.0, 30.0], "size": [3.0, 4.0, 3.0]}
    nav.update({"a": look((10.0, 2.0, 30.0), [box])})
    nav.update({"a": look((10.0, 2.0, 30.0), tick=1)})
    assert not nav.obstacles
