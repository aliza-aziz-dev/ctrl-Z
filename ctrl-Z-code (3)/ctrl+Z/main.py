"""Merge point (Member 1). Run: python main.py --mode sim --seed 1 --view"""
import argparse
import sys
import time

from abdullah_unknown_world import Action, OracleError

from brain.brain import Brain
from nav.navigator import Navigator
from sim.world import (LEVELS, make_oracle, patient, register, save_metrics, save_summary,
                       send_report, send_step)

CELL = 10.0   # coverage cell


def coverage(visited, dims):
    """Zameen ke kitne % cells kisi agent ne dekhe (sirf own_position se)."""
    total = int(dims[0] // CELL) * int(dims[2] // CELL)
    return round(100 * len(visited) / total, 1) if total else 0.0


def cell_of(ob):
    x, _, z = ob.own_position
    dims = ob.world_dimensions
    return (min(int(x // CELL), int(dims[0] // CELL) - 1),
            min(int(z // CELL), int(dims[2] // CELL) - 1))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("demo", "sim", "oracle"), default="demo")
    ap.add_argument("--seed", type=int, default=1, help="sim aur demo mode")
    ap.add_argument("--difficulty", choices=tuple(LEVELS), default="medium", help="sim mode")
    ap.add_argument("--steps", type=int, help="default: demo 60, sim 300")
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--view", action="store_true", help="3D view (demo aur sim)")
    ap.add_argument("--snapshot", help="sim: aakhri 3D tasveer is file mein save karo")
    ap.add_argument("--all", action="store_true",
                    help="oracle: campaign ke paanchon runs ek saath")
    args = ap.parse_args()
    args.steps = args.steps or (300 if args.mode == "sim" else 60)
    return args


def play_run(oracle, args):
    """Ek poora run: reset se finish tak. finish() ka summary wapas deta hai."""
    episode = patient(oracle.reset)   # oracle mode: chalu run ya campaign ka agla run
    if args.mode == "oracle":
        print(f"OFFICIAL RUN {episode.get('stage_number')}/{episode.get('stage_count')} "
              f"- {episode.get('difficulty')}")
    if args.view and args.mode == "demo":
        oracle.start_viewer()
    ids = register(oracle, args.agents, episode.get("episode_id"))
    first = patient(lambda: oracle.step(observe_agent_ids=ids))
    obs = {o.agent_id: o for o in first.observations}

    viewer = None
    if args.mode == "sim" and (args.view or args.snapshot):
        from sim.view import Viewer   # matplotlib sirf zaroorat par
        viewer = Viewer(oracle)

    brain, nav = Brain(), Navigator()
    accepted = 0
    visited = {cell_of(o) for o in obs.values()}
    started = time.time()

    for turn in range(episode.get("max_steps", args.steps)):
        alive = {i: o for i, o in obs.items()
                 if not o.agent_destroyed and not o.episode_done and o.battery > 0}
        if not alive:
            break
        nav.update(alive)
        goals, reports = brain.decide(alive)
        for report in reports:
            answer = send_report(oracle, report)
            if answer is not None:
                accepted += answer
                brain.feedback(report.estimate, answer)
        actions = [Action(g.agent_id, nav.next_position(g.agent_id, g),
                          alive[g.agent_id].timestamp + 1) for g in goals]
        result = send_step(oracle, actions, list(alive))
        obs.update({o.agent_id: o for o in result.observations})
        visited.update(cell_of(o) for o in result.observations)
        if args.mode == "oracle" and turn % 10 == 0:
            print(f"  step {turn}: discoveries {accepted}")
        if viewer:
            viewer.record()
        if viewer and args.view:
            viewer.draw(pause=0.4)     # har step aahista dikhao
            if not viewer.is_open():
                viewer = None          # window band ki: run bina view ke chalta rahe
        elif args.view:
            time.sleep(0.3)

    status = patient(oracle.status)
    dims = next(iter(obs.values())).world_dimensions
    row = {"mode": args.mode,
           "seed": args.seed if args.mode != "oracle" else "",
           "difficulty": episode.get("difficulty"),
           "agents": args.agents,
           "steps": status["timestamp"],
           "discoveries": accepted,
           "total_objects": status.get("total_beacons", ""),
           "destroyed": sum(o.agent_destroyed for o in obs.values()),
           "coverage_pct": coverage(visited, dims),
           "api_requests": status["api_requests"],
           "collisions": status.get("collisions", ""),
           "seconds": round(time.time() - started, 1)}
    save_metrics(row)
    print(row)
    if viewer:
        viewer.draw(pause=0)
        if args.snapshot:
            viewer.save(args.snapshot)
    summary = oracle.finish()
    if args.mode == "oracle":
        print("Oracle summary:", summary)
        save_summary(summary)
    if viewer and args.view:
        print("Run khatam. Band karne ke liye 3D window close karein.")
        viewer.show()
    return summary


def main():
    args = parse_args()
    try:
        with make_oracle(args.mode, args.steps, args.seed, args.difficulty) as oracle:
            summary = play_run(oracle, args)
            # --all: campaign ke baqi runs bhi (zyada se zyada 5)
            for _ in range(4 if args.mode == "oracle" and args.all else 0):
                if summary.get("campaign_complete"):
                    break
                summary = play_run(oracle, args)
    except (OSError, ValueError, OracleError) as error:
        sys.exit(f"Error: {error}\nRun rok diya gaya. Dobara chalane se pehle error parhein.")


if __name__ == "__main__":
    main()
