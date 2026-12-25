"""Oracle mode ka test: asal OracleClient ek nakli server (SimWorld) se baat karta hai.
Asal server ki limits alag ho sakti hain; yeh sirf hamare code ka raasta check karta hai."""
import json
import sys
from dataclasses import asdict

import httpx
from abdullah_unknown_world import Action, OracleClient

import main


class FakeServer:
    def __init__(self):
        from sim.world import SimWorld
        self.make = lambda run: SimWorld(seed=run, difficulty="medium")
        self.run, self.world, self.finished = 1, None, 0
        self.drop_next_step = True      # ek dafa timeout

    def __call__(self, request):
        path = request.url.path
        body = json.loads(request.content or b"{}")
        if path == "/api/v1/episodes":
            if self.world is None:
                self.world = self.make(self.run)
                self.info = self.world.reset()
            return httpx.Response(200, json={**self.info, "stage_number": self.run,
                                             "stage_count": 5})
        world = self.world
        if path.endswith("/agents"):
            return httpx.Response(200, json={"agent_ids": [
                a.agent_id for a in world.register_agents(body["count"])]})
        if path.endswith("/step"):
            if body["actions"] and self.drop_next_step:
                self.drop_next_step = False
                raise httpx.ReadTimeout("slow", request=request)
            result = world.step([Action(**a) for a in body["actions"]], body["observe_agent_ids"])
            return httpx.Response(200, json={"states": result.states,
                                             "observations": [asdict(o) for o in result.observations]})
        if path.endswith("/discoveries"):
            return httpx.Response(200, json=world.report_discovery(body["agent_id"], body["estimate"]))
        if path.endswith("/status"):
            return httpx.Response(200, json=world.status())
        self.finished += 1
        summary = {**world.finish(), "campaign_complete": self.run == 5}
        self.run, self.world = self.run + 1, None
        return httpx.Response(200, json=summary)


def play(monkeypatch, tmp_path, *flags):
    server = FakeServer()
    client = OracleClient("http://fake", "team", "key")
    client._client = httpx.Client(base_url="http://fake", transport=httpx.MockTransport(server))
    monkeypatch.setattr(main, "make_oracle", lambda *a: client)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "oracle", *flags])
    main.main()
    return server, (tmp_path / "oracle_summary.jsonl").read_text().splitlines()


def test_default_plays_exactly_one_run(monkeypatch, tmp_path):
    server, lines = play(monkeypatch, tmp_path)
    assert server.finished == 1 and len(lines) == 1


def test_all_plays_five_runs(monkeypatch, tmp_path):
    server, lines = play(monkeypatch, tmp_path, "--all")
    assert server.finished == 5 and json.loads(lines[-1])["campaign_complete"]


def test_survives_long_outage_and_reuses_agents(monkeypatch, tmp_path):
    server = FakeServer()
    original, outage = server.__call__, {"left": 0, "steps": 0}

    def flaky(request):
        if request.url.path.endswith("/step"):
            outage["steps"] += 1
            if outage["steps"] == 3:
                outage["left"] = 5          # lagatar 5 requests fail
        if outage["left"]:
            outage["left"] -= 1
            raise httpx.ConnectError("down", request=request)
        return original(request)

    client = OracleClient("http://fake", "team", "key")
    client._client = httpx.Client(base_url="http://fake", transport=httpx.MockTransport(flaky))
    monkeypatch.setattr(main, "make_oracle", lambda *a: client)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr(sys, "argv", ["main.py", "--mode", "oracle"])
    main.main()
    assert server.finished == 1
    assert len(json.loads((tmp_path / "agents.json").read_text())["sim-1"]) == 3
