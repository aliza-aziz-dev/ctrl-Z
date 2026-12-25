# The Unknown World - Technical Report
**Team ctrl+Z**  
Members: Aliza (Member 1), Bisma (Member 2), Tayyba (Member 3)

## 1. Architecture
`main.py` runs one loop: observations -> `Navigator.update` -> `Brain.decide` -> discovery
reports -> `Navigator.next_position` -> one batched `step()`. The modules share only
`contracts.py` and the SDK's `Observation`, so agents never see hidden positions.

![architecture](architecture.png)

## 2. Algorithms and why
| Task | Method | Reason |
|---|---|---|
| Exploration | 10x10 ground cells; each agent takes the nearest unseen cell away from the others | cheap, spreads the team, raises coverage |
| Localisation | bearing rays, clustering, weighted least squares | sensors give noisy direction, not distance; several viewpoints fix the position |
| Tracking | the agent with the strongest signal approaches at an angle | gives rays from different viewpoints |
| Path planning | 3D A* on a 2-unit grid, replanned every step | finds routes around large walls; simple to explain; handles change by replanning |
| Safety | threat positions estimated from direction and strength, remembered 30 steps, added as A* cost; escape move when close | defenders are hidden, so only estimates are possible |
| Moving obstacles | a nearby remembered box that is no longer observed is forgotten | avoids ghost walls |

D* Lite was considered; the grid is small enough that replanning A* each step is affordable
and easier to verify. No learning method was used: final maps are random and there was no
training budget.

## 3. Coordination
All agents run in one process and share one memory: rays, visited cells, reported objects,
obstacles and threats. One agent's observation immediately helps the others.
`communicate()` is not called.

## 4. Sensor and Oracle integration
Only documented SDK calls: reset, register_agents, step, report_discovery, status, finish.
Credentials are read from the git-ignored `config.yaml`. A rejected batched step is resent
agent by agent. After a timeout the agents re-observe instead of resending moves.
`--all` repeats the policy until `campaign_complete`. The Oracle path is tested against a mock
server (`sim/test_oracle_mode.py`). A rejected report lets the brain search that area again (at most 3 tries).


### Official Oracle attempts
We ran our agents on the instructor's server, but we have **no completed run**, so there is no
official summary or score. The first two sessions below were Run 1 (Easy).

- Connections dropped repeatedly ("Could not connect", timeouts). One step took roughly
  25 seconds in the period we measured (steps 40 to 120).
- In one session the agents reached step 290 with **6 accepted discoveries**, then the
  connection failed before `finish()`.
- A later session continued the run, had 2 accepted reports by step 160, and ended with
  `HTTP 404: Episode not found`. We do not know the cause.
- A further session on a different computer passed turn 370 with 5 accepted discoveries in
  that session, then timed out after 60 s and ended with the same HTTP 404.
- Discovery counts are per session and are not added together. The total number of objects
  and the step limit are unknown.

![Oracle session reaching step 290](oracle_run1_step290.png)

![Run ending with HTTP 404](oracle_run1_404.png)

![Later session: turn 370, then HTTP 404](oracle_step370.png)

## 5. Simulation
Seeded random buildings, walls, restricted volumes, hazards, moving obstacles, stationary
and moving objects, one fixed and one patrolling defender; noisy, range-limited sensors with
dropouts, false readings and occlusion. Our assumptions: world 60x20x60, max move 6,
object range 18, defender range 22, kill radius 2.5, report accepted within 3 units.

![simulation](sim_view.png)

## 6. Experiments
Seeds 1-100 per difficulty, 3 agents, 300-step limit. "Baseline" is the starter navigator
with the starter brain.

![comparison](comparison.png)

Final system:
```
level    found%  all-found%  lost%  steps  requests  coverage%  collisions
easy     100.0      100.0    0.0     23        30      68.9       0.00
medium   100.0      100.0    0.0     31        39      75.0       0.00
hard      99.7       98.0    0.0     72        84      87.8       0.00
```
Stress test, defender kill radius 5.0, seeds 1-50:

| | found% (easy/medium/hard) | agents lost% | steps |
|---|---|---|---|
| Baseline | 97.5 / 99.2 / 95.3 | 2.0 / 1.3 / 3.3 | 48 / 44 / 129 |
| Final | 100 / 100 / 99.7 | 0 / 0 / 0.7 | 23 / 30 / 76 |

Team size, medium, seeds 1-30:

| Agents | found% | lost% | steps | API requests |
|---|---|---|---|---|
| 1 | 97.3 | 0.0 | 149 | 160 |
| 2 | 100.0 | 0.0 | 47 | 55 |
| 3 | 100.0 | 0.0 | 29 | 37 |
| 4 | 100.0 | 0.0 | 23 | 31 |

## 7. Challenges and debugging
- A* routes cut wall corners because only grid points were checked; the agent froze. Edges are now checked.
- The first threat settings lost more agents than the baseline under stress. The danger radius
  and threat memory were increased, tuned on seeds 1000-1024.
- The edge check made planning too slow; obstacles are now rasterised once into a point set.
- A rejected report stopped the brain from ever revisiting that spot.
- On the real Oracle the 10 s timeout was too short (raised to 60 s), and short network
  failures ended the program. We added retries with growing waits and saved agent IDs so a
  restarted program reuses its agents.

## 8. Limitations and improvements
- Results come from our own simulation and do not predict Oracle scores.
- Obstacle forgetting assumes the server reports all nearby boxes.
- Threat distance assumes signal strength = 1 - distance/22.
- No battery-aware planning, and no explicit communication messages.

## 9. AI development disclosure
Claude (Anthropic) wrote `sim/`, `main.py`, `nav/`, the tests and this draft, changed
`brain/brain.py` (faster clustering, rejected-report handling) and ran the experiments.
Debugging by the group: Aliza set up the project on Windows, ran the test suite, configured
the credentials, raised the Oracle timeout, ran the Oracle attempts and reported the errors that
led to the retry handling.

## 10. Contributions
| Member | Assigned responsibility |
|---|---|
| Aliza (Member 1) | World simulation, Oracle integration, 3D view and merging of modules (`sim/`, `main.py`) |
| Bisma (Member 2) | Navigation, obstacle avoidance and safety (`nav/`) |
| Tayyba (Member 3) | Exploration, object localisation and coordination (`brain/`) |

AI assistance with these parts is described in section 9.
