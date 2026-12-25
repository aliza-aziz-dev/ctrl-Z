# Unknown World - Team ctrl+Z

Agents search a 3D world for hidden stationary and moving objects using only noisy
directional signals.

## Install (Python 3.10+)
    pip install -r requirements.txt

## Run
    python main.py --mode sim --seed 1 --view           # our random-map simulation, live 3D
    python main.py --mode sim --seed 7 --difficulty hard
    python main.py --mode sim --seed 1 --snapshot view.png
    python main.py --mode demo --view                   # SDK practice world (browser view)
    python -m sim.experiments                           # 10 seeds x 3 difficulties
    python -m pytest sim nav                            # tests
    python -m sim.benchmark 100                         # 100 random maps per difficulty
    python -m sim.benchmark 50 stress                   # safety test
    python -m sim.plots                                 # comparison graph

Options: `--seed`, `--difficulty easy|medium|hard`, `--steps`, `--agents` (1-4 in sim).
`--view` in sim mode needs a desktop with a GUI backend for matplotlib.

## Official Oracle
Copy `config.example.yaml` to `config.yaml` and fill in the instructor's values
(`config.yaml` is git-ignored; never commit it).

    python main.py --mode oracle         # ONE run of the five-run campaign (use to test)
    python main.py --mode oracle --all   # official campaign: repeats until campaign_complete

Every run ends with `finish()`, which cannot be undone. Test with one run first.
Server summaries are saved to `oracle_summary.jsonl`, metrics to `results.csv`.
If a run stops with an error it is not finished; read the error before rerunning.

## Architecture
![architecture](docs/architecture.png)

| Folder | Content | Owner |
|---|---|---|
| `sim/` | SimWorld, Oracle connection, 3D viewer, metrics | Member 1 |
| `nav/` | 3D A* navigation and threat avoidance | Member 2 |
| `brain/` | Exploration, localisation, coordination | Member 3 |
| `contracts.py` | Shared interface (Goal, Report) | all |

`brain/` and `nav/` receive only `Observation` objects. Hidden positions stay inside
`sim/` and are used only for the viewer and for scoring reports.

## Metrics (`results.csv`)
`discoveries`, `total_objects`, `steps`, `destroyed`, `coverage_pct` (share of 10x10
ground cells visited by any agent), `api_requests`, `collisions` (moves rejected
because they crossed an obstacle; sim only), `seconds`.
Each run appends one row; delete the file before a new set of experiments.

Technical report: `docs/report.md`.
