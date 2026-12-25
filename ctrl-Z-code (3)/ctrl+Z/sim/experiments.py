"""Kai seeds chalao: python -m sim.experiments   (project folder se)
Har run results.csv mein ek line jodta hai; aakhir mein average dikhata hai."""
import csv
import statistics
import subprocess
import sys

SEEDS = range(1, 11)
LEVELS = ("easy", "medium", "hard")

for level in LEVELS:
    for seed in SEEDS:
        subprocess.run([sys.executable, "main.py", "--mode", "sim", "--seed", str(seed),
                        "--difficulty", level], check=True)

with open("results.csv", newline="") as handle:
    rows = [r for r in csv.DictReader(handle) if r["mode"] == "sim"]
print("\ndifficulty  runs  found%  destroyed  coverage%  steps  requests")
for level in LEVELS:
    group = [r for r in rows if r["difficulty"] == level]

    def mean(key):
        return statistics.mean(float(r[key]) for r in group)

    found = statistics.mean(int(r["discoveries"]) / int(r["total_objects"]) for r in group)
    print(f"{level:10}  {len(group):4}  {100 * found:6.1f}  {mean('destroyed'):9.2f}  "
          f"{mean('coverage_pct'):9.1f}  {mean('steps'):5.0f}  {mean('api_requests'):8.0f}")
