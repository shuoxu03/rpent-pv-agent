import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

rows = defaultdict(list)
with Path(__file__).with_name("v3_paired_episodes.csv").open(newline="") as data:
    for row in csv.DictReader(data):
        rows[row["configuration"]].append(row)

initial_states = [
    {(r["suite"], r["task_id"], r["initial_state_id"]) for r in episodes}
    for episodes in rows.values()
]
if len(rows) != 3 or any(len(ids) != 39 or ids != initial_states[0] for ids in initial_states):
    raise ValueError("Expected three configurations with the same 39 initial states.")

for name, episodes in rows.items():
    seconds = [float(row["elapsed_seconds"]) for row in episodes]
    successes = sum(int(row["success"]) for row in episodes)
    print(f"{name}: {successes}/{len(seconds)}, {mean(seconds) / 60:.1f} min/episode, "
          f"{sum(seconds) / successes / 60:.1f} min/success")
