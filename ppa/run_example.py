"""Quick sanity check of the PPA example — run this directly, no arguments needed."""

import sys
from pathlib import Path

# Make the imports work even if Spyder's PYTHONPath manager isn't set up yet.
_HERE = Path(__file__).resolve().parent        # .../OCS_NEW/ppa
_REPO_ROOT = _HERE.parent                       # .../OCS_NEW
for _p in (_REPO_ROOT, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from udagger import run_episode
from udagger_ppa.experts import Expert
from udagger_ppa.instance import Instance, split_seeds
from udagger_ppa.problem import PPAProblem

instance = Instance()
problem = PPAProblem(instance)
test_seeds = split_seeds("test", 5)  # the first 5 test episodes (seeds 5001..5005)

#print("Greedy expert (no solver needed):")
#greedy = Expert("greedy")
det = Expert("det", mip_gap=0.02, time_limit=10.0)
for seed in test_seeds:
    result = run_episode(problem, seed, det)
    print(f"  seed {seed}: cost = {result.objective:.1f}")

print()
print("Full-information expert (solves a MIP per episode, needs Gurobi):")
full = Expert("full", mip_gap=0.02, time_limit=10.0)
for seed in test_seeds[:2]:  # just 2 episodes, to keep this quick
    result = run_episode(problem, seed, full)
    print(f"  seed {seed}: cost = {result.objective:.1f}")
