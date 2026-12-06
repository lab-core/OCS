"""Quick start of the udagger learning loop (DAgger) — run directly in Spyder."""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent        # .../ppa/udagger_ppa
_REPO_ROOT = _HERE.parent                       # .../ppa (the example's own root)
for _p in (_REPO_ROOT, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from udagger import LearnConfig, Runner, learn
from udagger_ppa.experts import Expert
from udagger_ppa.instance import Instance, split_seeds
from udagger_ppa.problem import PPAProblem

instance = Instance()
problem = PPAProblem(instance)
runner = Runner(problem, workers=1)  # workers=1 keeps this simple to run as a script

expert = Expert("det", mip_gap=0.02, time_limit=10.0)
train_seeds = split_seeds("train", 15)  # 15 episodes / per_iteration=5 -> 3 DAgger iterations
valid_seeds = split_seeds("valid", 20)

cfg = LearnConfig(mode="dagger", per_iteration=5, epochs=10)

# Under results/ so the repo's own .gitignore keeps it out of git automatically.
checkpoint_dir = _REPO_ROOT / "results" / "checkpoint_test"

result = learn(
    runner,
    expert,
    cfg,
    train_seeds,
    valid_seeds,
    checkpoint_dir=checkpoint_dir,
    checkpoint_every=1,  # save on every non-final iteration, so with just 3 total we still get one
)
print("Best iteration:", result.best)
print("Checkpoint (current + best policy) written under:", checkpoint_dir)