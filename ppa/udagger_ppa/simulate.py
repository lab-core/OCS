#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 17:12:03 2026

@author: prakashgawas
"""

"""Load the saved checkpoint policies and simulate them on test episodes."""

import glob
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent        # .../ppa/udagger_ppa
_REPO_ROOT = _HERE.parent                       # .../ppa
for _p in (_REPO_ROOT, _HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from udagger import Runner, mean_objective
from udagger.policy import NumpyPolicy
from udagger_ppa.instance import Instance, split_seeds
from udagger_ppa.problem import PPAProblem

checkpoint_dir = _REPO_ROOT / "results" / "checkpoint_test"


def load_policy(arrays: np.lib.npyio.NpzFile, prefix: str, sample: bool) -> NumpyPolicy:
    """Rebuild a NumpyPolicy from the arrays `prefix` saved by udagger.checkpoint."""
    weights = []
    i = 0
    while f"{prefix}/w{i}" in arrays:
        weights.append((arrays[f"{prefix}/w{i}"], arrays[f"{prefix}/b{i}"]))
        i += 1
    return NumpyPolicy(weights, sample=sample)


# Find the (single) checkpoint file and its sample-flag metadata.
[npz_path] = glob.glob(str(checkpoint_dir / "policies_*.npz"))
meta = json.loads((checkpoint_dir / "state.json").read_text())
arrays = np.load(npz_path)

current_policy = load_policy(arrays, "policy", meta["policy_sample"])
best_policy = load_policy(arrays, "best", meta["best_sample"])

instance = Instance()
problem = PPAProblem(instance)
runner = Runner(problem, workers=1)
test_seeds = split_seeds("test", 20)

for name, policy in [("current", current_policy), ("best", best_policy)]:
    results = runner.run(test_seeds, policy=policy)
    print(f"{name} policy: mean test objective = {mean_objective(results):.1f}")