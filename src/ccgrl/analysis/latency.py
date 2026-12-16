"""Decision latency: the wall time per control step from observation to action, per controller.

Every controller runs on one test-year season with the cover coefficient at the middle training
value, in a single PyTorch thread. The time of ``controller.control`` is recorded per step and
summarised by its median and 95th percentile after a warm-up. The estimated policy refits its
estimate inside its observation wrapper, so the time its environment step takes beyond the
conditioned policy's is the estimator's overhead, added to give its decision time.

Absolute times depend on the machine, which the result records; the ratios between controllers
are what carries over to another machine.
"""

import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from lettuce_greenhouse_gym import LettuceGreenhouseEnv
from lettuce_greenhouse_gym.baselines import Controller
from lettuce_greenhouse_gym.experiment import apply_wrappers, build_env

from .. import experiments
from ..controllers import Reference, reference_controller
from ..evaluation import Estimation, PolicyEvaluation, Season, plant_spec
from ..protocol import Training, load_contexts, load_training, load_weather
from ..training import PolicyRun, selected_policy

COEFFICIENT = "heat_transfer_cover"
WARM_UP = 10
"""Steps left out at the start, while caches and solvers warm up."""


def _timed(env: Any, controller: Controller, steps: int) -> dict[str, float | int]:
    inner: LettuceGreenhouseEnv = env.unwrapped
    obs, _ = env.reset(seed=0)
    controller.reset(inner)
    decide, step = [], []
    for _ in range(steps):
        t0 = time.perf_counter()
        u = controller.control(obs, inner)
        t1 = time.perf_counter()
        obs, _, terminated, truncated, _ = env.step(inner.encode_control(u))
        step.append(time.perf_counter() - t1)
        decide.append(t1 - t0)
        if terminated or truncated:
            obs, _ = env.reset(seed=0)
            controller.reset(inner)
    a, b = np.array(decide[WARM_UP:]) * 1e3, np.array(step[WARM_UP:]) * 1e3
    return {
        "control_median_ms": float(np.median(a)),
        "control_p95_ms": float(np.percentile(a, 95)),
        "env_step_median_ms": float(np.median(b)),
        "n": int(a.size),
    }


def _cpu() -> str:
    """The processor's name where the platform reports one, else its architecture."""
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            )
            if out.stdout.strip():
                return out.stdout.strip()
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def measure(
    runs_dir: str | Path, *, steps: int = 300, training: Training | None = None
) -> dict[str, Any]:
    """Decision latency of the policies and the model-based controllers; the model-based ones run
    for at most 100 steps. Needs the trained conditioned per-season policy of the cover
    coefficient (first training seed) in ``runs_dir``."""
    import torch
    from lettuce_greenhouse_gym.train.sb3 import PolicyController

    torch.set_num_threads(1)
    t = load_training() if training is None else training
    values = load_contexts().training_values(COEFFICIENT).tolist()
    value = float(values[len(values) // 2])
    source = load_weather().sources("test")[-1]
    season = Season(source, "in_distribution", (value,), 0)
    run = PolicyRun.single(COEFFICIENT, "per_season", "conditioned", t.seeds[0])
    model, vecnormalize, _ = selected_policy(run, runs_dir, t)
    policy = PolicyController(model, vecnormalize)
    window = int(experiments.get("policy_vs_mpc").config["window"])
    noise = next(n for n in experiments.get("policy_vs_mpc").config["sensor_noise"] if n)

    def policy_env(estimation: Estimation | None) -> Any:
        spec = PolicyEvaluation(run, "per_season", estimation=estimation).season_spec(season, t)
        return apply_wrappers(spec, build_env(spec, "eval"))

    def plant() -> LettuceGreenhouseEnv:
        return build_env(plant_spec((COEFFICIENT,), None, (value,), source, t), "eval")

    out: dict[str, Any] = {"conditioned_policy": _timed(policy_env(None), policy, steps)}
    estimated = _timed(policy_env(Estimation(window, noise)), policy, steps)
    overhead = estimated["env_step_median_ms"] - out["conditioned_policy"]["env_step_median_ms"]
    estimated["estimator_overhead_median_ms"] = overhead
    estimated["decision_median_ms"] = estimated["control_median_ms"] + max(overhead, 0.0)
    out["estimated_policy"] = estimated
    n_mpc = min(steps, 100)
    references: tuple[tuple[Reference, int | None], ...] = (
        ("nominal_mpc", None),
        ("matched_mpc", None),
        ("estimated_mpc", window),
        ("scenario_mpc", None),
    )
    for name, w in references:
        controller = reference_controller(name, COEFFICIENT, value, window=w)
        out[name] = _timed(plant(), controller, n_mpc)
    out["hardware"] = {
        "cpu": _cpu(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": 1,
        "season": source,
        "value": value,
    }
    return out
