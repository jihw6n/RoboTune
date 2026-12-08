"""Why is LeRobot's own `sample_actions` slower than RoboTune's default config, although both run the same maths?

Checks three things on the GPU, for the default config (LeRobot's as-loaded numerics):

1. the two paths return bit-identical actions,
2. their end-to-end latency,
3. how many tensor operators each path executes for one inference, and which operators differ.

Run (needs the model and a GPU):

    uv run python scripts/check_stock_overhead.py

Measured on the RTX A6000 (2026-11-29): library 135.9 ms vs RoboTune default 102.9 ms (median), 64,150 vs
47,586 operators per inference. The library recomputes the rotary position tables (sin/cos) at every
attention call, 282 times per inference; RoboTune builds masks and position tables once per instruction layout.
"""

from __future__ import annotations

import collections
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def main() -> int:
    from robotune.env import load_env_file

    load_env_file()
    import torch
    from torch.profiler import ProfilerActivity, profile

    from robotune.adapters import make_adapter

    adapter = make_adapter("smolvla")
    adapter.load()
    config = adapter.space().default()
    adapter.setup(config)

    def library():
        return adapter.library_infer(0)

    def robotune():
        return adapter.infer(0, config)

    def latency(fn, n: int = 30) -> tuple[float, float]:
        for _ in range(5):
            fn()
        samples = []
        for _ in range(n):
            adapter.synchronize()
            t0 = time.perf_counter()
            fn()
            adapter.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(samples)), float(np.percentile(samples, 95))

    def operators(fn) -> collections.Counter:
        fn()
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            fn()
            adapter.synchronize()
        return collections.Counter(e.name for e in prof.events() if e.name.startswith("aten::"))

    print("bit-identical outputs:", bool(torch.equal(library(), robotune())))
    print("library  median / p95 (ms): %.1f / %.1f" % latency(library))
    print("robotune median / p95 (ms): %.1f / %.1f" % latency(robotune))

    ops_lib, ops_rt = operators(library), operators(robotune)
    print(f"operators per inference: library {sum(ops_lib.values())}, robotune {sum(ops_rt.values())}")
    trig = ("aten::sin", "aten::cos")
    print(f"sin/cos calls: library {sum(ops_lib[k] for k in trig)}, robotune {sum(ops_rt[k] for k in trig)}")
    print("largest differences (library - robotune):")
    diff = collections.Counter({k: ops_lib[k] - ops_rt.get(k, 0) for k in ops_lib})
    for name, count in diff.most_common(15):
        print(f"  {name:<28} {count:>6}  (library {ops_lib[name]}, robotune {ops_rt.get(name, 0)})")
    adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
