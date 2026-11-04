"""Engines the harness benchmarks: what runs, behind one process boundary per run.

`mlx/gpu` (stock mlx-lm on the GPU, `mlx_gpu`) is the baseline and runs a checkpoint; the Soliton engines
(`soliton/coreml/ne` and `soliton/coreml/cpu`, `soliton_coreml`) run a bundle through the native bench driver and
the runtime's C ABI. Every engine prints its result as one JSON line after RESULT_PREFIX.
"""
RESULT_PREFIX = "soliton-engine-result "
CHECKPOINT_ENGINES = ("mlx/gpu",)
BUNDLE_ENGINES = ("soliton/coreml/ne", "soliton/coreml/cpu")
