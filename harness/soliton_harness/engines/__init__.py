"""Engines the harness benchmarks: what runs, behind one process boundary per run.

`mlx/gpu` (stock mlx-lm on the GPU) is the M0 baseline; the Soliton engines (`soliton/coreml/*`, through
the runtime's C ABI and the native driver) join in M1.
"""
