"""Authoring overrides and composite markers of the gemma4 family (03-model-packages.md): none. mlx-lm's definition
traces as it is: its compiled helpers (the gated MLP's GELU, the logit soft cap) trace as plain primitives, and its
other ops are MLX's own."""
OVERRIDES = []
MARKERS = []
