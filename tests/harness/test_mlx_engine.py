"""soliton_harness.engines.mlx_gpu: each trial waits for the step mlx-lm started past its last token before the next
trial's clock starts, and the prompt is the harness's file. MLX's load and generate_step are stand-ins here."""
import json

import pytest

from soliton_harness.engines import mlx_gpu

mx = pytest.importorskip("mlx.core")
generate = pytest.importorskip("mlx_lm.generate")


def test_each_trial_waits_for_mlx_lms_step_past_its_last_token(monkeypatch):
    events = []

    def fake_generate_step(prompt, model, max_tokens):
        events.append(("trial", [int(t) for t in prompt.tolist()]))
        for t in range(max_tokens):
            yield t, None
        events.append(("next step started",))  # mlx-lm's async step past the last token

    monkeypatch.setattr("mlx_lm.load", lambda path: (object(), None))
    monkeypatch.setattr(generate, "generate_step", fake_generate_step)
    monkeypatch.setattr(generate, "wired_limit", lambda model, streams: __import__("contextlib").nullcontext())
    monkeypatch.setattr(mx, "synchronize", lambda *streams: events.append(("synchronize",) + (
        () if streams == (generate.generation_stream,) else streams)))
    monkeypatch.setattr(mlx_gpu.hardware, "peak_footprint", lambda pid: 1 << 30)
    result = mlx_gpu.run("unused", [5, 6, 7], generate=4, trials=2, warmup=1)
    trials = [i for i, e in enumerate(events) if e[0] == "trial"]
    assert len(trials) == 3 and events[0] == ("trial", [5, 6, 7])
    for start, end in zip(trials, trials[1:] + [len(events)], strict=True):
        assert events[start + 1:end] == [("next step started",), ("synchronize",)]
    assert [len(t["token_times_ns"]) for t in result["trials"]] == [4, 4, 4]
    assert [t["warmup"] for t in result["trials"]] == [True, False, False]
    assert result["trials"][0]["tokens"] == [0, 1, 2, 3] and result["prompt_tokens"] == 3


def test_the_prompt_file_must_hold_token_ids(tmp_path, capsys):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps([1, "x"]))
    with pytest.raises(SystemExit):
        mlx_gpu.main(["--checkpoint", str(tmp_path), "--prompt-file", str(bad), "--generate", "4"])
    assert "token ids" in capsys.readouterr().err
