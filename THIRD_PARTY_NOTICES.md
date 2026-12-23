# Third-party notices

Soliton is licensed under the Apache License, Version 2.0 (`LICENSE`). The files below come from, or follow,
other projects and keep those projects' licenses.

## mlx-vlm (MIT)

`compiler/soliton/models/qwen3_5/mtp.py` re-creates, from mlx-lm's modules, the MTP head of mlx-vlm's Qwen3.5
drafter (`mlx_vlm.speculative.drafters.qwen3_5_mtp`, class `Qwen3_5MTPDraftModel`, mlx-vlm 0.7.11): the head's
structure and parameter names (`MTPHead`), its forward pass, and the way the drafter sanitizes the release's
tensors (`sanitize`). The package's parity tests compare the two.

Source: <https://github.com/Blaizzy/mlx-vlm>

```
MIT License

Copyright © 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen model configurations (Apache-2.0)

Four `config.json` files are copied, unmodified, from MLX conversions of Qwen3.5 and Qwen3.8 models. The models
are by the Qwen team at Alibaba Cloud (<https://huggingface.co/Qwen>) and the conversions by the mlx-community
contributors; each repository's model card gives its license as Apache-2.0, the text of which is in `LICENSE`.

| File under `compiler/soliton/models/qwen3_5/tests/configs/` | Copied from |
|---|---|
| `qwen3.5-0.8b-4bit.json` | <https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit> |
| `qwen3.5-9b-4bit.json` | <https://huggingface.co/mlx-community/Qwen3.5-9B-4bit> |
| `qwen3.8-27b-4bit.json` | <https://huggingface.co/mlx-community/Qwen3.8-27B-4bit> |
| `drafters/qwen3.8-27b-mtp-4bit.json` | <https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit> |

## Dependencies

Soliton installs these from their own distributions and redistributes none of their code; `requirements.lock`
pins every version.

| Project | License | Used for |
|---|---|---|
| [MLX](https://github.com/ml-explore/mlx) | MIT | the model definitions Soliton traces, and the references it is judged against |
| [mlx-lm](https://github.com/ml-explore/mlx-lm) | MIT | the Qwen3.5 family's definition, and the `mlx/gpu` baseline |
| [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) | MIT | the MTP drafter's stock definition, in parity tests only |
| [coremltools](https://github.com/apple/coremltools) | BSD-3-Clause | the Core ML back end |
