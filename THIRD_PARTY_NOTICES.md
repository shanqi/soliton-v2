# Third-party notices

Soliton is licensed under the Apache License, Version 2.0 (`LICENSE`). The files below come from, or follow,
other projects and keep those projects' licenses.

## mlx-vlm (MIT)

`compiler/soliton/models/qwen3_5/mtp.py` re-creates, from mlx-lm's modules, the MTP head of mlx-vlm's Qwen3.5
drafter (`mlx_vlm.speculative.drafters.qwen3_5_mtp`, class `Qwen3_5MTPDraftModel`, mlx-vlm 0.7.11): the head's
structure and parameter names (`MTPHead`), its forward pass, and the way the drafter sanitizes the release's
tensors (`sanitize`). The package's parity tests compare the two.

`compiler/soliton/models/gemma4/vision.py` re-creates the picture encoder of mlx-vlm's Gemma 4
(`mlx_vlm.models.gemma4.vision`, class `VisionModel`, and `MultimodalEmbedder` of `mlx_vlm.models.gemma4.gemma4`,
mlx-vlm 0.7.11): its structure, parameter names and forward pass; and `fitted` in `compiler/soliton/interp/pictures.py`
gives the size its processor resizes a picture to (`get_aspect_ratio_preserving_size`). The package's parity tests
compare them.

`compiler/soliton/models/gemma4/assistant.py` re-creates, from mlx-lm's modules, the drafter mlx-vlm runs beside Gemma 4
(`mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant`, class `Gemma4AssistantDraftModel`, mlx-vlm 0.7.11):
its structure, parameter names and forward pass, and the way its head picks a token from the best clusters. The
package's parity tests compare the two.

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

## Pillow (MIT-CMU)

`resized` in `compiler/soliton/interp/pictures.py`, `runtime/python/soliton_runtime/pictures.py` and
`runtime/Sources/SolitonRuntime/Pictures.swift` follows the arithmetic of Pillow's bicubic resize of 8-bit pictures
(`src/libImaging/Resample.c`): the filter, its weights in fixed point and the rounding of its two passes. The gemma4
package's tests compare the first with Pillow, and the runtime's tests the other two with the first.

Source: <https://github.com/python-pillow/Pillow>

```
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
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

## Gemma model configuration (Apache-2.0)

One `config.json` file is copied, unmodified, from a Gemma 4 model by Google, whose model card gives the
repository's license as Apache-2.0, the text of which is in `LICENSE`.

| File under `compiler/soliton/models/gemma4/tests/configs/` | Copied from |
|---|---|
| `gemma-4-e2b-it.json` | <https://huggingface.co/google/gemma-4-E2B-it> |

## Python documentation and standard library (PSF-2.0)

The document sets of `soliton eval` (`harness/soliton_harness/document_data/parity-v1.json` and `long-v1.json`)
hold texts copied, unmodified, from CPython 3.13.7: six chapters of the Python language reference as `pydoc`
carries them (the `execmodel`, `compound`, `formatstrings`, `string-methods`, `naming` and `types` entries of
`Lib/pydoc_data/topics.py`), three modules of the standard library (`Lib/heapq.py`, `Lib/fractions.py`,
`Lib/difflib.py`) and the release's `LICENSE` file. They are evaluation text: nothing imports or runs them.
The only change is the container: each text is stored whole as a JSON string.

Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved. Python software and documentation are
licensed under the Python Software Foundation License Version 2, below; code examples in the documentation are
also under the Zero-Clause BSD license. `harness/soliton_harness/document_data/LICENSE-PYTHON.txt` is the
release's complete license file, with the earlier agreements it lists.

Source: <https://github.com/python/cpython/tree/v3.13.7>

```
PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2
--------------------------------------------

1. This LICENSE AGREEMENT is between the Python Software Foundation
("PSF"), and the Individual or Organization ("Licensee") accessing and
otherwise using this software ("Python") in source or binary form and
its associated documentation.

2. Subject to the terms and conditions of this License Agreement, PSF hereby
grants Licensee a nonexclusive, royalty-free, world-wide license to reproduce,
analyze, test, perform and/or display publicly, prepare derivative works,
distribute, and otherwise use Python alone or in any derivative version,
provided, however, that PSF's License Agreement and PSF's notice of copyright,
i.e., "Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved"
are retained in Python alone or in any derivative version prepared by Licensee.

3. In the event Licensee prepares a derivative work that is based on
or incorporates Python or any part thereof, and wants to make
the derivative work available to others as provided herein, then
Licensee hereby agrees to include in any such work a brief summary of
the changes made to Python.

4. PSF is making Python available to Licensee on an "AS IS"
basis.  PSF MAKES NO REPRESENTATIONS OR WARRANTIES, EXPRESS OR
IMPLIED.  BY WAY OF EXAMPLE, BUT NOT LIMITATION, PSF MAKES NO AND
DISCLAIMS ANY REPRESENTATION OR WARRANTY OF MERCHANTABILITY OR FITNESS
FOR ANY PARTICULAR PURPOSE OR THAT THE USE OF PYTHON WILL NOT
INFRINGE ANY THIRD PARTY RIGHTS.

5. PSF SHALL NOT BE LIABLE TO LICENSEE OR ANY OTHER USERS OF PYTHON
FOR ANY INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES OR LOSS AS
A RESULT OF MODIFYING, DISTRIBUTING, OR OTHERWISE USING PYTHON,
OR ANY DERIVATIVE THEREOF, EVEN IF ADVISED OF THE POSSIBILITY THEREOF.

6. This License Agreement will automatically terminate upon a material
breach of its terms and conditions.

7. Nothing in this License Agreement shall be deemed to create any
relationship of agency, partnership, or joint venture between PSF and
Licensee.  This License Agreement does not grant permission to use PSF
trademarks or trade name in a trademark sense to endorse or promote
products or services of Licensee, or any third party.

8. By copying, installing or otherwise using Python, Licensee
agrees to be bound by the terms and conditions of this License
Agreement.
```

## Dependencies

Soliton installs these from their own distributions and redistributes none of their code; `requirements.lock`
pins every version.

| Project | License | Used for |
|---|---|---|
| [MLX](https://github.com/ml-explore/mlx) | MIT | the model definitions Soliton traces, and the references it is judged against |
| [mlx-lm](https://github.com/ml-explore/mlx-lm) | MIT | the Qwen3.5 family's definition, and the `mlx/gpu` baseline |
| [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) | MIT | the stock definitions of the drafters and the picture encoder, in parity tests only |
| [coremltools](https://github.com/apple/coremltools) | BSD-3-Clause | the Core ML back end |
