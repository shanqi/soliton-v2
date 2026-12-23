# Content prompt sets

Each `<name>.json` here is a prompt set for speculative decoding: its experiments, its W8 workload and its
exactness oracle (`../content_prompts.py`; schema `soliton-prompt-set`).

## A set is frozen

A set never changes once records cite it. Its revision is a hash of its whole definition, the exactness
oracle pins `content-v1.json` by SHA-256 (`../eval/speculative.py`), and a bundle's tie margin is derived
from the set's held-out split. Different prompts are a new set under a new name, with new measurements.

## The code-copy prompts are snapshots, not live code

Each of content-v1's 16 `code_copy` prompts asks for a file of this repository back with a small edit, so
each holds that file's text as it was at the commit its `source` names (`<path>@<commit>`). The copies are
prompt text. Nothing imports, builds or runs them, and they are **not** updated when the files change, so
several already differ from the files in the tree. Read the tree for the code, never these copies.

`source` names commit `25379bca039dfc32871eaea242460520d69e9343`, an id from before this repository's
history was published. The same tree is commit `de520eeddd7dbe5e3b3a26ea915c965e8d493571` here, and
`tests/harness/test_content_prompts.py` checks every copy against it when the clone has that commit.
