# Schemas

JSON Schemas (draft 2020-12) for the files Soliton's components exchange. Each file is named
`<schema>.v<version>.schema.json`, and its `$id` is `urn:soliton:schema:<schema>:v<version>`.

| Schema | Describes | Written by | Read by |
|---|---|---|---|
| `soliton-model-spec` | `authored/spec.json` | compiler (author) | compiler (trace, lower) |
| `soliton-ir` | `traced/*.ir.json` and later IR modules | compiler | compiler, `soliton inspect` |
| `soliton-bundle` | a bundle's `manifest.json` | compiler (package) | runtime, harness |
| `soliton-profile` | `device-profile.json` | harness (`soliton probe`) | compiler (partitioning) |
| `soliton-record` | one line of a run's `records.jsonl`, placement evidence included | harness | harness (`soliton report`, `soliton store`) |
| `soliton-eval-report` | the output of `soliton eval` | harness | harness, reviewers |
| `soliton-matrix` | `harness/matrices/*.yaml` | maintainers | harness (`soliton bench`) |
| `soliton-prompt-set` | `harness/soliton_harness/prompt_data/*.json` (content-type prompt sets) | implementers | harness (`content_prompts`) |
| `soliton-token-streams` | greedy speculative generations recorded for a bundle, prompt by prompt; protected with the oracle that reads it | experiment drivers, the runtime | harness (`soliton eval oracles --speculative`) |

Every document carries `format` and `format_version` (a record stream carries them on its `hello`
line). The schemas are strict, except the bundle manifest, whose readers ignore unknown fields outside
states, step programs and pipelines. JSON Schema cannot reject `NaN` or `Infinity`; loaders must.

## Fixtures

`fixtures/valid/<schema>/` holds documents the schema accepts. `fixtures/invalid/<schema>/` holds
documents that each break one rule; its `expected.json` names the error each must raise (the JSON
pointer and the failing keyword, or `"load": "non-finite"`). `tests/schemas/test_schemas.py` checks
them all, and checks that definitions shared by several schemas stay identical.
