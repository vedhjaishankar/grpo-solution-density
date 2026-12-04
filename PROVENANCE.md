# Provenance

Everything below was copied (never imported) from **thicket-coverage**, the authors' earlier (private) project on
solution density across model sizes, at commit **`b57e82ace5b116b110cb83b92bcc46a0ec1031e7`**. That repository is
not needed to run anything here. The tests that compare against it skip when it is absent.

## Files copied as files

| here | source | change | sha256 here |
|---|---|---|---|
| `daa/_vendor/countdown_strict.py` | `src/landscape/countdown.py` (STRICT = RandOpt's train rule `is_correct`, `last_answer`, `safe_eval`) | none: byte-identical | `a7697269056346ebf181c43b85e5326f7261bafccd433b77d931181c504ecc2a` |
| `daa/_vendor/tolerant.py` | `src/geometry/tolerant.py` (TOLERANT, the frozen geometry scorer) | one line: `from src.landscape.countdown import TOLERANCE, safe_eval` became `from daa._vendor.countdown_strict import ...`. Restoring that line gives back the original sha256 `8c22bfb8…5435885`, which matches the geometry manifest and `grid.yaml` | `c1a4ff2e03e3ad7e125436b8a6229cf7996fdd1ea174edc3e76966ed87da0f6e` |
| `data/thicket_countdown/countdown.json` | `data/countdown/countdown.json` (VsonicV/es-at-scale @ 1775c72) | none: byte copy, used for the exclusion set and the stored slice-B checks | `f1b5c5865d9f4bc517991740175f14f6869a2f8e4b00f8602f4655fdc6ccd8ba` |

`tests/test_vendor.py` checks all of the above: the strict file against the source, the rebuilt original of the
tolerant file, and this file's listing.

## Code re-implemented from thicket-coverage (same behaviour, new code)

| here | source | what is kept / what differs |
|---|---|---|
| `daa/prompt.py`, `prompt.*` in `configs/base.yaml` | `src/landscape/tasks.py::build_task_prompt` (Countdown branch), via `diagnostics/thicket_countdown.py::build_prompt` "paper"; template from `configs/experiments/fig2_landscape.yaml` | Kept: Python-list numbers, `str(target)`, one user turn and no system message, `apply_chat_template(..., add_generation_prompt=True)`, `tokenizer(prompt)["input_ids"]`. The template is frozen by sha256. Checked: 400/400 slice-B prompts are byte-identical to thicket-coverage's own render (token ids too), and item 0 matches the stored `prompt_item0` |
| `daa/backends.py::VLLMBackend` | `src/generation/vllm_backend.py` | Kept: `generation_config="vllm"`, every decoding setting passed per request, `max_model_len` = 1024 total, per-request `max_tokens` = 1024 − prompt length, prompts as token ids, the GenerationConfig stop ids, prefix caching off, eager mode. Added: batch-invariant mode, asserted, and one generate call per evaluation |
| `daa/backends.py::set_vllm_env` | `grid/run.py::batch_invariant_env`, `grid/engine.py` | Kept: `VLLM_BATCH_INVARIANT=1`, `VLLM_ENABLE_V1_MULTIPROCESSING=0`, and refusing a conflicting environment |
| `daa/vllm_worker.py` | `src/models/vllm_perturb.py::PerturbWorkerExtension` | Kept: the worker extension over `collective_rpc`, a pristine snapshot, reset by copy, and the changed-tensor check. **Noise differs:** each tensor gets its own seed, `blake2b(namespace\|seed_i\|HF name)`. thicket-coverage's `iid` scheme uses one generator advancing in sorted-name order, and its `repo` scheme reseeds every tensor with the same seed. Fused vLLM tensors take the concatenated noise of their HF pieces, so one seed is the same perturbation in transformers, in vLLM and in the geometry code |
| `daa/perturb.py::tensor_sha256`, `weights_sha256`, `select` | `src/models/vllm_perturb.py`, `src/models/perturb.py::select_parameters` | Same logic |
| `daa/perturb.py::Perturber` | `src/models/perturb.py` | Same invariant: restore from a snapshot (never subtract the noise), add the noise in fp32, cast to the parameter dtype |
| `daa/io.py::trim_partial_tail`, `read_jsonl` | `diagnostics/geometry_run.py`, `src/generation/cache.py` | Same logic; gzip-aware reading added |
| `daa/density.py::wilson` | `src/geometry/stats.py::wilson` | Same formula; checked against scipy |
| `tensor_seed` hashing | `src/generation/seeds.py` (blake2b, never `hash()`) | 8-byte digest, the full 64-bit value |

## Not from thicket-coverage

`data/countdown_tinyzero/train.parquet`: TinyZero's Countdown set, `Jiayi-Pan/Countdown-Tasks-3to4`, file
`data/train-00000-of-00001.parquet` at revision `408f70d177020686d34a56bba5952feb45aaaee4`. sha256
`a1b37bea0f439c858b11b908daa682e521f13f9592f1866b08650f58b730d126`, 490,364 rows. Downloaded once and
committed; every load checks the sha256 and the row count.
