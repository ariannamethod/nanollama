# NANOLLAMALOG

The engineering log of [nanollama](README.md). Newest entries come first.

Record fixes, failed runs, measurements and open bugs here. Date each entry,
link the code or commit and include the check that exposed or verified the
change. When a new model, backend or training method lands, summarize it
in the README and link back here for the details. Entries predating this
log trace the work through the linked commits and run reports.

## 2026-12-24 — Nano defaults to FineWeb-Edu

[`data.prepare_fineweb`](data/prepare_fineweb.py) and
[`scripts.base_train --model-size nano`](scripts/base_train.py) now share
[`get_fineweb_dir()`](nanollama/common.py). Both use `data/fineweb` under
`NANOLLAMA_BASE_DIR` (default `~/.cache/nanollama`). The trainer prints the
selected directory. An explicit `--data-dir` still takes priority. If the
default has no training shards, Nano stops before compute even when other
corpora are available. Other model sizes keep their previous defaults.

**Check.** Run `python -m pytest -q tests/test_dataloader.py -k nano_corpus_selection`.
On `3ea98e2`, only the explicit override passed. All five [cases](tests/test_dataloader.py)
now pass, including a missing FineWeb directory and one with only validation data.
An offline check used 320 synthetic training documents and a local SentencePiece
tokenizer. With both Goldie and ClimbMix present, the README command read
`train_0000.bin` from the preparation directory. The first input sequence and
its shifted targets matched the file in a 32 × 2,048 batch.

## 2026-12-24 — Keep held-out tokens out of training

The [loader](nanollama/dataloader.py) now checks both the filename and
the target of a merged symlink before shuffling. It reserves the split
labels `val`, `valid`, `validation`, `eval` and `test` as separate fields
in a filename. This covers `val_0000.bin` and `fineweb_val_0000.bin` while
keeping legacy `shard_*.bin` files. The same rule applies to personality data.

[Base training](scripts/base_train.py) opens the corpus before compute
initialization. A missing, empty or validation-only training directory
stops the run. The random-token fallback is gone.

**Reproduction.** Run `python -m pytest -q tests/test_dataloader.py`.
All eight [regression cases](tests/test_dataloader.py) failed on `eac5205`
and passed with the fix. With one sequence per file, both simulated ranks
read only 11 and 22 across repeated wraps. The validation marker 99 never
appeared in inputs or targets. A two-step CPU smoke run with an out-of-vocabulary
validation marker saved a checkpoint. The validation-only run stopped before
creating one.

**At the time of this fix**, automatic discovery still selected merged
Goldie data or ClimbMix. The following change resolved this for Nano.

## 2026-12-24 — The training loader picks up the validation shard

**Reproduced on `f543379`.** [FineWeb-Edu preparation](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/data/prepare_fineweb.py#L173-L225)
writes `train_*.bin` and `val_0000.bin` into the same directory.
[`DistributedDataLoader._find_shards`](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/nanollama/dataloader.py#L86-L95)
accepts every file ending in `.bin`. In an isolated check with two empty
shards and `metadata.json`, the training list contained both
`train_0000.bin` and `val_0000.bin`. Shuffling changes their order and
leaves the validation file in the training pool.

**Two more ways to get the wrong corpus.** The [preparation script](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/data/prepare_fineweb.py#L97-L101)
defaults to `data/fineweb`. Without `--data-dir`, the [trainer](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/scripts/base_train.py#L203-L235)
looks for merged Goldie shards and then falls back to `data/climbmix`.
If loader construction raises an exception, the trainer prints a warning
and [generates random inputs and targets](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/scripts/base_train.py#L273-L280).

## 2026-12-24 — Counting the 89M base before the NoTorch port

The first target is the English `nano` base from random initialization.
The [named configuration](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/nanollama/llama.py#L40-L50) has 13 blocks of
width 576, nine query and nine KV heads, a 1,536-wide SwiGLU and two
independent 32,000 × 576 vocabulary matrices.

| Component | Calculation | Parameters |
| --- | ---: | ---: |
| Embedding and output | 2 × 32,000 × 576 | 36,864,000 |
| Attention | 13 × 4 × 576 × 576 | 17,252,352 |
| SwiGLU | 13 × 3 × 576 × 1,536 | 34,504,704 |
| RMSNorm scales | (2 × 13 + 1) × 576 | 15,552 |
| **Total** | | **88,636,608** |

The [April config](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/config/train_nano.py) counts 88,621,056 matrix
parameters. The 27 learned norm vectors account for the difference.

**Integration plan.** Keep the training loop in Python and link an external
NoTorch build. The [C reference trainer](https://github.com/ariannamethod/nanollama-notorch/blob/4731f4c02dcdd0117661c6f615dccb070e8d980b/nanollama.c#L284-L319)
accumulates gradients, clips the norm at 1.0 and applies Chuck. At NoTorch
`34e8c49`, the [C API](https://github.com/ariannamethod/notorch/blob/34e8c497ef5205d43f6ca5bcc89cef30a7ec409b/notorch.h#L247-L261) exposes backward
and Chuck. The [Python wrapper](https://github.com/ariannamethod/notorch/blob/34e8c497ef5205d43f6ca5bcc89cef30a7ec409b/python/notorch.py#L103-L170) covers
matrix operations and GGUF access. The [CUDA archive](https://github.com/ariannamethod/notorch/blob/34e8c497ef5205d43f6ca5bcc89cef30a7ec409b/Makefile#L196-L202)
and the [shared library](https://github.com/ariannamethod/notorch/blob/34e8c497ef5205d43f6ca5bcc89cef30a7ec409b/Makefile#L225-L229) have separate build rules.

First compare one Python-driven update against the C reference with identical
weights and token IDs. Check loss, gradients by layer and updated weights.
Repeat on CUDA, then compare an uninterrupted run with a save and restart
on the same next batch.

## 2026-05-02 — Reading the Intel run

The [CPU experiment](https://github.com/ariannamethod/nanollama-notorch/blob/4731f4c02dcdd0117661c6f615dccb070e8d980b/README.md) used a 512-token context and two
accumulation steps. At 1,024 target tokens per update, the initial 15,000
updates consumed 15.36M tokens and the next 10,000 consumed 10.24M. That
gives 25.60M sampled training positions from a corpus of about 22.86M tokens.

The [training loop](https://github.com/ariannamethod/nanollama-notorch/blob/4731f4c02dcdd0117661c6f615dccb070e8d980b/nanollama.c#L294-L332) tracks the lowest batch
average seen in each run. The reported 3.16 and 2.68 are those minima.
The final print reads an accumulator that was reset on the last update.
For comparisons, record held-out loss separately from the last batch
and the best training batch.

## 2026-03-30 — Two configurations share the Goldie name

The [February model](https://github.com/ariannamethod/nanollama/commit/1ff58258f979cd3279396bcfeecc661f76cdaaaa) and the
[March preset](https://github.com/ariannamethod/nanollama/commit/d125af25889069eb2ae1b9fcf67aa232a6bfeeca) use different tensor
shapes. Both counts include two independent vocabulary matrices with
48,000 rows each and all learned RMSNorm scales.

| Goldie | Layers | Width | Heads / KV | FFN | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| February checkpoint | 22 | 2,048 | 32 / 8 | 5,632 | 1,188,653,056 |
| March preset | 28 | 1,536 | 24 / 6 | 4,096 | 841,176,576 |

Use the checkpoint dimensions when loading the February weights. The Goldie
samples in the README come from the 22-layer model.

## 2026-03-30 — Nano returns to FineWeb-Edu

[The March change](https://github.com/ariannamethod/nanollama/commit/6c008633c8034c082e402704375eda6aa91d670f) replaced the 46M nano
preset with the 89M model. The team returned to FineWeb-Edu after comparing continuations
from runs with similar loss. The [base samples](https://github.com/ariannamethod/nanollama/blob/f543379f6836ef84591c1f641e5a84b6f044431a/nano89_samples.txt)
preserve the prompts and outputs for comparison with future runs.

## 2026-02-24 — Goldie vocabulary in GGUF

The tokenizer had 47,987 SentencePiece entries and 13 additional special
tokens. [`7d36aef`](https://github.com/ariannamethod/nanollama/commit/7d36aefeef6d14aff3b7e3bc429b91c0352d33d6) made the exporter include the special tokens
so the GGUF vocabulary matched all 48,000 embedding rows.

## 2026-02-23 — The first Goldie run never reached the Russian shards

The merged corpus put the English shards first. The sequential reader
finished the run before it reached the other languages. [`5b5b8a4`](https://github.com/ariannamethod/nanollama/commit/5b5b8a43be6568dc9d31ac17ac2240bf4d859cb5)
shuffled the shard list with one shared seed across ranks. For the next
mixed run, count the tokens actually consumed from each source.

## 2026-02-21 — RMSNorm after allocation

The training path created the model on the meta device and allocated
empty parameter buffers. The initializer filled the projections but left
the normalization scales uninitialized. [`6f877fd`](https://github.com/ariannamethod/nanollama/commit/6f877fd592afb565ac135406e11c3d8874926058) explicitly set
the attention, FFN and final RMSNorm weights to one.
