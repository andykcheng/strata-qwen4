# Qwen4-35B-A3B (experimental)

**Experimental.** Setup offers it ([below](#setup)); the manual steps after that section do the same by hand.
Validated on one PC: Linux, an RTX 4060 Ti (16 GB), 62 GB of RAM, a CPU without AVX-512, CUDA 12.4, on 2026-12-04, with
[ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) `Q4_K`.

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is the same architecture as Qwen3.8-Flash-Next (GGUF
`general.architecture = qwen4exp`: DeltaNet and attention mixers, hyper-connections, the n-gram embedding at layer 1,
routed experts, one MTP layer) in other sizes:

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | ---: | ---: |
| Width / layers | 2560 / 48 | 2048 / 40 |
| Experts per layer, used per token | 512, 10 | 256, 8 |
| Expert inner width | 640 | 512 |
| Attention heads / DeltaNet value heads | 24 / 48 | 16 / 32 |
| Hyper-connection low rank | 320 | 256 |
| N-gram table rows x width | 320,001,536 x 160 | 160,003,584 x 128 |
| Tokenizer `pre` | `qwen35` | `qwen4` (the same pre-tokenizer with `ignore_merges`) |

## Setup

```sh
./setup.sh --family qwen4            # Windows: START-HERE.bat --family qwen4
```

or run setup without arguments and choose **Qwen4-35B-A3B**, marked `[experimental]`. What setup does differently
for this model:

- **It compiles the engine on your PC** (`-DSTRATA_MODEL=qwen4-35b-a3b`, into `engine-qwen4-35b-a3b/`; 10-20
  minutes, once). There is no ready-made engine for it, so it needs the NVIDIA CUDA Toolkit (12.0 or newer; 13.0 for
  RTX 50 cards) and a C++ compiler; setup offers to install them, as it does for `--build`. The engine of the other
  models (`engine/`) is not touched, and both can be installed side by side.
- NVIDIA only (`--backend hip` is refused), one GPU, no images, no low-RAM mode: none of these were run with it.
- It downloads the three shards below from the pinned revision `06c1bf2` and checks their sizes and SHA-256.
- It packs with `--compat-bf16`, and builds this model's own MTP draft layer (`mtp-qwen4-35b-a3b/` in the data
  folder, 1.6 GB of range reads from `Qwen/Qwen4-35B-A3B` at revision `849378c`).
- It needs about 24 GB of RAM (19 GiB measured while it answers; a 32 GB PC is fine).
- The context choices are the usual ones; the model's trained context is 1,048,576, so no rope scaling is added.
  8K, 32K and 128K were run (128K with 8-bit KV, with and without KV streaming); the others were not.
- The draft layer's token subsets (`--draft-vocab`) apply: this model's vocabulary is Flash-Next's, token for token
  (checked against both GGUFs' token lists).

Not run through setup: Windows (the same code path as `START-HERE.bat --build`, which upstream supports, but this
model was never compiled or started there).

## A separate engine binary

The kernels have the model's sizes as compile-time constants, so the engine is built per model
(`include/strata/model.hpp`). The default build is Qwen3.8-Flash-Next's, unchanged; for this model:

```sh
cmake -G Ninja -S . -B build-qwen4-35b -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_MODEL=qwen4-35b-a3b
ninja -C build-qwen4-35b
```

(`-DSTRATA_BUILD_TESTS=OFF`: the kernel parity tests are written for Flash-Next's sizes.) An engine built for one
model refuses the other's files (`check_architecture`, the expert layout).

## The files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf` | 10,948,032 | `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c` |
| `Qwen4-35B-A3B-Q4_K-00002-of-00003.gguf` | 27,989,660,224 | `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634` |
| `Qwen4-35B-A3B-Q4_K-00003-of-00003.gguf` | 4,897,230,240 | `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7` |

The routed experts are Q4_K (gate, up and down; 16.9 GiB); the attention and shared-expert projections, the token
embedding, the head and the PLE key are Q8_0; the n-gram table is IQ4_NL. Two things this file needed that
Flash-Next's did not:

- **Merged tensors.** Current llama.cpp conversions store pairs of projections as one matrix
  (`hc_attn_down_inject`, `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`). The packer and the engine split
  them back by rows (a GGUF matrix is quantized row by row, so each half is a byte range).
- **Q4_K / Q5_K down projections on the GPU.** Their 256-value blocks need an inner width in whole blocks: 512 is,
  Flash-Next's 640 is not, which is why those kernels did not exist for the down side.

Not every quantization of this model runs: a down projection must be IQ4_NL, IQ4_XS, Q2_0, Q5_1, Q8_0, Q4_K or Q5_K
(Unsloth's `UD-Q4_K_XL` has Q6_K down projections in 24 layers and is refused at start).

## The pack

```sh
STRATA_GGUF_PY=/path/to/llama.cpp/gguf-py .venv/bin/python tools/iq_pack.py \
  --gguf /path/to/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf --out packs/qwen4-35b-a3b-q4_k --compat-bf16
```

A few seconds; 0.78 GB (`dense.bin`, the index, the tokenizer with the model's chat template). `--compat-bf16`
rounds 122 small Q8_0 projections to BF16 (largest absolute error 0.0078, listed in `conversions.json`).

## The MTP draft layer

From the BF16 checkpoint, as for Flash-Next, with the repository named (1.6 GB of range reads):

```sh
STRATA_MTP_REPO=Qwen/Qwen4-35B-A3B .venv/bin/python tools/mtp_fetch.py fetch --out mtp-qwen4-35b
.venv/bin/python tools/mtp_pack.py --src mtp-qwen4-35b --experts q2_0 --out mtp-qwen4-35b/mtp-q2_0.gguf
.venv/bin/python tools/mtp_rt.py --gguf mtp-qwen4-35b/mtp-q2_0.gguf --out mtp-qwen4-35b/rt
```

`mtp_fetch.py`'s SHA-256 table is Flash-Next's and is not applied to another repository. Copy
`data/draft_vocab.bin` to `mtp-qwen4-35b/rt/` as for Flash-Next (the two vocabularies are the same token for token;
with it the draft head covers 106,299 tokens in 221 MiB of VRAM).

## The server

`data/expert-profile-qwen4-35b-a3b.bin` ranks this model's 40 x 256 experts. It was built from the routing of four
500-token answers only (`--dump-routing`, `tools/make_profile.py --n-layer 40 --n-expert 256 --no-base`), so treat
it as a starting point; the adaptive cache moves to what a conversation uses.

```json
{
  "exe": "build-qwen4-35b/strata",
  "args": [
    "--pack", "packs/qwen4-35b-a3b-q4_k",
    "--native", "/path/to/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf",
    "--expert-profile", "data/expert-profile-qwen4-35b-a3b.bin", "--expert-cache", "auto",
    "--prefill", "auto", "--spec", "4", "--spec-min-p", "0.5",
    "--mtp", "mtp-qwen4-35b/rt", "--max-context", "8192"
  ],
  "cwd": ".",
  "tokenizer": "packs/qwen4-35b-a3b-q4_k/tokenizer",
  "model_name": "qwen4-35b-a3b-q4_k",
  "log": "strata-qwen4-35b-a3b-q4_k.log",
  "host": "127.0.0.1",
  "port": 8080
}
```

```sh
.venv/bin/python -m serve.server --engine strata --config strata-qwen4-35b-a3b-q4_k.json --port 8080
```

## What was measured (RTX 4060 Ti 16 GB, 62 GB RAM, 8K context, greedy)

- The engine keeps all 16.9 GiB of experts in RAM and 6,715 of the 10,240 in VRAM (11.1 GiB).
- Answers: 69-84 tokens/s (seven answers of 200-500 tokens; 70-76% of the drafted tokens accepted in the two
  where it was counted).
- Prompt: 1,232 tokens/s on a 1,555-token prompt.
- Chat through the server (system + user message, reasoning split from the answer, stop at `<|im_end|>`) and a
  1,555-token document summary both gave correct answers.

**Against llama.cpp on the same file** (llama.cpp `78ab1ed`, CUDA build with 20 layers on the GPU; the method of
[UNSLOTH_Q4.md](UNSLOTH_Q4.md#quality-against-llamacpp-on-the-same-file): the same 430 tokens - a 30-token coding
prompt and Strata's greedy 400-token answer - teacher-forced through Strata's verify windows and through
`llama-server`, top 20 log-probabilities per position):

| Positions | Argmax agreement | Top-5 / top-10 overlap | KL | Perplexity Strata / llama.cpp |
| ---: | ---: | ---: | ---: | ---: |
| 429 | 98.4% | 91.5% / 92.0% | 0.013 | 1.276 / 1.295 |

The 7 positions with a different most likely token are near-ties in llama.cpp's own distribution (its top two
within 0.5 nat; six within 0.17). One set of tokens on one PC: a check that the port computes this model, not a
quality study. The tokenizer gave llama.cpp's ids on 14 test strings (English, code, CJK, Cyrillic, emoji, chat
markers).

## Memory, smaller cards and long contexts (measured on the same PC)

RAM is about 19 GiB whatever the settings: all 16.9 GiB of experts stay in RAM. VRAM is about 4.2 GB of fixed parts
at 8K context plus the expert cache, which only buys speed (`--expert-cache N` caps it; one 1,500-token answer each):

| Experts cached in VRAM | VRAM used | Answers |
| --- | ---: | ---: |
| auto: 6,715 of 10,240 | 15.5 GB | 87 tokens/s |
| 1,500 | 6.7 GB | 80 tokens/s |
| 300 | 4.7 GB | 54 tokens/s |

At a 128K context the KV cache takes 2.8 GiB more than at 8K with fp16 and 1.5 GiB more with `--kv int8`. A
118,038-token prompt (this repository's docs and source, with a planted sentence near its start) was read in 43-45 s
(2,640-2,720 tokens/s) and answered correctly, quoting the planted sentence, at 71 tokens/s with 8-bit KV and at 85
tokens/s with KV streaming on as well (`--kv-resident 32768`: 1.3 GiB of the KV in pinned RAM, 6,360 experts cached).

## Not done

- A ready-made engine (setup compiles it), Windows (never compiled or run there) and the AMD (HIP) backend.
- A real 8 or 12 GB card: the numbers for them below come from capping the expert cache on a 16 GB card.
- Images, multi-GPU, the low-RAM modes, contexts past 128K and the canonical Q2_0 pack format were not run with it.
- The kernel parity tests still assume Flash-Next's sizes.
