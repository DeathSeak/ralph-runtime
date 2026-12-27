<div align="center">

# Ralph Runtime

**Fast, memory-lean inference for 2-bit `.ralph` models on NVIDIA GPUs and plain x86 CPUs.**

CUDA + Triton on the GPU. Dependency-free Rust on the CPU. One OpenAI-compatible API on top of both.

[Download a model](#1-download-a-ralph-model) &nbsp;|&nbsp; [GPU runtime](#2-gpu-runtime-ralph_gpu) &nbsp;|&nbsp; [CPU runtime](#3-cpu-runtime-ralph-engine) &nbsp;|&nbsp; [Connect a client](#4-connecting-openai-compatible-clients) &nbsp;|&nbsp; [License](#license)

</div>

---

## Overview

Ralph Runtime is a pair of native engines that load the same `.ralph` container (a zero-repack, memory-mappable 2-bit weight format) and serve it with no conversion step.

| | `ralph_gpu` | `ralph-engine` |
| :--- | :--- | :--- |
| **Target** | NVIDIA Turing through Blackwell (`RTX 20/30/40/50`, `T4`, `L4`, `A100`, `H100`, `B200`) | Any x86_64 CPU (`AVX2`, `AVX-VNNI`, `AVX-512`, scalar fallback) |
| **Implementation** | CUDA kernels + Triton, driven from Python | Pure Rust, zero runtime dependencies |
| **Decode** | CUDA Graph capture and replay | Hybrid P-core detection, dedicated decode and prefill thread pools |
| **Prefill** | INT8 Tensor-Core GEMM | Tiled AVX-VNNI batch kernels |
| **KV cache** | `fp16` or `q8`, circular sliding-window + global layers | `fp16`, circular sliding-window + global layers |
| **Low-memory mode** | `--cpu-embed` keeps embeddings in host RAM | Memory-mapped weights, optional `--in-ram` load |
| **Server** | OpenAI-compatible HTTP + SSE | OpenAI-compatible HTTP + SSE |

**Flagship model:** [`DeathSeak/granite-4.2-8b-ralph-2bit`](https://huggingface.co/DeathSeak/granite-4.2-8b-ralph-2bit) &mdash; `2.63 GB`, quantization-aware trained at 2 bits throughout.

```mermaid
flowchart LR
    M[".ralph model file"] --> G["ralph_gpu<br/>CUDA + Triton"]
    M --> C["ralph-engine<br/>Rust, AVX2 / VNNI / AVX-512"]
    G --> S["OpenAI-compatible server<br/>/v1/chat/completions (SSE)"]
    C --> S
    S --> U["Open WebUI, Cherry Studio, AnythingLLM,<br/>SillyTavern, Jan, Continue, Cline, OpenAI SDK"]
```

---

## Performance

`Granite-4.2-8B`, `2.63 GB` `.ralph`, measured on a laptop **RTX 4050 (6 GB)** and **Intel Core i5-14450HX** (single-channel DDR5-5600) against **`llama.cpp b13723`** (`bartowski/granite-4.2-8b-GGUF` `Q2_K`, `3.58 GB`, CUDA 13.5, FlashAttention `-fa on`).

| Benchmark | `llama.cpp` `Q2_K` (`3.58 GB`) | **Ralph Runtime (`2.63 GB`)** | Delta |
| :--- | :---: | :---: | :---: |
| **GPU Decode** (`4K`, `fp16` KV) | `50.18 tok/s` | **`60.23 tok/s`** | **`+20.0%`** |
| **GPU Decode** (`4K`, `q8` KV) | `49.49 tok/s` | **`58.60 tok/s`** (`--cpu-embed`) | **`+18.4%`** |
| **GPU Prefill** (`p=512`, `4K fp16` KV) | `1,704 tok/s` (`0.30s`) | **`1,493 tok/s`** (`0.34s`) | within `40 ms` |
| **GPU VRAM** (`4K`, `fp16` KV) | `4.32 GB` | **`3.44 GB`** | **`-0.88 GB` (`-20%`)** |
| **GPU VRAM** (`4K`, `q8` KV) | `4.01 GB` | **`2.89 GB`** (`--cpu-embed`) | **`-1.12 GB` (`-28%`)** |
| **GPU `16K` context** (`q8` KV) | `5.08 GB` *(tight on 6 GB)* | **`3.87-4.09 GB`** (`903 tok/s` `14K` prefill, `6/6` needle) | **`-1.0 to -1.2 GB`** |
| **CPU Decode** (`i5-14450HX`) | `10.46 tok/s` (`t=8` best) | **`11.40-11.68 tok/s`** (`t=4` auto) | **`+9-12%`** |
| **CPU Prefill** (`i5-14450HX`, pure CPU) | n/a | **`67.9 tok/s`** (`--threads-batch auto`, P-cores) | AVX-VNNI |

---

## 1. Download a `.ralph` Model

```bash
pip install huggingface_hub
huggingface-cli download DeathSeak/granite-4.2-8b-ralph-2bit \
  granite42_8b_qat_v2_q4q6.ralph tokenizer.json tokenizer_config.json chat_template.jinja config.json \
  --local-dir ./granite-4.2-8b-ralph
```

---

## 2. GPU Runtime (`ralph_gpu`)

### Requirements

- Python `>= 3.10` and CUDA-enabled PyTorch `>= 2.5`
- NVIDIA CUDA Toolkit (`nvcc`) and a C++ compiler (GCC or Clang on Linux, Visual Studio Build Tools on Windows)
- `triton` (`triton-windows` on Windows) for INT8 Tensor-Core prefill

### Install from source (Linux and Windows)

```bash
git clone https://github.com/DeathSeak/ralph-runtime.git
cd ralph-runtime

# Build the CUDA extension against your installed PyTorch (fast local-GPU build):
pip install --no-build-isolation ./ralph_gpu
```

> **Tip:** set `RALPH_CUDA_ARCH_LIST="8.9"` (or `"7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX"` for multi-GPU portability) before `pip install` to control the target architectures.

### Usage

```bash
# Interactive chat (~2.89 GB VRAM at 4K context)
python -m ralph_gpu run \
  --model ./granite-4.2-8b-ralph/granite42_8b_qat_v2_q4q6.ralph \
  --tokenizer ./granite-4.2-8b-ralph/tokenizer.json \
  --chat --ctx-len 4096 --kv-dtype q8 --cpu-embed --max-tokens 1024

# Local OpenAI-compatible server (16K context in ~4 GB VRAM)
python -m ralph_gpu serve \
  --model ./granite-4.2-8b-ralph/granite42_8b_qat_v2_q4q6.ralph \
  --tokenizer ./granite-4.2-8b-ralph/tokenizer.json \
  --host 127.0.0.1 --port 8080 \
  --ctx-len 16384 --kv-dtype q8 --cpu-embed

# Speed and VRAM benchmark
python -m ralph_gpu bench \
  --model ./granite-4.2-8b-ralph/granite42_8b_qat_v2_q4q6.ralph \
  --ctx-len 4096 --prompt-len 512 --gen-len 128
```

For `128K` context on a 16 GB+ GPU, pass `--ctx-len 131072 --kv-dtype q8 --cpu-embed`.

---

## 3. CPU Runtime (`ralph-engine`)

### Prebuilt Binaries

Download the binary for your platform from the [Releases](https://github.com/DeathSeak/ralph-runtime/releases) page, and verify it against `SHA256SUMS.txt`.

| Platform | Asset |
| :--- | :--- |
| Linux x86_64 | `ralph-linux-x86_64` |
| Windows x86_64 | `ralph-windows-x86_64.exe` |
| macOS (Apple Silicon) | `ralph-macos-arm64` |

The x86_64 builds target baseline x86_64 and dispatch between AVX2 / AVX-VNNI / FMA / F16C at runtime with a scalar fallback, so they run on any x86_64 CPU.

```bash
# Linux
chmod +x ralph-linux-x86_64
./ralph-linux-x86_64 --help
```

### Build from source (Linux, macOS, Windows)

Requires Rust `>= 1.89`.

```bash
cd ralph-runtime/ralph-engine
RUSTFLAGS="-C target-cpu=native" cargo build --release
# Binary: target/release/ralph  (target/release/ralph.exe on Windows)
```

### Usage

```bash
# Single prompt
./ralph run \
  --model ./granite-4.2-8b-ralph/granite42_8b_qat_v2_q4q6.ralph \
  --tokenizer ./granite-4.2-8b-ralph/tokenizer.json \
  --prompt "Explain quantum entanglement simply." --temperature 0.0 --max-tokens 256

# Local OpenAI-compatible server
./ralph serve \
  --model ./granite-4.2-8b-ralph/granite42_8b_qat_v2_q4q6.ralph \
  --tokenizer ./granite-4.2-8b-ralph/tokenizer.json \
  --host 127.0.0.1 --port 8080

# Benchmark
./ralph bench \
  --model ./granite-4.2-8b-ralph/granite42_8b_qat_v2_q4q6.ralph \
  --prompt-len 128 --gen-len 64 --fast-open
```

---

## 4. Connecting OpenAI-Compatible Clients

Start either `python -m ralph_gpu serve ...` or `./ralph serve ...`, then point **Open WebUI, Cherry Studio, AnythingLLM, SillyTavern, Jan, Continue, or Cline** at:

| Setting | Value |
| :--- | :--- |
| **Base URL** | `http://127.0.0.1:8080/v1` |
| **API key** | any non-empty placeholder, e.g. `ralph-local` |
| **Model** | `granite42_8b_qat_v2_q4q6` |

Or use the OpenAI Python SDK directly:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="ralph-local")
stream = client.chat.completions.create(
    model="granite42_8b_qat_v2_q4q6",
    messages=[{"role": "user", "content": "Write a Python function to check if a number is prime."}],
    max_completion_tokens=512,
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

---

## Repository Layout

| Path | Contents |
| :--- | :--- |
| `ralph_gpu/` | Python package, CUDA kernels (`csrc/`), Triton prefill GEMM, CUDA Graph decode, server |
| `ralph-engine/` | Rust library and `ralph` binary: format loader, AVX2 / AVX-VNNI kernels, tokenizer, server |

---

## License

Dual-licensed (see [`LICENSE`](LICENSE)):

1. **Non-commercial use** &mdash; [`PolyForm Noncommercial License 1.0.0`](https://polyformproject.org/licenses/noncommercial/1.0.0/). Free for personal, local, educational, academic, and other non-commercial use.
2. **Commercial use** &mdash; a paid yearly commercial license is required for any commercial use, hosted API/SaaS, or business deployment for monetary advantage. Reach out via the contact details on [Hugging Face (`@DeathSeak`)](https://huggingface.co/DeathSeak) or [GitHub (`@DeathSeak`)](https://github.com/DeathSeak).
