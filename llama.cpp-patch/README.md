# A faster llama.cpp for RDNA 4 (optional)

TAT-KV runs with the release package of llama.cpp. This page describes another build of the same release, with a patch that adds faster code paths for Radeon cards with RDNA 4. The new code paths for the GPU stay off until you set the [environment variables](#environment-variables). The effect on `ask` is in the [speed tests](../README.md#speed-tests-since-v02) of the main README.

Made for one setup: RX 9070 XT (gfx1201), Windows 11, ROCm 7.1. A build made with these steps wrote the same tokens as the build of our measurements: `llama-server` with all the variables below, 9 prompts, 200 tokens each. It also passed the [tests](#tests) of the three changed operations.

In the commands, `C:\tat-kv` stands for the folder of this repository.

## Requirements

- Visual Studio 2022 Build Tools (C++ workload; it contains the CMake and Ninja used here)
- HIP SDK / ROCm 7.1 for Windows. Its installer sets the variable `HIP_PATH`.
- Git
- About 1 GB of disk space. The compiler needs little memory here (at most 0.3 GB per file).

Use the "x64 Native Tools Command Prompt for VS 2022" for all commands.

## 1. Source and patch

```bat
git clone --depth 1 --branch prism-b12220-41c86f7 https://github.com/PrismML-Eng/llama.cpp C:\llama\fast
cd /d C:\llama\fast
git apply --ignore-whitespace C:\tat-kv\llama.cpp-patch\llama.cpp-prism-b12220-tat-kv.patch
git diff --shortstat
```

In a clone, the last command must print `23 files changed, 738 insertions(+), 80 deletions(-)`. Keep the option `--ignore-whitespace`: with it, the command works with every line-ending setting of Git.

If you unpacked the source archive of the release instead of cloning it, run `git init` in its top folder before `git apply`. Without it, `git apply` may skip every file and print no error, if the folder lies inside another Git repository. After `git init`, `git diff --shortstat` prints nothing. Check the result with this command instead:

```bat
findstr /m GGML_HIP_FUSE ggml\src\ggml-cuda\ggml-cuda.cu
```

It must print the name of the file.

## 2. Build

```bat
set "PATH=%HIP_PATH%\bin;%PATH%"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama llama-server llama-tokenize -j 4
```

- The compiler times of all files add up to 55 minutes on a Ryzen 7 7800X3D, so expect about 15 minutes with `-j 4`. Two files, `mmvq.cu` and `quantize.cu`, take about 5 minutes each, so the build seems to stand still at them.
- The compiler prints thousands of warnings, most of them `__declspec attribute 'dllimport' is not supported`. They come from the original source.
- `-DLLAMA_USE_PREBUILT_UI=OFF` leaves out the web page of `llama-server`. Without this option, CMake downloads that page during the build.
- `GPU_TARGETS` names the chip. The new code paths are limited to RDNA 4 (gfx1200 and gfx1201), and only gfx1201 was built and measured.
- The CPU part is built for the CPU of your PC (`-march=native`). Copied to a PC with an older CPU, it may not start.

The files are in `build\bin`. They need the DLLs in the `bin` folder of ROCm at run time, so that folder has to be in the `PATH`. Do not copy `rocblas.dll` next to them: it looks for its kernels in `rocblas\library` beside itself.

## 3. Use it with TAT-KV

The engine from the [Quickstart](../README.md#quickstart) works with these libraries too; it does not have to be built again. Only the list of the files is new. In the "x64 Native Tools" window, in the folder of this repository:

```bat
python tools\prepare_library.py C:\llama\fast\build\bin C:\llama\fast-dev
```

In `config.json`, change these entries. `extra_path` is the `bin` folder of ROCm (`%HIP_PATH%\bin`), and the comma at the end is needed when other entries follow, as in the example file:

```json
  "library_dir": "C:/llama/fast/build/bin",
  "manifest": "C:/llama/fast-dev/MANIFEST.json",
  "extra_path": ["C:/Program Files/AMD/ROCm/7.1/bin"],
  "environment": {
    "GGML_HIP_PQ2_MC_MIN": "3",
    "GGML_HIP_PQ2_MC_WARPS": "4",
    "GGML_HIP_PQ2_MC_UNROLL": "2",
    "GGML_HIP_PQ2_MC_SPLITK": "2",
    "GGML_CUDA_FA_TILE_NATIVE": "1",
    "GGML_CUDA_FA_MMA_NATIVE": "1",
    "GGML_HIP_FUSE": "127",
    "LLAMA_ATTN_FOLD": "3",
    "LLAMA_RS_REPLAY": "1"
  },
```

`ask` finds out by itself that these libraries can draft all tokens in one graph, and uses it; this needs no variable. A session that was saved with the release package opens with `--other-libraries`.

`llama-server` can be used without TAT-KV. These are the settings of the [code test](../README.md#code-with-the-long-context-open):

```bat
set "PATH=%HIP_PATH%\bin;%PATH%"
rem now the ten "set" lines under "Environment variables" below; without them, the new code is not used
C:\llama\fast\build\bin\llama-server.exe -m C:\models\model.gguf -ngl 99 --device ROCm0 -np 1 -c 12288 --spec-type draft-mtp --spec-draft-n-max 2
```

## Environment variables

Without them, all new code paths for the GPU are off, and the build computes the same results as the original source; only the check described under `LLAMA_MTP_CHAIN` is corrected.

```bat
set GGML_HIP_PQ2_MC_MIN=3
set GGML_HIP_PQ2_MC_WARPS=4
set GGML_HIP_PQ2_MC_UNROLL=2
set GGML_HIP_PQ2_MC_SPLITK=2
set GGML_CUDA_FA_TILE_NATIVE=1
set GGML_CUDA_FA_MMA_NATIVE=1
set GGML_HIP_FUSE=127
set LLAMA_ATTN_FOLD=3
set LLAMA_RS_REPLAY=1
set LLAMA_MTP_CHAIN=1
```

| Variable | Default | Measured | Meaning | Read in |
|---|---|---|---|---|
| `GGML_HIP_PQ2_MC_MIN` | 0 (off) | 3 | *N*: products of a PQ2_0 matrix with *N* to 8 columns use the multi-column kernel | `ggml/src/ggml-cuda/common.cuh` |
| `GGML_HIP_PQ2_MC_WARPS` | 4 | 4 | Warps per work group of that kernel, 1 to 4. This and the next two act only together with `GGML_HIP_PQ2_MC_MIN` | `ggml/src/ggml-cuda/mmvq-pq2_0.cuh` |
| `GGML_HIP_PQ2_MC_UNROLL` | 1 (off) | 2 | 2: the kernel handles two blocks per loop step. The order of the sums stays the same | `ggml/src/ggml-cuda/mmvq-pq2_0.cuh` |
| `GGML_HIP_PQ2_MC_SPLITK` | 1 (off) | 2 | 2: with 3 columns, two warps share a row and add their halves. The last bits of the results change | `ggml/src/ggml-cuda/mmvq-pq2_0.cuh` |
| `GGML_CUDA_FA_TILE_NATIVE` | 0 (off) | 1 | 1: the tile kernel of flash attention reads a Q4_0 K/V cache in place, without an F16 copy (head size 256) | `ggml/src/ggml-cuda/fattn-tile.cuh` |
| `GGML_CUDA_FA_MMA_NATIVE` | 0 (off) | 1 | 1: the same for the matrix kernel of flash attention | `ggml/src/ggml-cuda/fattn-mma-f16.cuh` |
| `GGML_HIP_FUSE` | 0 (off) | 127 | Sum of the fusions to allow: 1 add + norm + Hadamard transform, 2 norm + Hadamard transform with other nodes in between, 4 quantized output for 1 and 2, 8 convolution chain of the recurrent layers, 16 pairs of matrix-vector products, 32 Hadamard transform + quantization, 64 add + norm | `ggml/src/ggml-cuda/ggml-cuda.cu` |
| `LLAMA_ATTN_FOLD` | 0 (off) | 3 | *F*: *F* query heads that share a K/V head are computed as *F* rows of one head. The number of query heads per K/V head must be divisible by *F*. Acts from 4,096 K/V cells on, and while *F* times the tokens of the batch is at most 32. The last bits of the results can change | `src/llama-graph.cpp` |
| `LLAMA_RS_REPLAY` | 0 (off) | 1 | 1: after rejected drafts, the recurrent state is rebuilt from the last accepted state instead of a saved copy per token. Also accepted for CUDA, not tested there | `src/llama-memory-recurrent.cpp` |
| `LLAMA_MTP_CHAIN` | 0 (off) | 1 | Only for `llama-server` (TAT-KV does not need it). Variable of the original source: the NextN head drafts all tokens of a step in one run (greedy, one sequence). With this model, the original build stops with an error at the first draft; the patch fixes that | `common/speculative.cpp` |

The `GGML_` variables act only on RDNA 4. The values are read once, at the first use.

Because two of the switches change the last bits of sums, a greedy answer can differ from the answer of the original build at places where two tokens are nearly equally likely.

## What the patch contains

| Part | Files |
|---|---|
| Multi-column PQ2_0 kernel on RDNA 4 | `common.cuh`, `mmvq-pq2_0.cuh`, `mmvq.cu` |
| Flash attention on a Q4_0 cache without an F16 copy | `fattn.cu`, `fattn-tile.cuh`, `fattn-mma-f16.cuh`, `ggml-hip/CMakeLists.txt` |
| Fusions on RDNA 4 | `ggml-cuda.cu` |
| Undo of the recurrent state by replay (`GGML_OP_GATED_DELTA_NET_REPLAY`) on the GPU | `gated_delta_net.cu`, `gated_delta_net.cuh`, `ggml-cuda.cu`, `llama-memory-recurrent.cpp`, `delta-net-base.cpp`, and small changes in `ggml.h`, `ggml.c`, `ggml-cpu/ops.cpp`, `ggml-sycl.cpp` |
| Folded query heads | `llama-graph.cpp`, `llama-graph.h` |
| Drafting: chained drafts for PQ2_0 models, and an optional small draft vocabulary (`llama_mtp_set_draft_vocab`) | `llama-context.cpp`, `llama-context.h`, `llama-ext.h`, `qwen35.cpp` |
| More test cases | `tests/test-backend-ops.cpp` |

The shared `.cu` and `.cuh` files are also used by CUDA builds. The patch was not compiled with CUDA.

## Tests

The tests of the changed operations compare the GPU with the CPU. Set the `PATH` (step 2) and the variables first; without the variables, the tests run the original code paths:

```bat
cmake --build build --target test-backend-ops -j 4
build\bin\test-backend-ops.exe test -b ROCm0 -o GATED_DELTA_NET_REPLAY
build\bin\test-backend-ops.exe test -b ROCm0 -o FLASH_ATTN_EXT -p "hsk=256,hsv=256.*type_K=q4_0,type_V=q4_0"
build\bin\test-backend-ops.exe test -b ROCm0 -o MUL_MAT -p "type_a=pq2_0"
```

The fusions and the folded query heads have no tests of their own; for them there is only the comparison of the written tokens above. Two cases can fail at random, with or without the patch: `MUL_MAT(type_a=pq2_0,type_b=f32,m=1,n=1,k=1024,...)`, which failed in 10 of 60 runs with the release package, and, less often, the same case with `n=2`. Their results are only one and two numbers, and the error is measured relative to them, so it is large when they are close to zero.

License of the patch: MIT, the same as llama.cpp.
