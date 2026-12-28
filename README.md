# TAT-KV

**Paged KV cache on top of llama.cpp: 1M-token contexts with a 27B hybrid model on a 16 GB consumer GPU.**

![License: MIT](https://img.shields.io/badge/license-MIT-257de0) ![Platform: Windows 11](https://img.shields.io/badge/platform-Windows%2011-666666) ![Measured on: RX 9070 XT 16 GB](https://img.shields.io/badge/measured%20on-RX%209070%20XT%2016%20GB-f47230) ![Status: v0.1 research release](https://img.shields.io/badge/status-v0.1%20research%20release-666666)

The context is prefilled once through a fixed-size KV cache in VRAM. Older KV pages move to RAM and the SSD, while the model's recurrent layers carry state over the whole context. For each query, BM25 finds matching passages (about 7,400 tokens) and their KV pages are copied back into VRAM. The context is never prefilled again.

<!-- headline:start -->
- **Peak VRAM: 8.25 GiB** at 1,048,576 tokens (process, weights included), 8.24 GiB at 258,048 tokens
- **Prefill: 1,048,576 tokens in 28:18 min** (618 tok/s), saved as a 19.7 GiB session that reopens after a restart
- **Query at 1,048,576 tokens: TTFT 0.33 s, decode 39 tok/s**, 0.45 s of engine time per short answer (retrieval and rollback not included)
- **Far-context QA at 1,048,576 tokens: 80% (159/198) correct** on short questions with evidence in one place. 77–83% when re-scored by LLM judges, 5% (10/198) with KV fetch disabled
- **Plain RAG does better on these questions: 91% (181/198)**, with the text of the 8 best BM25 windows (about 1,000 tokens, first token after 0.82 s) and no prefill of the full 1M-token context. See [Compared with plain RAG](#compared-with-plain-rag)
<!-- headline:end -->
- **No training, no fine-tuning, no change to the GGUF.** Ternary-Bonsai-2.5-27B: about 2 bits per weight (7 GiB), 16 attention layers and 48 recurrent layers
- **One PC:** Radeon RX 9070 XT 16 GB, Ryzen 7 7800X3D, 32 GB RAM, one NVMe SSD, Windows 11

This is **not** full attention over 1M tokens, and it is **not** O(1) overall. VRAM is O(1); RAM + SSD and prefill time are O(T). See [Limitations](#limitations).

![Peak VRAM by context length: 8.16 to 8.25 GiB with TAT-KV (measured), 10.2 GiB (measured) to 26.0 GiB (calculated) with the full KV in VRAM](docs/vram.png)

Memory of the process only; the Windows desktop and other programs used another 2.7–3.5 GiB. Hollow points are calculated lower bounds.

## Results

<!-- results:start -->
| Context length (tokens) | 126,976 | 258,048 | 524,288 | 1,048,576 |
|---|---:|---:|---:|---:|
| **Peak VRAM** (process, weights included) | **8.16 GiB** | **8.24 GiB** | **8.25 GiB** | **8.25 GiB** |
| KV in VRAM | 0.70 GiB | 0.70 GiB | 0.70 GiB | 0.70 GiB |
| KV offloaded to RAM/SSD | 2.1 GiB | 4.4 GiB | 8.9 GiB | 17.9 GiB |
| Baseline: peak VRAM with the full KV in VRAM | 10.2 GiB | *12.4 GiB* | *17.0 GiB* | *26.0 GiB* |
| Prefill time, once per context (min:s) | 3:16 | 6:41 | 13:47 | 28:18 |
| Prefill throughput | 646 tok/s | 643 tok/s | 634 tok/s | 618 tok/s |
| Saved session on the SSD | – | – | 10.2 GiB | 19.7 GiB |
| Start with a saved session (model load included) | – | – | 32 s | 35 s |
| TTFT per query, mean | – | – | 0.33 s | 0.33 s |
| Decode throughput | – | – | 39 tok/s | 39 tok/s |
| Engine time per short query, mean | – | – | 0.44 s | 0.45 s |
| State rollback after each query, mean | – | – | 0.11 s | 0.11 s |
| **Far-context QA accuracy** (two-shot prompt) | – | – | **81% (96/119)** | **80% (159/198)** |
| Same questions, KV fetch disabled | – | – | – | 5% (10/198) |
<!-- results:end -->

- *Italic* values are calculated: the measured peak at 126,976 tokens plus 18 KiB of KV per additional token. Compute buffers also grow, so these are lower bounds. At 258,048 tokens the full KV may still fit on the card; this was not tried.
- Peak VRAM is the dedicated memory of the process, sampled with the Windows GPU counters. The process also used up to 0.19 GiB of shared (host) GPU memory. With the desktop included, the card peaked at 11.6 GiB at 126,976 tokens, 11.0 GiB in the longer runs and 13.6 GiB in the baseline run.
- KV cache type: Q4_0 for K and V. Offloaded pages are bit-exact copies.
- Where the offloaded pages were: in RAM up to 258,048 tokens; in RAM and then saved to the SSD at 524,288; on the SSD with a 5 GiB page cache in RAM at 1,048,576. The queries ran on the reopened sessions, with a page cache of 6 GiB (524,288) and 5 GiB (1,048,576).
- TTFT, engine time and rollback are means over the two-shot answers (143 questions at 524,288 tokens, 275 at 1,048,576). TTFT and engine time include copying the pages into VRAM. They exclude the BM25 lookup (the page lists were prepared before these runs; about 0.04 s per query at 1,048,576 tokens) and the rollback of the state after an answer. Through the Python front end, with a 2 GiB page cache, six questions at 1,048,576 tokens took 0.8–0.9 s each, everything included.
- Decode throughput is the mean over answers of 9 to 32 tokens.
- "Start with a saved session" is the run time of the engine minus the time for the questions. Part of the model file may still have been in the file cache of Windows.

![Prefill throughput: 646, 643, 634 and 618 tok/s from 126,976 to 1,048,576 tokens. Far-context QA: 81% at 524,288 tokens, 80% at 1,048,576 tokens, 5% with KV fetch disabled](docs/prefill-and-accuracy.png)

Right: two-shot prompt, scored automatically. 119 of the 198 questions at 1,048,576 tokens are the ones from 524,288 tokens.

### What scales, and what does not

| Resource | With context length T | At 1,048,576 tokens |
|---|---|---|
| VRAM | **O(1)** | 40,960 KV cells (0.70 GiB): a pool of 512 pages, the last 4,096 tokens, and room for the question |
| RAM | page cache with a fixed limit, plus a retrieval index that is O(T) | 5 GiB page cache |
| SSD | **O(T)** | 18 KiB of KV per token, 19.7 GiB per session |
| Prefill time | **O(T)** | 28 min, once per context |
| Query latency | nearly flat from 524,288 to 1,048,576 tokens | 0.45 s in the engine, 0.8–0.9 s through the front end |

## How it works

1. **Prefill with eviction.** The KV is split into pages of 64 tokens (1.1 MiB). VRAM holds the last 4,096 tokens and a pool of 512 pages: the first 2 pages, a scaffold of 58 pages spread evenly over the context, and the most recent older pages. Every page that leaves the 4,096-token window is also written to RAM or the SSD. When the pool is full, its oldest pages make room; the first pages and the scaffold stay.
2. **Session save.** The KV pages, the recurrent state and the index are written to a folder, so a session survives a restart. It opens only with the model file and the llama.cpp libraries it was saved with (checked at every start).
3. **Retrieval and page-in.** The query is matched against the text with BM25 over character 2- and 3-grams (windows of 3 pages). The pages of the 64 best windows, about 115 pages or 7,400 tokens, are copied into VRAM. After the answer, the state is rolled back, so every query starts from the same session.
4. **RoPE distance compression beyond the trained length.** The model was trained up to 262,144 tokens. In longer contexts, distances up to 65,536 tokens stay as they are, and larger ones are mapped linearly into 65,536–131,072, page by page (tokens inside a page keep their spacing). This is applied to K when a page is loaded; the files on the SSD do not change.

The scaffold matters: in an early test with nothing kept from the far context, the model could no longer answer questions about the *nearby*, visible text either (0/3).

## Evaluation

**Data.** Transcripts of the Japanese Diet from October to December 2026. The far and near questions were written by an LLM (Gemini 4 Neon) from the transcripts, each with a short expected answer and the pages that contain it.

**Protocol.** The question list, the page lists, the scoring program and the cutoffs were fixed before each GPU run, with their SHA-256 written down (a local ledger, not a public registry). Greedy decoding, at most 32 new tokens, single-turn. [`receipts/mark.py`](receipts/mark.py) scores the first non-empty line of each answer with fixed rules: the expected name, number or date must be there, and a second number with the same unit, another date, or another name listed beside it counts as wrong. The rules check the form, not the meaning.

**Terms.** *Far*: the evidence is more than 4,096 tokens before the end of the context. *Near*: it is inside them. Unless stated otherwise, the prompt contains two solved examples from the same transcripts (two-shot).

<!-- cutoffs:start -->
| Pre-registered cutoff at 1,048,576 tokens | Needed | Measured |
|---|---:|---:|
| Far questions, two-shot prompt | ≥ 159/198 | 159/198 |
| Near questions, two-shot prompt | ≥ 20/24 | 20/24 |
| Far questions: better than with KV fetch disabled (one-sided sign test) | p < 0.05 | 150 vs 1, p = 5e-44 |
<!-- cutoffs:end -->

All three were met, **the first two with zero margin**.

<!-- details:start -->
| Question set and prompt | n | Correct | Accuracy | 95% CI |
|---|---:|---:|---:|---:|
| **1,048,576 tokens** | | | | |
| Far, all (primary, pre-registered) | 198 | 159 | 80% | 74–85% |
| – held-out: second half of the context, first use | 79 | 65 | 82% | 72–89% |
| – re-test: first half, already scored at 524,288 | 119 | 94 | 79% | 71–85% |
| Far, zero-shot chat template (what `tatkv ask` sends) | 198 | 160 | 81% | 75–86% |
| Far, KV fetch disabled | 198 | 10 | 5% | 3–9% |
| Far, oracle pages only (upper reference, not usable in practice) | 198 | 167 | 84% | 79–89% |
| Near (last 4,096 tokens) | 24 | 20 | 83% | 64–93% |
| **524,288 tokens** | | | | |
| Far, held-out | 119 | 96 | 81% | 73–87% |
| Near (last 4,096 tokens) | 24 | 18 | 75% | 55–88% |
| Two-hop (evidence in two places) | 12 | 6 | 50% | 25–75% |

- **Retrieval:** all evidence pages were loaded for 112 of 119 far questions at 524,288 tokens, and for 190 of 198 at 1,048,576 tokens.
- **Fewer pages:** `fewer_places` in the receipts (8 windows, ranked with attention heads of the model and BM25 together) scored 82% (97/119) on the far questions at 524,288 tokens with 57 instead of 114 pages per question. The front end uses BM25 only.
- **Error analysis:** 17 of 23 wrong far answers at 524,288 tokens, and 31 of 39 at 1,048,576 tokens, came with all evidence pages in VRAM. Why the model missed them is not established.
- **"KV fetch disabled" is not an empty cache.** The scaffold and the last 33,024 tokens stay in VRAM. The evidence of 5 far questions lies there, and all of them were answered without fetching. For the other 193: 80% (155/193) with KV fetch, 3% (5/193) without.
- The CIs are Wilson intervals and assume independent questions. The 198 far questions come from only 17 meetings, often several from the same exchange, so treat the CIs as a rough guide.
<!-- details:end -->

**Re-scoring by an LLM.** Every far answer was also read by an LLM judge that did not see the automatic score (Gemini 4 Carbon, from the same model family as the question writer): one judgment per answer, in three batches ([`receipts/rescoring.json`](receipts/rescoring.json)). No answer that was scored as correct was judged wrong. Read strictly, the result at 1,048,576 tokens is below the cutoff of 159.

<!-- rescoring:start -->
| Two-shot prompt | Automatic score | Judge: correct | Judge: borderline | Judge: wrong |
|---|---|---:|---:|---:|
| 1,048,576 tokens | correct (159) | 152 | 7 | 0 |
| 1,048,576 tokens | wrong (39) | 1 | 4 | 34 |
| 524,288 tokens | correct (96) | 93 | 3 | 0 |
| 524,288 tokens | wrong (23) | 0 | 4 | 19 |

- Borderline answers all counted as wrong: 77% (153/198) at 1,048,576 tokens and 78% (93/119) at 524,288. All counted as correct: 83% (164/198) and 84% (100/119).
- Chat template at 1,048,576 tokens: 77% (152/198) to 84% (167/198).
- The judges flagged 38 of the 198 questions as possibly answerable from general knowledge. With KV fetch disabled, the model got 2 of these right. Without them, the main result is 81% (130/160).
<!-- rescoring:end -->

### Compared with plain RAG

The simpler alternative: find passages with the same BM25 search, and let an unmodified `llama-server` read only their text, from an empty cache. Same model file, questions and scoring. No session and no prefill of the whole context are needed.

<!-- rag:start -->
| 1,048,576 tokens, the 198 far questions | Prompt tokens per query | Time to first token, mean | Correct | 95% CI | 53 selected questions |
|---|---:|---:|---:|---:|---:|
| **TAT-KV**, KV of 64 windows, two-shot (primary result) | 116 | 0.34 s | 159/198 (80%) | 74–85% | 42/53 |
| TAT-KV, KV of 64 windows, chat template | 81 | 0.30 s | 160/198 (81%) | 75–86% | 41/53 |
| **Plain RAG**, text of 8 windows, chat template | 1,044 | 0.82 s | 181/198 (91%) | 87–95% | 33/53 |
| Plain RAG, text of 3 windows, chat template | 454 | 0.38 s | 165/198 (83%) | 78–88% | 31/53 |
| Plain RAG, text of the same 64 windows, two-shot | 7,514 | 6.02 s | 179/198 (90%) | 85–94% | 45/53 |
| Plain RAG, text of 8 windows, two-shot (first measurement, see below) | 1,079 | 0.85 s | 142/198 (72%) | 65–78% | 32/53 |
| Text of the evidence pages only, chat template (upper reference) | 444 | 0.37 s | 195/198 (98%) | 96–99% | 53/53 |
| Experiment: TAT-KV plus the text of 3 windows, two-shot | 490 | 0.91 s | 170/198 (86%) | 80–90% | 45/53 |
| Experiment: TAT-KV plus the text of 8 windows, chat template | 1,045 | 1.83 s | 180/198 (91%) | 86–94% | 41/53 |

- **8 windows of text beat the paged KV:** 29 questions were answered correctly only by RAG, 7 only by TAT-KV (two-sided sign test, p = 0.0006 after Holm correction for 2 comparisons). With 3 windows no difference could be shown (24 vs 18, p = 0.44; difference +3.0 points, 95% CI -3.5 to +9.6, not corrected). TAT-KV is the two-shot result here, RAG used the chat template.
- **Adding the same 8 windows of text to the saved context showed no significant advantage over plain RAG.** With the 1M-token session open and the KV of 64 windows fetched, the prompt of plain RAG gave 180 of 198, plain RAG alone 181. 4 questions were answered correctly only with the session, 5 only without it (two-sided sign test, p = 1.0; difference -0.5 points, 95% CI -4.0 to +2.9). Mean engine time to first token was 1.83 s. The RAG server reported 0.82 s of prompt processing. The two runs also differ in the KV type (Q4_0 and F16) and in the program, so this compares the complete setups. It was measured after the RAG results were known.
- **The same 64 windows as text also beat their KV:** 27 vs 7 (both two-shot), p = 0.0033 (Holm, 4 comparisons).
- **Finding the pages is not enough.** 31 of the 39 wrong answers of TAT-KV came although all evidence pages had been loaded. Given the text of the evidence pages and up to two neighboring pages on each side, the model answered 195 of 198 with the chat template; given only the KV of the same pages, 167 with the two-shot prompt. The cause is not established.
- **The fetched KV is not useless.** The text of 3 windows in front of the question gives 156 without fetched KV and 170 with it (p = 0.02, Holm). That 170 is better than the primary result could not be shown (p = 0.053).
- **The short RAG prompts were changed and measured again.** The first measurement used the two-shot prompt of TAT-KV: 142 of 198 correct with 8 windows and 125 with 3, but 41 and 55 of the answers were empty. After that result was known, the prompt was changed to the chat template, and the same questions were measured again: 181 and 165 correct, none empty. The wording and the tests were fixed before the second run. RAG with 64 windows was not measured with the chat template.
- **The 53 selected questions are not an accuracy.** They were chosen because the model had answered them correctly with the full KV at 126,976 tokens, and they were reused during development. Their evidence is harder to find with BM25: it is complete in the 8 best windows for 33 of them, and in the 64 best for 47. TAT-KV got 42 right, RAG with 8 windows 33, and RAG with 64 windows 45.
<!-- rag:end -->

The two programs measure the time to first token differently (`prompt_ms` of the server, and the engine's own timer, which includes the copying of the pages), and neither includes the search. The server ran with a context of 12,288 tokens and an F16 KV cache. Its peak VRAM was 8.05 GiB. All comparisons are for short, single-fact questions with one search method, on one text and one model.

<details>
<summary><b>How much is lost as the context grows (53 selected questions, teacher-forced)</b></summary>

These 53 questions were selected *because* the model had answered them correctly with the full KV at 126,976 tokens, and they were reused during development. They show what is lost when the same text grows. **They are not an accuracy.** A question counts only if every token of the expected answer is the model's first choice. The distance to the evidence grows with the length, and position compression is used at 524,288 and 1,048,576 tokens only.

<!-- lengths:start -->
| Context length (tokens) | 126,976 | 258,048 | 524,288 | 1,048,576 |
|---|---:|---:|---:|---:|
| KV fetch enabled | 48/53 | 39/53 | 41/53 | 39/53 |
| KV fetch disabled | 15/53 | 0/53 | 0/53 | – |
| KV fetch enabled, no position compression | – | – | 28/53 | – |
<!-- lengths:end -->

At 126,976 tokens the VRAM slots still hold roughly the last quarter of the context, so some answers are visible even with KV fetch disabled.

</details>

## Limitations

- **On these single-fact questions, the eight-window chat RAG baseline was more accurate.** On the far questions, plain RAG with 8 windows of text got 181 of 198 right, TAT-KV 159, and RAG needs no 28-minute prefill ([comparison](#compared-with-plain-rag)). With the same text added to the saved session, it got 180. An advantage of the saved KV and the recurrent state on questions that retrieval cannot answer has not been shown here.
- **Not equivalent to full attention.** During prefill, the attention layers see only the scaffold and the most recent pages. Only the recurrent layers carry state over the whole context. How far this falls behind full attention at 524,288 tokens and beyond is unknown: that reference does not fit on this card.
- **The approach depends on the model.** Ternary weights take 7 GiB for 27B parameters, and only 16 of the 64 layers have attention. A usual 27B model at Q4 fills most of a 16 GB card, and a model with attention in every layer needs about four times the KV.
- **Retrieval is lexical only.** The far questions were written with at least two clues each (who, which policy, where, when, which number), so the right pages were almost always found. Queries that share no words with the text will miss.
- **Short, single-location answers only.** Questions with evidence in two places: 6/12. Not tested: summaries, questions about the text as a whole, long generation at 524,288 tokens and beyond, multi-turn chat.
- **Finding the page is not enough.** Most wrong answers came with all evidence pages already in VRAM (see [Evaluation](#evaluation)).
- **Distances are distorted beyond 262,144 tokens.** Far passages keep their order, but the compression shrinks the distances between them. Questions about order or distance were not tested.
- **One domain, one language, one model.** Japanese parliamentary transcripts and [Ternary-Bonsai-2.5-27B-Uncensored-Heretic](https://huggingface.co/OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF) (PQ2_0), a community derivative. The [original](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) has the same architecture and was not measured.
- **79 of the 198 far questions were new at 1,048,576 tokens.** The other 119 had already been scored at 524,288 tokens.
- **The GPU numbers come from the development build.** The published source is that engine plus the interactive query loop, an AVX2 code path and English comments. The published build was only smoke-tested on the GPU, not measured again. With the release package named below it prefilled and saved a 44,623-token text and answered 3 of 3 questions. With the libraries of the measurements it reopened the 1,048,576-token session, and 6 of 6 answers were identical to the measured run.

## Quickstart

**Requirements**

- Windows 11, a CPU with AVX2, 32 GB RAM
- a Radeon GPU with 16 GB that is supported by the HIP backend of llama.cpp (measured: RX 9070 XT, gfx1201)
- free SSD space for a session: 21 GiB for 524,288 tokens, 30 GiB for 1,048,576 tokens (10 GiB of it stay free), besides 9 GB for the model and llama.cpp
- Python 3.11 or newer with `numpy`, and Visual Studio 2022 Build Tools (C++)

**1. llama.cpp and model**

- llama.cpp fork by Prism ML, which runs ternary models: release [`prism-b12220-41c86f7`](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12220-41c86f7). Unpack `llama-prism-b12220-41c86f7-bin-win-hip-radeon-x64.zip` so that `C:\llama\bin\llama.dll` exists, and the source code of the same release so that `C:\llama\src\include\llama.h` exists (the source archive has one more folder at the top; move its content up).
- Model: [`Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PQ2_0-mtp.gguf`](https://huggingface.co/OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF) (7.5 GB). This is the measured file.

The measurements used our own build of the same commit (ROCm 7.1, `-DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON`), not the release package.

**2. Build the engine** in an "x64 Native Tools Command Prompt for VS 2022", in the folder of this repository:

```bat
python tools\prepare_library.py C:\llama\bin C:\llama\dev
set LLAMA_SOURCE=C:\llama\src
set LLAMA_LIB=C:\llama\dev
call engine\build.cmd
copy config.example.json config.json
```

Then fill in `model`, `library_dir` and `manifest` in `config.json`. `device` is the name of the GPU in llama.cpp, `ram_gib` the page cache of `ask` in RAM (2 by default; the measurements used 6 and 5). ROCm does not have to be installed: the HIP runtime comes with the AMD driver (tested with 26.12.1). If it is not found, add its folder to `extra_path`. Use folders with plain ASCII names.

**3. Run**, in the same folder:

```bat
rem example text from the public API of the National Diet Library: exactly the measured 524,288 tokens
rem (without --half: exactly the measured 1,048,576 tokens)
python examples\fetch_diet_minutes.py minutes.txt --half

rem prefill once and save the session (about 14 min for 524,288 tokens)
python -m tatkv read minutes.txt sessions\minutes --language ja

rem ask as often as you like
python -m tatkv ask sessions\minutes
```

`ask` prints the answer, shows a retrieved excerpt, and reports whether a normalized match for the answer was found in the retrieved passages. A match helps you check the answer; it does not prove that the model used that passage. Use `-q "..."` for a single question and `--json` for scripts. Any UTF-8 text file from about 37,000 to 1,048,576 tokens works as input; `--language` (`en` or `ja`) sets the language of the prompt. Languages other than Japanese were not evaluated.

## Receipts

[`receipts/`](receipts/) contains the raw records of the runs behind every table and chart: memory, timings, the questions, and every free answer.

```bat
python receipts\verify.py
```

This scores every free answer again from its text, recomputes the headline numbers, the result tables and the notes on memory and time, and compares them with this file (standard library only, exit code 0 if everything agrees). Teacher-forced results and the labels of the judges are stored values: they are checked for completeness and counted. `python tests\test_verify.py` damages copies of the records and checks that each damage is found. `python docs\charts.py` redraws the charts as SVG from the same records.

## Related work

VRAM/RAM/SSD tiers for the KV cache, selective page recall and sessions on disk all existed before this project. TAT-KV is an independent implementation for Windows and Radeon, with measurements.

| Project | Relation |
|---|---|
| [KVMem](https://github.com/kvmem/kvmem) ([arXiv:2609.04852](https://arxiv.org/abs/2609.04852)) | Closest. KV history paged across VRAM, RAM and NVMe, blocks selected in the model's own attention space; up to 1M tokens on consumer GPUs, with Windows and AMD builds. |
| [KVQSA](https://github.com/kvmem/kvqsa) ([arXiv:2612.38596](https://arxiv.org/abs/2612.38596)) | Small trained routing heads on frozen models that select KV blocks; the KV can stay in host RAM. |
| [llama-tierkv](https://github.com/arczhi/llama-tierkv) | llama.cpp fork with KV pages in VRAM and host RAM, SSD snapshots, and page selection by attention and by words; 27B on 16 GB, measured to 256K. |
| [Oceanus](https://github.com/RaymondHuang210129/llama.cpp-adaptive-kv-streaming) | llama.cpp fork that streams the full KV from RAM through a bounded VRAM pool; 27B on 16 GB, 256K context. **If 256K tokens are enough, it lets the model use the whole KV, which TAT-KV does not.** |
| [HorizonKV](https://github.com/ashhart/HKV) | KV offload to NVMe up to 1M tokens with saved sessions, on Apple Silicon (MLX), with PyTorch adapters for CUDA and ROCm. |
| [SpillKV](https://arxiv.org/abs/2612.24831) | Hybrid recurrent-attention models with O(1) GPU memory, trained to search the transcript for what has faded. |
| [LMCache](https://github.com/LMCache/LMCache) | KV cache layer for serving engines: reuses saved KV from RAM and disk instead of prefilling again. |
| [MFlashKV](https://arxiv.org/abs/2612.09588) | Model and storage co-design: a trained lookahead selects KV blocks early enough to fetch them from SSDs. |
| [InfLLM](https://arxiv.org/abs/2402.04617), [Quest](https://arxiv.org/abs/2406.10774), [RetrievalAttention](https://arxiv.org/abs/2409.10516) | Training-free selection of KV blocks, pages or vectors by the query. |
| [StreamingLLM](https://arxiv.org/abs/2309.17453) | Attention sinks: why the first tokens must stay. |
| [SelfExtend](https://arxiv.org/abs/2401.01325) | Closest to the distance compression here: exact positions nearby, grouped positions far away, no tuning. |
| [Position Interpolation](https://arxiv.org/abs/2306.15595), [RiRoPE](https://arxiv.org/abs/2611.37952) | Rescaled positions with a short fine-tuning; reindexed positions built into the training of sparse attention. |
| [HeadMem](https://arxiv.org/abs/2611.41395) | Retrieval with the model's own attention heads. Tested here as an alternative at 524,288 tokens (see Evaluation), not part of the front end. |

## Repository layout

| Path | Content |
|---|---|
| `engine/` | C++ engine: page pool, eviction, SSD store, sessions, distance compression, query loop |
| `tatkv/` | Python front end: `read`, `ask`, BM25 retrieval |
| `tools/`, `examples/`, `tests/` | import libraries for the build, the example text, tests for the K rotation and for `verify.py` |
| `receipts/` | raw records, questions, scoring, `verify.py` |
| `docs/` | charts and the program that draws them |

## License

[MIT](LICENSE). The model files, llama.cpp (MIT) and the transcripts are not part of this repository and keep their own terms. *Created using Bonsai by Prism ML.*
