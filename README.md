# TAT-KV

**Paged KV cache on top of llama.cpp: 1M-token contexts with a 27B hybrid model on a 16 GB consumer GPU.**

![License: MIT](https://img.shields.io/badge/license-MIT-257de0) ![Platform: Windows 11, Linux](https://img.shields.io/badge/platform-Windows%2011%20%7C%20Linux-666666) ![Measured on: RX 9070 XT 16 GB](https://img.shields.io/badge/measured%20on-RX%209070%20XT%2016%20GB-f47230) ![Status: v0.2.2 research release](https://img.shields.io/badge/status-v0.2.2%20research%20release-666666)

The context is prefilled once through a fixed-size KV cache in VRAM. Older KV pages move to RAM and the SSD, while the model's recurrent layers carry state over the whole context. For each question, BM25 finds the best matching windows (192 tokens each, overlapping). The KV of the 64 best, together about 7,400 tokens, is copied back into VRAM; since v0.2, the text of the 8 best (about 1,000 tokens) is also read again before the question, and since v0.2.2 this text and the question are given [twice in a row](#the-message-twice-since-v022). The long context itself is never prefilled again.

<!-- headline:start -->
- **Decode at 1,048,576 tokens: 101 tok/s** on texts of up to 300 tokens, counted after the first token, with the defaults of v0.2 and the llama.cpp patch of this repository; 65 tok/s with the defaults and the unmodified release of llama.cpp, 40 tok/s with the settings of v0.1. The defaults use *relaxed* drafting, which also keeps some tokens that are not the first choice of the model. With strict drafting (greedy decoding) and the patch it was 84 tok/s
- **Far-context QA at 1,048,576 tokens: 91% (180/198) correct** on short questions with evidence in one place, with the defaults of v0.2: fetched KV plus the text of 8 windows. With the fetched KV alone it was 81% (160/198), or 80% (159/198) with the two-shot prompt of the pre-registered test. With KV fetch disabled, the two-shot prompt gave 5% (10/198)
- **TTFT 1.5 s** with the text of 8 windows, 0.3 s with the fetched KV alone (medians; time in the engine, without the search)
- **Peak VRAM: 8.83 GiB** while answering with the defaults of v0.2, 8.25 GiB for the prefill and with the settings of v0.1 (process, weights included)
- **Prefill: 1,048,576 tokens in 28 min 18 s** (618 tok/s), saved as a 19.7 GiB session that reopens after a restart
- **Plain RAG gives as many correct answers on these questions, without the prefill: 91% (181/198)**, with the text of the 8 best BM25 windows (about 1,000 tokens, median 0.8 s until the first token, without the search). On explanations with several facts and on questions about the text as a whole, plain RAG was better. See [When to use this, and when plain RAG](#when-to-use-this-and-when-plain-rag)
<!-- headline:end -->
- **`ask` gives its message twice since v0.2.2; the lines above are with the message once.** With the message twice, 75 instead of 56 of 120 questions with evidence in several places were right, and 182 of 198 with evidence in one place. Plain RAG gains as well (71 instead of 60 of the 120), so this is no advantage over it. The first token of these short answers came after 3.4 s instead of 1.4 s (medians, without the search); long texts were written at 106 tok/s. See [The message twice](#the-message-twice-since-v022)
- **No training, no fine-tuning, no change to the GGUF.** Ternary-Bonsai-2.5-27B: about 2 bits per weight (7 GiB), 16 attention layers and 48 recurrent layers
- **One PC:** Radeon RX 9070 XT 16 GB, Ryzen 7 7800X3D, 32 GB RAM, one NVMe SSD, Windows 11. Linux with an NVIDIA card works since v0.2.1, but that was [checked only once](#linux-and-nvidia-since-v021), with a short text on an L4

This is **not** full attention over 1M tokens, and it is **not** O(1) overall. VRAM is O(1); RAM + SSD and prefill time are O(T). Compared with plain RAG with a suitable prompt, no advantage in accuracy was found. On short questions, plain RAG with 8 windows also writes its first token sooner than `ask` with its defaults. `ask` answers in one line: it stops at the first line break. The long texts behind the decode speed were written without this stop. See [Limitations](#limitations) and [When to use this, and when plain RAG](#when-to-use-this-and-when-plain-rag).

![Peak VRAM by context length: 8.16 to 8.25 GiB with TAT-KV (measured), 10.2 GiB (measured) to 26.0 GiB (calculated) with the full KV in VRAM](docs/vram.png)

Memory of the process only, with the settings of v0.1, which v0.2 still uses for the prefill; the Windows desktop and other programs used another 2.7–3.5 GiB. Hollow points are calculated lower bounds.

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
| Decode throughput (answers of 9 tokens or more) | – | – | 39 tok/s | 39 tok/s |
| Engine time per short query, mean | – | – | 0.44 s | 0.45 s |
| State rollback after each query, mean | – | – | 0.11 s | 0.11 s |
| **Far-context QA accuracy** (two-shot prompt) | – | – | **81% (96/119)** | **80% (159/198)** |
| Same questions, KV fetch disabled | – | – | – | 5% (10/198) |
<!-- results:end -->

These are the results of v0.1: 512 page slots in VRAM for the prefill and for the answers, no drafting, and no text of the windows in the prompt. v0.2 prefills in the same way; `tatkv ask` now uses other settings, [measured below](#speed-tests-since-v02).

<details>
<summary><b>Notes on the table</b></summary>

- *Italic* values are calculated: the measured peak at 126,976 tokens plus 18 KiB of KV per additional token. Compute buffers also grow, so these are lower bounds. At 258,048 tokens the full KV may still fit on the card; this was not tried.
- Peak VRAM is the dedicated memory of the process, sampled with the Windows GPU counters. The process also used up to 0.19 GiB of shared (host) GPU memory. With the desktop included, the card peaked at 11.6 GiB at 126,976 tokens, 11.0 GiB in the longer runs and 13.6 GiB in the baseline run.
- KV cache type: Q4_0 for K and V. Offloaded pages are bit-exact copies.
- Where the offloaded pages were: in RAM up to 258,048 tokens; in RAM and then saved to the SSD at 524,288; on the SSD with a 5 GiB page cache in RAM at 1,048,576. The queries ran on the reopened sessions, with a page cache of 6 GiB (524,288) and 5 GiB (1,048,576).
- TTFT, engine time and rollback are means over the two-shot answers (143 questions at 524,288 tokens, 275 at 1,048,576): the far and near questions, and at 1,048,576 tokens also the 53 selected ones (see [Evaluation](#evaluation)). TTFT and engine time include copying the pages into VRAM. They exclude the BM25 lookup (the page lists were prepared before these runs; about 0.04 s per query at 1,048,576 tokens) and the rollback of the state after an answer. Through the front end of v0.1, with a 2 GiB page cache, six questions at 1,048,576 tokens took 0.8–0.9 s each, everything included.
- Decode throughput is the mean over the answers of 9 to 32 tokens: 8 of 143 at 524,288 tokens, 17 of 275 at 1,048,576. Most answers are shorter.
- "Start with a saved session" is the run time of the engine minus the time for the questions. Part of the model file may still have been in the file cache of Windows.

</details>

![Prefill throughput: 646, 643, 634 and 618 tok/s from 126,976 to 1,048,576 tokens. Far-context QA: 81% at 524,288 tokens, 80% at 1,048,576 tokens, 5% with KV fetch disabled](docs/prefill-and-accuracy.png)

Right: two-shot prompt, scored automatically. 119 of the 198 questions at 1,048,576 tokens are the ones from 524,288 tokens.

### What scales, and what does not

| Resource | With context length T | At 1,048,576 tokens |
|---|---|---|
| VRAM | **O(1)** | 40,960 KV cells (0.70 GiB): a pool of 512 pages, the last 4,096 tokens, and room for the question. `tatkv ask` in v0.2: 21,504 cells (0.37 GiB), with a pool of 208 pages. The peak of the process is higher there, because drafting needs memory too |
| RAM | page cache with a fixed limit, plus a retrieval index that is **O(T)** | 5 GiB page cache, about 0.8 GiB for the index |
| SSD | **O(T)** | 18 KiB of KV per token, 19.7 GiB per session (17.9 GiB of it is offloaded KV pages; the rest is the KV that was in VRAM, the average keys of each page for a search that `ask` does not use, and the recurrent state) |
| Prefill time | **O(T)** | 28 min, once per context |
| Query latency (settings of v0.1) | in the engine nearly flat from 524,288 to 1,048,576 tokens; the BM25 search is **O(T)** | 0.45 s in the engine; 0.8–0.9 s through the front end, search included (six questions) |

## How it works

1. **Prefill with eviction.** The KV is split into pages of 64 tokens (1.1 MiB). VRAM holds the last 4,096 tokens and a pool of 512 pages: the first 2 pages, a scaffold of 58 pages spread evenly over the context, and the most recent older pages. Every page that leaves the 4,096-token window is also written to RAM or the SSD. When the pool is full, its oldest pages make room; the first pages and the scaffold stay.
2. **Session save.** The KV and the recurrent state are written to a folder, with the tokens of the text, so a session survives a restart. It opens only with the model file it was saved with, and with the same llama.cpp libraries unless `--other-libraries` is given (checked at every start).
3. **Retrieval and page-in.** The query is matched against the text with BM25 over character 2- and 3-grams, in windows of 3 pages (192 tokens), one around every page. The 64 best windows partly overlap; together they are about 115 pages or 7,400 tokens, which are copied into VRAM. Since v0.2, the text of the 8 best windows is also put before the question, and the model reads it again; since v0.2.2, it reads this text and the question twice. After the answer, the state is rolled back, so every query starts from the same session.
4. **RoPE distance compression beyond the trained length.** The model was trained up to 262,144 tokens. In longer contexts, distances from the question of up to 65,536 tokens stay as they are. Larger ones, up to the start of the context, are mapped linearly into 65,536–131,072, page by page (tokens inside a page keep their spacing). This is applied to K when a page is loaded; the files on the SSD do not change.
5. **Fewer page slots and drafting while answering (since v0.2).** The time per token grows with the number of KV cells in use. `ask` therefore reopens the session with a pool of 208 page slots: 60 for the first pages and the scaffold, which always stay, and 148 that hold the most recent older pages until fetched pages replace them. The last 4,096 tokens have cells of their own, the other pages stay in RAM or on the SSD, and the recurrent state is the saved one. Up to 4 tokens are drafted ahead: copied from the prompt or from the answer so far when at least 3 tokens repeat, otherwise by the NextN head in the GGUF (multi-token prediction, MTP), which continues on its own drafts. The main model computes the next token and the drafts in one batch, as in the MTP drafting of llama.cpp. The drafts that are not kept are rolled back. The head sees only the prompt and the answer so far, not the context.
6. **Strict or relaxed drafting.** Strict: a drafted token is kept only if it is the most likely token of the main model. Relaxed: it is also kept if its probability is at least R times that of the most likely token. `--accept R` sets this (default 0.2, larger is stricter), and `--accept 0` switches to strict. Tokens with digits, kanji numerals or a percent sign are always strict. Relaxed drafting is faster, but it is no longer greedy decoding: the answer can differ from the one without drafting.
7. **A patch for llama.cpp** ([`llama.cpp-patch/`](llama.cpp-patch/), optional): faster ternary kernels for RDNA 4, combined GPU steps for the recurrent layers, recurrent states that are replayed instead of copied at a rollback, and all drafts of the NextN head in one graph, with a vocabulary cut to the tokens of the context and common ones. The engine also runs with the unmodified release, but slower.

The scaffold matters: in an early test with nothing kept from the far context, the model could no longer answer questions about the *nearby*, visible text either (0/3).

## Evaluation

**Data.** Transcripts of the Japanese Diet from October to December 2026. The far and near questions were written by an LLM (Gemini 4 Neon) from the transcripts, each with a short expected answer and the pages that contain it.

**Protocol.** The question list, the page lists, the scoring program and the cutoffs were fixed before each GPU run, with their SHA-256 written down (a local ledger, not a public registry). Greedy decoding (except for relaxed drafting), at most 32 new tokens, single-turn. Unless stated otherwise, TAT-KV ran with the settings of v0.1: 512 page slots, no drafting, no text of the windows. [`receipts/mark.py`](receipts/mark.py) scores the first non-empty line of each answer with fixed rules: the expected name, number or date must be there, and a second number with the same unit, another date, or another name listed beside it counts as wrong. The rules check the form, not the meaning.

**Terms.** *Far*: the evidence is more than 4,096 tokens before the end of the context. *Near*: it is inside them. *Selected*: 53 questions used during development; they do not count in the accuracy. Unless stated otherwise, the prompt contains two solved examples from the same transcripts (two-shot).

**Builds of llama.cpp.** Three builds of the same commit (release [`prism-b12220-41c86f7`](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12220-41c86f7)) were used:

- *Release package*: the download for Windows, unmodified.
- *Own build*: compiled with ROCm 7.1 from the same commit plus local changes: a faster ternary kernel for batches of 3 to 8 tokens (the patch contains a later version of it), a corrected assertion for drafts in one graph (also in the patch), and kernels for another ternary format that this model does not use.
- *Patched*: the same commit with the faster code of the [patch](llama.cpp-patch/) in this repository. The second and third speed tests, the code test and the explanations (all below) ran on a development version of it, which also contained diagnostics and trials; the check of the published build uses the patch as it is published.

TAT-KV ran on the own build unless a table or note says otherwise. Its faster kernel matters only for drafting: the prefill computes 128 tokens at once, and without drafting, an answer is computed one token at a time. This was checked. A text of 45,056 tokens was prefilled at 747 tok/s with our own build and at 746 tok/s with the release package, and the saved KV pages were identical. With the settings of v0.1, the release package wrote the 24 long texts of the second speed test (below) at 41.6 tok/s and our own build at 38.0 tok/s; 24 of the 24 texts were identical. Part of the difference is the newer engine: choosing a token took 0.2 ms instead of 1.4 ms. The rest, mostly llama.cpp, took 23.9 ms per token with the release package and 24.9 ms with our own build.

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
| Far, zero-shot chat template | 198 | 160 | 81% | 75–86% |
| Far, KV fetch disabled | 198 | 10 | 5% | 3–9% |
| Far, oracle pages only (upper reference, not usable in practice) | 198 | 167 | 84% | 79–89% |
| Near (last 4,096 tokens) | 24 | 20 | 83% | 64–93% |
| **524,288 tokens** | | | | |
| Far, held-out | 119 | 96 | 81% | 73–87% |
| Near (last 4,096 tokens) | 24 | 18 | 75% | 55–88% |
| Two-hop (evidence in two places) | 12 | 6 | 50% | 25–75% |

- **Retrieval:** all evidence pages were loaded for 112 of 119 far questions at 524,288 tokens, and for 190 of 198 at 1,048,576 tokens.
- **Fewer pages:** `fewer_places` in the receipts (8 passages of several pages, found with attention heads of the model and BM25 together) scored 82% (97/119) on the far questions at 524,288 tokens with 57 instead of 114 pages per question. The front end uses BM25 only.
- **Error analysis:** 17 of 23 wrong far answers at 524,288 tokens, and 31 of 39 at 1,048,576 tokens, were given with all evidence pages in VRAM. Why the model missed them is not established.
- **"KV fetch disabled" is not an empty cache.** The scaffold and the last 33,024 tokens stay in VRAM: the window of the most recent tokens and, in the slots meant for fetched pages, the pages before it. The evidence of 5 far questions lies there, and all of them were answered without fetching. For the other 193: 80% (155/193) with KV fetch, 3% (5/193) without.
- The CIs are Wilson intervals and assume independent questions. The 198 far questions come from only 17 meetings, often several from the same exchange, so treat the CIs as a rough guide.
<!-- details:end -->

**Re-scoring by an LLM.** Every far answer was also read by an LLM judge that did not see the automatic score (Gemini 4 Carbon, from the same model family as the question writer): one judgment per answer, in three batches ([`receipts/rescoring.json`](receipts/rescoring.json)). No answer that was scored as correct was judged wrong. If its borderline answers count as wrong, the judge's total at 1,048,576 tokens is below the cutoff of 159.

<!-- rescoring:start -->
| Two-shot prompt | Automatic score | Judge: correct | Judge: borderline | Judge: wrong |
|---|---|---:|---:|---:|
| 1,048,576 tokens | correct (159) | 152 | 7 | 0 |
| 1,048,576 tokens | wrong (39) | 1 | 4 | 34 |
| 524,288 tokens | correct (96) | 93 | 3 | 0 |
| 524,288 tokens | wrong (23) | 0 | 4 | 19 |

- Borderline answers all counted as wrong: 77% (153/198) at 1,048,576 tokens and 78% (93/119) at 524,288. All counted as correct: 83% (164/198) and 84% (100/119).
- Chat template at 1,048,576 tokens: 77% (152/198) to 84% (167/198).
- The judge flagged 38 of the 198 questions as possibly answerable from general knowledge. With KV fetch disabled, the model got 2 of these right. Without them, the main result is 81% (130/160).
<!-- rescoring:end -->

### Speed tests (since v0.2)

Three tests on the saved session of 1,048,576 tokens looked for faster settings than those of v0.1. In each run, the engine answered the 222 far and near questions (chat template, KV of 64 windows) and wrote *long texts* of at most 300 tokens about topics of far questions: 12 topics in the first test, these and 12 new ones in the second, and those 12 new ones and another 12, each written twice, in the third. The windows had been searched beforehand. Only the last two rows of the table are from the published build, with the 222 questions asked through `tatkv ask`.

*Drafted* tokens are guessed ahead and checked by the main model in one batch (speculative decoding). *Strict*: a draft is kept only if it is the first choice of the model. *Relaxed*: it is also kept if its probability is at least 0.2 times that of the first choice. *Own build*, *patched* and *release package* are the [builds of llama.cpp](#evaluation).

<!-- speed:start -->
| Settings while answering, 1,048,576 tokens | llama.cpp | Decode (long texts) | Far questions | Near questions | TTFT in the engine, median | Peak VRAM (process) | Topics with a text stuck in a repetition loop |
|---|---|---:|---:|---:|---:|---:|---:|
| 512 page slots, no drafting (v0.1) | own build | 40.1 and 37.0 tok/s | 160/198 | 22/24 | 0.30 s | 8.24 GiB | 2 of 24 |
| The same, plus the text of 8 windows | own build | not measured | 180/198 | 18/24 | 1.68 s | – | – |
| 256 page slots, 2 tokens drafted, strict | own build | 60.3 tok/s | 159/198 | 22/24 | 0.27 s | 8.59 GiB | 0 of 12 |
| 208 page slots, 4 tokens drafted, strict | patched | 84.0 tok/s | 161/198 | 21/24 | 0.29 s | 8.83 GiB | 0 of 24 |
| 208 page slots, 4 tokens drafted, relaxed | patched | 103.9 tok/s | 160/198 | 20/24 | 0.29 s | 8.82 GiB | 0 of 24 |
| **The same, plus the text of 8 windows (defaults of v0.2)** | patched | **101.0 tok/s** | 180/198 | 18/24 | 1.54 s | 8.83 GiB | 0 of 24 |
| Check of the published build, defaults of v0.2 | patched | 104.9 tok/s | 180/198 | 19/24 | 1.37 s | 8.61 GiB | 0 of 24 |
| Check of the published build, defaults of v0.2 | release package | 64.8 tok/s | 180/198 | 19/24 | 1.44 s | 8.67 GiB | 0 of 24 |
<!-- speed:end -->

![Decode at 1,048,576 tokens: 40 tok/s with the settings of v0.1, 65 with the defaults of v0.2 and the release package of llama.cpp, 84 with the patch and strict drafting, 101 with the patch and the defaults. Far questions right: 81, 91, 81 and 91%, plain RAG 91%](docs/decode.png)

- **Decode** counts the tokens of the long texts after the first one, divided by the time after the first token. TTFT and the opening of the session are not included. Texts that got stuck in a repetition loop are left out, because repetitions are easy to draft. In the second test, the speed counts only the 12 new topics: the settings had been tuned on the others. The last column counts all topics of a test. The row of v0.1 gives the speeds of the first two tests; its other columns are from the second.
- **Compared with v0.1.** The defaults of v0.2 got more far questions right than v0.1 as it was released (180 instead of 160) but fewer near ones (18 instead of 22). The first token comes later (median 1.54 s instead of 0.30 s), and a short answer takes longer as a whole (mean 1.63 s instead of 0.41 s).
- **The long texts are often broken, with every setting.** Two LLM judges read them in pairs without knowing the settings, and marked repetitions, sentences without meaning, and contradictions. In the second test, both marked 14 of the 24 texts with the settings of v0.1, and 9 with relaxed drafting. In a second reading, of the 12 topics that the second and third tests share, both marked 4 of the texts written without the text of the windows, and 6 of those written with it (otherwise the defaults of v0.2). The last column of the table counts only the worst case, a text that repeats the same words over and over. The judges did not see the transcripts, so this says nothing about the facts.
- **Relaxed drafting changes what is written.** In the long texts of the third test, 7.7% of the tokens were not the first choice of the model. Only tokens with numbers are always checked strictly; names and negations are not.
- **Accuracy without the text of the windows.** In the second test, the relaxed setting without text got 8 far questions right that v0.1 got wrong, and 8 the other way round (difference +0.0 points, 95% CI -4.3 to +4.3). This does not prove equal quality, and all of these questions had been used in earlier runs.
- **Near questions.** 22 of the 24 near questions were right with the settings of v0.1, 20 with relaxed drafting, and 18 with the text of 8 windows, no matter whether the other settings were those of v0.1 or of v0.2. In these tests the text came only from the part of the context before the last 4,096 tokens, so it never contained the answer to a near question. The front end chooses it from the whole context: there, 19 of the 24 were right with the patch and 19 with the release package (last rows of the table), still fewer than with v0.1.

<details>
<summary><b>More about the speed tests: cutoffs, single runs, memory, the published build</b></summary>

- **Cutoffs, fixed before each test:** at most 4 far and 2 near questions fewer, a median TTFT at most 0.10 s longer, and at most 9.5 GiB of VRAM; in the first test at least 1.10 times the throughput of v0.1, in the second and third at least 100 tok/s and at most 2 more texts stuck in a repetition loop. The first two tests were compared with the settings of v0.1. The third was compared with the settings of v0.1 plus the same text of 8 windows (second row: 180 far and 18 near questions right, TTFT 1.68 s). In this comparison the defaults of v0.2 met all cutoffs, but the 100 tok/s only just. Against v0.1 itself, they would have missed two: 4 near questions fewer, and a TTFT 1.2 s longer. Strict drafting missed the 100 tok/s and met the others.
- **Same prompt, other settings.** With the text of 8 windows, 3 far questions were right only with the defaults of v0.2, and 3 only with the same prompt and the settings of v0.1 (180 and 180 of 198 right, 95% CI of the difference -3.0 to +3.0 points).
- **First test** (own build): page slots and drafting separately. 11 of the 12 topics were free of repetition loops in every run, and only these count. A second run with the settings of v0.1 at the end gave 40.1 tok/s and the same texts. With 512 page slots and 2 drafted tokens it was 49.5 tok/s, with 256 page slots and no drafting 45.2.
- **Second test** (patched, the settings of v0.1 on the own build): two runs with the same relaxed settings gave 104.0 and 103.7 tok/s and the same texts. With the 12 topics of the first test included, the speeds are 38.0 (v0.1), 84.0 (strict) and 102.4 tok/s (relaxed).
- **Third test** (patched, the defaults of v0.2): the first pass over the 24 topics gave 101.9, the second 100.1 tok/s, with the same texts. 45% of the drafted tokens were kept, and one batch of the main model gave 2.8 tokens on average.
- **Memory.** Drafting 2 tokens takes about 0.7 GiB of VRAM: 8.24 GiB without and 8.93 with drafting at 512 page slots, 7.90 and 8.59 at 256. With 208 page slots, 4 tokens drafted and the patch, the peak was 8.83 GiB; its parts were not measured separately.
- **Short answers gain little** from drafting, because most of their time is TTFT: without the text of the windows, the mean engine time went from 0.41 to 0.38 s per answer. With the text it is longer, because the text is computed before the first token.
- **Check of the published build** (last two rows): the third test again with an engine built with the steps [below](#quickstart), once with the patched llama.cpp and once with the release package. The questions went through `tatkv ask`. For the long texts, a test program gave the engine the prompts of the third test and the settings of `ask`, but without its stop at the first line break. For 26 of the 222 questions the prompt differs from the third test, because `ask` also looks for text windows in the last 4,096 tokens. With the patch, 196 of the other 196 answers and 48 of the 48 long texts were identical to the third test. With the release package, which wrote every long text only once, 192 of these 196 answers and 0 of the 24 long texts were identical. Other texts are expected here: without the patch, the NextN head drafts from the whole vocabulary instead of a part of it, and relaxed drafting keeps every draft that is likely enough. Through the front end, a short question took 1.9 s (median) from the question to the end of the answer. This is the second run of the check. The first run gave the same texts, but only at 94.2 tok/s with the patch and 61.3 tok/s with the release package: the engine is compiled for AVX2 here, and chose each token in a plain loop over the whole vocabulary, which took 1.1 ms; the engine of the third test used AVX-512. The published engine now picks vector code for the CPU at run time (0.2 ms), and everything was measured again.
- **Not measured:** other texts, context lengths and cards.

</details>

### Code with the long context open

Do short, unrelated tasks still work with the session of 1,048,576 tokens open? The engine got the Python tasks of HumanEval+ directly, with no KV fetched and no text of the windows. (`tatkv ask` always fetches some KV and adds text by default; this was not tested with code.) For comparison, `llama-server` from the same patched source solved them from an empty context (`-c 12288`). One answer per task, at most 768 tokens, temperature 0, scored with evalplus 0.3.1.

<!-- code:start -->
| HumanEval+, 164 tasks | Original tests | Plus tests | Decode (not comparable) |
|---|---:|---:|---:|
| TAT-KV, 1,048,576 tokens open, relaxed | 145 (88%) | 138 (84%) | 173 tok/s |
| TAT-KV, 1,048,576 tokens open, strict | 144 (88%) | 138 (84%) | 165 tok/s |
| `llama-server`, empty context, strict | 150 (91%) | 142 (87%) | 136 tok/s |
<!-- code:end -->

With the Plus tests, TAT-KV solved 138 of the 164 tasks with relaxed and 138 with strict drafting, `llama-server` 142 (two-sided sign tests: p = 0.54 and 0.45). With the original tests it was 145, 144 and 150 (p = 0.30 and 0.18). No difference could be shown, but a loss of several points is not excluded either: with the Plus tests, the difference from `llama-server` was -2.4 points with relaxed (95% CI -8.7 to +3.6) and -2.4 with strict drafting (-7.8 to +2.6). The speeds are not comparable: TAT-KV drafted 4 tokens per batch, also by copying from the prompt or the answer so far (Q4_0 KV), the server drafted 2 with the NextN head alone (F16 KV). Questions about the code of a repository were not tested.

### Linux and NVIDIA (since v0.2.1)

The engine and the front end also run on Linux, and there with the CUDA package of the same llama.cpp release. This was checked in one run on a rented machine with an NVIDIA L4 (24 GB, driver 580.82.07, Ubuntu 24.04.5 LTS, g++ 13.3.0, CUDA 12.4 package). A made-up English text was prefilled, saved, and reopened twice for the same three questions.

<!-- nvidia:start -->
| One run on an NVIDIA L4 (24 GB), text of 8,128 tokens | Prefill | `ask --draft 0` | `ask`, defaults |
|---|---:|---:|---:|
| Right answers | – | 3 of 3 | 3 of 3 |
| Time in the engine | 14.3 s (570 tok/s) | 1.4–1.5 s per question | 1.4–1.7 s per question |
| Whole time, asked without a pause | – | 1.5–2.4 s per question | 1.7–2.3 s per question |
| Peak VRAM (whole card) | 7.1 GiB | 7.2 GiB | 8.1 GiB |
| Reopened session identical to the saved one | – | yes | yes |
<!-- nvidia:end -->

This shows that the program works there, and nothing more. The answers have only 3 to 8 tokens, so they say little about speed, and three questions say nothing about accuracy. The whole time also includes the search and, from the second question on, the rollback of the state after the answer before. The session was a small one: 80 page slots and a window of 8 pages, so that 39 of the 127 pages had to leave the VRAM. No longer text was tried. Not tried at all: cards with 16 GB, other generations of NVIDIA cards, NVIDIA on Windows, and Radeon on Linux. All other numbers in this file come from the PC with the Radeon.

### Compared with plain RAG

The simpler alternative: find the windows with the same BM25 search, and let `llama-server` (release package) read only their text, from an empty cache. Same model file, questions and scoring. No session and no prefill of the whole context are needed. "TAT-KV" in the notes means the primary result: two-shot prompt, settings of v0.1.

<!-- rag:start -->
| 1,048,576 tokens, the 198 far questions | Prompt tokens per query | Time to first token, mean (without the search) | Correct | 95% CI | 53 selected questions |
|---|---:|---:|---:|---:|---:|
| **TAT-KV**, KV of 64 windows, two-shot (primary result) | 116 | 0.34 s | 159/198 (80%) | 74–85% | 42/53 |
| TAT-KV, KV of 64 windows, chat template | 81 | 0.30 s | 160/198 (81%) | 75–86% | 41/53 |
| **Plain RAG**, text of 8 windows, chat template | 1,044 | 0.82 s | 181/198 (91%) | 87–95% | 33/53 |
| Plain RAG, text of 3 windows, chat template | 454 | 0.38 s | 165/198 (83%) | 78–88% | 31/53 |
| Plain RAG, text of the same 64 windows, two-shot | 7,514 | 6.02 s | 179/198 (90%) | 85–94% | 45/53 |
| Plain RAG, text of 8 windows, two-shot (first measurement, see the notes) | 1,079 | 0.85 s | 142/198 (72%) | 65–78% | 32/53 |
| Text of the evidence pages and up to 2 neighboring pages on each side, chat template (upper reference) | 444 | 0.37 s | 195/198 (98%) | 96–99% | 53/53 |
| TAT-KV, KV of 64 windows and text of 3, two-shot (experiment) | 490 | 0.91 s | 170/198 (86%) | 80–90% | 45/53 |
| TAT-KV, KV of 64 windows and text of 8, chat template (settings of v0.1, prompt of v0.2) | 1,045 | 1.83 s | 180/198 (91%) | 86–94% | 41/53 |

- **8 windows of text beat the paged KV:** 29 questions were answered correctly only by RAG, 7 only by TAT-KV (two-sided sign test, p = 0.0006 after Holm correction for 2 comparisons). With 3 windows no difference could be shown (24 vs 18, p = 0.44; difference +3.0 points, 95% CI -3.5 to +9.6, not corrected). TAT-KV is the two-shot result here, RAG used the chat template.
- **Adding the same 8 windows of text to the saved context showed no significant advantage over plain RAG.** With the 1M-token session open and the KV of 64 windows fetched, the prompt of plain RAG gave 180 of 198, plain RAG alone 181. 4 questions were answered correctly only with the session, 5 only without it (two-sided sign test, p = 1.0; difference -0.5 points, 95% CI -4.0 to +2.9). Mean engine time to first token was 1.83 s. The RAG server reported 0.82 s of prompt processing. The two runs also differ in the KV type (Q4_0 and F16) and in the program, so this compares the complete setups. It was measured after the RAG results were known.
<!-- rag:end -->

<details>
<summary><b>More about this comparison</b></summary>

<!-- ragnotes:start -->
- **The same 64 windows as text also beat their KV:** 27 vs 7 (both two-shot), p = 0.0033 (Holm, 4 comparisons).
- **Finding the pages is not enough.** 31 of the 39 wrong answers of TAT-KV were given although all evidence pages had been loaded. Given the text of the evidence pages and up to two neighboring pages on each side, the model answered 195 of 198 with the chat template; given only the KV of the same pages, 167 with the two-shot prompt. The cause is not established.
- **With the two-shot prompt, fetched KV helped when it was added to 3 windows of text.** With the session open and the text of 3 windows in front of the question, the model got 156 right without fetched KV and 170 with it (p = 0.02, Holm). Whether 170 is better than the primary result could not be shown (p = 0.053). Plain RAG with 3 windows got 165 with the chat template.
- **The short RAG prompts were changed and measured again.** The first measurement used the two-shot prompt of TAT-KV: 142 of 198 correct with 8 windows and 125 with 3, but 41 and 55 of the answers were empty. After that result was known, the prompt was changed to the chat template, and the same questions were measured again: 181 and 165 correct, none empty. The wording and the tests were fixed before the second run. RAG with 64 windows was not measured with the chat template.
- **The 53 selected questions are development questions; the score on them is not a measure of accuracy.** They were chosen because the model had answered them correctly with the full KV at 126,976 tokens. Their evidence is harder to find with BM25: it is complete in the 8 best windows for 33 of them, and in the 64 best for 47. TAT-KV got 42 right, RAG with 8 windows 33, and RAG with 64 windows 45.
<!-- ragnotes:end -->
- **Limits of the comparison.** The two programs measure the time to first token differently (`prompt_ms` of the server, and the engine's own timer, which includes the copying of the pages), and neither includes the search. The server ran with a context of 12,288 tokens and an F16 KV cache. Its peak VRAM was 8.05 GiB. All of this is for short, single-fact questions with one search method, on one text and one model.

</details>

#### Questions with evidence in two to five places

160 more questions have their evidence in two to five places of the 1,048,576 tokens. They ask for a fact that is reached through another passage, for something that two passages share, for a complete list, or for a change or a difference. The rules were fixed beforehand. The best form of each side was chosen on 40 of these questions, and the two were compared once on the other 120. All prompts use the chat template. TAT-KV ran with the settings of v0.1, plain RAG on the release package. The searches combine BM25 with a 0.6B embedding model (Qwen3-Embedding-0.6B), except where the table says BM25 only. The front end of this repository has only BM25; TAT-KV was not measured with BM25 alone on these questions.

<!-- several:start -->
| 1,048,576 tokens, 120 questions with evidence in 2 to 5 places | Prompt tokens per query | Time to first token, mean (with the search) | All evidence found | Correct | 95% CI |
|---|---:|---:|---:|---:|---:|
| **TAT-KV, KV of 64 windows and text of 8** (chosen) | 1,135 | 2.28 s | 104/120 | 42/120 (35%) | 27–44% |
| TAT-KV, KV of 64 windows | 134 | 0.64 s | 104/120 | 29/120 (24%) | 17–33% |
| **Plain RAG, text of 64 windows** (chosen) | 7,253 | 6.07 s | 104/120 | 51/120 (42%) | 34–51% |
| Plain RAG, two searches, text of 8 windows each | 3,812 | 3.55 s | 56/120 | 47/120 (39%) | 31–48% |
| Plain RAG, text of 8 windows | 1,134 | 1.17 s | 46/120 | 38/120 (32%) | 24–40% |
| Reference: plain RAG, text of 8 windows, BM25 only | 1,048 | 0.90 s | 52/120 | 53/120 (44%) | 36–53% |
| Reference: `llama-server`, text of the evidence pages and their neighbors | 918 | 0.73 s | 120/120 | 79/120 (66%) | 57–74% |
| Reference: TAT-KV, the same text, no KV fetched | 919 | 1.44 s | 120/120 | 52/120 (43%) | 35–52% |
| Reference: TAT-KV, KV of the same pages | 134 | 0.25 s | 120/120 | 36/120 (30%) | 23–39% |
| Reference: `llama-server`, the question alone | 133 | 0.14 s | 0/120 | 4/120 (3%) | 1–8% |
<!-- several:end -->

TAT-KV got 42 and plain RAG 51 of the 120 right: no difference could be shown (10 right only with TAT-KV, 19 only with plain RAG, two-sided sign test, p = 0.14; difference -7.5 points, 95% CI -16.6 to +1.4). Plain RAG with BM25 alone and 8 windows got 53, with the first token after 0.90 s; it was planned as a reference, not as a form to choose. With two searches, the model reads 8 windows, writes a second query, and answers from the text of both; tokens and time are those of both prompts together. **On these questions, reading was worse with the session open:** from the text of the evidence alone, `llama-server` answered 79 of 120 correctly (first token after 0.73 s); from the same text with the session of 1,048,576 tokens open, TAT-KV answered 52 (1.44 s). The cause was not isolated. With [the message twice](#the-message-twice-since-v022), both get better and the gap stays. The questions were written and checked by LLMs (Gemini 4) on the same transcripts, and 32 of the 120 can also be answered when one of the places is missing.

#### Explanations with several facts

45 prompts ask for 210 facts in all, four to six each, from at least three places, for example what was decided, how much it costs and who said it. Both sides used the same combined search as above, the patched llama.cpp and strict drafting: TAT-KV with 208 page slots, 4 drafted tokens and Q4_0 KV, `llama-server` with 2 drafted tokens and F16 KV. They wrote the whole text at once (at most 720 tokens), or *in sections*: first an outline from the prompt alone, then one search and one section per point (at most 6 sections of 120 tokens). That plain RAG reads 64 windows had been chosen beforehand, on other topics.

<!-- explanations:start -->
| 45 prompts that ask for 210 facts | Facts right | Time to first token, median (with the search) | Time for the whole text, median | Texts stuck in a repetition loop |
|---|---:|---:|---:|---:|
| TAT-KV, KV of 64 windows and text of 8, all at once | 165/210 (79%) | 2.3 s | 4.8 s | 5 of 45 |
| TAT-KV, KV of 64 windows and text of 8, in sections | 173/210 (82%) | 3.3 s | 11.3 s | 0 of 45 |
| Plain RAG, text of 64 windows, all at once | 192/210 (91%) | 6.4 s | 8.9 s | 0 of 45 |
| Plain RAG, text of 64 windows, in sections | 190/210 (90%) | 7.6 s | 32.8 s | 0 of 45 |
| TAT-KV, KV of 8 windows, all at once | 104/210 (50%) | 0.7 s | 3.9 s | 7 of 45 |
| TAT-KV, KV of 64 windows and text of 8, all at once, message twice | 177/210 (84%) | 4.9 s | 8.1 s | 0 of 45 |
<!-- explanations:end -->

The comparison that was planned: written in sections, TAT-KV got 173 and plain RAG 190 of the 210 facts right (exact permutation test over the prompts, p = 0.004). All at once, it was 165 and 192 (p = 0.00007). All at once with the message twice (measured later), TAT-KV got 177 facts, and none of the 45 texts got stuck (message once: 165 and 5). A gain in facts over the message once could not be shown (p = 0.10), and plain RAG stays ahead. Writing in sections stopped the repetitions of TAT-KV, but took longer. In sections, the time to first token also includes the outline. The score only checks whether each name, number or date is in the text, not whether the rest is right.

#### Questions about the text as a whole

Questions that no single passage answers: how something changed, all cases of something, the main lines, or whether the text says something at all. There are two sets of 30. In each, 20 are about the transcripts and 10 about two annual reports of the Japanese environment ministry (452,608 tokens, a session of their own). For these 60 questions, 489 key points of complete answers had been written down beforehand, and a program had found the quotes behind each of them in the text. Both sides used the combined search and the patched llama.cpp, got their message once, and wrote at most 700 tokens: TAT-KV with relaxed drafting as in v0.2, but with 512 page slots, `llama-server` with strict drafting and a context that holds the whole prompt (16,384 to 32,768 tokens). Two LLM judges, the first Claude Sonnet, the second Gemini 4, marked which key points an answer covers, and counted statements that contradict them, without knowing how an answer had been written. Percentages are means over the questions of a set, so every question counts the same; intervals and p values are those of the first judge. The questions and the key points come from an LLM as well (Gemini 4). The main comparisons were fixed beforehand. The second set was written after the first results, in the same way but on other topics, to test whether missing headings explain the gap.

<!-- whole:start -->
| Key points covered (mean over the questions) | First judge | First judge, only transcripts (1,048,576 tokens) | First judge, only annual reports (452,608 tokens) | Second judge | Wrong statements, total (first / second judge) |
|---|---:|---:|---:|---:|---:|
| **First set** |  |  |  |  |  |
| TAT-KV: KV of 64 windows and text of 8 | 24% | 17% | 37% | 19% | 43 / 44 |
| TAT-KV without the fetched KV: text of 8 | 15% | 12% | 22% | 11% | 46 / 43 |
| `llama-server`, empty context: text of 8 | 14% | 13% | 16% | 8% | 48 / 41 |
| Plain RAG: text of 64 windows | 38% | 35% | 45% | 29% | 29 / 29 |
| **Second set** |  |  |  |  |  |
| TAT-KV: KV of 64 windows and text of 8 | 17% | 14% | 22% | 15% | 67 / 54 |
| Plain RAG: text of 64 windows | 36% | 31% | 46% | 34% | 35 / 29 |
| Plain RAG with the headings of the 8 best windows only | 36% | 31% | 46% | 30% | 30 / 27 |
<!-- whole:end -->

Both sides are far from complete answers.

- **Plain RAG was better in both sets.** In the first set, plain RAG with the text of all 64 windows covered 14.5 points more than TAT-KV (95% CI 7.3 to 21.7, p < 0.001; second judge: 10.3). In the second set, it covered 19.5 points more (95% CI 12.0 to 26.9, p < 0.001; second judge: 19.2). TAT-KV also made more statements that contradict the key points: 43 and 44 in the first set (first and second judge), plain RAG 29 and 29; in the second set 67 and 54, plain RAG 35 and 29.
- **It is open whether TAT-KV adds anything to the text of the 8 windows here.** In the first set, TAT-KV covered 9.7 percentage points more of the key points than the text of the 8 windows alone in an empty context (95% CI 2.9 to 16.5, p = 0.005; second judge: 10.7). Compared with the same prompt in the open session without the fetched KV, it was 8.6 points (95% CI 1.9 to 15.2, p = 0.011; second judge: 7.8). In the second set (a later marking, described below), no gain over the text of the 8 windows alone in an empty context could be shown: +0.8 points (95% CI -4.2 to +5.8, p = 0.793; second judge: +0.0). The open session without the fetched KV was not measured in that set.

Where the gap comes from was tested in four steps from plain RAG to TAT-KV. In plain RAG, one message contains the text of the 64 windows and the question.

1. `llama-server` reads the 64 windows first, before the message starts. The message then contains the text of the 8 best ones once more and the question, as in TAT-KV.
2. In the 64 windows before the message, headings and separators are left out, so that only raw tokens of the file remain, as in the KV pages. The 8 windows in the message keep theirs. A heading names the document that a window comes from: meeting and date, or year and chapter. KV pages have none, because they hold only what the file says at that place, and the transcripts had been joined without names and dates.
3. The TAT-KV engine reads the same tokens into a session of their own (5,824 to 9,344 tokens) and answers with the saved and restored KV of all of them.
4. The KV of the same windows comes from the session of the whole text. This is TAT-KV.

<!-- steps:start -->
| Difference in key points covered, in percentage points (95% CI) | First set | Second judge | Second set | Second judge |
|---|---:|---:|---:|---:|
| Plain RAG instead of TAT-KV | +14.5 (+7.3 to +21.7) | +10.3 | +19.5 (+12.0 to +26.9) | +19.2 |
| Step 1: all 64 windows in one message, not before it with 8 of them again in it | +3.1 (-2.1 to +8.2) | +3.3 | +5.7 (+0.8 to +10.6) | +5.4 |
| Step 2: the windows before the message with headings and separators, not only raw tokens | +8.7 (+2.7 to +14.7) | +5.7 | +0.1 (-3.6 to +3.8) | +0.4 |
| Step 3: raw tokens in `llama-server`, not saved and restored KV | -0.2 (-4.6 to +4.3) | -1.6 | +1.8 (-1.9 to +5.5) | +2.2 |
| Step 4: this KV from a short session, not from the long one | +2.9 (-3.2 to +9.0) | +2.9 | +13.0 (+5.4 to +20.5) | +12.7 |
| TAT-KV instead of the text of the 8 windows alone in an empty context | +9.7 (+2.9 to +16.5) | +10.7 | +0.8 (-4.2 to +5.8) | +0.0 |
<!-- steps:end -->

Positive numbers mean more key points with the form named first; the intervals are those of the first judge. In the second set, the first row comes from the same marking as the table above, and the other rows from a later marking with more forms, in which TAT-KV was marked again. In step 1, only the 8 best windows had headings there, on both sides: the 64 windows before the message had separators only. Step 2 compares all headings and separators with raw tokens, as in the first set. The steps of the second set therefore do not join up, and they do not add up to the first row. The link between steps 1 and 3 is separators alone instead of raw tokens (-2.0 points, 95% CI -6.2 to +2.3, p = 0.357; second judge: -4.6). This comparison and steps 1, 3 and 4 were the main ones of that marking. After the correction for these four comparisons (Holm), only step 4 was clear (p = 0.002; step 1: p = 0.070).

- **Headings and separators helped in the first set; in the second, no effect could be shown.** In the first set, step 2 was the largest one (+8.7 points, p = 0.003; second judge: +5.7, p = 0.061). In the second set, no difference could be shown for it (+0.1 points, p = 0.972). The same holds for the headings inside the message (rows of the first table): plain RAG with all of them covered 0.4 points more than with those of the 8 best windows only (95% CI -5.4 to 6.1, p = 0.904; second judge: 3.7).
- **The long session made the largest difference in the second set; in the first, no effect could be shown.** In the second set, step 4 was the largest one (+13.0 points, p < 0.001; second judge: +12.7, p < 0.001); in the first, no difference could be shown for it (+2.9 points, p = 0.337). What exactly matters in it (the KV itself, the recurrent state, the distances, the other pages in the cache) was not separated.
- **Saving and restoring the KV (step 3) made no difference that could be shown** in either set.

### The message twice (since v0.2.2)

`ask` puts the text of the 8 best windows, the instruction and the question into one message. Since v0.2.2 it gives this message twice in a row, word for word; `--text-copies 1` gives it once. That a repeated prompt helps language models is known ([Prompt Repetition](https://arxiv.org/abs/2512.14982)), and recurrent ones in particular ([Just Read Twice](https://arxiv.org/abs/2407.05483)). Here it was tested on the [questions with evidence in several places](#questions-with-evidence-in-two-to-five-places), after several ways of asking had been compared on the 40 questions for choosing. The rules were fixed beforehand. "Only the text of the evidence" means that no search takes part: the right pages and their neighbors are in the prompt, and no KV is fetched.

<!-- twice:start -->
| 1,048,576 tokens, 120 questions with evidence in 2 to 5 places | Message once | Message twice | Right only once / only twice | Two-sided sign test, uncorrected |
|---|---:|---:|---:|---:|
| **`tatkv ask` (BM25), 208 page slots** (default) | 56 (47%) | 75 (62%) | 4 / 23 | p = 0.0003 |
| TAT-KV, only the text of the evidence, 208 page slots | 60 (50%) | 83 (69%) | 3 / 26 | p < 0.0001 |
| `tatkv ask` (BM25), 512 page slots | 63 (52%) | 74 (62%) | 6 / 17 | p = 0.0347 |
| TAT-KV, only the text of the evidence, 512 page slots | 71 (59%) | 80 (67%) | 6 / 15 | p = 0.0784 |
| Plain RAG, text of 8 windows (BM25) | 60 (50%) | 71 (59%) | 2 / 13 | p = 0.0074 |
| `llama-server`, empty context, only the text of the evidence | 84 (70%) | 103 (86%) | 2 / 21 | p < 0.0001 |
<!-- twice:end -->

With the message once, `tatkv ask` answered 56 of the 120 questions with evidence in several places correctly, and 75 with the message twice (two-sided sign test, p = 0.0003); from only the text of the evidence it was 60 and 83 (p < 0.0001). On 35 more questions that had not been used in any run before, `tatkv ask` went from 16 to 19, and with only the text of the evidence it was 13 and 22; plain RAG with the message twice got 18.

- **The gap to an empty context stays.** The same change also helps without a long context, so the gap stays: `llama-server` went from 84 to 103 with the text of the evidence. Why a long context makes the reading worse was not found out completely.
- **Page slots.** Slots without a fetched page keep the most recent pages of the text, so their number matters without fetched KV, too. With the message once and only the text of the evidence, the 208 page slots of v0.2 were worse than the 512 of v0.1 (60 instead of 71 right, p = 0.0127; `tatkv ask`: 56 and 63). With the message twice, this loss was not seen (83 and 80; `tatkv ask`: 75 and 74).
- **Plain RAG gains too.** Plain RAG with the message twice got 71; no difference to `ask` could be shown (14 right only with plain RAG, 18 only with `ask`, p = 0.5966).
- **Check of the published build** with the patch: the questions of the third [speed test](#speed-tests-since-v02) through `tatkv ask`, and its long texts with the settings of `ask`, but without its stop at the first line break. With the defaults of v0.2.2, 182 of the 198 far and 21 of the 24 near questions were right (with v0.2: 180 and 19), and none of the 24 long texts got stuck in a repetition loop. With the release package instead of the patched build, it was 181 and 21, and none of the 24 long texts got stuck.
- **The price is time.** The prompt is almost twice as long: the first token came after 3.4 s instead of 1.4 s (medians), and a short question took 4.1 s instead of 1.9 s. The 24 long texts were written at 106.4 tok/s with the message twice and at 101.9 tok/s with the message once.

### When to use this, and when plain RAG

- **Plain RAG, if a search can find the passages.** With the chat template, no comparison here showed an advantage of TAT-KV over it. It needs no prefill of the whole context and no session of 19.7 GiB, and its long texts did not get stuck. The llama.cpp patch also works with `llama-server`.
- **TAT-KV, to study how far a paged KV cache goes on one consumer GPU,** or as a base for work on long contexts. As a tool for finding facts it has no advantage here: it needs 28 minutes of prefill and 19.7 GiB on the SSD, and no kind of question was found on which its answers could be shown to be more accurate than those of plain RAG. Only the recurrent layers carry state over the whole context, and that alone does not answer questions: without fetched KV, only 5% (10/198) of the far questions were answered correctly.
- **The full KV in VRAM, if the text is short enough** (tested here with 126,976 tokens). An ordinary llama.cpp then sees the whole text, and nothing has to be paged or searched.

<details>
<summary><b>How much is lost as the context grows (53 selected questions, teacher-forced)</b></summary>

A question counts here only if every token of the expected answer is the model's first choice, which is stricter than scoring a freely written answer: at 1,048,576 tokens, 42 of the 53 were answered correctly in free answers with the two-shot prompt, and 39 by this count. The 53 questions were selected *because* they passed this count with the full KV at 126,976 tokens (in an earlier test program) and failed it with the far part of the context hidden, and they were reused during development. They show what is lost when the same text grows. **This is not a measure of accuracy.** The prompt is two-shot, with the settings of v0.1. The distance to the evidence grows with the length, and RoPE distance compression is used at 524,288 and 1,048,576 tokens only.

<!-- lengths:start -->
| Context length (tokens) | 126,976 | 258,048 | 524,288 | 1,048,576 |
|---|---:|---:|---:|---:|
| KV fetch enabled | 48/53 | 39/53 | 41/53 | 39/53 |
| KV fetch disabled | 15/53 | 0/53 | 0/53 | – |
| KV fetch enabled, no RoPE distance compression | – | – | 28/53 | – |
<!-- lengths:end -->

At 126,976 tokens the VRAM slots still hold roughly the last quarter of the context, so some answers are visible even with KV fetch disabled.

</details>

## Limitations

- **No advantage over plain RAG.** On the far questions, plain RAG with 8 windows of text got 181 of 198 right, TAT-KV 159 with the fetched KV alone, and RAG needs no 28-minute prefill ([comparison](#compared-with-plain-rag)). With the same text added to the saved session, TAT-KV got 180. On questions about several places, TAT-KV with the fetched KV alone was 7.5 points behind; with 120 questions, no significant difference could be shown. With the text of 8 windows and the message twice on both sides, it was 75 for TAT-KV and 71 for plain RAG, again without a significant difference. In explanations with several facts and on [questions about the text as a whole](#questions-about-the-text-as-a-whole), plain RAG was better.
- **Not equivalent to full attention.** During prefill, the attention layers see only the scaffold and the most recent pages. Only the recurrent layers carry state over the whole context. How far this falls behind full attention at 524,288 tokens and beyond is unknown: that reference does not fit on this card.
- **The approach depends on the model.** Ternary weights take 7 GiB for 27B parameters, and only 16 of the 64 layers have attention. A usual 27B model at Q4 fills most of a 16 GB card, and a model with attention in every layer needs about four times the KV.
- **The retrieval of the front end is lexical only.** The far questions were written with at least two clues each (who, which policy, where, when, which number), so the right pages were almost always found. Queries that share no words with the text will miss.
- **`ask` answers in one line.** It stops at the first line break, and after 64 tokens at the latest (`--max-new`). The long texts, the explanations and the answers about the text as a whole were written by test programs, with the engine but without this stop. `ask` has no option for that yet.
- **Long answers are worse than short ones.** Texts of 300 tokens often repeat themselves or make no sense in places, with every setting ([speed tests](#speed-tests-since-v02)). Explanations contained fewer of the expected facts than with plain RAG, and 5 of 45 got stuck in a repetition loop (none with [the message twice](#the-message-twice-since-v022)).
- **Several places at once are hard.** Questions with evidence in two places at 524,288 tokens: 6/12. With two to five places at 1,048,576 tokens, it answered 42 of 120 correctly, and plain RAG 51 (settings of v0.1; for the defaults of v0.2.2 see [above](#the-message-twice-since-v022)).
- **Questions about the text as a whole get incomplete answers.** On two sets of 30, the answers of TAT-KV covered 24% and 17% of the key points, those of plain RAG 38% and 36% ([details](#questions-about-the-text-as-a-whole)).
- **Not tested:** summaries, multi-turn chat.
- **Finding the page is not enough.** Most wrong answers were given with all evidence pages already in VRAM (see [Evaluation](#evaluation)).
- **Distances are distorted beyond 262,144 tokens.** Far passages keep their order, but the compression shrinks the distances between them. Questions about order or distance were not tested.
- **One domain, one language, one model.** Japanese parliamentary transcripts (for 20 of the questions about the text as a whole, annual reports of a ministry) and [Ternary-Bonsai-2.5-27B-Uncensored-Heretic](https://huggingface.co/OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF) (PQ2_0), a community derivative. The [original](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) has the same architecture and was not measured.
- **79 of the 198 far questions were new at 1,048,576 tokens.** The other 119 had already been scored at 524,288 tokens.
- **One PC.** Everything was measured on one Radeon RX 9070 XT with Windows 11. From other hardware there is only [one short check on an NVIDIA L4](#linux-and-nvidia-since-v021).
- **Most numbers come from the development version.** It answered prepared lists of questions, and mostly ran on our own build of llama.cpp ([builds](#evaluation)). The published source is the same engine plus the interactive query loop, code paths for AVX2 and English comments. It was checked with the questions and topics of the third [speed test](#speed-tests-since-v02).

## Quickstart

**Requirements**

- Windows 11 with a Radeon that the HIP backend of llama.cpp supports (measured: RX 9070 XT, gfx1201), or Linux on x86-64 with an NVIDIA card (checked once: L4 with 24 GB; the cards that the packages support are listed [below](#linux-with-an-nvidia-card)). Other combinations were not tried
- 16 GB of VRAM, 32 GB of RAM, and a CPU with AVX2 (the measured one also has AVX-512, which the engine uses when it is there)
- free SSD space: 21 GiB for a session of 524,288 tokens or 30 GiB for one of 1,048,576 tokens (in both cases 10 GiB of it stays free), and 9 GB for the model and llama.cpp
- Python 3.11 or newer with `numpy`, and Visual Studio 2022 Build Tools (C++), or g++ on Linux

**1. llama.cpp and model**

- llama.cpp fork by Prism ML, which runs ternary models: release [`prism-b12220-41c86f7`](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12220-41c86f7). Unpack `llama-prism-b12220-41c86f7-bin-win-hip-radeon-x64.zip` so that `C:\llama\bin\llama.dll` exists, and the source code of the same release so that `C:\llama\src\include\llama.h` exists (the source archive has one more folder at the top; move its content up). Keep the whole source folder: the engine also uses `src\llama-ext.h` in it.
- Model: [`Ternary-Bonsai-2.5-27B-Uncensored-Heretic-PQ2_0-mtp.gguf`](https://huggingface.co/OS-Software/Ternary-Bonsai-2.5-27B-Uncensored-Heretic-GGUF) (7.5 GB). This is the measured file. It contains the NextN (MTP) layer that `ask` uses for drafting. If a GGUF does not have this layer, `ask` stops with a message; `--draft 0` switches drafting off.

**2. Build the engine** in an "x64 Native Tools Command Prompt for VS 2022", in the folder of this repository:

```bat
python tools\prepare_library.py C:\llama\bin C:\llama\dev
set LLAMA_SOURCE=C:\llama\src
set LLAMA_LIB=C:\llama\dev
call engine\build.cmd
copy config.example.json config.json
```

Then set `model` in `config.json` to your GGUF, with forward slashes (`C:/models/...`). With the folders above, `library_dir` (`C:/llama/bin`) and `manifest` (`C:/llama/dev/MANIFEST.json`, written by the first command) are right already.

- `device` is the short name of the GPU in llama.cpp, such as `ROCm0`. `C:\llama\bin\llama-cli.exe --list-devices` lists the names with the cards. Check it if the PC has more than one GPU; many CPUs contain one too.
- `ram_gib` is the page cache of `ask` in RAM. The example has 2; the measurements at 1,048,576 tokens used 5, so set it to 5 to repeat them.
- `environment` holds the switches of the patch (step 4). The release package ignores them.
- ROCm does not have to be installed: the HIP runtime comes with the AMD driver (tested with 26.12.1). If it is not found, add its folder to `extra_path`.
- Use folders with plain ASCII names.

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

`ask` prints the answer (one line: it stops at the first line break), shows a retrieved excerpt, and reports whether a normalized match for the answer was found in the retrieved passages. A match helps you check the answer; it does not prove that the model used that passage. Use `-q "..."` for a single question and `--json` for scripts. Any UTF-8 text file from about 37,000 to 1,048,576 tokens works as input; shorter texts are refused, because an ordinary chat program can hold them in VRAM as a whole. `--language` (`en` or `ja`) of `read` sets the language of the prompt; without it, `language` in `config.json` does. `ask` uses the language of the session unless it gets its own `--language`. Languages other than Japanese were not evaluated.

| Option of `ask` | Default | Meaning |
|---|---|---|
| `--as-text N` | 8 | windows whose text is read again before the question; 0 uses the fetched KV alone, and the first token comes sooner |
| `--text-copies N` | 2 | 1 or 2: how often the text of these windows and the question are given. 2 gives more right answers, 1 the first token about 2 s sooner (as in v0.2). With `--as-text 0`, the question is always given once |
| `--draft N` | 4 | tokens drafted ahead per batch, 0 to 8; 0 turns drafting off |
| `--accept R` | 0.2 | relaxed drafting: also keep a drafted token whose probability is at least R times that of the most likely one (R above 0, up to 1; smaller is looser). It can change the answer. 0 switches it off: only the most likely token is kept, as without drafting |
| `--pool-pages N` | 208 | page slots in VRAM while answering, at most as many as the session was saved with |
| `--places N` | 64 | windows (3 pages each) whose KV is fetched, best first, as many as fit into the page slots |
| `--max-new N` | 64 | longest answer in tokens; an answer also ends at its first line break |
| `--other-libraries` | off | open a session that was saved with another build of llama.cpp (the rounding differs slightly) |

`--text-copies 1` gives the settings of v0.2, and `--as-text 0 --text-copies 1 --draft 0 --pool-pages 512` those of v0.1. Sessions saved with v0.1 can be opened without a new prefill. Values other than those in the [table above](#speed-tests-since-v02) were not measured.

**4. Optional: the faster llama.cpp.** The patch in [`llama.cpp-patch/`](llama.cpp-patch/) is made for this release and for RDNA 4 (gfx1201). The README in that folder describes the build, which needs ROCm 7.1, and the settings in `config.json` (`library_dir`, `manifest`, `extra_path`, `environment`). Sessions saved with the release package can be opened with `--other-libraries`: the KV on the SSD stays the same, but the two builds round differently, so answers can differ in rare cases. The prefill of a text of 45,056 tokens ran at 802 tok/s with the patched build and its switches, at 746 tok/s with the release package, and at 747 tok/s with our own build, which was compiled on the same PC as the patched one. Longer texts were not prefilled with the patch.

### Linux with an NVIDIA card

[Checked once](#linux-and-nvidia-since-v021), on an L4 with the package for CUDA 12.4. The steps are those above, with these differences:

- **llama.cpp:** from the same release, unpack `llama-prism-b12220-41c86f7-bin-linux-cuda-<version>-x64.tar.gz` so that `~/llama/bin/libllama.so` exists, and the source code so that `~/llama/src/include/llama.h` exists. Which version fits:

| Package | Driver | Compute capability of the card |
|---|---|---|
| CUDA 12.4 | 550.54.15 or newer | 7.5, 8.6 or 8.9 (for example T4, RTX 30, RTX 40, L4) |
| CUDA 12.8 | 570.124.06 or newer | these, or 12.0 (RTX 50) |
| CUDA 13.3 | 580.65.06 or newer | these, or 8.0, 9.0 or 12.1 (for example A100, H100) |

- **The CUDA libraries** `libcudart`, `libcublas` and `libcublasLt` are not in the package. They come with the CUDA toolkit of the same version, or with NVIDIA's Python packages (for CUDA 12.4: `nvidia-cuda-runtime-cu12==12.4.127` and `nvidia-cublas-cu12==12.4.5.8`). The system does not look into Python packages by itself: add both `nvidia/cuda_runtime/lib` and `nvidia/cublas/lib` in `site-packages` to `extra_path` in `config.json` (below). The packages for CUDA 13 put both libraries into one folder, `nvidia/cu13/lib`. Do the same with the folder of a toolkit that it does not find.
- **Build**, in the folder of this repository:

```sh
python3 tools/prepare_library.py ~/llama/bin ~/llama/dev
LLAMA_SOURCE=~/llama/src LLAMA_LIB=~/llama/bin sh engine/build.sh
cp config.example.json config.json
```

- **`config.json`:** set `engine` to `engine/mini_engine` and `device` to `CUDA0`, and write full paths for `model`, `library_dir`, `manifest` and `extra_path` (`~` is not expanded there).
- **Run** `python3 -m tatkv read ...` and `python3 -m tatkv ask ...` as above. The sessions have to be on a local disk: the engine reads and writes them past the file cache (`O_DIRECT`) and stops with a message if the file system does not allow that. The `overlay` file system of the container in the check allows it.
- The patch of this repository is for Radeon cards. On NVIDIA, `ask` runs with the release package, as in the check.

A short first test takes a few minutes instead of the long prefill; it also works on Windows. `python3 examples/make_short_text.py log.txt` writes the text of the check. This line, added right after the first `{` in `config.json`, allows such a short text (remove it afterwards):

```json
"geometry": {"pool_pages": 80, "window_pages": 8, "scaffold_pages": 8, "ctx": 9728, "batch": 128, "chunk": 2048},
```

```sh
python3 -m tatkv read log.txt sessions/log --language en
python3 -m tatkv ask sessions/log -q "What is the new code word for the lamp room?"
```

The answer should be "amber kettle".

## Changes

### v0.2.2

- **`ask` gives its message twice by default:** more questions with evidence in several places are answered correctly, and the first token comes about 2 s later ([measured here](#the-message-twice-since-v022)). `--text-copies 1` for the message once, as before. 4,096 tokens are kept for a question and its answer; with a larger `--as-text` or `--max-new` than the defaults, the text may not fit twice, and `ask` stops with a message.
- **New records:** the message once and twice, and [questions about the text as a whole](#questions-about-the-text-as-a-whole).
- **Fixed:** `read` changed escape sequences that are written out in a text, such as `\n` or `\"` in source code, into the characters that they stand for. Sessions of such texts made with earlier versions contain the changed text: `read` them again. No result here is affected. The measured texts contain no backslashes, and the code benchmark was tokenized separately, without this fault.
- **Correction:** the READMEs of v0.2 and v0.2.1 said that the check of the published build went through `tatkv ask`. That is true for its questions. Its long texts were written with the same engine and settings, but without the stop at the first line break, which `ask` has had since v0.1 and which the README did not mention. The numbers stay the same.
- The engine is the same as in v0.2.1. Sessions saved with earlier versions can be opened as before.

### v0.2.1

- **Linux and NVIDIA:** the engine and the front end also run on Linux, and there with the CUDA package of llama.cpp ([one short check](#linux-and-nvidia-since-v021)).
- On Windows, the engine still computes the same: with the release package, 222 of the 222 short answers and 24 of the 24 long texts of the [check of v0.2](#speed-tests-since-v02) came out identical, at 65.0 tok/s (v0.2: 64.8).

### v0.2

- **`ask` has new defaults:** 208 instead of 512 page slots in VRAM (`--pool-pages 512` for the old value), 4 tokens drafted per batch (`--draft 0` for none) with relaxed acceptance, which can change the answer (`--accept 0` for strict drafting), and the text of the 8 best windows before the question (`--as-text 0` for none).
- **An optional patch for llama.cpp** for more speed on RDNA 4.
- **Choosing the next token** uses vector code of the CPU (AVX2 or AVX-512) and takes about 1 ms less per token.
- **RoPE distance compression:** the largest distance that `ask` prepares for now is the one of the measurements: 1,064,960 tokens for a context of 1,048,576 (1/64 more, as room for the question and the answer). The front end of v0.1 used 1,056,768, so its scale for far pages was slightly different.
- **New records:** three speed tests, questions about several places, explanations with several facts, and code.
- **Correction:** the README of v0.1 said that the measurements used our own build of the same llama.cpp commit. It did not say that this build had local changes. They are listed under [Builds of llama.cpp](#evaluation), with a check against the release package.

The prefill and the format of the sessions are the same.

## Receipts

[`receipts/`](receipts/) contains the raw records of the runs behind every table and chart: memory, timings, the questions, and every short free answer. The long texts, the explanations and the answers about the text as a whole are not included, because they quote the transcripts or the reports; the records have their scores and SHA-256 and, for the first two, the timings.

```bat
python receipts\verify.py
```

This scores every short free answer again from its text, recomputes the headline numbers, the result tables and the notes on memory and time, and compares them with this file (standard library only, exit code 0 if everything agrees). Teacher-forced results, the facts found in the explanations, the passed tests of the code, and the labels and marks of the judges are stored values: they are checked for completeness and counted. `python tests\test_verify.py` changes copies of the records in many ways and checks that every change is noticed. `python tests\test_ask_settings.py` checks, with a stand-in for the engine, which settings `ask` passes on (it needs `numpy`). `python docs\charts.py` redraws the charts as SVG from the same records.

## Related work

VRAM/RAM/SSD tiers for the KV cache, selective page recall and sessions on disk all existed before this project. TAT-KV is an independent implementation, made and measured on Windows with a Radeon card.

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
| `engine/` | C++ engine: page pool, eviction, SSD store, sessions, RoPE distance compression, drafting, query loop |
| `tatkv/` | Python front end: `read`, `ask`, BM25 retrieval |
| `llama.cpp-patch/` | optional patch for llama.cpp, with build steps |
| `tools/`, `examples/`, `tests/` | import libraries for the build, the example text, a short text for a first test, tests for the RoPE distance compression, for the file functions on both systems, for the settings of `ask` and for `verify.py` |
| `receipts/` | raw records, questions, scoring, `verify.py` |
| `docs/` | charts and the program that draws them |

## License

[MIT](LICENSE). The model files, llama.cpp (MIT) and the transcripts are not part of this repository and keep their own terms. *Created using Bonsai by Prism ML.*
