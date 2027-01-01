# Receipts

Records of the measurements, and the program that recomputes the results in the main README from them. In the folder of the repository:

```
python receipts/verify.py
```

`verify.py` needs only the standard library of Python, and no GPU. It

1. scores every short free answer again from its text (`mark.py`, and `mark_list.py` for answers with several parts) and compares the result with the recorded one,
2. checks that the records fit together:
   - every planned question has exactly one answer per prompt, and the 53 selected questions and the labels of the judges are complete;
   - lengths, throughput and the counts of the drafted tokens add up;
   - the SHA-256 recorded for the reopened KV pages is the one recorded for the saved pages;
   - every run recorded the build of llama.cpp that the README names for it;
   - the answers and the engine reports name the same original files (SHA-256),
3. recomputes the tables and the notes on memory and time, and compares them with the main README. Exit code 0 means that everything agrees.

These are stored values. They are counted, but cannot be derived again from this folder, because the lists of fetched pages, the long texts, the explanations with their expected facts, and the test programs are not in it: teacher-forced results (`all_tokens_first`), whether the evidence was there (`answer_pages_fetched`, `evidence_in_prompt`, `evidence_there`), `repeating`, `facts_written`, the passed tests of the code (`passed_base`, `passed_plus`), and the labels and marks of the judges (`covered`, `wrong_statements`).

## Files

`<tokens>` is the context length: 126976, 258048, 524288 or 1048576. Sessions were saved and reopened at the last two.

| File | Content |
|---|---|
| `questions.json` | the questions with evidence in one place, and 12 with evidence in two places at 524,288 tokens: expected answer, pages with the evidence (64 tokens each, counted from 0), and the meeting (issueID in the [API of the National Diet Library](https://kokkai.ndl.go.jp/api.html); two if the evidence is in two meetings). The questions about two to five places are in `1048576-several-places.json` |
| `runs/<tokens>-read.json` | prefill: throughput, KV sizes, peak VRAM, checks of the engine |
| `runs/126976-full-kv.json` | the baseline: same engine and text, all KV in VRAM |
| `runs/<tokens>-open.json` | the run that reopened a saved session and answered the questions |
| `runs/1048576-open-oracle.json` | a second run on the same saved session, for the prompt `evidence_only` |
| `runs/524288-open-strict.json` | an earlier run on the same saved session; `524288-strict.json` comes from it |
| `runs/<tokens>-answers.json` | every free answer with its automatic score and timings |
| `runs/<tokens>-strict*.json` | the 53 selected questions, teacher-forced. `strict-nothing-fetched`: KV fetch disabled. `strict-no-squeeze`: without RoPE distance compression |
| `runs/1048576-rag.json` | plain RAG for comparison: every answer of `llama-server` (release package) that read only the retrieved text |
| `runs/1048576-reread.json` | an experiment on the saved session: the text of the 3 best windows in front of the question |
| `runs/1048576-reread-chat.json` | an experiment on the saved session: the prompt of `rag_8` after the fetched KV |
| `runs/1048576-speed-<setting>.json` | the runs of the three speed tests on the same saved session. The names give the page slots in VRAM and the drafted tokens. First test, our own build of llama.cpp: `512`, `512-draft-2`, `256`, `256-draft-2`, `512-again`. Second test: `512-later` with our own build, and with the llama.cpp patch `208-draft-4-relaxed`, `208-draft-4`, `208-draft-4-relaxed-again`. Third test: `208-draft-4-relaxed-text-8`, the defaults of v0.2. `512`, `512-again` and `512-later` have the settings of v0.1 |
| `runs/1048576-speed-short.json` | speed tests: every answer to the far and near questions with its automatic score and timings |
| `runs/1048576-speed-long.json` | speed tests: length, timings and SHA-256 of the long texts. `question` is the far question whose topic the text is about. The texts quote the transcripts and are not included, and neither are the prompts |
| `runs/1048576-long-text-reading.json` | second and third speed tests: what two LLM judges said about 36 pairs of long texts, without knowing the settings: which text is better, and which is broken |
| `runs/1048576-release.json` | check of the published build: the questions of the third speed test again, through `tatkv ask`, and its long texts, with the settings of `ask` but without its stop at the first line break; both with the patched llama.cpp and with the release package (`unmodified`). `texts_v01` are the long texts of the second test with the settings of v0.1 and the release package. `texts_first` are the long texts of the first run of this check, when the engine still chose tokens with a slow loop |
| `runs/1048576-release-021.json` | the same check with the Windows engine of v0.2.1 and the release package, each long text once |
| `runs/1048576-release-022.json` | the far and near questions through `tatkv ask` with the defaults of v0.2.2 (the message twice) and the patched llama.cpp, and the same long texts with the message once and twice, again without the stop at the first line break |
| `runs/1048576-release-022-package.json` | the same check with the unmodified release package. Other programs were running at that time, so its timings are not used |
| `runs/prefill-builds.json` | the first 45,056 tokens of the text, prefilled with our own build, the release package and the patched build: time, and SHA-256 of the saved pages and states |
| `runs/1048576-several-places.json` | 160 questions with evidence in two to five places, and every answer in ten forms with its automatic score. `part`: 40 questions to choose the best form for TAT-KV and the best one for plain RAG, 120 for the comparison of the two |
| `runs/1048576-twice.json` | the message once and twice: every answer to the 120 questions of the comparison in `1048576-several-places.json`, and to 35 new questions with evidence in several places |
| `runs/1048576-explanations.json` | 45 explanations in six forms: which of the expected facts appear in the text, length, time and SHA-256. The prompts, the texts and the expected facts are not included |
| `runs/whole-text.json` | Two sets of 30 questions about a text as a whole, with the key points of a complete answer. For each form (seven in the first set, three in the second, seven when the second set was marked again in `round` 3) and each of two LLM judges: the key points that the answer covers, the number of wrong statements, and the SHA-256 of the answer. The first judge is Claude Sonnet, the second Gemini 4. The answers quote the texts and are not included. The judges marked them together with other variants of both sides: 11 in round 1, 4 in round 2, none in round 3. Two of the 4 were attempts to repair TAT-KV; neither reached the line fixed beforehand. Round 3 had four planned comparisons, one for each step from `text_64_fewer_headings` over `separated_64_and_text_8`, `raw_64_and_text_8` and `kv_64_short_context_and_text_8` to `kv_64_and_text_8`. Only the last one, into the long context, was clear after the correction for four comparisons (Holm, p 0.002). For step 2, README.md compares `headed_64_and_text_8` with `raw_64_and_text_8` in both sets |
| `runs/1048576-code.json` | HumanEval+: which tasks passed the original tests (`passed_base`) and the Plus tests (`passed_plus`), length and time |
| `runs/8128-nvidia-l4.json` | the only run on an NVIDIA card: machine, libraries, prefill of 8,128 tokens, and three questions without drafting and with the defaults |
| `rescoring.json` | the answers to the far questions, scored again by an LLM judge (one judgment per answer) |
| `verify.py`, `speed_test.py`, `release.py`, `other_tests.py`, `nvidia.py`, `twice.py`, `whole_text.py`, `stats.py` | the check described above |
| `mark.py`, `mark_list.py` | scoring |

## Terms in the records

| In the records | Meaning |
|---|---|
| `words_per_second` | prefill throughput in **tokens** per second |
| `answer_pages_fetched` | were all pages with the evidence among the pages loaded for this question? |
| `local_vram_peak_gib`, `nonlocal_vram_peak_gib` | peak dedicated and shared GPU memory of the process (Windows GPU counters) |
| `dll_manifest_sha256` | the build of llama.cpp: SHA-256 of the list of its files. `5cb89417…` is our own build, `499c990a…` the development version of the patched build, `b81ad29b…` the release package, and `886090c6…` the patched build made with the published steps. The main README describes them under *Builds of llama.cpp* |
| `pool`, `shelf` | page slots in VRAM; offloaded pages in RAM and on the SSD |
| `scaffold` | the pages that always stay in VRAM: 58 evenly spaced ones, besides the first two |
| `pos_squeeze` | RoPE distance compression |
| `first_word_seconds` | time to first token in the engine, with the copying of KV pages into VRAM, without the search |
| `prompt_ms`, `request_seconds` | `llama-server`: time to read the prompt, and the whole request, both without the search |
| `first_token_seconds` | several places and explanations: time to first token with the search, and with all earlier steps if there are several |
| `evidence_in_prompt` | were all pages with the evidence in the text that was read before the question? |
| `evidence_there` | were they all in the text of the prompt or in the fetched KV? |
| `setting` | the run of the speed test, named like its engine report |
| `environment` | environment variables of the engine that switch on the parts of the llama.cpp patch |
| `topics_used_for_tuning` | the 12 topics of the first speed test. The settings of the other two tests were chosen with texts about them. The main README therefore leaves them out of the speeds of the second test; the third test did not use them |
| `mtp` | drafting. `rounds`: batches of the main model after the prompt, `drafted` and `accepted`: tokens, `text_rounds`, `text_drafted`, `text_accepted`: the part of them that was copied from the prompt or the answer so far, `loose`: tokens that were kept although another one was more likely, `head_seconds`: time of the NextN (MTP) head |
| `shrink_pool` | the session was reopened with fewer page slots than it was saved with. `pinned`: first pages and scaffold. Of the other pages in the slots, the newest were kept (`kept_newest`) and the rest was `dropped` |
| `same_prompt` | is the prompt of this question the same as in the third speed test? |
| `whole_seconds` | from the question to the end of the answer, through the front end |
| `repeating` | did the long text get stuck in a repetition? It did if it ends with the same 8 or more characters three times in a row, or contains a sentence of 12 or more characters three times (sentences that quote the topic from the prompt do not count) |
| `times` | how often the message (text windows, instruction, question) was given. In `1048576-release.json` it is the number of the run |
| `facts_written` | for each expected fact of an explanation: does the value or name appear in the text? |
| `round` | questions about the text as a whole: answers with the same number were marked together, under random letters |
| `covered`, `wrong_statements` | according to one judge: for each key point, does the answer contain it? And how many statements of the answer contradict the key points or the quotes behind them? Statements that the judge could not check are not counted |

| Prompt (`form`) | Meaning |
|---|---|
| `examples` | retrieved pages, two solved examples in the prompt (primary) |
| `chat` | retrieved pages, zero-shot chat template |
| `nothing` | KV fetch disabled |
| `evidence_only` | only the pages with the evidence and two pages on each side (needs to know the answer) |
| `fewer_places` | 8 passages of several pages, found with attention heads and words together |
| `rag_8`, `rag_3` in `1048576-rag.json` | text of the 8 or 3 best BM25 windows, chat template, empty cache |
| `evidence_text` in `1048576-rag.json` | text of the evidence pages and two pages on each side, chat template |
| `*_two_shot` | the same with two solved examples instead of the chat template; `rag_64_two_shot` has the 64 windows whose KV TAT-KV fetches, `no_text_two_shot` no passage |
| `kv_and_text_3`, `text_3_only` | on the saved session, two-shot: text of the 3 best windows with and without the fetched KV |
| `kv_and_text_8_chat` | on the saved session, with the KV of the 64 windows: the same prompt as `rag_8` |
| `strict` | the expected answer is given; is every token of it the first choice of the model? |

The questions about several places and the explanations have forms of their own, all with the chat template. The search combines BM25 with an embedding model, except for `rag_8_bm25_only`:

| Form | Meaning |
|---|---|
| `kv_64_and_text_8`, `kv_64` | on the saved session: KV of the 64 best windows, with or without the text of the 8 best |
| `ask` | in `1048576-twice.json`: what `tatkv ask` does, with BM25 only: KV of the 64 best windows and text of the 8 best |
| `kv_64_and_text_8_twice` | explanations only, on the saved session: `kv_64_and_text_8` with the message twice |
| `text_64`, `text_8`, `text_8_session_open` | questions about the text as a whole only: plain RAG with the text of the 64 or 8 best windows, and the prompt with 8 windows on the saved session without fetched KV |
| `text_64_fewer_headings` | as `text_64`, but only the 8 best windows are preceded by the name of the document that they come from, as in `kv_64_and_text_8` |
| `headed_64_and_text_8` | questions about the text as a whole only, `llama-server`: the 64 best windows with headings and separators in front of the message with the text of the 8 best |
| `separated_64_and_text_8` | the same without the headings |
| `raw_64_and_text_8` | the same without headings and separators: only the raw tokens, as in the KV pages |
| `kv_64_short_context_and_text_8` | the same raw tokens, read by the TAT-KV engine into a session of their own: KV of all of them, and the message with the text of the 8 best |
| `kv_8` | explanations only, on the saved session: KV of the 8 best windows |
| `rag_64`, `rag_8`, `rag_8_bm25_only` | plain RAG: text of the 64 or 8 best windows, empty cache |
| `rag_two_searches` | plain RAG: the model reads 8 windows, writes a second search, and answers from the text of both. `n_prompt` and the time are the sums of both prompts |
| `evidence_text`, `evidence_text_after_context` | text of the evidence pages and one page on each side, with an empty cache or on the saved session (needs to know the answer) |
| `evidence_kv` | on the saved session: KV of the same pages (needs to know the answer) |
| `no_text` | the question alone, empty cache |
| `kv_64_and_text_8_in_sections`, `rag_64_in_sections` | explanations only: the model first lists the points of the explanation, then searches and writes one section per point |

| Set of questions | Meaning |
|---|---|
| `second_half` | 79 far questions about the second half of the 1,048,576 tokens; first used in that run |
| `first_half` | 119 far questions about the first 524,288 tokens; first used in the run at 524,288 |
| `recent_524288`, `recent_1048576` | for each of these lengths, 24 questions about the last 4,096 tokens |
| `two_places_524288` | 12 questions with evidence in two places, asked at 524,288 tokens |
| `selected` | 53 questions that the model had answered with the full KV at 126,976 tokens, counted as in `strict`, in an earlier test program |

## What was changed

The records were cut down to the fields used here and formatted, and local paths were reduced to file names. `right` and `answer_pages_fetched` were added from the answers and the page lists, `repeating`, `facts_written` and `text_sha256` from the long texts, and `meeting` from the position of the evidence. The values of the engine and of the launcher were not changed. `source` holds the SHA-256 of the original files; these are not published, so it identifies them but proves nothing by itself. The transcripts themselves are not included: `examples/fetch_diet_minutes.py` gets them from the public API. Questions and answers contain names of members and officials as they stand in the public transcripts.

`runs/1048576-reread.json`: the engine answered all questions and ended normally, but afterwards the free disk space (28.8 GiB) was below the safety limit of 30 GiB. The launcher therefore stopped before its check of the records, and at first nothing was counted. The same check functions were then applied to the saved records, before any score was seen, and the answers were counted with the unchanged program.

One known flaw: question `W16_17` asks for the official name of a guideline, but the expected answer is the short form used in the transcript.
