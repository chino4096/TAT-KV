# Receipts

Records of the measurements, and the program that recomputes the results in the main README from them.

```bat
python receipts\verify.py
```

`verify.py` needs only the standard library. It

1. scores every free answer again from its text with `mark.py` and compares the result with the recorded one,
2. checks that every planned question has exactly one answer per prompt, that the 53 selected questions and the labels of the judges are complete, that lengths and throughput fit the records, that the reopened KV pages have the same SHA-256 as the saved ones, and that the answers belong to the engine reports,
3. recomputes the tables and the notes on memory and time, and compares them with the main README. Exit code 0 means that everything agrees.

Teacher-forced results (`all_tokens_first`), `answer_pages_fetched` and the labels of the judges are stored values. They are counted, but cannot be derived again from this folder.

## Files

| File | Content |
|---|---|
| `questions.json` | every question: expected answer, pages with the evidence (64 tokens each, counted from 0), and the meeting (issueID in the [API of the National Diet Library](https://kokkai.ndl.go.jp/api.html); two if the evidence is in two meetings) |
| `runs/<tokens>-read.json` | prefill: throughput, KV sizes, peak VRAM, checks of the engine |
| `runs/126976-full-kv.json` | the baseline: same engine and text, all KV in VRAM |
| `runs/<tokens>-open.json` | the run that reopened a saved session and answered the questions |
| `runs/1048576-open-oracle.json` | a second run on the same saved session, for the prompt `evidence_only` |
| `runs/524288-open-strict.json` | an earlier run on the same saved session; `524288-strict.json` comes from it |
| `runs/<tokens>-answers.json` | every free answer with its automatic score and timings |
| `runs/<tokens>-strict*.json` | the 53 selected questions, teacher-forced |
| `runs/1048576-rag.json` | plain RAG for comparison: every answer of an unmodified `llama-server` that read only the retrieved text |
| `runs/1048576-reread.json` | an experiment on the saved session: the text of the 3 best windows in front of the question |
| `runs/1048576-reread-chat.json` | an experiment on the saved session: the prompt of `rag_8` after the fetched KV |
| `rescoring.json` | the answers to the far questions, scored again by an LLM judge (one judgment per answer) |
| `mark.py`, `verify.py` | scoring, and the check described above |

## Terms in the records

| In the records | Meaning |
|---|---|
| `words_per_second` | prefill throughput in **tokens** per second |
| `answer_pages_fetched` | were all pages with the evidence among the pages loaded for this question? |
| `local_vram_peak_gib`, `nonlocal_vram_peak_gib` | peak dedicated and shared GPU memory of the process (Windows GPU counters) |
| `pool`, `shelf` | page slots in VRAM; offloaded pages in RAM and on the SSD |
| `scaffold` | the pages that always stay in VRAM: 58 evenly spaced ones, besides the first two |
| `pos_squeeze` | RoPE distance compression |
| `first_word_seconds` | time to first token |
| `prompt_ms`, `request_seconds` | `llama-server`: time to read the prompt, and the whole request |
| `evidence_in_prompt` | were all pages with the evidence in the text that the server read? |

| Prompt (`form`) | Meaning |
|---|---|
| `examples` | retrieved pages, two solved examples in the prompt (primary) |
| `chat` | retrieved pages, zero-shot chat template, as in `tatkv ask` |
| `nothing` | KV fetch disabled |
| `evidence_only` | only the pages with the evidence and two pages on each side (needs to know the answer) |
| `fewer_places` | 8 windows, ranked with attention heads and words together |
| `rag_8`, `rag_3` | text of the 8 or 3 best BM25 windows, chat template, empty cache |
| `evidence_text` | text of the evidence pages and two pages on each side, chat template |
| `*_two_shot` | the same with two solved examples instead of the chat template; `rag_64_two_shot` has the 64 windows whose KV TAT-KV fetches, `no_text_two_shot` no passage |
| `kv_and_text_3`, `text_3_only` | on the saved session, two-shot: text of the 3 best windows with and without the fetched KV |
| `kv_and_text_8_chat` | on the saved session, with the KV of the 64 windows: the same prompt as `rag_8` |
| `strict` | the expected answer is given; is every token of it the first choice of the model? |

| Set of questions | Meaning |
|---|---|
| `second_half` | 79 far questions about the second half of the 1,048,576 tokens; first used in that run |
| `first_half` | 119 far questions about the first 524,288 tokens; first used in the run at 524,288 |
| `recent_*` | 24 questions about the last 4,096 tokens |
| `two_places_524288` | 12 questions with evidence in two places |
| `selected` | 53 questions that the model had answered with the full KV at 126,976 tokens |

## What was changed

The records were cut down to the fields used here and formatted, and local paths were reduced to file names. `right` and `answer_pages_fetched` were added from the answers and the page lists, and `meeting` from the position of the evidence. The values of the engine and of the launcher were not changed. `source` holds the SHA-256 of the original files; these are not published, so it identifies them but proves nothing by itself. The transcripts themselves are not included: `examples/fetch_diet_minutes.py` gets them from the public API. Questions and answers contain names of members and officials as they stand in the public transcripts.

`runs/1048576-reread.json`: the engine answered all questions and ended normally, but afterwards the free disk space (28.8 GiB) was below the safety limit of 30 GiB. The launcher therefore stopped before its check of the records, and the first tally was withheld. The same check functions were then applied to the saved records, before any score was seen, and the answers were counted with the unchanged program.

One known flaw: question `W16_17` asks for the official name of a guideline, but the expected answer is the short form used in the transcript.
