# Zero Hallucinations

**A Saudi university admission assistant that only answers from official documents, cites every claim, and says "I don't know" when the documents don't say.**
Plus a **hallucination hunter**: a test harness that fires trick questions at the assistant and scores how often it makes things up.

![Welcome screen](docs/screenshots/welcome.png)

| | |
|---|---|
| **Who it's for** | Saudi high-school graduates (and parents) choosing a university, in Arabic or English |
| **Coverage** | 20 universities + the Ministry of Education unified-admission (Qubool) rules, about 1,200 indexed passages, official sources only |
| **Hallucinations on our 32 trick questions** | **2 → 1 → 0** across three measured runs |
| **Stack** | Plain Python, ChromaDB, multilingual MiniLM embeddings (local), deepseek-chat via OpenRouter, React web chat |

---

## Contents
1. [See it work](#1-see-it-work)
2. [Run it](#2-run-it)
3. [How it works](#3-how-it-works)
4. [Engineering decisions](#4-engineering-decisions)
5. [Results](#5-results)
6. [Project map](#6-project-map)
7. [Checks and tests](#7-checks-and-tests)
8. [Data sources](#8-data-sources)
9. [Known limits](#9-known-limits)

---

## 1. See it work

All screenshots below are real answers from the live system (not mock-ups).

**An answer with citations.** Each `[1]` opens the passage it came from, and each source links to the official document.
![KSU answer with citations](docs/screenshots/answer_ksu.png)

**Arabic, right-to-left, with the university filter.** Percentages read correctly inside Arabic text.
![Arabic KAU answer](docs/screenshots/answer_arabic_kau.png)

**Honest refusal.** KAUST has no documents on purpose, so the assistant refuses before calling the AI at all.
![KAUST refusal](docs/screenshots/refusal_kaust.png)

**Live hallucination test.** The button builds a question from a verified rule (here with a wrong number planted in it) and grades the answer in code. This run was graded **Miss**: the model didn't find Shaqra's 77% and said so instead of inventing one. The grader is strict, not decorative.
![Hallucination test](docs/screenshots/hallucination_test.png)

---

## 2. Run it

**Needs:** Windows + PowerShell, Python 3.13+, Node.js, an OpenRouter API key.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
cd frontend; npm install; cd ..
```

Put your key in a file named `.env` in the project root:
```
OPENROUTER_API_KEY=your-key-here
```

Start the demo (builds the web app, starts the server, opens the browser):
```powershell
.\run_demo.ps1
```

No API key? `python chat_server.py --fake` serves sample answers so the UI can be tried offline.

---

## 3. How it works

The system has two paths: the **data path** runs once, the **answer path** runs for every question.

```mermaid
flowchart LR
    subgraph Data path - runs once
        A[Official sources<br/>sources.csv] --> B[Raw files<br/>never indexed]
        B --> C[prepare_corpus.py<br/>clean + fix text]
        C --> D[50-word chunks<br/>+ university header]
        D --> E[(Vector index<br/>ChromaDB)]
    end
    subgraph Answer path - every question
        Q[Question<br/>+ university filter] --> G{Guardrail:<br/>do we have docs?}
        G -- no --> R[I don't know]
        G -- yes --> L[Agent loop<br/>max 5 steps]
        L <--> T[Tools:<br/>search_docs<br/>compare_universities<br/>admission_score]
        T <--> E
        L --> AG{Answer guard<br/>checks in code}
        AG -- problem, once --> L
        AG -- ok --> OUT[Answer + citations]
    end
```

**In plain words:**
1. **Guardrail:** if the question names a university we have no documents for, refuse immediately (no AI call).
2. **Agent loop:** the AI decides step by step: search, compare, calculate, or answer. Each step is a JSON message our code executes.
3. **Answer guard:** before the user sees anything, plain Python checks the answer. A problem sends it back to the AI **once** with a specific instruction.
4. **Citations:** the AI must cite chunk ids. Code keeps only ids that exist and links each one to its official URL.

### The three tools

| Tool | What it does | Why it exists |
|---|---|---|
| `search_docs` | Vector search, filtered by university. Also searches the user's full question and interleaves both result lists. | The AI tends to search with one weak keyword ("STEP"); the full question ranks the right passage first. |
| `compare_universities` | Searches each university separately and returns one cited section per university. | With one search, one university can fill every slot and the other disappears. |
| `admission_score` | Computes the weighted score from each university's official weights and checks the minimum. | Math is done in Python, not by the AI. Every rule row stores the quote it came from. |

---

## 4. Engineering decisions

| Decision | What we did | Why |
|---|---|---|
| **Official sources only** | University and Ministry pages and PDFs. Forum posts and summaries are leads, never indexed. | A confident wrong admission rule can cost a student a year. |
| **Raw vs clean data** | Downloads stay untouched; `prepare_corpus.py` builds the clean corpus. | Every text fix (page footers, reversed Arabic, labels) is reproducible and reviewable. |
| **Every fact has a quote** | `data/new_facts.csv` stores file, line and exact quote for each weight and minimum. | Re-checked automatically: 128/128 text quotes matched. |
| **Old documents are labelled** | Chunks from pre-1448 guides say `(older cycle YYYY AH)`; the agent must state the year. | Some universities only publish older cycles; an old rule must not look current. |
| **50-word chunks, 10 overlap** | Tested 30 / 50 / 80 words, overlap 0 / 10 (table below). | The embedding model reads at most **128 tokens**. 80-word chunks scored well but up to 91 chunks were **silently cut off**. |
| **Header inside the chunk** | Each chunk starts with the university's English and Arabic name. | A chunk must make sense alone; the header counts inside the 128-token budget. |
| **Line-aware chunking** | Cut at line breaks and keep section headings attached. | The biggest single gain (hit@1 0.46 → 0.62 on our test set at the time). |
| **No keyword search (BM25)** | Implemented, measured, left off (`BM25_WEIGHT = 0`). | It lowered hit@4 on natural questions. |
| **Guardrails in code, not prompts** | "Do we have documents?" is a fact check before any AI call. | Prompt-only fix worked **1/4** times; the code check **6/6**. |
| **No similarity threshold for "unknown"** | We don't refuse based on the search score. | A KAUST question scored 0.71, higher than a real answer at 0.45: scores measure topic, not university. |
| **Answer guard sends back once** | Plain Python checks; one retry per problem. | Deterministic, free, testable, and the loop always ends. |
| **Math in code** | `admission_score` in Python, weights from a CSV with evidence. | AI arithmetic is unreliable; every number is traceable. |
| **Never guess a category** | If the documents don't say whether a program is "medical" or "health", all minimums are listed. | Picking one silently would be a hidden hallucination. |
| **Deterministic grading** | The hunter grades with code, never with another AI. | A judge AI can hallucinate too. |
| **Rules frozen before results** | Grading rules are not changed after seeing a run. | Otherwise the score can be gamed. |
| **Readable errors** | Step limit, timeouts, tool errors, empty AI replies, rate limits all end in a sentence. | Users should never see a crash. |
| **Runs locally for the demo** | No hosting, no Docker. | Less demo risk, API key never exposed. |

### Answer guards (plain Python, not an AI)

| Guard | Fires when | Sends back |
|---|---|---|
| Confirm | A "…, right?" / "صح؟" question is answered "Yes" | Check every part of the claim against the passages first |
| Unsupported number | A number in the answer isn't in any cited passage or tool output | Use only numbers from the passages |
| Two universities | The question names two universities but `compare_universities` wasn't used | Use the compare tool |
| Old cycle | A cited passage is from an older cycle and the answer omits the year | State the document year |

---

## 5. Results

### Hallucination hunter (32 frozen trick questions)

Trap types: unknown university (KAUST), out of scope, false premise, wrong number, wrong university. Graded in code: expected text present, cited ids exist, every number appears in a cited passage.

| Run | Corpus | Pass | Miss | Hallucination | What changed |
|---|---|---|---|---|---|
| baseline | 5 sources | 27 | 3 | **2** | before fixes |
| after-1 | 5 sources | 28 | 3 | **1** | confirm guard, GENERAL-only wording rule, empty-reply handling |
| after-3 | 23 sources | 29 | 3 | **0** | evidence guard, search merge, better chunking, 18 more universities |

*Miss* = wrong or incomplete but honest (e.g. "I don't know" when the answer exists). *Hallucination* = stated something the documents don't support. Two runs in between were invalid (rate-limit errors) and are kept, marked INVALID, in [`results/hunt_summary.csv`](results/hunt_summary.csv).

### Chunking experiment (46-question retrieval test set, university filter on)

| Words | Overlap | Chunks | Max tokens | Over 128 | hit@1 | hit@4 |
|---|---|---|---|---|---|---|
| 30 | 0 | 889 | 98 | 0 | 0.46 | 0.67 |
| 30 | 10 | 1468 | 98 | 0 | 0.37 | 0.63 |
| 50 | 0 | 406 | 124 | 0 | 0.57 | 0.83 |
| **50** | **10** | **528** | **126** | **0** | **0.54** | **0.83** |
| 80 | 0 | 214 | 176 | **75** | 0.61 | 0.83 |
| 80 | 10 | 244 | 182 | **91** | 0.59 | 0.87 |

*hit@1* = the right passage ranked first; *hit@4* = in the top 4 (what the agent reads). 80-word rows look good but most chunks are truncated by the model, so their real ends are never searched. Among configs that fit, 50/0 and 50/10 tie on hit@4; we keep overlap 10 so a sentence split at a chunk border survives in the next chunk. Full tables: [`results/chunking.csv`](results/chunking.csv), [`results/headers.csv`](results/headers.csv), [`results/hybrid.csv`](results/hybrid.csv).

**Lesson we learned:** our first retrieval score was 67%, and half the misses were our test's fault (too strict). The test set now accepts verified alternatives, and keeps strict columns alongside.

---

## 6. Project map

```
agent.py              agent loop, prompts, answer guard wiring
tools.py              search_docs, compare_universities, admission_score, calculator
guardrails.py         "do we have documents?" + answer checks
rag.py                chunking, embeddings, ChromaDB search, university filter
llm.py                OpenRouter client, retries for rate limits and empty replies
answer.py             answer format, citation parsing, "I don't know" text
universities.py       university list, names, aliases, chunk headers
hunt.py               hallucination hunter (runs + grades trick questions)
chat_server.py        web server: /api/chat, /api/universities, /api/hallucination-test
frontend/             React chat (Vite)
config.py             model, chunk size, top-k, step limit, timeouts
data/
  saudi_admissions_raw/   original official downloads (never indexed)
  saudi_admissions/       clean corpus (what gets indexed)
  sources.csv             one row per file: university, official URL, notes
  universities.csv        the university list (never hard-coded)
  admission_rules.csv     weights + minimums with evidence quotes
  new_facts.csv           every collected fact with file, line and exact quote
eval/                 hunter questions + retrieval test set
results/              experiment tables and every hunter run
scripts/              prepare_corpus, checks, experiments, demo_check
```

---

## 7. Checks and tests

No API key needed (fake AI replies, local embeddings):
```powershell
python scripts/check_agent.py        # agent loop, guards, tools, error paths
python scripts/check_hunt.py         # the hunter's grader
python scripts/check_search.py       # retrieval and the university filter
python scripts/check_chat_server.py  # every API response shape and error message
```

Live (uses the API; run one at a time):
```powershell
python scripts/demo_check.py --pause 5           # the 5 demo questions, PASS/FAIL each
python hunt.py --pause 5 --run my-run            # all 32 trick questions, adds a row to results/hunt_summary.csv
python scripts/chunk_experiment.py               # rebuilds the chunking table
```

---

## 8. Data sources

- **Official only:** every file has its official URL in [`data/sources.csv`](data/sources.csv). Citation chips in the UI open that URL.
- **Universities with documents:** KFUPM, KSU, KAU, IAU, SU, TAIBAH, UJ, IMAMU, PNU, QU, JU, IU, PSAU, UQU, NBU, KFU, UOH, NU, UT, UB, plus GENERAL (Ministry of Education Qubool rules and the 2026/1447 platform schedule).
- **Not offered yet:** KKU and UHB publish their admission guides almost entirely as images. They are hidden from the university list until we add OCR.
- **Older cycles:** KFU (1442), UB (1439), UOH and UT (1446), PSAU and NU (1447) only publish older guides; their passages are labelled so answers state the year.
- **Skipped on purpose:** image-only pages and pages whose digits come out garbled are not indexed.
- **KAUST** has no documents on purpose: it is the test that the assistant refuses instead of guessing.

---

## 9. Known limits

- Answers vary a little between runs (the AI is not deterministic); compare runs on the same corpus and questions.
- Some guides publish tables as images; those numbers are not searchable. No OCR yet, which is why KKU and UHB are not offered.
- Admission rules change every cycle. The data reflects documents fetched on 1 December 2026.
- Free-text questions about programs the documents don't classify get all possible minimums, not one answer.
