# LLM JSON Extraction & Evaluation Harness

Turn messy, real-world job postings into **validated JSON** with LLMs, then **measure** which model and prompt does it best: accuracy per field, hallucination rate, JSON validity, latency, tokens and cost.

It also ships as a **FastAPI service** (`POST /extract`) so the extractor can sit behind any backend.

```
messy text ─► prompt variant ─► LLM (Gemini / Claude) ─► JSON parse ─► Pydantic validation ─► field-level scoring ─► report.md + chart.png
```

## Why

Most "LLM extraction" demos stop at "it returned some JSON". In production you need to know:

- **How often is the JSON valid** and does it match the schema?
- **Which fields does the model get wrong?** (salary normalisation? experience ranges?)
- **Does it hallucinate** values the posting never stated?
- **Is a better prompt worth its extra tokens?** And is a bigger model worth the latency?

This harness answers those questions with numbers instead of vibes.

## What's inside

| Part | File | What it does |
|---|---|---|
| Schema | `extractor/schema.py` | Pydantic `JobPosting` model: 13 fields with enums, ranges and `extra="forbid"` |
| Prompts | `extractor/prompts.py` | 3 variants: `zero_shot`, `few_shot`, `few_shot_guarded` (few-shot + anti-hallucination and normalisation rules) |
| Providers | `extractor/providers.py` | Gemini (`google-genai`, JSON mode), Claude (`anthropic`), and an offline mock, behind one interface |
| Parsing | `extractor/parsing.py` | Strips markdown fences / chatter, parses JSON, validates against the schema |
| Scoring | `extractor/scoring.py` | Per-field scoring: fuzzy text, exact enums, ±1% salaries, skills F1 with alias normalisation, hallucination + miss tracking |
| Runner | `extractor/runner.py` | Runs model × prompt × document grid with retries and rate limiting; streams results to JSONL |
| Report | `extractor/report.py` | Summary table, per-field accuracy table, p50/p95 latency, cost per 1k docs, matplotlib chart |
| API | `extractor/api.py` | FastAPI `POST /extract` with request validation, 502 on bad model output |
| Dataset | `data/job_posts.jsonl` | 20 hand-labelled postings: Indian LPA salaries, hourly/monthly pay, USD/EUR/CAD/GBP, recruiter-agency decoys, Hinglish, vague "rockstar" posts with nothing to extract |
| Tests | `tests/test_extractor.py` | 18 offline tests (no API key needed) |

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# set your key (free at https://aistudio.google.com/apikey)
setx GEMINI_API_KEY "your-key"    # Windows; open a new terminal afterwards

pytest                            # 18 tests, offline

# extract one posting
python -m extractor extract "Hiring Python Backend Dev at Nimbus Labs, Pune. Hybrid. 3+ yrs FastAPI, Postgres. 10-14 LPA."

# benchmark 2 models x 3 prompts x 20 postings
python -m extractor run --model gemini:gemini-3.1-flash-lite --model gemini:gemini-3.5-flash --rpm 12

# serve it
uvicorn extractor.api:app --reload    # then open http://127.0.0.1:8000/docs
```

Claude works the same way: `--model claude:claude-opus-5-5` (sign in with `ant auth login`, or set `ANTHROPIC_API_KEY`).

## Scoring rules

- **Field accuracy**: mean of 13 field scores per document (skills count as an F1 between 0 and 1).
- **Hallucination rate**: of all fields whose gold value is empty, the share the model filled in anyway.
- **JSON valid / schema valid**: did the output parse, and did it pass Pydantic validation?
- Output that fails to parse scores 0 on every field.

## Results (20 postings, live Gemini API, Dec 2026)

![results](results/run-20261220-104633/chart.png)

| model | prompt | field accuracy | hallucination rate | JSON / schema valid | p50 latency | avg in / out tokens |
|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | zero_shot | 92.3% | 25.7% | 100% / 100% | 0.77 s | 271 / 167 |
| gemini-3.1-flash-lite | few_shot | 92.0% | 27.0% | 100% / 100% | 0.95 s | 635 / 165 |
| gemini-3.1-flash-lite | **few_shot_guarded** | **94.5%** | **16.2%** | 100% / 95% | 0.99 s | 906 / 163 |
| gemini-3.5-flash (thinking) | zero_shot | **98.4%** | **4.3%** | 100% / 100% | 42.3 s | 271 / 825 |

Full tables, including accuracy by field: [`results/run-20261220-104633/report.md`](results/run-20261220-104633/report.md).

**What I learned**

1. **Explicit rules beat examples.** Few-shot examples alone did nothing (92.0% vs 92.3%). Adding guardrail rules ("use null if not stated", how to convert LPA, how to read "3+ years") cut hallucinations by **37%** (25.7% to 16.2%) and raised accuracy to 94.5%, at the same latency.
2. **The hallucination hotspot is `employment_type`.** The small model assumes "full_time" whenever a posting doesn't say. It scored 35% on that field zero-shot and 55% with the guardrails, while every salary field scored 100%.
3. **A bigger "thinking" model is more accurate but about 55x slower.** gemini-3.5-flash reached 98.4% with 4.3% hallucinations, but took 42 s per posting (vs 0.8 s) and produced 5x the output tokens. **Use flash-lite + guardrails for a real-time API, and the thinking model for offline batch jobs.**
4. **Validation catches what prompts miss.** The one schema failure was a vague "rockstar engineers" post where the model returned `title: null`. Pydantic rejected it, and the API returns a 502 instead of passing bad data downstream.

*Note: the free-tier daily quota for gemini-3.5-flash ran out after 20 calls, so its few-shot variants were not scored. Quota errors are reported as API errors and excluded from quality metrics.*


## Limitations

- 20 documents is enough to compare prompts and spot failure patterns, not to claim tight confidence intervals.
- Gold labels were written by one person; some fields (e.g. whether "walk-in" means on-site) are judgement calls.
- Gemini prices are left blank in `extractor/pricing.py`: fill them in from the official pricing page to get cost per 1k docs.

## Tech

Python · Pydantic · FastAPI · google-genai · anthropic · pytest · matplotlib
