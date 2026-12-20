# Extraction benchmark: run-20261220-104633

![results](chart.png)

## Summary

| model | prompt | n scored | API errors | JSON valid | schema valid | field accuracy | hallucination rate | p50 latency (s) | p95 latency (s) | avg in/out tokens | cost / 1k docs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini:gemini-3.1-flash-lite | few_shot | 20 | 0 | 100.0% | 100.0% | **92.0%** | 27.0% | 0.95 | 3.00 | 635 / 165 | n/a |
| gemini:gemini-3.1-flash-lite | few_shot_guarded | 20 | 0 | 100.0% | 95.0% | **94.5%** | 16.2% | 0.99 | 1.26 | 906 / 163 | n/a |
| gemini:gemini-3.1-flash-lite | zero_shot | 20 | 0 | 100.0% | 100.0% | **92.3%** | 25.7% | 0.77 | 2.17 | 271 / 167 | n/a |
| gemini:gemini-3.5-flash | zero_shot | 19 | 1 | 100.0% | 100.0% | **98.4%** | 4.3% | 42.27 | 114.47 | 271 / 825 | n/a |

## Accuracy by field

| field | gemini-3.1-flash-lite / zero_shot | gemini-3.1-flash-lite / few_shot | gemini-3.1-flash-lite / few_shot_guarded | gemini-3.5-flash / zero_shot |
|---|---|---|---|---|
| title | 100% | 100% | 95% | 100% |
| company | 100% | 100% | 100% | 100% |
| location | 90% | 90% | 90% | 95% |
| work_mode | 95% | 95% | 95% | 100% |
| employment_type | 35% | 35% | 55% | 95% |
| experience_min_years | 100% | 95% | 100% | 100% |
| experience_max_years | 95% | 90% | 95% | 100% |
| salary_min | 100% | 100% | 100% | 100% |
| salary_max | 100% | 100% | 100% | 100% |
| salary_currency | 100% | 100% | 100% | 100% |
| salary_period | 100% | 100% | 100% | 100% |
| skills | 85% | 91% | 98% | 89% |
| apply_email | 100% | 100% | 100% | 100% |
