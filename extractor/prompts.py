"""Prompt variants under test.

zero_shot        - instructions + schema only
few_shot         - adds two worked examples
few_shot_guarded - few-shot + explicit anti-hallucination and normalisation rules
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .schema import schema_for_prompt

BASE_SYSTEM = (
    "You extract structured data from job postings. "
    "Reply with a single JSON object that matches this schema and nothing else:\n"
    + schema_for_prompt()
)

GUARD_RULES = """
Rules:
1. Use only facts stated in the posting. If a field is not stated, use null (or [] for skills). Never guess.
2. Salaries: convert to full numbers. "LPA" / "lakhs per annum" means x 100000 INR per year. "k" means x 1000.
   "up to 15 LPA" sets salary_max only; "from 6 LPA" sets salary_min only; one exact figure sets both.
3. Experience: "3+ years" -> min 3, max null. "fresher" / "0 years" -> min 0, max 0. A range "2-5" -> 2 and 5.
4. company is the employer. A recruiting agency's client is the company if named; never use the agency or a product name.
5. location: the city/region only. For fully remote roles with no city, use null.
6. skills: short canonical names ("Python", "PostgreSQL", "Docker"); no soft skills, no duplicates.
7. work_mode: "remote" only if the role is fully remote; "hybrid" if mixed; "onsite" if office-based.
"""

# Two examples that are NOT in the evaluation set.
EXAMPLES = [
    (
        "Hiring!! Jr. Data Analyst @ Brightlane Analytics, Pune (WFO 5 days). Freshers welcome. "
        "Must know Excel, SQL; Power BI is a plus. Stipend-to-hire: 3.6 LPA after 6 months. "
        "Mail CV to talent@brightlane.in",
        {
            "title": "Jr. Data Analyst", "company": "Brightlane Analytics", "location": "Pune",
            "work_mode": "onsite", "employment_type": "full_time",
            "experience_min_years": 0, "experience_max_years": 0,
            "salary_min": 360000, "salary_max": 360000, "salary_currency": "INR", "salary_period": "year",
            "skills": ["Excel", "SQL", "Power BI"], "apply_email": "talent@brightlane.in",
        },
    ),
    (
        "Contract role (6 months, fully remote): Senior DevOps Engineer. 5+ yrs with AWS, Terraform "
        "and Kubernetes. Rate $60-75/hr. Apply through our careers page.",
        {
            "title": "Senior DevOps Engineer", "company": None, "location": None,
            "work_mode": "remote", "employment_type": "contract",
            "experience_min_years": 5, "experience_max_years": None,
            "salary_min": 60, "salary_max": 75, "salary_currency": "USD", "salary_period": "hour",
            "skills": ["AWS", "Terraform", "Kubernetes"], "apply_email": None,
        },
    ),
]


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


def _examples_block() -> str:
    parts = []
    for i, (text, out) in enumerate(EXAMPLES, 1):
        parts.append(f"Example {i}\nPosting:\n{text}\nJSON:\n{json.dumps(out)}")
    return "\n\n".join(parts)


def build(variant: str, posting: str) -> Prompt:
    user = f"Posting:\n{posting}\n\nJSON:"
    if variant == "zero_shot":
        return Prompt(BASE_SYSTEM, user)
    if variant == "few_shot":
        return Prompt(BASE_SYSTEM + "\n\n" + _examples_block(), user)
    if variant == "few_shot_guarded":
        return Prompt(BASE_SYSTEM + "\n" + GUARD_RULES + "\n" + _examples_block(), user)
    raise ValueError(f"unknown prompt variant: {variant}")


VARIANTS = ["zero_shot", "few_shot", "few_shot_guarded"]
