"""The target schema: what we want the LLM to pull out of a messy job post."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

WorkMode = Literal["remote", "hybrid", "onsite"]
EmploymentType = Literal["full_time", "part_time", "contract", "internship"]
SalaryPeriod = Literal["year", "month", "hour"]


class JobPosting(BaseModel):
    """Structured view of a job posting. Every field except title may be null."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="Job title as written, without company or location.")
    company: Optional[str] = Field(None, description="Hiring company (not a client or recruiter agency's customer).")
    location: Optional[str] = Field(None, description="City or region. Null for fully remote roles with no location.")
    work_mode: Optional[WorkMode] = None
    employment_type: Optional[EmploymentType] = None
    experience_min_years: Optional[int] = Field(None, ge=0)
    experience_max_years: Optional[int] = Field(None, ge=0)
    salary_min: Optional[float] = Field(None, ge=0, description="Full number, e.g. 8 LPA -> 800000.")
    salary_max: Optional[float] = Field(None, ge=0)
    salary_currency: Optional[str] = Field(None, description="ISO 4217 code, e.g. INR, USD.")
    salary_period: Optional[SalaryPeriod] = None
    skills: list[str] = Field(default_factory=list, description="Technical skills / tools required or preferred.")
    apply_email: Optional[str] = None


FIELDS: list[str] = list(JobPosting.model_fields.keys())


def schema_for_prompt() -> str:
    """A compact, human-readable schema description to put in prompts."""
    return """{
  "title": string,
  "company": string | null,
  "location": string | null,
  "work_mode": "remote" | "hybrid" | "onsite" | null,
  "employment_type": "full_time" | "part_time" | "contract" | "internship" | null,
  "experience_min_years": integer | null,
  "experience_max_years": integer | null,
  "salary_min": number | null,
  "salary_max": number | null,
  "salary_currency": ISO-4217 string | null,
  "salary_period": "year" | "month" | "hour" | null,
  "skills": string[],
  "apply_email": string | null
}"""
