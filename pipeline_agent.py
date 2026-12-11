"""
===============================================================================
 PHARMA COMPETITIVE PIPELINE INTELLIGENCE AGENT
 (built on Google's Gemma model and the public ClinicalTrials.gov registry)
===============================================================================

WHAT IT DOES
------------
A pharma analyst (for example, in a company's Irish commercial or strategy team)
types in a disease such as "psoriasis", and optionally "our product" and its
mechanism of action. The agent then:

    STEP 1  PLAN     Gemma turns the disease into search terms
                     (synonyms and the drug classes used to treat it).
    STEP 2  SEARCH   Calls the free ClinicalTrials.gov API v2 for active
                     Phase 2 and Phase 3 trials.
    STEP 3  EXTRACT  Takes the hard facts (NCT ID, sponsor, phase, dates)
                     straight from the API's structured fields, and uses Gemma
                     only to name the drug and describe its mechanism.
    STEP 4  DECIDE   Gemma reviews the gaps in what it has found and chooses
                     follow-up searches. This loop is capped so it always ends.
    STEP 5  ASSESS   Scores each competitor's threat out of 100 from phase,
                     timing, sponsor type and (weighted most) how close its
                     mechanism is to ours.
    STEP 6  REPORT   Writes a markdown briefing with a threat table. Every
                     claim cites a trial ID (NCT number) that the API returned.

WHY IT IS "AGENTIC"
-------------------
Steps 2 to 4 form a loop: the agent looks at its own results, decides what is
missing, and chooses its next action (which search to run) by itself, within
limits set in code. A fixed script could not adapt like this to each disease.

HALLUCINATION SAFEGUARDS (search the code for "GUARD" to find each one)
-----------------------------------------------------------------------
    GUARD 1  Every answer from Gemma must be valid JSON in the expected shape.
             If it is not, the agent asks again and explains the error.
    GUARD 2  Facts (phase, sponsor, dates, trial IDs) come only from the API,
             never from Gemma.
    GUARD 3  Gemma may only name a drug that appears in that trial's own record.
    GUARD 4  A mechanism Gemma says came from the registry must be supported by
             the registry text. Otherwise it is relabelled "model knowledge".
    GUARD 5  Every NCT ID in the report is checked in code against the IDs the
             API actually returned. Unverified IDs are removed and logged.
    GUARD 6  Missing fields are shown as "unknown", never guessed.
    GUARD 7  The report keeps FACTS (from the registry) apart from INFERENCE
             (Gemma's interpretation), and labels each one.
    GUARD 8  The follow-up search loop has a hard cap, skips repeated searches,
             and stops early if a round finds nothing new.

HOW TO RUN (on a Mac, inside the project folder with the .venv active)
---------------------------------------------------------------------
    python pipeline_agent.py --demo
    python pipeline_agent.py --disease "atopic dermatitis"
    python pipeline_agent.py --disease psoriasis --our-product "Product X" \
        --our-mechanism "oral TYK2 inhibitor"
    python pipeline_agent.py --demo --mock-llm      (test mode, no Gemma key)

API KEY
-------
This file contains NO API key. Put your own key in a file called ".env" in the
same folder, on one line:

    GEMINI_API_KEY=YOUR_API_KEY_HERE        <-- placeholder, replace with your key

Get a key from Google AI Studio (https://aistudio.google.com/app/apikey).
ClinicalTrials.gov needs no key.

Requirements: pip install google-genai python-dotenv httpx
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import httpx  # HTTP client for ClinicalTrials.gov (install: pip install httpx)

# =============================================================================
# 1. CONFIGURATION
#    All the settings live here, so they are easy to find and change.
# =============================================================================

# The API key is read from the .env file (see the top of this file).
# PLACEHOLDER: GEMINI_API_KEY=YOUR_API_KEY_HERE
API_KEY_ENV_NAME = "GEMINI_API_KEY"

# Gemma models, in order of preference. The first one is reliable. The second
# is larger but often overloaded (HTTP 503), so the agent switches between them.
GEMMA_MODELS = ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]

# Retry settings for Gemma calls. Google's free Gemma models are often
# overloaded (HTTP 503), so the agent is patient: in each "round" it tries
# every model once; if all are busy it waits, doubling the wait each round
# (5s, 10s, 20s, 40s, 60s, 60s ...). With these settings it keeps trying for
# about 5 minutes before giving up on one request.
MAX_RETRY_ROUNDS = 8
# A single Gemma call that takes longer than this is cancelled and retried,
# so the agent can never hang on one request.
GEMMA_TIMEOUT_SECONDS = 90
BACKOFF_START_SECONDS = 5.0
BACKOFF_MAX_SECONDS = 60.0
# Errors worth retrying: rate limit (429) and server-side problems (5xx).
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}

# ClinicalTrials.gov settings.
CT_API_URL = "https://clinicaltrials.gov/api/v2/studies"
CT_STUDY_URL = "https://clinicaltrials.gov/study/{nct_id}"
ACTIVE_STATUSES = ["RECRUITING", "ACTIVE_NOT_RECRUITING",
                   "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION"]
TARGET_PHASES = {"PHASE2", "PHASE3"}
RESULTS_PER_SEARCH = 100      # maximum trials taken from any one search
PAGE_SIZE = 50

# Agent limits (GUARD 8: the loop always ends).
MAX_FOLLOW_UP_ROUNDS = 2      # how many times STEP 4 may send the agent back to search
MAX_SEARCHES_PER_ROUND = 2
EXTRACT_BATCH_SIZE = 6        # drugs sent to Gemma at once in STEP 3 (small = more reliable)
ASSESS_BATCH_SIZE = 12        # drugs rated at once in STEP 5 (keeps answers short)
REPORT_TOP_N = 15             # competitors shown in the threat table

# Intervention types that count as a drug, and names that are not competitors.
DRUG_INTERVENTION_TYPES = {"DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", "GENETIC"}
NON_COMPETITOR_WORDS = ("placebo", "vehicle", "standard of care", "saline", "sham")

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

# STEP 3 answers are saved here, so if a run stops (e.g. Gemma is overloaded),
# the next run reuses them and only asks Gemma about the drugs still missing.
CACHE_FILE = Path(__file__).resolve().parent / "cache" / "extract_cache.json"


# =============================================================================
# 2. CONSOLE OUTPUT HELPERS
#    Clear, step-by-step printing, so the agent's flow is easy to screenshot.
# =============================================================================

def banner(step: str, title: str) -> None:
    """Print a large header at the start of each agent step."""
    line = "=" * 78
    print(f"\n{line}\n {step}: {title}\n{line}")


def info(message: str) -> None:
    print(f"   - {message}")


def warn(message: str) -> None:
    print(f"   ! WARNING: {message}")


def guard(message: str) -> None:
    """Print when a hallucination safeguard steps in (useful for the report)."""
    print(f"   [GUARD] {message}")


# =============================================================================
# 3. DATA STRUCTURES
#    Simple containers for trials, competitors and the agent's memory ("state").
# =============================================================================

@dataclass
class Trial:
    """One clinical trial. Fields marked FACT come straight from the API."""
    nct_id: str                       # FACT, e.g. "NCT01234567"
    title: str                        # FACT
    status: str                       # FACT, e.g. "RECRUITING"
    phases: list[str]                 # FACT, e.g. ["PHASE3"]
    sponsor: str                      # FACT, lead sponsor name
    sponsor_class: str                # FACT, e.g. "INDUSTRY"
    interventions: list[dict]         # FACT, drug arms only (name/type/description)
    primary_completion: str           # FACT, "YYYY-MM(-DD)" or "unknown"
    countries: list[str]              # FACT, countries with trial sites
    found_by: str                     # which search found it
    # Filled in by Gemma in STEP 3 (INFERENCE, checked by GUARDS 3 and 4):
    drug: str = "unknown"
    mechanism: str = "unknown"
    mechanism_source: str = "unknown"  # "registry", "model knowledge" or "unknown"

    @property
    def url(self) -> str:
        return CT_STUDY_URL.format(nct_id=self.nct_id)

    @property
    def phase_label(self) -> str:
        """Human-readable phase, e.g. 'Phase 2/3'."""
        if not self.phases:
            return "unknown"
        numbers = sorted(p.replace("PHASE", "") for p in self.phases)
        return "Phase " + "/".join(numbers)

    def registry_text(self) -> str:
        """All the free text the registry holds about this trial's drugs."""
        parts = [self.title]
        for item in self.interventions:
            parts += [item["name"], item["description"], " ".join(item["other_names"])]
        return " ".join(parts).lower()


@dataclass
class Competitor:
    """One competing drug, built from one or more trials (STEP 5)."""
    drug: str
    sponsor: str
    best_phase: str
    mechanism: str
    mechanism_source: str
    earliest_completion: str
    closeness: str                    # same / related / different / unknown / not assessed
    closeness_rationale: str
    score: int
    score_breakdown: str              # e.g. "P30 + T20 + M40 + S10"
    threat: str                       # High / Medium / Low
    nct_ids: list[str]
    ireland_sites: bool


@dataclass
class AgentState:
    """Everything the agent knows and has done. Passed from step to step."""
    disease: str
    our_product: str
    our_mechanism: str
    plan: dict = field(default_factory=dict)
    searches_done: list[tuple[str, str]] = field(default_factory=list)
    trials: dict[str, Trial] = field(default_factory=dict)   # key = NCT ID
    decision_log: list[str] = field(default_factory=list)
    safeguard_log: list[str] = field(default_factory=list)
    models_used: set[str] = field(default_factory=set)

    def record_guard(self, message: str) -> None:
        """Print a safeguard event and keep it for the report."""
        guard(message)
        self.safeguard_log.append(message)


# =============================================================================
# 4. GEMMA CLIENT, WITH RETRY, BACKOFF AND MODEL FALLBACK
# =============================================================================

class GemmaClient:
    """
    Sends a prompt to Gemma and returns its text answer.

    Reliability: the agent cycles between the Gemma models. In each round it
    tries every model once, starting with the one that last worked ("sticky"
    choice). If all models are busy, it waits and tries again, doubling the
    wait each round (exponential backoff, capped at BACKOFF_MAX_SECONDS).
    A model that gives an error retrying cannot fix (e.g. 404) is dropped.
    """

    def __init__(self, api_key: str):
        # Imported here so test mode (--mock-llm) works without the package.
        from google import genai
        from google.genai import errors, types

        self._types = types
        self._errors = errors
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta",
                                         timeout=GEMMA_TIMEOUT_SECONDS * 1000),  # in ms
        )
        self.last_model = ""

    def generate(self, prompt: str) -> str:
        """Return Gemma's answer to the prompt, or raise RuntimeError if all models fail."""
        config = self._types.GenerateContentConfig(
            temperature=0.2,          # low temperature = more consistent, factual answers
            max_output_tokens=8192,
        )
        problems = []
        usable = list(GEMMA_MODELS)
        wait = BACKOFF_START_SECONDS
        for round_number in range(1, MAX_RETRY_ROUNDS + 1):
            # Try the model that worked last time first, then the others.
            for model in sorted(usable, key=lambda m: m != self.last_model):
                try:
                    response = self._client.models.generate_content(
                        model=model, contents=prompt, config=config)
                    text = (response.text or "").strip()
                    if not text:
                        # Say why it was empty (e.g. MAX_TOKENS), to help diagnose.
                        reason = "unknown"
                        if getattr(response, "candidates", None):
                            reason = str(getattr(response.candidates[0], "finish_reason", "unknown"))
                        raise ValueError(f"empty answer, finish reason {reason}")
                    if round_number > 1 or model != self.last_model and self.last_model:
                        info(f"Answer received from {model}.")
                    self.last_model = model
                    return text
                except self._errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    problems.append(f"{model} round {round_number}: HTTP {code}")
                    if code not in RETRYABLE_HTTP_CODES:
                        warn(f"{model} returned HTTP {code}, which retrying will not fix. "
                             "Dropping this model for this request.")
                        usable.remove(model)
                    else:
                        warn(f"{model} is busy (HTTP {code}). Trying the other model.")
                except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                    problems.append(f"{model} round {round_number}: {exc}")
                    warn(f"{model} problem ({exc}). Trying the other model.")
            if not usable:
                break
            if round_number < MAX_RETRY_ROUNDS:
                pause = min(wait, BACKOFF_MAX_SECONDS) + random.uniform(0, 2)
                info(f"All Gemma models busy (round {round_number}/{MAX_RETRY_ROUNDS}). "
                     f"Waiting {pause:.0f}s before trying again ...")
                time.sleep(pause)
                wait *= 2
        raise RuntimeError("All Gemma models failed: " + "; ".join(problems))


def extract_json(text: str) -> Any:
    """
    Pull the JSON object out of Gemma's answer. Gemma sometimes wraps JSON in
    ```json fences or adds a sentence before it, so we look for the outermost
    { ... } block and parse that.
    """
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the answer")
    return json.loads(cleaned[start:end + 1])


def ask_gemma_json(llm, prompt: str, validate: Callable[[Any], None],
                   state: AgentState, purpose: str, attempts: int = 3) -> dict:
    """
    GUARD 1: ask Gemma for JSON and check its shape with `validate`.
    If the answer is broken, ask again and say what was wrong, so Gemma can
    correct itself. Raise ValueError if it never produces a valid answer.
    """
    current_prompt = prompt
    for attempt in range(1, attempts + 1):
        answer = llm.generate(current_prompt)
        state.models_used.add(getattr(llm, "last_model", "unknown"))
        try:
            data = extract_json(answer)
            validate(data)
            return data
        except (ValueError, KeyError, TypeError) as exc:
            # json.JSONDecodeError is a kind of ValueError, so it is caught too.
            state.record_guard(f"{purpose}: Gemma's answer was invalid ({exc}). "
                               f"Asking again ({attempt}/{attempts}).")
            current_prompt = (prompt + "\n\nYOUR PREVIOUS ANSWER WAS REJECTED because: "
                              f"{exc}. Reply again with ONLY valid JSON in the exact format.")
    raise ValueError(f"{purpose}: no valid JSON from Gemma after {attempts} attempts")


def require(condition: bool, message: str) -> None:
    """Small helper for the validators: raise ValueError with a clear message."""
    if not condition:
        raise ValueError(message)


def is_short_text(value: Any, max_len: int = 80) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= max_len


# =============================================================================
# 5. TOOL: CLINICALTRIALS.GOV SEARCH
#    This is the agent's only source of facts (GUARD 2).
# =============================================================================

def search_clinical_trials(condition: str, intervention: str = "",
                           max_results: int = RESULTS_PER_SEARCH) -> list[dict]:
    """
    Call the ClinicalTrials.gov API v2 and return the raw study records.

    condition    -> the disease, e.g. "psoriasis" (query.cond)
    intervention -> optional drug or drug class, e.g. "IL-23" (query.intr)
    Only active Phase 2 and Phase 3 trials are requested.
    """
    params = {
        "query.cond": condition,
        "filter.overallStatus": ",".join(ACTIVE_STATUSES),
        "filter.advanced": "AREA[Phase](PHASE2 OR PHASE3)",
        "pageSize": PAGE_SIZE,
        "format": "json",
    }
    if intervention:
        params["query.intr"] = intervention

    headers = {"User-Agent": "pipeline-intelligence-agent/1.0 (student project)"}
    studies: list[dict] = []
    with httpx.Client(timeout=30, headers=headers) as http:
        while len(studies) < max_results:
            response = _get_with_retry(http, params)
            if response.status_code == 400 and "filter.advanced" in params:
                # If the API rejects the phase filter, drop it. Phase is still
                # checked in code (in parse_study), so the results stay correct.
                warn("The API rejected the phase filter, so phases will be checked in code.")
                params.pop("filter.advanced")
                continue
            response.raise_for_status()
            payload = response.json()
            studies.extend(payload.get("studies", []))
            token = payload.get("nextPageToken")
            if not token:
                break
            params["pageToken"] = token
    return studies[:max_results]


def _get_with_retry(http: httpx.Client, params: dict, attempts: int = 3) -> httpx.Response:
    """GET with a simple retry, in case of a network blip or a busy server."""
    for attempt in range(1, attempts + 1):
        try:
            response = http.get(CT_API_URL, params=params)
            if response.status_code < 500 and response.status_code != 429:
                return response
            warn(f"ClinicalTrials.gov returned HTTP {response.status_code}, retrying ...")
        except httpx.HTTPError as exc:
            warn(f"Network problem reaching ClinicalTrials.gov ({exc}), retrying ...")
        time.sleep(2 * attempt)
    raise RuntimeError("ClinicalTrials.gov could not be reached. "
                       "Check your internet connection and try again.")


def parse_study(study: dict, found_by: str) -> Trial | None:
    """
    Turn one raw API record into a Trial, using ONLY the API's structured
    fields (GUARD 2). Missing values become "unknown" (GUARD 6).
    Returns None if the trial is not an active Phase 2/3 drug trial.
    """
    proto = study.get("protocolSection", {})
    ident = proto.get("identificationModule", {})
    status = proto.get("statusModule", {})
    sponsor = proto.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
    design = proto.get("designModule", {})
    arms = proto.get("armsInterventionsModule", {})
    locations = proto.get("contactsLocationsModule", {}).get("locations", [])

    nct_id = ident.get("nctId", "")
    phases = design.get("phases", []) or []
    if not re.fullmatch(r"NCT\d{8}", nct_id):
        return None
    if not TARGET_PHASES.intersection(phases):          # phase double-check in code
        return None
    if status.get("overallStatus") not in ACTIVE_STATUSES:
        return None

    # Keep only real drug arms: no placebo, vehicle or standard-of-care arms.
    interventions = []
    for item in arms.get("interventions", []) or []:
        name = (item.get("name") or "").strip()
        if item.get("type") not in DRUG_INTERVENTION_TYPES or not name:
            continue
        if any(word in name.lower() for word in NON_COMPETITOR_WORDS):
            continue
        interventions.append({
            "name": name,
            "type": item.get("type", "unknown"),
            "description": (item.get("description") or "")[:400],
            "other_names": item.get("otherNames", []) or [],
        })
    if not interventions:
        return None

    completion = status.get("primaryCompletionDateStruct", {}).get("date") or "unknown"
    countries = sorted({loc.get("country") for loc in locations if loc.get("country")})

    return Trial(
        nct_id=nct_id,
        title=ident.get("briefTitle") or "unknown",
        status=status.get("overallStatus", "unknown"),
        phases=sorted(phases),
        sponsor=sponsor.get("name") or "unknown",
        sponsor_class=sponsor.get("class") or "unknown",
        interventions=interventions,
        primary_completion=completion,
        countries=countries,
        found_by=found_by,
    )


# =============================================================================
# 6. THE AGENT'S SIX STEPS
# =============================================================================

# ---------- STEP 1: PLAN ------------------------------------------------------

def step1_plan(llm, state: AgentState) -> None:
    """Gemma turns the disease into condition synonyms and drug-class search terms."""
    banner("STEP 1", "PLAN - Gemma designs the search strategy")
    prompt = f"""TASK: PLAN
You are a pharmaceutical competitive-intelligence analyst.
Disease or indication: "{state.disease}"
Our product's mechanism (may be blank): "{state.our_mechanism}"

Produce search terms for the ClinicalTrials.gov registry:
- "condition_terms": the disease name plus up to 3 common synonyms or closely
  related indication names used in trial registries.
- "intervention_terms": up to 5 drug classes or mechanisms (short, e.g. "IL-23",
  "JAK inhibitor") that are in development for this disease. Include our
  product's mechanism class if one was given.
- "rationale": one sentence explaining the strategy.

Reply with ONLY this JSON, no other text:
{{"condition_terms": ["..."], "intervention_terms": ["..."], "rationale": "..."}}"""

    def validate(data):
        require(isinstance(data, dict), "answer must be a JSON object")
        for key in ("condition_terms", "intervention_terms"):
            require(isinstance(data.get(key), list), f"'{key}' must be a list")
            require(all(is_short_text(t, 60) for t in data[key]),
                    f"every item in '{key}' must be a short piece of text")
        require(len(data["condition_terms"]) >= 1, "need at least one condition term")

    try:
        plan = ask_gemma_json(llm, prompt, validate, state, "Plan")
    except (ValueError, RuntimeError) as exc:
        # Fallback plan: search the disease itself and our own mechanism.
        warn(f"{exc}. Using a simple fallback plan instead.")
        plan = {"condition_terms": [state.disease],
                "intervention_terms": [state.our_mechanism] if state.our_mechanism else [],
                "rationale": "Fallback plan (Gemma unavailable): the disease and our mechanism."}

    # The user's own disease always comes first, whatever Gemma said.
    terms = [state.disease] + [t.strip() for t in plan["condition_terms"]
                               if t.strip().lower() != state.disease.lower()]
    plan["condition_terms"] = terms[:4]
    plan["intervention_terms"] = [t.strip() for t in plan["intervention_terms"]][:5]
    state.plan = plan

    info(f"Condition terms:    {', '.join(plan['condition_terms'])}")
    info(f"Drug-class terms:   {', '.join(plan['intervention_terms']) or '(none)'}")
    info(f"Rationale:          {plan.get('rationale', '')}")
    state.decision_log.append(f"Plan: {plan.get('rationale', '')}")


# ---------- STEP 2: SEARCH ----------------------------------------------------

def step2_search(state: AgentState, searches: list[tuple[str, str]]) -> list[Trial]:
    """
    Run each search as (field, term), where field is "condition" or
    "intervention". Return only trials the agent has not seen before.
    """
    banner("STEP 2", "SEARCH - querying ClinicalTrials.gov (live registry data)")
    new_trials: list[Trial] = []
    for field_name, term in searches:
        if (field_name, term.lower()) in state.searches_done:
            continue
        state.searches_done.append((field_name, term.lower()))

        if field_name == "condition":
            raw = search_clinical_trials(condition=term)
            label = f"condition = '{term}'"
        else:
            # Drug-class searches stay inside the user's disease.
            raw = search_clinical_trials(condition=state.disease, intervention=term)
            label = f"drug class = '{term}' within '{state.disease}'"

        added = 0
        for study in raw:
            trial = parse_study(study, found_by=label)
            if trial and trial.nct_id not in state.trials:
                state.trials[trial.nct_id] = trial
                new_trials.append(trial)
                added += 1
        info(f"Search {label}: {len(raw)} records returned, {added} new Phase 2/3 drug trials kept.")

    info(f"Total unique trials collected so far: {len(state.trials)}")
    return new_trials


# ---------- STEP 3: EXTRACT ---------------------------------------------------

def step3_extract(llm, state: AgentState, trials: list[Trial]) -> None:
    """
    Gemma names the investigational drug in each trial and describes its
    mechanism. All other fields already came from the API.
    """
    banner("STEP 3", "EXTRACT - Gemma reads each trial record (facts stay from the API)")
    if not trials:
        info("No new trials to read.")
        return

    # Many trials test the same drug, so Gemma reads each drug only once.
    # One "representative" trial per drug name is sent; its answer is then
    # copied to the other trials of the same drug. This cuts Gemma calls a lot.
    by_drug: dict[str, list[Trial]] = {}
    for t in trials:
        by_drug.setdefault(t.interventions[0]["name"].lower(), []).append(t)
    info(f"{len(trials)} trials test {len(by_drug)} different drugs. "
         "Gemma reads each drug once.")

    # Reuse answers saved by earlier runs (the cache), so a rerun resumes.
    cache = _load_cache()
    representatives = []
    for key, group in by_drug.items():
        if key in cache:
            group[0].drug = cache[key]["drug"]
            group[0].mechanism = cache[key]["mechanism"]
            group[0].mechanism_source = cache[key]["mechanism_source"]
        else:
            representatives.append(group[0])
    if len(representatives) < len(by_drug):
        info(f"{len(by_drug) - len(representatives)} drugs reused from the saved cache; "
             f"{len(representatives)} left for Gemma to read.")

    for start in range(0, len(representatives), EXTRACT_BATCH_SIZE):
        batch = representatives[start:start + EXTRACT_BATCH_SIZE]
        records = [{
            "nct_id": t.nct_id,
            "title": t.title,
            "interventions": [{"name": i["name"], "description": i["description"],
                               "other_names": i["other_names"]} for i in t.interventions],
        } for t in batch]

        prompt = f"""TASK: EXTRACT
You are a pharmaceutical analyst. For each trial record below, identify the
main investigational drug (not the comparator) and its mechanism of action.

Rules:
- "drug" MUST be copied from that trial's own intervention names.
- "mechanism": short, e.g. "IL-23 p19 antibody", "oral TYK2 inhibitor".
- "mechanism_source": "registry" if the mechanism is stated in the record text,
  "model knowledge" if you know it but the record does not say it,
  "unknown" if you are not sure. Never guess: use "unknown" instead.

Trial records:
{json.dumps(records, indent=1)}

Reply with ONLY this JSON, one entry per trial, no other text:
{{"trials": [{{"nct_id": "NCT...", "drug": "...", "mechanism": "...", "mechanism_source": "registry"}}]}}"""

        def validate(data):
            require(isinstance(data, dict) and isinstance(data.get("trials"), list),
                    "answer must contain a 'trials' list")
            for entry in data["trials"]:
                require(isinstance(entry, dict), "each trial entry must be an object")
                require(all(k in entry for k in ("nct_id", "drug", "mechanism", "mechanism_source")),
                        "each entry needs nct_id, drug, mechanism and mechanism_source")

        try:
            data = ask_gemma_json(llm, prompt, validate, state, "Extract")
        except (ValueError, RuntimeError) as exc:
            # Graceful degradation: one failed batch does not stop the agent.
            # These drugs keep "unknown" (GUARD 6) and are retried on the next run.
            warn(f"{exc}. These drugs keep 'unknown' mechanisms for now.")
            continue

        _apply_extraction(state, batch, data["trials"])
        for t in batch:
            if t.mechanism == "unknown":
                continue        # not saved, so the next run asks Gemma again
            cache[t.interventions[0]["name"].lower()] = {
                "drug": t.drug, "mechanism": t.mechanism, "mechanism_source": t.mechanism_source}
        _save_cache(cache)
        info(f"Read drugs {start + 1}-{start + len(batch)} of {len(representatives)}.")

    # Copy each representative's drug and mechanism to its sibling trials.
    for group in by_drug.values():
        for sibling in group[1:]:
            sibling.drug = group[0].drug
            sibling.mechanism = group[0].mechanism
            sibling.mechanism_source = group[0].mechanism_source

    known = sum(1 for t in trials if t.mechanism != "unknown")
    info(f"Mechanism identified for {known} of {len(trials)} new trials.")


def _load_cache() -> dict:
    """Read saved STEP 3 answers (an empty dict if there are none yet)."""
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict) -> None:
    """Save STEP 3 answers after every batch, so no work is lost if a run stops."""
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def _apply_extraction(state: AgentState, batch: list[Trial], entries: list[dict]) -> None:
    """Copy Gemma's answers onto the trials, after checking each one."""
    batch_by_id = {t.nct_id: t for t in batch}
    for entry in entries:
        nct_id = str(entry.get("nct_id", "")).strip().upper()
        trial = batch_by_id.get(nct_id)
        if trial is None:
            # Gemma mentioned a trial we did not send it: discard (GUARD 5).
            state.record_guard(f"Extract: ignored unknown trial ID '{nct_id}' from Gemma.")
            continue

        # GUARD 3: the drug name must appear in this trial's own intervention names.
        drug = str(entry.get("drug", "")).strip()
        names = [i["name"] for i in trial.interventions] + \
                [n for i in trial.interventions for n in i["other_names"]]
        if drug and any(drug.lower() in n.lower() or n.lower() in drug.lower() for n in names):
            trial.drug = drug
        else:
            trial.drug = trial.interventions[0]["name"]
            state.record_guard(f"{nct_id}: Gemma's drug name '{drug}' is not in the record; "
                               f"used the registry name '{trial.drug}' instead.")

        # GUARD 4: a "registry" mechanism must actually be backed by the registry text.
        mechanism = str(entry.get("mechanism", "")).strip() or "unknown"
        source = str(entry.get("mechanism_source", "unknown")).strip().lower()
        if mechanism.lower() == "unknown" or source not in ("registry", "model knowledge"):
            mechanism, source = "unknown", "unknown"
        elif source == "registry" and not _supported_by_text(mechanism, trial.registry_text()):
            state.record_guard(f"{nct_id}: mechanism '{mechanism}' is not in the registry text, "
                               "so it is relabelled 'model knowledge'.")
            source = "model knowledge"
        trial.mechanism, trial.mechanism_source = mechanism, source


def _supported_by_text(claim: str, text: str) -> bool:
    """True if at least one meaningful word of the claim appears in the text."""
    stop_words = {"inhibitor", "antibody", "agonist", "antagonist", "oral", "monoclonal",
                  "selective", "small", "molecule", "receptor", "blocker", "the", "and"}
    words = [w for w in re.findall(r"[a-z0-9\-]+", claim.lower())
             if len(w) >= 3 and w not in stop_words]
    return any(w in text for w in words)


# ---------- STEP 4: DECIDE ----------------------------------------------------

def find_gaps(state: AgentState) -> dict:
    """Work out, in code, what is still missing. Gemma uses this to decide."""
    searched = {term for _, term in state.searches_done}
    trials = list(state.trials.values())
    mechanisms: dict[str, int] = {}
    for t in trials:
        mechanisms[t.mechanism] = mechanisms.get(t.mechanism, 0) + 1
    return {
        "trials_found": len(trials),
        "phase3_trials": sum(1 for t in trials if "PHASE3" in t.phases),
        "trials_with_unknown_mechanism": sum(1 for t in trials if t.mechanism == "unknown"),
        "mechanisms_found": mechanisms,
        "searches_already_done": sorted(searched),
        "planned_condition_terms_not_searched":
            [t for t in state.plan.get("condition_terms", []) if t.lower() not in searched],
        "planned_drug_class_terms_not_searched":
            [t for t in state.plan.get("intervention_terms", []) if t.lower() not in searched],
        "our_mechanism": state.our_mechanism or "(not given)",
    }


def step4_decide(llm, state: AgentState, round_number: int) -> list[tuple[str, str]]:
    """
    The agentic core: Gemma looks at the gaps and chooses the next searches,
    or decides the picture is complete. Code enforces the limits (GUARD 8).
    """
    banner("STEP 4", f"DECIDE - Gemma reviews gaps (round {round_number} of {MAX_FOLLOW_UP_ROUNDS})")
    gaps = find_gaps(state)
    info(f"Trials so far: {gaps['trials_found']} (Phase 3: {gaps['phase3_trials']}), "
         f"unknown mechanisms: {gaps['trials_with_unknown_mechanism']}")

    prompt = f"""TASK: DECIDE
You are leading a competitive-intelligence search on "{state.disease}".
Here is what has been found so far and what is still unsearched:
{json.dumps(gaps, indent=1)}

Decide whether more searching would materially improve the competitor picture.
You may choose up to {MAX_SEARCHES_PER_ROUND} follow-up searches. Each is either
a "condition" search (a disease synonym) or an "intervention" search (a drug
class or mechanism, searched within {state.disease}). Prefer gaps that matter
most to a company whose product mechanism is: {gaps['our_mechanism']}.
Do not repeat a search that is already done.

Reply with ONLY this JSON, no other text:
{{"done": false, "reason": "one sentence", "next_searches": [{{"field": "intervention", "term": "...", "why": "..."}}]}}"""

    def validate(data):
        require(isinstance(data, dict), "answer must be a JSON object")
        require(isinstance(data.get("done"), bool), "'done' must be true or false")
        require(isinstance(data.get("next_searches", []), list), "'next_searches' must be a list")
        for s in data.get("next_searches", []):
            require(s.get("field") in ("condition", "intervention"),
                    "each search 'field' must be 'condition' or 'intervention'")
            require(is_short_text(s.get("term"), 60), "each search needs a short 'term'")

    try:
        decision = ask_gemma_json(llm, prompt, validate, state, "Decide")
    except (ValueError, RuntimeError) as exc:
        warn(f"{exc}. Stopping the search loop safely.")
        return []

    reason = decision.get("reason", "")
    if decision["done"]:
        info(f"Gemma decided the picture is complete: {reason}")
        state.decision_log.append(f"Round {round_number}: stop. {reason}")
        return []

    chosen = []
    for s in decision.get("next_searches", []):
        key = (s["field"], s["term"].strip())
        if (key[0], key[1].lower()) in state.searches_done or key in chosen:
            state.record_guard(f"Decide: skipped repeated search '{key[1]}'.")
            continue
        chosen.append(key)
        info(f"Next search -> {key[0]}: '{key[1]}'  (why: {s.get('why', 'n/a')})")
    chosen = chosen[:MAX_SEARCHES_PER_ROUND]
    state.decision_log.append(
        f"Round {round_number}: {reason} Searches chosen: "
        + (", ".join(f"{f} '{t}'" for f, t in chosen) or "none"))
    return chosen


# ---------- STEP 5: ASSESS ----------------------------------------------------

def step5_assess(llm, state: AgentState) -> list[Competitor]:
    """
    Group trials by drug and score each competitor out of 100:
      P  phase                        up to 30  (FACT)
      T  timing of primary completion up to 20  (FACT)
      M  mechanism closeness to ours  up to 40  (INFERENCE by Gemma)
      S  industry sponsor             up to 10  (FACT)
    Closeness carries the most weight on purpose: a late-stage drug with a
    different mechanism is a smaller threat to OUR product than one that
    works the same way. High = 75 or more, Medium = 55 to 74, Low = under 55.
    """
    banner("STEP 5", "ASSESS - scoring each competitor's threat")

    # Group trials by drug name (case-insensitive).
    groups: dict[str, list[Trial]] = {}
    for trial in state.trials.values():
        groups.setdefault(trial.drug.lower(), []).append(trial)
    info(f"{len(state.trials)} trials grouped into {len(groups)} competing drugs.")

    closeness = _rate_closeness(llm, state, groups) if state.our_mechanism else {}

    competitors = []
    for key, trials in groups.items():
        best = max(trials, key=lambda t: _phase_points(t.phases))
        dates = [t.primary_completion for t in trials if t.primary_completion != "unknown"]
        earliest = min(dates) if dates else "unknown"
        mech_trial = next((t for t in trials if t.mechanism != "unknown"), best)
        rating = closeness.get(key, {"closeness": "not assessed" if not state.our_mechanism
                                     else "unknown", "rationale": ""})

        p = _phase_points(best.phases)
        t = _timing_points(earliest)
        m = _closeness_points(rating["closeness"])
        s = 10 if any(tr.sponsor_class == "INDUSTRY" for tr in trials) else 0
        score = p + t + m + s
        competitors.append(Competitor(
            drug=best.drug,
            sponsor=best.sponsor,
            best_phase=best.phase_label,
            mechanism=mech_trial.mechanism,
            mechanism_source=mech_trial.mechanism_source,
            earliest_completion=earliest,
            closeness=rating["closeness"],
            closeness_rationale=rating["rationale"],
            score=score,
            score_breakdown=f"P{p} + T{t} + M{m} + S{s}",
            threat="High" if score >= 75 else "Medium" if score >= 55 else "Low",
            nct_ids=sorted(t.nct_id for t in trials),
            ireland_sites=any("Ireland" in t.countries for t in trials),
        ))

    competitors.sort(key=lambda c: c.score, reverse=True)
    counts = {level: sum(c.threat == level for c in competitors) for level in ("High", "Medium", "Low")}
    info(f"Threat levels: High {counts['High']}, Medium {counts['Medium']}, Low {counts['Low']}.")
    info("Top 5 competitors:")
    for c in competitors[:5]:
        info(f"{c.threat:<6} {c.score:>3}/100  {c.drug} ({c.sponsor}, {c.best_phase})")
    return competitors


def _phase_points(phases: list[str]) -> int:
    if "PHASE3" in phases and "PHASE2" in phases:
        return 25                      # Phase 2/3 seamless design
    if "PHASE3" in phases:
        return 30
    return 15                          # Phase 2


def _timing_points(completion: str) -> int:
    """Sooner primary completion = sooner data = bigger near-term threat."""
    if completion == "unknown":
        return 5
    try:
        when = datetime.strptime(completion[:7], "%Y-%m").date()
    except ValueError:
        return 5
    months = (when.year - date.today().year) * 12 + (when.month - date.today().month)
    if months <= 12:
        return 20                      # includes dates already passed: results may be imminent
    if months <= 24:
        return 15
    if months <= 36:
        return 10
    return 5


def _closeness_points(closeness: str) -> int:
    # "not assessed" (no mechanism of ours given) is neutral; "unknown" is
    # scored low-ish so a missing mechanism cannot push a drug to High.
    return {"same": 40, "related": 25, "different": 5, "not assessed": 20}.get(closeness, 10)


def _rate_closeness(llm, state: AgentState, groups: dict[str, list[Trial]]) -> dict:
    """
    Ask Gemma how close each drug's mechanism is to ours (INFERENCE).
    Drugs are sent in small batches: one call for 80 drugs can make Gemma's
    answer too long (finish reason MAX_TOKENS), which gives an empty reply.
    Drugs with an unknown mechanism are not sent at all (GUARD 6: no guessing).
    """
    drugs = [{"drug": trials[0].drug, "mechanism": trials[0].mechanism}
             for trials in groups.values() if trials[0].mechanism != "unknown"]
    skipped = len(groups) - len(drugs)
    if skipped:
        info(f"{skipped} drugs have an unknown mechanism, so their closeness stays 'unknown'.")

    def validate(data):
        require(isinstance(data, dict) and isinstance(data.get("ratings"), list),
                "answer must contain a 'ratings' list")
        for r in data["ratings"]:
            require(r.get("closeness") in ("same", "related", "different", "unknown"),
                    "closeness must be same, related, different or unknown")

    ratings = {}
    for start in range(0, len(drugs), ASSESS_BATCH_SIZE):
        batch = drugs[start:start + ASSESS_BATCH_SIZE]
        prompt = f"""TASK: ASSESS
Our product's mechanism: "{state.our_mechanism}" (disease: {state.disease}).
Rate how close each competitor's mechanism is to ours:
"same" = same target and modality, "related" = same pathway or same patient
choice, "different" = different pathway, "unknown" = mechanism unknown.
Keep each rationale under 15 words.

Competitors:
{json.dumps(batch, indent=1)}

Reply with ONLY this JSON, one entry per competitor, no other text:
{{"ratings": [{{"drug": "...", "closeness": "same", "rationale": "short reason"}}]}}"""

        try:
            data = ask_gemma_json(llm, prompt, validate, state, "Assess")
        except (ValueError, RuntimeError) as exc:
            # Graceful degradation: this batch keeps closeness "unknown".
            warn(f"{exc}. Closeness stays 'unknown' for these {len(batch)} drugs.")
            continue

        for r in data["ratings"]:
            key = str(r.get("drug", "")).strip().lower()
            if key not in groups:
                state.record_guard(f"Assess: ignored rating for unknown drug '{r.get('drug')}'.")
                continue
            ratings[key] = {"closeness": r["closeness"],
                            "rationale": str(r.get("rationale", ""))[:200]}
        info(f"Rated closeness for drugs {start + 1}-{start + len(batch)} of {len(drugs)}.")
    return ratings


# ---------- STEP 6: REPORT ----------------------------------------------------

def step6_report(llm, state: AgentState, competitors: list[Competitor]) -> Path:
    """Write the markdown briefing. Every citation is verified (GUARD 5)."""
    banner("STEP 6", "REPORT - writing the briefing with verified citations")
    top = competitors[:REPORT_TOP_N]
    summary = _write_summary(llm, state, top)

    lines = [
        f"# Competitive Pipeline Briefing: {state.disease.title()}",
        "",
        f"*Generated {datetime.now():%d %B %Y %H:%M} by the Pipeline Intelligence Agent.*  ",
        f"*Data: ClinicalTrials.gov API v2 (live). Model: {', '.join(sorted(state.models_used)) or 'n/a'}.*  ",
        f"*Our product: {state.our_product or 'not given'}; mechanism: {state.our_mechanism or 'not given'}.*",
        "",
        "> **How to read this briefing.** FACT = taken directly from the ClinicalTrials.gov",
        "> record. INFERENCE = Gemma's interpretation, which an analyst should check.",
        "> Every NCT ID below was returned by the registry and checked in code.",
        "",
        "## 1. Executive summary (INFERENCE, with cited evidence)",
        "",
        summary,
        "",
        "## 2. Threat table",
        "",
        "Score out of 100 = **P** phase (up to 30, FACT) + **T** timing of primary completion "
        "(up to 20, FACT) + **M** closeness of mechanism to ours (up to 40, INFERENCE) + "
        "**S** industry sponsor (10, FACT). High = 75+, Medium = 55-74, Low = under 55.",
        "",
        "| # | Drug | Sponsor | Phase | Mechanism (source) | Primary completion | "
        "Closeness to ours | Threat | Evidence |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, c in enumerate(top, start=1):
        evidence = ", ".join(_cite(n) for n in c.nct_ids[:4])
        if len(c.nct_ids) > 4:
            evidence += f" +{len(c.nct_ids) - 4} more"
        lines.append(
            f"| {rank} | {_md(c.drug)} | {_md(c.sponsor)} | {c.best_phase} | "
            f"{_md(c.mechanism)} ({c.mechanism_source}) | {c.earliest_completion} | "
            f"{c.closeness} | **{c.threat}** ({c.score}: {c.score_breakdown}) | {evidence} |")

    irish = [c for c in competitors if c.ireland_sites]
    lines += ["", "## 3. Ireland footprint (FACT)", ""]
    if irish:
        lines.append("Competitors with at least one trial site in Ireland, relevant to Irish "
                     "medical-affairs, recruitment and market-access teams:")
        lines += [f"- {_md(c.drug)} ({_md(c.sponsor)}): " + ", ".join(_cite(n) for n in c.nct_ids)
                  for c in irish]
    else:
        lines.append("No competitor in this search lists a trial site in Ireland.")

    lines += ["", "## 4. Agent decision log", ""]
    lines += [f"- {entry}" for entry in state.decision_log]
    lines += ["", "**Searches run:** " + "; ".join(f"{f} '{t}'" for f, t in state.searches_done)]

    unknown_mech = sum(1 for t in state.trials.values() if t.mechanism == "unknown")
    unknown_date = sum(1 for t in state.trials.values() if t.primary_completion == "unknown")
    lines += [
        "", "## 5. Data quality and safeguards", "",
        f"- Trials analysed: {len(state.trials)}. Mechanism unknown: {unknown_mech}. "
        f"Completion date unknown: {unknown_date}.",
        f"- Safeguard interventions during this run: {len(state.safeguard_log)}.",
    ]
    lines += [f"  - {_md(entry)}" for entry in state.safeguard_log]
    lines += [
        "", "## 6. Method and limitations", "",
        "- Only active (recruiting, not yet recruiting, active, or by invitation) Phase 2 and "
        "Phase 3 interventional drug trials on ClinicalTrials.gov are covered. Trials only on "
        "the EU CTIS register, or not yet registered, will be missing.",
        "- Mechanisms labelled 'model knowledge' come from Gemma, not the registry, and must "
        "be verified.",
        "- The threat score is a screening aid, not a forecast of approval or sales.",
        "",
    ]

    REPORTS_DIR.mkdir(exist_ok=True)
    safe_name = re.sub(r"[^a-z0-9]+", "_", state.disease.lower()).strip("_")
    path = REPORTS_DIR / f"pipeline_{safe_name}_{datetime.now():%Y%m%d_%H%M}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    info(f"Report saved to: {path}")
    return path


def _write_summary(llm, state: AgentState, top: list[Competitor]) -> str:
    """Gemma writes the executive summary. Its citations are then verified in code."""
    facts = [{"drug": c.drug, "sponsor": c.sponsor, "phase": c.best_phase,
              "mechanism": c.mechanism, "primary_completion": c.earliest_completion,
              "closeness_to_ours": c.closeness, "threat": c.threat, "nct_ids": c.nct_ids[:4]}
             for c in top]
    prompt = f"""TASK: SUMMARY
You are briefing a pharma commercial team on the "{state.disease}" pipeline.
Our product: {state.our_product or 'not given'} ({state.our_mechanism or 'mechanism not given'}).

Use ONLY the facts below. Write 4 to 6 bullet points ("- ...") on the most
important competitive threats and what they mean for us. End EVERY bullet with
the supporting trial IDs in square brackets, e.g. [NCT########]. Only use trial
IDs from the facts. Do not invent drugs, dates or numbers.

FACTS:
{json.dumps(facts, indent=1)}

Reply with ONLY the bullet points."""

    allowed = set(state.trials)
    text = ""
    for attempt in (1, 2):
        try:
            text = llm.generate(prompt).strip()
        except RuntimeError as exc:
            warn(f"{exc}. The report will have no AI summary; the threat table is unaffected.")
            state.record_guard("Summary: Gemma unavailable, so no AI-written summary was added.")
            return "- No AI summary this run (Gemma was unavailable). See the threat table below."
        state.models_used.add(getattr(llm, "last_model", "unknown"))
        cited = set(re.findall(r"NCT\d{8}", text))
        invalid = cited - allowed
        if not invalid:
            break
        state.record_guard(f"Summary cited trial IDs not returned by the registry: "
                           f"{', '.join(sorted(invalid))} (attempt {attempt}).")
        prompt += ("\n\nYOUR PREVIOUS ANSWER WAS REJECTED because it cited trial IDs that "
                   f"are not in the facts: {', '.join(sorted(invalid))}. Use only the listed IDs.")

    # GUARD 5: remove any unverified ID that is still there.
    def check_id(match: re.Match) -> str:
        nct_id = match.group(1)
        return _cite(nct_id) if nct_id in allowed else "(citation removed: not verified)"

    bullets = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"\[?\b(NCT\d{8})\b\]?", check_id, line)
        if not line.startswith(("-", "*")):
            line = "- " + line
        if "clinicaltrials.gov/study/" not in line:
            # GUARD 7: a claim with no evidence is flagged, not silently trusted.
            line += " *(no citation: treat as unverified inference)*"
            state.record_guard("Summary: a bullet had no citation and was flagged.")
        bullets.append(line)
    return "\n".join(bullets) or "- No summary could be produced."


def _cite(nct_id: str) -> str:
    """Markdown link to the trial's page on ClinicalTrials.gov."""
    return f"[{nct_id}]({CT_STUDY_URL.format(nct_id=nct_id)})"


def _md(text: str) -> str:
    """Stop text from breaking the markdown table."""
    return str(text).replace("|", "/").replace("\n", " ")


# =============================================================================
# 7. ORCHESTRATOR: runs the steps in order, including the decision loop
# =============================================================================

def run_agent(llm, disease: str, our_product: str = "", our_mechanism: str = "") -> Path | None:
    state = AgentState(disease=disease.strip(), our_product=our_product.strip(),
                       our_mechanism=our_mechanism.strip())
    print("\n" + "#" * 78)
    print(f"#  PIPELINE INTELLIGENCE AGENT  |  disease: {state.disease}")
    if state.our_mechanism:
        print(f"#  our product: {state.our_product or '(unnamed)'}  |  mechanism: {state.our_mechanism}")
    print("#" * 78)

    step1_plan(llm, state)

    # First searches: the disease itself plus its first synonym.
    first_searches = [("condition", t) for t in state.plan["condition_terms"][:2]]
    new_trials = step2_search(state, first_searches)
    step3_extract(llm, state, new_trials)

    # STEP 4 loop: the agent decides what to search next, up to the cap (GUARD 8).
    for round_number in range(1, MAX_FOLLOW_UP_ROUNDS + 1):
        next_searches = step4_decide(llm, state, round_number)
        if not next_searches:
            break
        new_trials = step2_search(state, next_searches)
        if not new_trials:
            info("This round found no new trials, so the agent stops searching.")
            state.decision_log.append(f"Round {round_number}: no new trials found; loop ended.")
            break
        step3_extract(llm, state, new_trials)
    else:
        state.decision_log.append("Search loop reached its maximum number of rounds.")

    if not state.trials:
        warn("No active Phase 2/3 drug trials were found. Check the spelling of the "
             "disease or try a broader term.")
        return None

    competitors = step5_assess(llm, state)
    report_path = step6_report(llm, state, competitors)

    banner("DONE", "Summary")
    info(f"Trials analysed: {len(state.trials)} | Competitors: {len(competitors)} | "
         f"High threats: {sum(c.threat == 'High' for c in competitors)}")
    info(f"Safeguard interventions: {len(state.safeguard_log)}")
    info(f"Open the report: {report_path}")
    return report_path


# =============================================================================
# 8. TEST MODE: a fake Gemma, so the pipeline can be tested without an API key
# =============================================================================

class MockGemma:
    """
    Gives fixed, sensible answers to each TASK. Used with --mock-llm to test the
    code (searching, guards, scoring, report) without calling Gemma.
    """
    last_model = "mock-gemma (test mode)"

    def generate(self, prompt: str) -> str:
        if "TASK: PLAN" in prompt:
            return json.dumps({"condition_terms": ["plaque psoriasis"],
                               "intervention_terms": ["IL-23", "TYK2", "IL-17"],
                               "rationale": "Cover the disease, its main subtype and key drug classes."})
        if "TASK: EXTRACT" in prompt:
            records = json.loads(prompt.split("Trial records:\n", 1)[1].split("\n\nReply", 1)[0])
            return json.dumps({"trials": [{"nct_id": r["nct_id"], "drug": r["interventions"][0]["name"],
                                           "mechanism": "unknown", "mechanism_source": "unknown"}
                                          for r in records]})
        if "TASK: DECIDE" in prompt:
            gaps = json.loads(prompt.split("still unsearched:\n", 1)[1].split("\n\nDecide", 1)[0])
            todo = gaps["planned_drug_class_terms_not_searched"]
            return json.dumps({"done": not todo, "reason": "Check the main drug classes.",
                               "next_searches": [{"field": "intervention", "term": t, "why": "planned"}
                                                 for t in todo[:2]]})
        if "TASK: ASSESS" in prompt:
            drugs = json.loads(prompt.split("Competitors:\n", 1)[1].split("\n\nReply", 1)[0])
            return json.dumps({"ratings": [{"drug": d["drug"], "closeness": "unknown",
                                            "rationale": "test mode"} for d in drugs]})
        if "TASK: SUMMARY" in prompt:
            ids = re.findall(r"NCT\d{8}", prompt.split("FACTS:", 1)[1])[:2]
            return (f"- Test-mode summary line citing [{ids[0] if ids else 'NCT00000000'}]\n"
                    "- A fake citation that the guard must remove [NCT99999999]")
        return "{}"


# =============================================================================
# 9. COMMAND LINE ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Pharma competitive pipeline intelligence agent")
    parser.add_argument("--disease", help='disease or indication, e.g. "psoriasis"')
    parser.add_argument("--our-product", default="", help='name of our product, e.g. "Product X"')
    parser.add_argument("--our-mechanism", default="", help='e.g. "oral TYK2 inhibitor"')
    parser.add_argument("--demo", action="store_true",
                        help="run the sample case: psoriasis, Product X, oral TYK2 inhibitor")
    parser.add_argument("--mock-llm", action="store_true",
                        help="test mode: use a fake Gemma (no API key needed)")
    args = parser.parse_args()

    if args.demo:
        args.disease = args.disease or "psoriasis"
        args.our_product = args.our_product or "Product X"
        args.our_mechanism = args.our_mechanism or "oral TYK2 inhibitor"
    if not args.disease:
        # Interactive mode: ask the user, so the script also works with no arguments.
        args.disease = input("Disease or indication (e.g. psoriasis): ").strip()
        args.our_product = input("Our product name (press Enter to skip): ").strip()
        args.our_mechanism = input("Our product's mechanism (press Enter to skip): ").strip()
    if not args.disease:
        sys.exit("A disease or indication is needed.")

    if args.mock_llm:
        llm = MockGemma()
    else:
        try:
            from dotenv import load_dotenv
            load_dotenv()                          # reads GEMINI_API_KEY from .env
        except ImportError:
            pass
        api_key = os.getenv(API_KEY_ENV_NAME)
        if not api_key or api_key == "YOUR_API_KEY_HERE":
            sys.exit(f"No API key found. Create a .env file containing "
                     f"{API_KEY_ENV_NAME}=YOUR_API_KEY_HERE (with your real key).")
        llm = GemmaClient(api_key)

    try:
        run_agent(llm, args.disease, args.our_product, args.our_mechanism)
    except RuntimeError as exc:
        sys.exit(f"\nThe agent stopped: {exc}")


if __name__ == "__main__":
    main()
