from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

DEFAULT_BASE_URL = "http://localhost:11434"
RECOMMENDED_MODEL = "qwen3.5:4b"
# In this harness's evals (evals/RESULTS.md, research/task-ledger.md) the recommended module holds
# character best and does better on multi-step work; this one is the most reliable at short tasks.
# The boot hint names both.
TASK_MODEL = "ibm/granite4:3b-h"
SPEECH_MODEL = "phonon:31m-en"
SPEECH_SAMPLE_RATE = 24000
VOICE_FX = "program"  # the owner's choice by ear; /voice fx switches and saves
SPEECH_LOCALE = "en-IN"

NUM_CTX = 8192
KEEP_ALIVE = "30m"
NUM_PREDICT = 1024
NUM_PREDICT_REASONING = 2048
MAX_STEPS = 8
MAX_FORMAT_ERRORS = 3
MAX_REQUESTS = 16
TOOL_OUTPUT_CAP = 4000
LIVE_TURN_TIMEOUT = 180


@dataclass(frozen=True)
class Profile:
    tools: bool
    think: Optional[bool]
    locked: bool = False
    note: str = ""
    profiled: bool = True


PROFILES = {
    "qwen3.5:4b": Profile(
        True, False,
        note="holds character best and is the better choice for multi-step work (31% on 4-10 step "
             "tasks); slower and heavier; often writes compound commands that need approval",
    ),
    "ibm/granite4:3b-h": Profile(
        True, None, note="most reliable at short tasks (1-5 steps); invents content on longer ones "
                         "(0% on 4-10 step tasks); plainer voice; no reasoning mode",
    ),
    "lfm3:1.7b": Profile(
        True,
        False,
        note="fastest; weakest at staying in character; searches the web more than it needs to",
    ),
    "qwen3:4b": Profile(True, True, locked=True, note="cannot stop reasoning; 15-55 s per step"),
    "phi4-mini:3.8b-q4_K_M": Profile(False, None, note="chat only: cannot make tool calls"),
    "lfm2.5-thinking:1.2b-q4_K_M": Profile(
        False, True, locked=True, note="chat only: always reasons"
    ),
}


def profile_from_capabilities(capabilities: List[str]) -> Profile:
    return Profile(
        tools="tools" in capabilities,
        think=False if "thinking" in capabilities else None,
        note="unprofiled",
        profiled=False,
    )


def num_predict(think: Optional[bool]) -> int:
    return NUM_PREDICT_REASONING if think else NUM_PREDICT


def full_at(think: Optional[bool]) -> int:
    return NUM_CTX - num_predict(think) - 150


def mask_at(think: Optional[bool]) -> int:
    return full_at(think) - 1000
