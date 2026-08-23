"""
Prompt templates: neutral (prompt_conditioning OFF) vs persona-conditioned
(prompt_conditioning ON).

Grounding and the 150-200 word band are present in BOTH cases -- they are
experimental controls, not part of the personalisation manipulation, so
holding them constant across configs prevents them acting as a confound for
H1/H2.
"""

from __future__ import annotations

from typing import Optional

# Present in every config regardless of prompt_conditioning: keeps the
# grounding behaviour and length band constant so a readability difference
# between configs can't just be a groundedness or length difference.
GROUNDING_AND_LENGTH_INSTRUCTION = (
    "Answer the question using ONLY the information in the retrieved documents "
    "below. If the documents do not contain the answer, say so explicitly -- "
    "do not rely on outside medical knowledge.\n\n"
    "Write between 150 and 200 words."
)

NEUTRAL_SYSTEM_PROMPT = (
    "You are a health information assistant helping a patient understand "
    "their condition."
)

# Only injected when prompt_conditioning=True. Deliberately keyed on
# health_literacy alone (not comorbidities) -- literacy is the manipulated
# variable this study measures; comorbidity is a stratification factor for
# H3, not something the prompt or retriever is supposed to react to.
LITERACY_INSTRUCTIONS = {
    "low": (
        "The patient has LOW health literacy. Target a grade 6 reading level "
        "(roughly age 11-12): short sentences, no more than one idea per "
        "sentence, everyday vocabulary. If a medical term is unavoidable, "
        "explain it immediately in plain words."
    ),
    "high": (
        "Write at a grade 12 level. Use appropriate medical terminology and "
        "longer sentences where they improve clarity, but avoid unnecessary "
        "complexity. Aim for educated non-specialist readers."
    ),
}


def build_system_prompt(persona: Optional[dict], prompt_conditioning: bool) -> str:
    if prompt_conditioning and persona:
        literacy_instruction = LITERACY_INSTRUCTIONS[persona["health_literacy"]]
        return f"{NEUTRAL_SYSTEM_PROMPT} {literacy_instruction}"
    return NEUTRAL_SYSTEM_PROMPT


def build_user_prompt(question: str, context_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Document {i}] Topic: {c.get('focus', 'unknown')}\n"
        f"Q: {c.get('question', '')}\nA: {c.get('answer', '')}"
        for i, c in enumerate(context_chunks, 1)
    )
    return (
        f"{GROUNDING_AND_LENGTH_INSTRUCTION}\n\n"
        f"=== Retrieved Documents ===\n{context}\n\n"
        f"=== Question ===\n{question}\n\n"
        "=== Answer ==="
    )
