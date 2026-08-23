"""
The single pipeline with two boolean flags (retrieval_conditioning,
prompt_conditioning), rather than four separate code paths -- this is what
lets 04_analyse.py fit main effects + an interaction term instead of just
comparing four unrelated systems.
"""

from __future__ import annotations

import json
import os
import statistics
from typing import Optional

import faiss
import numpy as np
from openai import OpenAI

from personalised_rag.config import (
    FAISS_FILE,
    FAISS_META,
    EMBED_MODEL,
    GENERATE_MODEL,
    TEMPERATURE,
    TOP_K_RETRIEVE,
    TOP_K_FINAL,
)
from personalised_rag.prompts import build_system_prompt, build_user_prompt
from personalised_rag.readability import word_count as count_words
from personalised_rag.reranker import Candidate, ReadabilityReranker, plain_top_k
from personalised_rag.retry import with_retry


class Pipeline:
    def __init__(self, retrieval_conditioning: bool, prompt_conditioning: bool):
        self.retrieval_conditioning = retrieval_conditioning
        self.prompt_conditioning = prompt_conditioning
        self.reranker = ReadabilityReranker()

        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set.")
        self.client = OpenAI(api_key=api_key)

        if not FAISS_FILE.exists() or not FAISS_META.exists():
            raise FileNotFoundError(
                f"Study index not found at {FAISS_FILE}. Run scripts/01_build_index.py first."
            )
        self.index = faiss.read_index(str(FAISS_FILE))
        with open(FAISS_META) as f:
            self.metadata = json.load(f)

    def _embed_query(self, query: str) -> np.ndarray:
        resp = with_retry(
            lambda: self.client.embeddings.create(model=EMBED_MODEL, input=[query]),
            label="embed_query",
        )
        vec = np.array([resp.data[0].embedding], dtype="float32")
        # Matches the index build: normalised so FAISS's inner product
        # (IndexFlatIP) is a cosine similarity, not a raw dot product.
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    def retrieve(self, query: str, persona: Optional[dict]) -> list[Candidate]:
        qvec = self._embed_query(query)
        sims, idxs = self.index.search(qvec, TOP_K_RETRIEVE)
        candidates: list[Candidate] = [
            dict(self.metadata[i], similarity=float(s))
            for s, i in zip(sims[0], idxs[0])
            if i >= 0
        ]

        if self.retrieval_conditioning:
            if not persona:
                raise ValueError("retrieval_conditioning=True requires a persona (for target_grade).")
            return self.reranker.rerank(candidates, target_grade=persona["target_grade"], top_k=TOP_K_FINAL)
        return plain_top_k(candidates, top_k=TOP_K_FINAL)

    def run(self, question: str, persona: Optional[dict]) -> dict:
        """One (question, persona) generation under this pipeline's config.
        `persona` is passed regardless of config -- the flags decide whether
        it's *used* for retrieval, prompting, both, or neither (C1)."""
        retrieved = self.retrieve(question, persona)
        system_prompt = build_system_prompt(persona, self.prompt_conditioning)
        user_prompt = build_user_prompt(question, retrieved)

        resp = with_retry(
            lambda: self.client.chat.completions.create(
                model=GENERATE_MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=400,  # soft backstop above the ~200-word target, not a hard truncation
            ),
            label="generate",
        )
        answer = resp.choices[0].message.content.strip()

        # M1 -- manipulation check, not an outcome: FKGL of what the
        # generator actually received. Logged so M1 (retrieval worked) can be
        # distinguished from M2 (did it survive generation) at analysis time.
        # Median is the pre-specified primary M1 statistic (robust to the
        # skew a single boilerplate/list chunk can still introduce into a
        # 5-document set); mean is also logged for comparison.
        retrieved_fkgls = [c["fkgl"] for c in retrieved]
        retrieved_mean_fkgl = sum(retrieved_fkgls) / len(retrieved_fkgls) if retrieved_fkgls else None
        retrieved_median_fkgl = statistics.median(retrieved_fkgls) if retrieved_fkgls else None

        return {
            "answer": answer,
            "word_count": count_words(answer),
            "retrieved": retrieved,
            "retrieved_contexts": [c["answer"] for c in retrieved],
            "retrieved_mean_fkgl": retrieved_mean_fkgl,
            "retrieved_median_fkgl": retrieved_median_fkgl,
            "retrieved_n": len(retrieved),
            "retrieved_ids": [c.get("chunk_id") for c in retrieved],
        }


def build_pipeline(retrieval_conditioning: bool, prompt_conditioning: bool) -> Pipeline:
    return Pipeline(
        retrieval_conditioning=retrieval_conditioning,
        prompt_conditioning=prompt_conditioning,
    )
