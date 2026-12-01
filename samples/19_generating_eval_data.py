"""How eval data (query -> relevant chunk labels) is actually generated in
practice — not hand-written, the way 17_rag_methods_and_eval.py's tiny
6-query EVAL_SET was. That file's eval set was deliberately small to keep
things legible, which is exactly why its conclusions were scoped to "this
k, this eval set" rather than any general claim about the methods. This
file shows the real, scalable alternative: four techniques, each actually
run against this repo's real corpus, not described hypothetically.

  1. Synthetic query generation ("backward" generation) — ask Gemini to
     write questions a passage would answer; the passage IS the ground
     truth, by construction. The dominant technique behind RAGAS-style
     "testset generation," and the main way real eval sets get built at
     any scale beyond a handful of hand-written examples.
  2. Quality filtering — generation alone produces real junk (vague
     questions that could apply to many passages, or ones the passage
     doesn't actually answer). A second LLM call checks "can this
     question actually be answered from only this passage?" and rejects
     it if not. This file reports the real rejection rate, not a
     hypothetical one.
  3. LLM-as-judge relevance labeling — for a query that did NOT come from
     backward-generation (e.g. mined from real user logs, where you don't
     control the wording and don't automatically know the answer), label
     candidate passages' relevance after the fact instead of before.
  4. Pooling — the classic TREC technique: instead of labeling the whole
     corpus for every query, only label the UNION of what several
     different retrieval methods actually returned (the "pool"). It's
     usually tiny compared to the full corpus, and still captures
     everything any reasonable system would have found.
"""

import math
import os
import re
from collections import Counter

import numpy as np
from pydantic import BaseModel

from common import DEFAULT_MODEL, get_client
from google.genai import types
from vector_store import INDEX_PATH, build_index, embed_texts

# ---------------------------------------------------------------------------
# corpus (same one 17_rag_methods_and_eval.py uses)
# ---------------------------------------------------------------------------


def load_corpus() -> tuple[list[str], list[str], np.ndarray]:
    if not os.path.exists(INDEX_PATH):
        build_index()
    data = np.load(INDEX_PATH, allow_pickle=True)
    return list(data["texts"]), list(data["sources"]), data["vectors"]


# ---------------------------------------------------------------------------
# technique 1: synthetic query generation ("backward" generation)
# ---------------------------------------------------------------------------


class QuestionSet(BaseModel):
    questions: list[str]


def generate_questions(chunk_text: str, n: int = 2) -> list[str]:
    """Ask the model for questions THIS passage answers. The passage is
    the ground truth by construction — no separate labeling step needed
    for the generation itself (that's step 2's job, for a different
    reason: checking the generation didn't go wrong)."""
    client = get_client()
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=(
            f"Passage:\n{chunk_text}\n\n"
            f"Write {n} different, natural questions a real user might ask, each of "
            "which this passage directly and fully answers. Use your own words — "
            "don't just lift phrases straight out of the passage."
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=QuestionSet
        ),
    )
    return response.parsed.questions


# ---------------------------------------------------------------------------
# technique 2: quality filtering — catching bad generations for real
# ---------------------------------------------------------------------------


class FilterVerdict(BaseModel):
    answerable: bool
    reason: str


def filter_question(question: str, chunk_text: str) -> FilterVerdict:
    """A second, independent LLM call, asked to be adversarial about the
    first one's output. A generated question can fail this for being too
    vague (generic enough to match almost any passage) or for drifting
    into something the passage doesn't actually support."""
    client = get_client()
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=(
            f"Passage:\n{chunk_text}\n\nQuestion: {question!r}\n\n"
            "Can this question be answered FULLY and SPECIFICALLY using only "
            "this passage, with no outside knowledge? A question vague enough "
            "to plausibly apply to many different passages should be marked "
            "not answerable, even if this passage happens to contain the answer."
        ),
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=FilterVerdict
        ),
    )
    return response.parsed


def build_synthetic_eval_set(texts: list[str], sources: list[str]) -> list[tuple[str, str]]:
    accepted, rejected = [], []
    for text, source in zip(texts, sources):
        for question in generate_questions(text, n=2):
            verdict = filter_question(question, text)
            if verdict.answerable:
                accepted.append((question, source))
            else:
                rejected.append((question, source, verdict.reason))

    print(f"generated {len(accepted) + len(rejected)} candidate questions across {len(texts)} chunks")
    print(f"  accepted: {len(accepted)}")
    print(f"  rejected: {len(rejected)}")
    for question, source, reason in rejected:
        print(f"    REJECTED [{source}] {question!r} — {reason}")
    return accepted


# ---------------------------------------------------------------------------
# technique 3: LLM-as-judge relevance labeling (query wasn't generated by us)
# ---------------------------------------------------------------------------


class RelevanceVerdict(BaseModel):
    relevant: bool
    reason: str


def label_relevance(query: str, candidate_text: str) -> RelevanceVerdict:
    """The scenario this is FOR: a query came from somewhere you don't
    control (real user logs, a support ticket) rather than from step 1 —
    so you don't automatically know which passage, if any, answers it.
    You still need labels to build an eval set; this labels them after
    the fact instead of generating them with the label already attached."""
    client = get_client()
    response = client.models.generate_content(
        model=DEFAULT_MODEL,
        contents=f"Query: {query!r}\nPassage: {candidate_text!r}\n\nDoes this passage answer the query?",
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=RelevanceVerdict
        ),
    )
    return response.parsed


# ---------------------------------------------------------------------------
# technique 4: pooling — label the union of what multiple retrievers
# returned, not the whole corpus
# ---------------------------------------------------------------------------


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Same compact implementation as 17_rag_methods_and_eval.py — kept
    here too (rather than imported) since a module can't import from a
    filename starting with a digit; this file is meant to be read
    standalone anyway."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokenized = [tokenize(d) for d in documents]
        self.doc_len = [len(d) for d in self.tokenized]
        self.avg_len = sum(self.doc_len) / len(self.doc_len)
        self.n_docs = len(documents)
        self.df: Counter = Counter()
        for doc in self.tokenized:
            for term in set(doc):
                self.df[term] += 1

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log((self.n_docs - n + 0.5) / (n + 0.5) + 1)

    def score(self, query: str, doc_index: int) -> float:
        counts = Counter(self.tokenized[doc_index])
        total = 0.0
        for term in tokenize(query):
            if term not in counts:
                continue
            freq = counts[term]
            numerator = freq * (self.k1 + 1)
            denom = freq + self.k1 * (1 - self.b + self.b * self.doc_len[doc_index] / self.avg_len)
            total += self.idf(term) * numerator / denom
        return total

    def order(self, query: str) -> list[int]:
        scores = [self.score(query, i) for i in range(self.n_docs)]
        return sorted(range(self.n_docs), key=lambda i: -scores[i])


def dense_order(query: str, vectors: np.ndarray) -> list[int]:
    query_vec = np.array(embed_texts([query], task_type="RETRIEVAL_QUERY")[0])
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vec)
    scores = (vectors @ query_vec) / np.where(norms == 0, 1e-8, norms)
    return list(np.argsort(-scores))


def build_judgment_pool(query: str, texts: list[str], vectors: np.ndarray, bm25: BM25, top_k: int = 3) -> set[int]:
    """The pool: union of the top_k from each retriever, not every chunk
    in the corpus. Only THIS set needs an expensive judgment call per
    candidate — everything outside it is implicitly treated as not
    relevant, on the (usually safe) assumption that if neither a dense
    nor a lexical retriever surfaced it, it's unlikely to be."""
    return set(dense_order(query, vectors)[:top_k]) | set(bm25.order(query)[:top_k])


def main():
    texts, sources, vectors = load_corpus()
    print(f"corpus: {len(texts)} chunks across {len(set(sources))} documents\n")

    print("=== Technique 1+2: synthetic generation, then quality filtering ===")
    synthetic_eval_set = build_synthetic_eval_set(texts, sources)
    print("\naccepted eval pairs:")
    for question, source in synthetic_eval_set:
        print(f"  [{source}] {question}")

    print(
        f"\n-> {len(synthetic_eval_set)} labeled (query, relevant_doc) pairs generated automatically, "
        "vs. the 6 we wrote by hand in 17_rag_methods_and_eval.py — and this scales to every "
        "chunk in a real corpus, not just ones a human had time to write questions for."
    )

    print("\n=== Technique 3: LLM-as-judge relevance labeling, for an EXTERNAL query ===")
    external_query = "what's the cutoff for expensing something without a receipt?"
    print(f"query (imagine this came from a real user, not generated by us): {external_query!r}")
    for text, source in zip(texts, sources):
        verdict = label_relevance(external_query, text)
        flag = "RELEVANT" if verdict.relevant else "not relevant"
        print(f"  [{flag:<12}] [{source}] {verdict.reason}")

    print("\n=== Technique 4: pooling — label only the union of retrievers' outputs ===")
    bm25 = BM25(texts)
    pool_query = synthetic_eval_set[0][0] if synthetic_eval_set else external_query
    pool = build_judgment_pool(pool_query, texts, vectors, bm25, top_k=3)
    print(f"query: {pool_query!r}")
    print(f"pool size: {len(pool)} chunks out of {len(texts)} total ({len(pool)/len(texts)*100:.0f}% of the corpus)")
    for i in sorted(pool):
        verdict = label_relevance(pool_query, texts[i])
        flag = "RELEVANT" if verdict.relevant else "not relevant"
        print(f"  [{flag:<12}] [{sources[i]}] chunk {i}")


if __name__ == "__main__":
    main()
