"""Hybrid dynamic retrieval guidance (v2).

BM25 (field-weighted, re-retrieved every step) fused by reciprocal-rank
fusion with the BGE dense encoder already baked into the official algorithm
image. Dense is optional: any import/model failure falls back to BM25-only
so the method still runs in a bare local checkout.

Improvements over v1 (BM25 top-3 + hints):
- Field weights: goal x3, actions x2 (all actions, capped per token),
  initial observation x1. v1 indexed only the first 5 actions.
- Light stemming + stopword removal on both index and query side.
- Query: goal weighted highest, current observation down-weighted and
  de-duplicated, recent *successful* actions added, failed actions excluded
  from the query (v1 let a long observation / failed actions dominate).
- Prefix alignment: trajectories whose action sequence matches the recent
  successful history get a bonus, and their following action is surfaced as
  a candidate next move (adapted, never copied blindly).
- MMR diversification so top-k is not three near-duplicate trajectories.
- Compact formatter: full numbered action plan per example plus only the
  relevant historical returns, instead of verbose returns for every step.
  Total guidance (hint + failed-action note included) stays within
  max_guidance_chars; v1 appended the hint on top of the budget.
- Guidance cache for repeated calls with an unchanged state.

No new dependencies. Deterministic: stable tie-breaks on task_id.
"""
import math
import re
import sys
from collections import Counter, defaultdict

from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.baselines.bm25 import ADVICE, tokenize, validate_corpus, candidates

HINTS = {
    "alfworld": "Plan: find target object, pick it, apply required transformation "
                "(heat/cool/clean) if stated, then place at destination. Track held "
                "object; do not revisit emptied locations.",
    "webshop": "Check every stated requirement (type, attributes, price cap) before "
               "buying. Search with key attributes, open promising items, verify "
               "options, only buy when all constraints match.",
    "hotpotqa": "Decompose into bridge entities: search first entity, extract linking "
                "fact, search second, verify both facts before answering with exact "
                "entity name.",
}

STOP = frozenset(
    "the a an and or to of in on at for with from by is are was were be been it "
    "this that these those you your i me my we our they their he she his her as "
    "if then than so such into onto over under about after before when where "
    "which who what how can could should would will do does did have has had "
    "not no yes there here please".split()
)


def stem(token):
    """Conservative suffix stripping, applied identically to index and query."""
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("es") and not token.endswith("ss"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token


def terms(text):
    return [stem(t) for t in tokenize(text) if t not in STOP]


# Query-side paraphrase expansion (goal terms only, lower weight). Dense
# retrieval should cover most of this; expansion keeps BM25-only fallback
# from missing e.g. "warm up" vs a corpus that says "heat".
SYNONYMS = {
    "warm": "heat", "chill": "cool", "refrigerate": "cool", "wash": "clean",
    "store": "put", "place": "put", "purchase": "buy", "cost": "price",
    "locate": "search", "born": "birthplace",
}


def _clip(text, limit):
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    marker = " [truncated]"
    return text[: max(0, limit - len(marker))] + marker


def _norm_action(action):
    return " ".join(tokenize(str(action)))


class Hybrid(PlanningAlgorithm):
    def __init__(self, top_k=3, max_chars=8000, use_dense=True, dense_weight=0.8,
                 mmr_lambda=0.03):
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if type(max_chars) is not int or max_chars < 1200:
            raise ValueError("max_guidance_chars must be an integer >= 1200")
        self.top_k = top_k
        self.max_chars = max_chars
        self.use_dense = bool(use_dense)
        self.dense_weight = float(dense_weight)
        self.mmr_lambda = float(mmr_lambda)
        self.corpus = None
        self.docs = []          # weighted term counters
        self.doc_len = []
        self.df = Counter()
        self.avg_len = 1.0
        self.postings = defaultdict(list)
        self.goal_terms = []    # set per doc, for MMR
        self.action_terms = []  # list[set] per doc, for prefix alignment
        self.encoder = None
        self.vectors = None
        self.dense_error = None
        self._cache_key = None
        self._cache_value = None

    # -- indexing ---------------------------------------------------------
    def prepare(self, corpus):
        validate_corpus(corpus)
        self.corpus = corpus
        self.docs, self.doc_len, self.goal_terms, self.action_terms = [], [], [], []
        self.df = Counter()
        self.postings = defaultdict(list)
        for i, row in enumerate(corpus):
            weighted = Counter()
            for t in terms(row["goal"]):
                weighted[t] += 3.0
            for t in terms(row["observations"][0]):
                weighted[t] += 1.0
            action_counts = Counter()
            per_action = []
            for action in row["actions"]:
                toks = terms(action)
                per_action.append(set(toks))
                action_counts.update(toks)
            for t, c in action_counts.items():
                weighted[t] += 2.0 * min(c, 3)
            self.docs.append(weighted)
            self.doc_len.append(sum(weighted.values()) or 1.0)
            self.goal_terms.append(set(terms(row["goal"])))
            self.action_terms.append(per_action)
            for t in weighted:
                self.df[t] += 1
                self.postings[t].append(i)
        self.avg_len = sum(self.doc_len) / max(1, len(self.doc_len))
        self._cache_key = self._cache_value = None
        self._prepare_dense(corpus)

    def _prepare_dense(self, corpus):
        self.vectors = None  # keep self.encoder: reload per domain is wasteful
        self.dense_error = None
        if not self.use_dense:
            return
        try:
            from algorithms.baselines.dense_static import BGEEncoder
            if self.encoder is None:
                self.encoder = BGEEncoder()
            texts = [self.encoder.state_text(r["goal"], r["observations"][0])
                     for r in corpus]
            self.vectors = self.encoder.encode(texts)
        except Exception as error:  # bare checkout / no baked weights: BM25 only
            self.encoder = self.vectors = None
            self.dense_error = f"{type(error).__name__}: {error}"
            print(f"hybrid: dense unavailable, BM25-only ({self.dense_error})",
                  file=sys.stderr)

    def reset(self, initial, corpus):
        if self.corpus is not corpus:
            self.prepare(corpus)
        candidates(corpus, initial)  # raises if nothing else to retrieve
        self.domain = initial.domain
        self._cache_key = self._cache_value = None

    # -- scoring ----------------------------------------------------------
    def _query(self, state):
        q = Counter()
        for t in terms(state.goal):
            q[t] += 3.0
            if t in SYNONYMS:
                q[stem(SYNONYMS[t])] += 1.8
        seen = set()
        for t in terms(state.observation):
            if t not in seen:
                seen.add(t)
                q[t] += 0.7
            if len(seen) >= 200:
                break
        for h in state.history[-5:]:
            if h.get("valid") is not False:
                for t in set(terms(str(h.get("action", "")))):
                    q[t] += 1.2
        if 0 < len(state.available_actions) <= 30:
            avail = set()
            for action in state.available_actions:
                avail.update(terms(action))
            for t in list(avail)[:60]:
                q[t] += 0.3
        return q

    def _bm25_scores(self, q, eligible):
        scores = {}
        n = len(self.docs)
        elig = set(eligible)
        for t, qw in q.items():
            df = self.df.get(t, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i in self.postings[t]:
                if i not in elig:
                    continue
                tf = self.docs[i][t]
                dl = self.doc_len[i]
                scores[i] = scores.get(i, 0.0) + qw * idf * tf * 2.2 / (
                    tf + 1.2 * (0.25 + 0.75 * dl / self.avg_len))
        return scores

    def _dense_scores(self, state, eligible):
        if self.encoder is None or self.vectors is None:
            return {}
        try:
            vec = self.encoder.encode([self.encoder.query(state)])[0]
            sims = self.vectors @ vec
            return {i: float(sims[i]) for i in eligible}
        except Exception as error:
            print(f"hybrid: dense query failed, BM25-only ({error})", file=sys.stderr)
            self.encoder = self.vectors = None
            return {}

    def _alignment(self, i, recent_sets):
        """Best match of recent successful actions inside doc i.

        Returns (alignment 0..1, index of the action after the match)."""
        actions = self.action_terms[i]
        if not recent_sets:
            return 0.0, 0
        k = len(recent_sets)
        best, best_pos = 0.0, 0
        for p in range(len(actions)):
            window = actions[p:p + k]
            if not window:
                break
            total = 0.0
            for recent, cand in zip(recent_sets, window):
                union = recent | cand
                total += (len(recent & cand) / len(union)) if union else 0.0
            score = total / k
            if score > best:
                best, best_pos = score, p + len(window)
        return best, best_pos

    def _rank(self, state):
        eligible = candidates(self.corpus, state)
        bm25 = self._bm25_scores(self._query(state), eligible)
        dense = self._dense_scores(state, eligible)
        fused = {}
        for rank, i in enumerate(sorted(eligible, key=lambda i: (
                -bm25.get(i, 0.0), self.corpus[i]["task_id"]))):
            fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank)
        if dense:
            for rank, i in enumerate(sorted(eligible, key=lambda i: (
                    -dense.get(i, 0.0), self.corpus[i]["task_id"]))):
                fused[i] = fused.get(i, 0.0) + self.dense_weight / (60 + rank)
        recent = [set(terms(str(h.get("action", ""))))
                  for h in state.history[-3:] if h.get("valid") is not False]
        recent = [r for r in recent if r]
        align = {}
        if recent:
            shortlist = sorted(eligible, key=lambda i: -fused[i])[:50]
            for i in shortlist:
                a, pos = self._alignment(i, recent)
                align[i] = (a, pos)
                fused[i] += 0.004 * a  # ~14% of a top RRF score at most
        return fused, align

    def _select(self, fused):
        ordered = sorted(fused, key=lambda i: (-fused[i], self.corpus[i]["task_id"]))
        top = fused[ordered[0]] or 1.0
        selected = []
        pool = ordered[: max(self.top_k * 8, self.top_k)]
        while pool and len(selected) < self.top_k:
            def mmr(i):
                sim = 0.0
                for j in selected:
                    union = self.goal_terms[i] | self.goal_terms[j]
                    if union:
                        sim = max(sim, len(self.goal_terms[i] & self.goal_terms[j])
                                  / len(union))
                return fused[i] / top - self.mmr_lambda * sim
            pick = max(pool, key=lambda i: (mmr(i), -pool.index(i)))
            selected.append(pick)
            pool.remove(pick)
        return selected

    # -- formatting -------------------------------------------------------
    def _format_example(self, row, allowance, align_pos):
        goal = _clip(row["goal"], min(240, allowance // 4))
        initial = _clip(row["observations"][0], min(320, allowance // 3))
        actions = [str(a) for a in row["actions"]]
        plan = " ".join(f"{n}) {a}" for n, a in enumerate(actions, 1))
        head = f"Example goal: {goal}\nInitial: {initial}\nActions: "
        budget = allowance - len(head) - 220  # reserve for relevant returns
        if len(plan) > budget > 0:
            keep = max(0, budget - 24)
            plan = plan[: keep * 2 // 3] + " ... " + plan[-(keep // 3):] if keep else ""
        text = head + plan
        # Historical returns only around the aligned position (or the start).
        start = max(0, min(align_pos - 1, len(actions) - 1)) if actions else 0
        returns = []
        for n in range(start, min(len(actions), start + 3)):
            returns.append(f"{n + 1}) {actions[n]} -> "
                           f"{_clip(row['observations'][n + 1], 160)}")
        if returns:
            text += "\nRelevant historical returns: " + " | ".join(returns)
        return text[:allowance]

    def get_guidance(self, state):
        if self.corpus is None:
            raise ValueError("Call reset/prepare before requesting guidance")
        last = state.history[-1].get("action", "") if state.history else ""
        key = (state.task_id, state.goal, state.observation,
               len(state.history), str(last))
        if key == self._cache_key and self._cache_value is not None:
            return self._cache_value
        fused, align = self._rank(state)
        selected = self._select(fused)

        failed = []
        for h in state.history:
            if h.get("valid") is False:
                a = str(h.get("action", "")).strip()
                if a and a not in failed:
                    failed.append(a)
        done = {_norm_action(h.get("action", "")) for h in state.history}
        failed_norm = {_norm_action(a) for a in failed}
        next_moves = []
        for i in selected:
            pos = align.get(i, (0.0, 0))[1]
            actions = self.corpus[i]["actions"]
            if pos < len(actions):
                cand = str(actions[pos]).strip()
                if (_norm_action(cand) not in done
                        and _norm_action(cand) not in failed_norm
                        and cand not in next_moves):
                    next_moves.append(cand)
        header_parts = [ADVICE]
        hint = HINTS.get(state.domain, "")
        if hint:
            header_parts.append(hint)
        if next_moves:
            header_parts.append(
                "Candidate next moves from similar trajectories "
                "(adapt objects/IDs to the current task): "
                + "; ".join(_clip(m, 120) for m in next_moves[:5]))
        if failed:
            header_parts.append("Avoid repeating failed actions: "
                                + "; ".join(_clip(a, 100) for a in failed[-3:]))
        header = "\n".join(header_parts)
        remaining = self.max_chars - len(header) - 2 * len(selected)
        allowance = max(400, remaining // max(1, len(selected)))
        sections = [header]
        for i in selected:
            sections.append(self._format_example(
                self.corpus[i], allowance, align.get(i, (0.0, 0))[1]))
        text = "\n\n".join(sections)[: self.max_chars]
        guidance = Guidance(text, tuple(self.corpus[i]["task_id"] for i in selected))
        self._cache_key, self._cache_value = key, guidance
        return guidance


def create_algorithm(config):
    config = config or {}
    opts = dict(config.get("options", {}) or {})
    return Hybrid(
        top_k=opts.get("top_k", config.get("top_k", 3)),
        max_chars=opts.get("max_guidance_chars",
                           opts.get("max_chars", config.get("max_guidance_chars", 8000))),
        use_dense=opts.get("use_dense", True),
        dense_weight=opts.get("dense_weight", 0.8),
        mmr_lambda=opts.get("mmr_lambda", 0.03),
    )
