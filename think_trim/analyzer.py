"""Deterministic reasoning-waste analyzer for LLM thinking traces."""

from __future__ import annotations

import math
import re
from typing import Sequence

from think_trim.models import (
    AggregateReport,
    CutoffRecommendation,
    StepAnalysis,
    TraceRecord,
    TraceReport,
)

DEFAULT_SAFETY_BUFFER = 64

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while",
        "of", "to", "in", "on", "at", "by", "for", "with", "about", "as", "into",
        "from", "up", "out", "over", "after", "before", "between", "through", "during",
        "is", "am", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may",
        "might", "must", "that", "this", "these", "those", "it", "its", "they", "them",
        "their", "we", "us", "our", "i", "me", "my", "you", "your", "he", "him", "his",
        "she", "her", "so", "also", "just", "only", "very", "too", "not", "no", "yes",
        "here", "there", "now", "well", "let", "lets", "let's", "make", "sure", "see",
        "check", "get", "got", "use", "using", "need", "want", "know", "think", "say",
        "like", "one", "more", "some", "any", "all", "each", "both", "such", "than",
        "what", "which", "who", "whom", "whose", "where", "why", "how", "because",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:'[a-z]+)?")
_CODE_IDENT_RE = re.compile(r"`([^`]{2,40})`")
_QUOTED_RE = re.compile(r'"([^"]{2,40})"')
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|step\s+\d+[:.)])\s+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"(```[\s\S]*?```)", re.MULTILINE)
_ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e|vs|etc|dr|mr|mrs|ms|prof|fig|no|st|approx)\.$", re.IGNORECASE)

# Strong hedge/backtracking phrases that signal filler/re-checking anywhere in a step.
_STRONG_HEDGE_RE = re.compile(
    r"\b(?:"
    r"wait\s+a\s+(?:sec|second|minute|moment)|"
    r"hold\s+on|"
    r"hmm+|"
    r"uh+|um+|"
    r"on\s+second\s+thought|"
    r"let\s+me\s+(?:double[\s-]?check|re[\s-]?check|check\s+again|verify|think\s+again|reconsider|pause|make\s+sure)|"
    r"let'?s\s+(?:double[\s-]?check|re[\s-]?check|check\s+again|verify|make\s+sure)|"
    r"double[\s-]?checking|double[\s-]?check|"
    r"re[\s-]?checking|re[\s-]?check|"
    r"just\s+to\s+be\s+(?:completely\s+)?sure|"
    r"just\s+in\s+case|"
    r"am\s+i\s+(?:really\s+)?sure|"
    r"is\s+that\s+(?:really\s+)?right|"
    r"is\s+that\s+correct|"
    r"could\s+i\s+be\s+wrong|"
    r"did\s+i\s+miss|"
    r"scratch\s+that|"
    r"never\s*mind|"
    r"no,\s*wait|"
    r"or\s+wait|"
    r"but\s+wait|"
    r"second[\s-]?guessing|"
    r"better\s+(?:double[\s-]?)?check|"
    r"not\s+(?:quite|entirely|totally|100%)\s+sure|"
    r"i\s+wonder\s+if"
    r")\b",
    re.IGNORECASE,
)

# Softer hedge markers checked near the start of a step (or in short questioning steps).
_LEADING_HEDGE_RE = re.compile(
    r"^\s*(?:[-*+•]\s+|\d+[.)]\s+)?(?:"
    r"wait\b|"
    r"actually\b|"
    r"or\s+maybe\b|"
    r"maybe\b|"
    r"perhaps\b|"
    r"what\s+if\s+i\b|"
    r"what\s+about\b|"
    r"hang\s+on\b|"
    r"oops\b|"
    r"whoa\b"
    r")",
    re.IGNORECASE,
)

# Strong convergence phrases (decisive conclusion even without final content).
_STRONG_CONVERGENCE_RE = re.compile(
    r"\b(?:"
    r"final\s+answer(?:\s+is|:)|"
    r"so\s+the\s+(?:final\s+)?answer\s+is|"
    r"the\s+answer\s+is|"
    r"in\s+conclusion|"
    r"ready\s+to\s+(?:answer|write|respond|output)|"
    r"i(?:'ll|\s+will)\s+(?:go\s+with|answer|return|output|use)|"
    r"let\s+me\s+(?:now\s+)?(?:write|give|output)\s+the\s+(?:final\s+)?(?:answer|response|solution)|"
    r"that\s+settles\s+it|"
    r"so\s+we\s+(?:are|'re)\s+done"
    r")\b",
    re.IGNORECASE,
)

# General convergence phrases (paired with answer-token overlap).
_CONVERGENCE_RE = re.compile(
    r"\b(?:"
    r"therefore|"
    r"thus|"
    r"hence|"
    r"so\s+we\s+(?:should\s+)?(?:return|use|get|have|choose|need)|"
    r"the\s+result\s+is|"
    r"that\s+(?:gives|means)|"
    r"this\s+gives|"
    r"we\s+should\s+(?:return|use|output)|"
    r"clearly|"
    r"so\s+the\s+best|"
    r"everything\s+checks\s+out|"
    r"confirmed|"
    r"definitely|"
    r"so\s+it(?:'s|\s+is)"
    r")\b",
    re.IGNORECASE,
)

# Uncertainty markers that disqualify a step from counting as convergence.
_UNCERTAINTY_RE = re.compile(
    r"\b(?:"
    r"probably|maybe|perhaps|might\s+be|could\s+be|unless|not\s+sure|uncertain|"
    r"wait|hold\s+on|double[\s-]?check|re[\s-]?check|i\s+guess|presumably"
    r")\b|\?",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count using chars / 4."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4))


def _allocate_proportional(weights: Sequence[float], total: int) -> list[int]:
    """Allocate an integer ``total`` proportionally using largest remainder."""
    if not weights:
        return []
    if total <= 0:
        return [0] * len(weights)

    weight_sum = sum(weights)
    if weight_sum <= 0:
        base, rem = divmod(total, len(weights))
        return [base + (1 if i < rem else 0) for i in range(len(weights))]

    exact = [w * total / weight_sum for w in weights]
    floors = [math.floor(x) for x in exact]
    remainder = total - sum(floors)
    order = sorted(range(len(weights)), key=lambda i: (exact[i] - floors[i], weights[i]), reverse=True)
    for i in order[:remainder]:
        floors[i] += 1
    return floors


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences while avoiding decimals & abbreviations."""
    parts: list[str] = []
    start = 0
    n = len(paragraph)
    i = 0

    while i < n:
        ch = paragraph[i]
        if ch in ".!?":
            # Consume consecutive punctuation like "..." or "?!".
            j = i + 1
            while j < n and paragraph[j] in ".!?":
                j += 1

            # Skip closing quote/paren right after punctuation.
            while j < n and paragraph[j] in "\"')]}":
                j += 1

            # Check for decimal number (e.g. 3.14).
            if ch == "." and i > 0 and j < n and paragraph[i - 1].isdigit() and paragraph[i + 1].isdigit():
                i += 1
                continue

            if j < n and paragraph[j].isspace():
                candidate = paragraph[start:j].strip()
                if not _ABBREV_RE.search(candidate):
                    k = j
                    while k < n and paragraph[k].isspace():
                        k += 1
                    if candidate:
                        parts.append(candidate)
                    start = k
                    i = k
                    continue
        i += 1

    tail = paragraph[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_steps(thinking: str) -> list[str]:
    """Split a thinking trace into logical steps (paragraphs, bullets, sentences)."""
    if not thinking or not thinking.strip():
        return []

    normalized = thinking.replace("\r\n", "\n").replace("\r", "\n").strip()
    steps: list[str] = []

    # Preserve fenced code blocks as atomic chunks.
    segments = _CODE_FENCE_RE.split(normalized)
    for segment in segments:
        if not segment.strip():
            continue
        if segment.startswith("```") and segment.rstrip().endswith("```"):
            steps.append(segment.strip())
            continue

        paragraphs = re.split(r"\n\s*\n+", segment.strip())
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            bullet_count = sum(1 for ln in lines if _BULLET_LINE_RE.match(ln))
            if len(lines) >= 2 and bullet_count >= 2:
                # Group continuation lines under their bullet.
                current = lines[0]
                for ln in lines[1:]:
                    if _BULLET_LINE_RE.match(ln):
                        steps.append(current)
                        current = ln
                    else:
                        current = f"{current} {ln}"
                steps.append(current)
                continue

            joined = " ".join(lines)
            if len(joined) > 140:
                sentences = _split_sentences(joined)
                if len(sentences) >= 2:
                    # Merge tiny trailing fragments (< 25 chars) into their neighbor.
                    merged: list[str] = []
                    for sent in sentences:
                        if merged and len(sent) < 25:
                            merged[-1] = f"{merged[-1]} {sent}"
                        else:
                            merged.append(sent)
                    steps.extend(merged)
                    continue

            steps.append(joined)

    return steps


def _word_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for tok in _word_tokens(text):
        if tok in _STOPWORDS:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        tokens.add(tok)
    return tokens


def _ngrams(tokens: Sequence[str], n: int = 3) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_answer_signature(content: str) -> tuple[set[str], set[str]]:
    """Return ``(content_words, key_tokens)`` extracted from the final answer."""
    if not content or not content.strip():
        return set(), set()

    words = _content_tokens(content)
    keys: set[str] = set()
    for num in _NUMBER_RE.findall(content):
        keys.add(num)
    for ident in _CODE_IDENT_RE.findall(content):
        keys.update(_content_tokens(ident))
    for quoted in _QUOTED_RE.findall(content):
        keys.update(_content_tokens(quoted))
    return words, keys


def _is_loop(
    words: list[str],
    content_set: set[str],
    trigrams: set[tuple[str, ...]],
    history: list[tuple[list[str], set[str], set[tuple[str, ...]]]],
) -> tuple[bool, float, int | None, str]:
    best_sim = 0.0
    best_idx: int | None = None
    best_kind = ""

    for prev_idx, (prev_words, prev_content, prev_trigrams) in enumerate(history):
        if len(words) >= 3 and words == prev_words:
            return True, 1.0, prev_idx, f"exact repeat of step {prev_idx + 1}"

        if len(content_set) >= 4 and len(prev_content) >= 4:
            union = len(content_set | prev_content)
            if union > 0:
                jaccard = len(content_set & prev_content) / union
                if jaccard > best_sim:
                    best_sim = jaccard
                    best_idx = prev_idx
                    best_kind = "jaccard"

        if len(trigrams) >= 4 and len(prev_trigrams) >= 4:
            denom = min(len(trigrams), len(prev_trigrams))
            overlap = len(trigrams & prev_trigrams) / denom
            if overlap > best_sim and overlap >= 0.60:
                best_sim = overlap
                best_idx = prev_idx
                best_kind = "trigram"

    if best_idx is not None:
        if best_kind == "jaccard" and best_sim >= 0.55:
            return True, round(best_sim, 2), best_idx, f"{best_sim:.0%} token overlap with step {best_idx + 1}"
        if best_kind == "trigram" and best_sim >= 0.60:
            return True, round(best_sim, 2), best_idx, f"{best_sim:.0%} repeated 3-gram overlap with step {best_idx + 1}"

    return False, round(best_sim, 2), best_idx, ""


def _match_hedge(text: str) -> str | None:
    strong = _STRONG_HEDGE_RE.search(text)
    if strong:
        return f"hedge marker '{strong.group(0).strip().lower()}'"

    leading = _LEADING_HEDGE_RE.search(text)
    if leading:
        phrase = re.sub(r"^\s*(?:[-*+•]\s+|\d+[.)]\s+)?", "", leading.group(0)).strip().lower()
        return f"leading hedge '{phrase}'"

    if len(text) < 160 and "?" in text:
        soft = re.search(r"\b(?:wait|actually|maybe|perhaps|or\s+should\s+i)\b", text, re.IGNORECASE)
        if soft:
            return f"uncertain backtracking '{soft.group(0).strip().lower()}'"

    return None


_GENERIC_CONCLUSION_WORDS = frozenset(
    {"answer", "final", "result", "results", "solution", "response", "output", "conclusion", "value", "total"}
)


def _is_convergence_step(
    text: str,
    step_content_tokens: set[str],
    answer_words: set[str],
    answer_keys: set[str],
) -> bool:
    if _UNCERTAINTY_RE.search(text):
        return False

    has_strong = _STRONG_CONVERGENCE_RE.search(text) is not None
    has_general = has_strong or (_CONVERGENCE_RE.search(text) is not None)
    if not has_general:
        return False

    if not answer_words and not answer_keys:
        return has_strong

    shared_keys = step_content_tokens & answer_keys
    shared_words = step_content_tokens & answer_words
    meaningful_step = step_content_tokens - _GENERIC_CONCLUSION_WORDS
    meaningful_ans = answer_words - _GENERIC_CONCLUSION_WORDS
    meaningful_shared = meaningful_step & meaningful_ans
    denom = max(1, min(len(meaningful_step), len(meaningful_ans))) if (meaningful_step and meaningful_ans) else max(
        1, min(len(step_content_tokens), len(answer_words))
    )
    overlap_ratio = len(meaningful_shared) / denom if (meaningful_step and meaningful_ans) else len(shared_words) / denom

    # Guard against an early wrong numeric conclusion when the answer has explicit numbers.
    answer_nums = {k for k in answer_keys if _NUMBER_RE.fullmatch(k)}
    step_nums = set(_NUMBER_RE.findall(text))
    if answer_nums and step_nums and not (answer_nums & step_nums):
        if len(answer_nums) <= 2 or overlap_ratio < 0.35:
            return False

    if has_strong:
        return bool(shared_keys or len(meaningful_shared) >= 1 or (not meaningful_ans and len(shared_words) >= 1))

    return bool(shared_keys and len(meaningful_shared) >= 1) or (len(meaningful_shared) >= 2 and overlap_ratio >= 0.25)


def analyze_trace(record: TraceRecord) -> TraceReport:
    """Analyze a single TraceRecord and return its TraceReport."""
    steps_text = split_steps(record.thinking)
    raw_step_weights = [max(1, len(s)) for s in steps_text]

    est_think = estimate_tokens(record.thinking)
    est_ans = estimate_tokens(record.content)

    if record.eval_count is not None and record.eval_count > 0:
        token_source = "eval_count"
        if est_think + est_ans > 0:
            alloc = _allocate_proportional([est_think, est_ans], record.eval_count)
            total_thinking_tokens, estimated_answer_tokens = alloc[0], alloc[1]
            if record.thinking.strip() and total_thinking_tokens == 0:
                total_thinking_tokens = 1
                estimated_answer_tokens = max(0, record.eval_count - 1)
        else:
            total_thinking_tokens = 0
            estimated_answer_tokens = record.eval_count
    else:
        token_source = "chars_div_4"
        total_thinking_tokens = est_think
        estimated_answer_tokens = est_ans

    step_tokens = _allocate_proportional(raw_step_weights, total_thinking_tokens)

    # Pass 1: classify loop, hedge, useful.
    history: list[tuple[list[str], set[str], set[tuple[str, ...]]]] = []
    step_content_list: list[set[str]] = []
    analyses: list[StepAnalysis] = []

    for idx, (text, tok_count) in enumerate(zip(steps_text, step_tokens)):
        words = _word_tokens(text)
        c_tokens = _content_tokens(text)
        trigrams = _ngrams(words, 3)

        is_loop, sim, sim_to, loop_reason = _is_loop(words, c_tokens, trigrams, history)
        if is_loop:
            category = "loop"
            reason = loop_reason
        else:
            hedge_reason = _match_hedge(text)
            if hedge_reason is not None:
                category = "hedge"
                reason = hedge_reason
                sim = 0.0
                sim_to = None
            else:
                category = "useful"
                reason = "new reasoning step"
                sim = 0.0
                sim_to = None

        analyses.append(
            StepAnalysis(
                index=idx,
                text=text,
                category=category,
                tokens=tok_count,
                reason=reason,
                similarity=sim,
                similar_to=sim_to,
            )
        )
        history.append((words, c_tokens, trigrams))
        step_content_list.append(c_tokens)

    # Pass 2: locate earliest verified convergence step.
    answer_words, answer_keys = _extract_answer_signature(record.content)
    convergence_step: int | None = None
    for idx, step in enumerate(analyses):
        if step.category != "useful":
            continue
        if _is_convergence_step(step.text, step_content_list[idx], answer_words, answer_keys):
            convergence_step = idx
            step.reason = "converged on final answer"
            break

    # Pass 3: label post-convergence non-loop steps as tail.
    if convergence_step is not None:
        for step in analyses[convergence_step + 1 :]:
            if step.category == "loop":
                continue
            prev_cat = step.category
            step.category = "tail"
            if prev_cat == "hedge":
                step.reason = f"post-convergence re-check (after step {convergence_step + 1})"
            else:
                step.reason = f"post-convergence tail (after step {convergence_step + 1})"

    useful_tokens = sum(s.tokens for s in analyses if s.category == "useful")
    hedge_tokens = sum(s.tokens for s in analyses if s.category == "hedge")
    loop_tokens = sum(s.tokens for s in analyses if s.category == "loop")
    tail_tokens = sum(s.tokens for s in analyses if s.category == "tail")
    waste_tokens = hedge_tokens + loop_tokens + tail_tokens
    waste_pct = round(100.0 * waste_tokens / total_thinking_tokens, 1) if total_thinking_tokens > 0 else 0.0

    if convergence_step is not None:
        tokens_to_convergence = sum(s.tokens for s in analyses[: convergence_step + 1])
    else:
        tokens_to_convergence = total_thinking_tokens

    truncated = (
        (record.done_reason == "length")
        or bool(record.metadata.get("unclosed_think"))
        or (not record.content.strip() and bool(record.thinking.strip()))
    )

    preview_clean = re.sub(r"\s+", " ", record.content.strip())
    if len(preview_clean) > 220:
        content_preview = preview_clean[:217] + "..."
    else:
        content_preview = preview_clean

    return TraceReport(
        trace_id=record.trace_id,
        model=record.model,
        source=record.source,
        passed=record.passed,
        done_reason=record.done_reason,
        truncated=truncated,
        total_thinking_tokens=total_thinking_tokens,
        estimated_answer_tokens=estimated_answer_tokens,
        token_source=token_source,
        useful_tokens=useful_tokens,
        hedge_tokens=hedge_tokens,
        loop_tokens=loop_tokens,
        tail_tokens=tail_tokens,
        waste_tokens=waste_tokens,
        waste_pct=waste_pct,
        tokens_to_convergence=tokens_to_convergence,
        convergence_step=convergence_step,
        content_preview=content_preview,
        steps=analyses,
    )


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolation percentile (0 <= p <= 100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(ordered[int(k)])
    return ordered[lo] + (k - lo) * (ordered[hi] - ordered[lo])


def _savings_pct(totals: Sequence[int], cutoff: int) -> float:
    raw_sum = sum(totals)
    if raw_sum <= 0:
        return 0.0
    capped_sum = sum(min(t, cutoff) for t in totals)
    pct = 100.0 * (1.0 - capped_sum / raw_sum)
    return round(max(0.0, pct), 1)


def compute_recommendation(
    reports: Sequence[TraceReport],
    safety_buffer: int = DEFAULT_SAFETY_BUFFER,
) -> CutoffRecommendation:
    """Compute recommended num_predict cutoffs (p50, p75, p90) and savings."""
    buf = max(0, int(safety_buffer))
    non_empty = [r for r in reports if (r.total_thinking_tokens + r.estimated_answer_tokens) > 0]
    if not non_empty:
        return CutoffRecommendation(
            p50=0,
            p75=0,
            p90=0,
            safety_buffer=buf,
            current_avg_total_tokens=0.0,
            current_max_total_tokens=0,
            savings_pct_p50=0.0,
            savings_pct_p75=0.0,
            savings_pct_p90=0.0,
            sample_size=0,
        )

    needed = [r.tokens_to_convergence + r.estimated_answer_tokens + buf for r in non_empty]
    totals = [r.total_thinking_tokens + r.estimated_answer_tokens for r in non_empty]

    p50 = max(1, round(percentile(needed, 50)))
    p75 = max(1, round(percentile(needed, 75)))
    p90 = max(1, round(percentile(needed, 90)))

    return CutoffRecommendation(
        p50=p50,
        p75=p75,
        p90=p90,
        safety_buffer=buf,
        current_avg_total_tokens=round(sum(totals) / len(totals), 1),
        current_max_total_tokens=max(totals),
        savings_pct_p50=_savings_pct(totals, p50),
        savings_pct_p75=_savings_pct(totals, p75),
        savings_pct_p90=_savings_pct(totals, p90),
        sample_size=len(non_empty),
    )


def analyze_records(
    records: Sequence[TraceRecord],
    safety_buffer: int = DEFAULT_SAFETY_BUFFER,
) -> AggregateReport:
    """Analyze a sequence of TraceRecords into an AggregateReport."""
    trace_reports = [analyze_trace(rec) for rec in records]
    count = len(trace_reports)

    total_thinking = sum(r.total_thinking_tokens for r in trace_reports)
    total_answer = sum(r.estimated_answer_tokens for r in trace_reports)
    useful = sum(r.useful_tokens for r in trace_reports)
    hedge = sum(r.hedge_tokens for r in trace_reports)
    loop = sum(r.loop_tokens for r in trace_reports)
    tail = sum(r.tail_tokens for r in trace_reports)
    waste = hedge + loop + tail

    waste_pct = round(100.0 * waste / total_thinking, 1) if total_thinking > 0 else 0.0
    avg_waste_pct = round(sum(r.waste_pct for r in trace_reports) / count, 1) if count > 0 else 0.0
    avg_thinking = round(total_thinking / count, 1) if count > 0 else 0.0
    avg_conv = round(sum(r.tokens_to_convergence for r in trace_reports) / count, 1) if count > 0 else 0.0

    truncated_count = sum(1 for r in trace_reports if r.truncated)
    passed_vals = [r.passed for r in trace_reports if r.passed is not None]
    passed_count = sum(1 for v in passed_vals if v) if passed_vals else None
    models = sorted({r.model for r in trace_reports})

    rec = compute_recommendation(trace_reports, safety_buffer=safety_buffer)

    return AggregateReport(
        trace_count=count,
        truncated_count=truncated_count,
        passed_count=passed_count,
        models=models,
        total_thinking_tokens=total_thinking,
        total_answer_tokens=total_answer,
        useful_tokens=useful,
        hedge_tokens=hedge,
        loop_tokens=loop,
        tail_tokens=tail,
        waste_tokens=waste,
        waste_pct=waste_pct,
        avg_waste_pct=avg_waste_pct,
        avg_thinking_tokens=avg_thinking,
        avg_tokens_to_convergence=avg_conv,
        recommendation=rec,
        traces=trace_reports,
    )
