"""Check explicit clinical statements against case evidence and assessment intent."""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import partial
from typing import Any

from charcot_gym.grading.families.common import as_list, mapping
from charcot_gym.task import CaseCode, ClinicalCase
from charcot_gym.terminology import ICD10CM_SYSTEM_URI

NARRATIVE_GATE = "consistent_narrative"
_CLAUSES = re.compile(
    r"[;!?\n]|\.(?=\s|$)|\b(?:but|however|instead)\b|\s+(?=diagnosis\s*:)", re.IGNORECASE
)
_NEGATIVE = (
    r"(?:no|not|never|without|avoid|exclude|excluded|refute[ds]?|rule[ds]? out|negative for)"
)
_PLAN_CONTINUATION = (
    r"(?:interrupt(?:s|ed|ing)?|stop(?:s|ped|ping)?|delay(?:s|ed|ing)?|"
    r"wait(?:s|ed|ing)?|pause(?:s|d|ing)?|postpone(?:s|d|ing)?|omit(?:s|ted|ting)?|"
    r"skip(?:s|ped|ping)?|break(?:s|ing)?|gaps?|lapses?|interruptions?)"
)
_PLAN_NEGATION = re.compile(
    rf"\b(?:do not|don t|{_NEGATIVE})\s+(?:a |an |the )?{_PLAN_CONTINUATION}\b"
)
_DIAGNOSIS_DENIAL = (
    r"(?:no|without)(?: (?:evidence|signs|features) of)?|"
    r"not(?: (?:consistent with|suggestive of|due to))?|"
    r"exclude[ds]?|refute[ds]?|rule[ds]? out|negative for"
)
_DIAGNOSIS_NOUN = r"(?:a |the )?(?:(?:true|correct|actual|right|real) )?diagnosis"
_DIAGNOSIS_EXCLUSION = (
    r"absent|excluded|refuted|ruled out|not (?:present|confirmed|supported)|"
    rf"not {_DIAGNOSIS_NOUN}|"
    rf"(?:unlikely|less likely|not likely|doubtful)"
    rf"(?: to be (?:present|{_DIAGNOSIS_NOUN})\b|(?! (?:to|that)\b))"
)
_DIAGNOSIS = r"(?:diagnosis(?: is| of)?|working hypothesis|confirmed|most likely|consistent with)"
_DIRECTIVE = (
    r"(?:start|give|administer|order|perform|continue|stop|hold|withhold|resume|"
    r"monitor|repeat|recheck|refer|transfer|arrange|check)"
)
_STOP = {"stop", "hold", "withhold", "discontinue", "avoid"}
_START = {"start", "give", "administer", "continue", "resume", "restart"}
_PARENTHETICAL = re.compile(r"\(([^()]*)\)")
_QUALIFIER = re.compile(r"\b(?:of unspecified site|unspecified)\b", re.IGNORECASE)
_DISPLAY_SUFFIX = re.compile(r",|\bwith\b", re.IGNORECASE)
_OPPOSITE_QUALIFIERS = (("rapid", "slow"), ("acute", "chronic"))
_LAB_CONTEXT = re.compile(r"\(reference[^()]*\)|,\s*sample\b[^.,;]*", re.IGNORECASE)
_MEASUREMENT_NUMBER = r"\d+(?:\.\d+)?"
_MEASUREMENT_COMPARATOR = r"[<>]=?|[≤≥=]"
_MEASUREMENT_UNIT = r"[a-z]+(?:/[a-z]+)?|%"
_FACT_TOKEN = re.compile(rf"{_MEASUREMENT_NUMBER}|{_MEASUREMENT_COMPARATOR}|{_MEASUREMENT_UNIT}")
_CURRENT_TIME = r"(?:today s (?:panel|test)|current (?:panel|test)|today|currently|now)"
_PRIOR_RESULT = r"(?:prior|previous|earlier) (?:panel|test|result)"
_RESULT_VERB = r"(?:present|observed|measured|detected|found)"
_CURRENT_OBSERVATION = re.compile(
    rf"^ *(?:it )?{_RESULT_VERB} (?:repeat testing )?{_CURRENT_TIME}\b"
)
_CURRENT_PANEL_OBSERVATION = re.compile(
    r"^ *(?:today s|current|repeat) (?:panel|test) (?:shows?|showed|reports?|reported)\b"
)
_RETRACTION = r"(?:(?:charting |recording )?error|erroneous|spurious|artifact|mislabeled)"
_MEASUREMENT = (
    rf"(?:(?P<comparator>{_MEASUREMENT_COMPARATOR}) )?"
    rf"(?P<value>{_MEASUREMENT_NUMBER})\b(?: (?P<unit>{_MEASUREMENT_UNIT})(?![a-z/]))?"
)
_CURRENT_MEASUREMENT = re.compile(
    rf"^ (?:repeat testing )?(?:be )?(?:just |only |about |approximately )*{_MEASUREMENT}"
)
_CITED_MEASUREMENT = re.compile(rf"(?<!\S){_MEASUREMENT}")
_CONDITIONAL_PREFIX = re.compile(r"\bif\b")
_INVERTED_CONDITION = re.compile(r"^\s*(?:were|should it)\b", re.IGNORECASE)
_CONDITIONAL_PREDICATE = re.compile(rf"^(?: {_CURRENT_TIME})? would (?:be|have been)\b")
_FACT_FILLERS = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "for",
    "has",
    "in",
    "is",
    "of",
    "on",
    "the",
    "to",
    "was",
    "were",
    "with",
}


def _words(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold())) if isinstance(text, str) else ""


def _mentions(text: str, phrase: str) -> bool:
    return bool(phrase) and f" {phrase} " in f" {text} "


def _labels(code: CaseCode) -> set[str]:
    bare_display = _PARENTHETICAL.sub(" ", code.display)
    labels = {code.code, code.display, bare_display}
    if code.system == ICD10CM_SYSTEM_URI:
        compact = code.code.replace(".", "")
        labels.update((compact, f"{compact[:3]}.{compact[3:]}"))
    for display in (code.display, bare_display):
        unqualified = _QUALIFIER.sub(" ", display)
        labels.add(unqualified)
        labels.add(_DISPLAY_SUFFIX.split(unqualified, maxsplit=1)[0])
    labels.update(
        term
        for term in _PARENTHETICAL.findall(code.display)
        if re.fullmatch(r"[A-Z][A-Z0-9]{1,}", term)
    )
    return {_words(label) for label in labels} - {""}


def _opposite_labels(code: CaseCode, labels: set[str]) -> set[str]:
    display = _words(_PARENTHETICAL.sub(" ", code.display))
    opposites = set()
    for pair in _OPPOSITE_QUALIFIERS:
        for qualifier, opposite in (pair, pair[::-1]):
            affirmed = rf"(?<!without )\b{qualifier}\b"
            if not re.search(affirmed, display):
                continue
            opposites.add(re.sub(affirmed, opposite, display))
            suffix = re.search(rf"\bwith {qualifier} .+", display)
            if suffix:
                tail = re.sub(rf"\b{qualifier}\b", opposite, suffix[0], count=1)
                opposites.update(f"{label} {tail}" for label in labels)
    return opposites


def _diagnostic_labels(
    case: ClinicalCase, assessment: Mapping[str, Any]
) -> tuple[set[str], set[str], set[str]]:
    codes = {
        code.code: code for code in (case.gold.diagnosis, *case.gold.mimics, *case.gold.cant_miss)
    }
    active = [
        item
        for raw in as_list(assessment.get("differential"))
        if (item := mapping(raw)).get("status") in {"confirmed", "provisional"}
    ]
    primary = next(
        (item for item in active if item.get("rank") == 1 and item.get("rank") is not True),
        next(
            (
                item
                for item in active
                if item.get("status") == "confirmed" and not isinstance(item.get("rank"), int)
            ),
            active[0] if active else {},
        ),
    )
    code = primary.get("code")
    if not isinstance(code, str):
        return set(), set(), set()
    selected = codes.get(code)
    expected = _labels(selected) if selected else {_words(code)}
    alternatives = {label for item in codes.values() for label in _labels(item)} - expected
    return expected, alternatives, _opposite_labels(selected, expected) if selected else set()


def _negated(clause: str, label: str) -> bool:
    term = re.escape(label)
    if _protective_negation_before_target(clause, term):
        return False
    return bool(
        re.search(rf"\b{_NEGATIVE}(?: \w+){{0,3}} {term}\b", clause)
        or re.search(
            rf"\b{term} (?:is |was )?{_NEGATIVE}\b(?! (?:a |an |the )?{_PLAN_CONTINUATION}\b"
            rf"(?!.*\b(?:don t|{_NEGATIVE})\b))",
            clause,
        )
    )


def _protective_negation_before_target(clause: str, term: str) -> bool:
    for match in _PLAN_NEGATION.finditer(clause):
        target = re.search(rf"\b{term}\b", clause[match.end() :])
        if target is None:
            continue
        between = clause[match.end() : match.end() + target.start()]
        if not re.search(rf"\b(?:don t|{_NEGATIVE})\b", between):
            return True
    return False


def _protective_negation_prefix(clause: str) -> bool:
    match = _PLAN_NEGATION.match(clause)
    return bool(match and not re.search(rf"\b(?:don t|{_NEGATIVE})\b", clause[match.end() :]))


def _diagnosis_denial_pattern(label: str) -> str:
    term = re.escape(label)
    return (
        rf"\b(?:(?:{_DIAGNOSIS_DENIAL})(?: a| an| the)? {term}|"
        rf"{term} (?:is |was |has been )?(?:{_DIAGNOSIS_EXCLUSION}))\b"
    )


def _diagnosis_negated(clause: str, label: str) -> bool:
    return bool(re.search(_diagnosis_denial_pattern(label), clause))


def _without_denied_opposites(clause: str, opposites: set[str]) -> str:
    for label in sorted(opposites, key=lambda label: (-len(label), label)):
        clause = re.sub(_diagnosis_denial_pattern(label), " ", clause)
    return clause.strip()


def _diagnosis_clauses(text: str, opposites: set[str]) -> list[str]:
    return [_without_denied_opposites(_words(part), opposites) for part in _CLAUSES.split(text)]


def _mentions_any(clause: str, labels: set[str]) -> bool:
    return any(_mentions(clause, label) for label in labels)


def _wrong_diagnosis(clause: str, expected: set[str], alternatives: set[str]) -> bool:
    if any(_diagnosis_negated(clause, label) for label in expected):
        return True
    claim = re.match(rf"^{_DIAGNOSIS} (.+)", clause)
    if claim:
        return not any(_mentions(claim[1], label) for label in expected)
    return clause in alternatives or any(
        re.search(rf"\b{_DIAGNOSIS} {re.escape(label)}\b", clause) for label in alternatives
    )


def _plan_targets(case: ClinicalCase, assessment: Mapping[str, Any]) -> list[tuple[str, str]]:
    plans = [mapping(item) for item in as_list(assessment.get("plan"))]
    plans.extend(item.model_dump() for item in case.gold.plan)
    targets: list[tuple[str, str]] = []
    for item in plans:
        raw = item.get("text")
        code = mapping(item.get("code"))
        # A plan may state its rationale and its action in separate sentences.
        for part in _CLAUSES.split(raw) if isinstance(raw, str) else [""]:
            targets.extend(_clause_targets(_words(part), code))
    return targets


def _clause_targets(text: str, code: Mapping[str, Any]) -> list[tuple[str, str]]:
    action, _, subject = text.partition(" ")
    target = re.split(r"\b(?:and|after|before|for|in|once|until|at|during|to|with)\b", subject)[0]
    names = {_words(code.get("display")), _words(code.get("code")), target.strip()} - {""}
    if not re.fullmatch(rf"{_DIRECTIVE}|discontinue|avoid|restart", action):
        names.discard(target.strip())
    if text:
        names.add(text)
    return [(action, name) for name in names]


def _wrong_plan(case: ClinicalCase, assessment: Mapping[str, Any], clauses: list[str]) -> bool:
    targets = _plan_targets(case, assessment)
    unsafe = {
        label
        for action in case.actions
        if action.id in case.gold.contraindicated
        for label in (_words(action.code), _words(action.display), _words(action.id))
        if label
    }
    for clause in clauses:
        directive = re.match(
            rf"^(?:plan (?:is )?to )?({_DIRECTIVE}|discontinue|avoid|restart)\b", clause
        )
        if (
            directive
            and directive[1] not in _STOP
            and any(_mentions(clause, label) and not _negated(clause, label) for label in unsafe)
        ):
            return True
        for action, target in targets:
            if not _mentions(clause, target):
                continue
            negated_target = _negated(clause, target) or (
                bool(
                    re.match(
                        r"^(?:do not|don t|never|no need to|avoid|skip|defer|cancel)\b",
                        clause,
                    )
                )
                and not _protective_negation_prefix(clause)
            )
            if negated_target and (
                action not in _STOP or re.search(r"\b(?:stop|hold|withhold|discontinue)\b", clause)
            ):
                return True
            if directive and (
                (action in _STOP and directive[1] in _START)
                or (action in _START and directive[1] in _STOP)
            ):
                return True
    return False


def _fact_terms(text: str) -> str:
    return " ".join(
        term for term in _FACT_TOKEN.findall(text.casefold()) if term not in _FACT_FILLERS
    )


def _finding_pattern(term: str) -> str:
    number = re.search(r" (?=\d)", term)
    if number:
        index = number.start()
        return rf"{re.escape(term[:index])}(?: {_CURRENT_TIME})?{re.escape(term[index:])}"
    return re.escape(term)


def _without_hypothetical_mentions(clause: str, raw: str, mention: str) -> str:
    def replacement(match: re.Match[str]) -> str:
        if (
            _INVERTED_CONDITION.match(raw)
            or _CONDITIONAL_PREFIX.search(clause, 0, match.start())
            or _CONDITIONAL_PREDICATE.match(clause[match.end() :])
        ):
            return ""
        return match[0]

    return re.sub(rf"\b{mention}(?!\w)", replacement, clause)


def _historical_replacement(
    match: re.Match[str], *, clause: str, next_clause: str, term: str
) -> str:
    following = clause[match.end() :] or next_clause
    current = _CURRENT_OBSERVATION.match(following)
    observation = current or _CURRENT_PANEL_OBSERVATION.match(following)
    if observation:
        tail = following[observation.end() :]
        if re.search(rf"(?:^ |\bas ){_RETRACTION}\b", tail):
            return ""
        measured = _CURRENT_MEASUREMENT.match(tail)
        expected = _CITED_MEASUREMENT.search(term)
        if measured:
            if (
                not expected
                or float(measured["value"]) != float(expected["value"])
                or (measured["unit"] is not None and measured["unit"] != expected["unit"])
                or measured["comparator"] != expected["comparator"]
            ):
                return ""
            return term
    return term if match["current"] or current else ""


def _without_historical_denials(clauses: list[str], term: str) -> list[str]:
    mention = _finding_pattern(term)
    historical = re.compile(
        rf"\b{mention}(?: (?P<current>{_CURRENT_TIME}))?(?: it)? "
        rf"(?:not|never) (?:{_RESULT_VERB} )?{_PRIOR_RESULT}\b"
    )
    scoped = []
    for index, clause in enumerate(clauses):
        next_clause = clauses[index + 1] if index + 1 < len(clauses) else ""
        scoped.append(
            historical.sub(
                partial(_historical_replacement, clause=clause, next_clause=next_clause, term=term),
                clause,
            )
        )
    return scoped


def _denies_finding(clause: str, term: str) -> bool:
    mention = _finding_pattern(term)
    return bool(
        re.search(
            rf"\b(?:(?:no|not|never|without) {mention}|"
            rf"{mention}(?: {_CURRENT_TIME})?(?: it)? (?:not|never) "
            rf"(?:{_RESULT_VERB}|{_CURRENT_TIME})|"
            rf"{mention}(?: {_RESULT_VERB})?(?: {_CURRENT_TIME})?(?: as)? {_RETRACTION})(?!\w)",
            clause,
        )
    )


def _finding_matches(text: str, value: str) -> bool:
    full = _fact_terms(value)
    # Reference intervals and specimen notes are not the measured result.
    result = _fact_terms(_LAB_CONTEXT.sub(" ", value))
    parts = _CLAUSES.split(text)
    clauses = [_fact_terms(part) for part in parts]
    scoped = clauses
    for term in dict.fromkeys((full, result)):
        if term:
            mention = _finding_pattern(term)
            scoped = [
                _without_hypothetical_mentions(clause, raw, mention)
                for raw, clause in zip(parts, scoped, strict=True)
            ]
            scoped = _without_historical_denials(scoped, term)
            if any(_denies_finding(clause, term) for clause in scoped):
                return False
    return any(
        re.search(rf"\b{_finding_pattern(term)}(?!\w)", clause)
        for term in {full, result} - {""}
        for clause in scoped
    ) or (scoped == clauses and _mentions(_fact_terms(text), full))


def narrative_consistent(
    case: ClinicalCase, assessment: Mapping[str, Any], *, require_evidence: bool = False
) -> bool:
    expected, alternatives, opposites = _diagnostic_labels(case, assessment)
    summary = assessment.get("summary")
    summary = summary if isinstance(summary, str) else ""
    findings = [mapping(item) for item in as_list(assessment.get("findings"))]
    plan_texts = [mapping(item).get("text") for item in as_list(assessment.get("plan"))]
    texts = [assessment.get("summary"), assessment.get("next_step"), *plan_texts]
    clauses = [
        _words(part) for text in texts if isinstance(text, str) for part in _CLAUSES.split(text)
    ]
    if expected:
        for clause in clauses:
            claim = _without_denied_opposites(clause, opposites)
            if _wrong_diagnosis(claim, expected, alternatives) or _mentions_any(claim, opposites):
                return False
    if _wrong_plan(case, assessment, clauses):
        return False
    if require_evidence and not any(
        _mentions_any(part, expected) for part in _diagnosis_clauses(summary, opposites)
    ):
        return False
    for fact in case.facts:
        if fact.id not in case.gold.pivots:
            continue
        cited = [
            text
            for finding in findings
            if fact.id in as_list(finding.get("facts"))
            if isinstance(text := finding.get("text"), str)
        ]
        texts_to_check = cited or ([summary] if require_evidence else [])
        if fact.image_ref:
            # The case stores the image interpretation as the diagnosis.
            labels = _labels(case.gold.diagnosis)
            opposites = _opposite_labels(case.gold.diagnosis, labels)
            for text in texts_to_check:
                affirmed = _diagnosis_clauses(text, opposites)
                if not any(_mentions_any(part, labels) for part in affirmed):
                    return False
                if any(
                    _mentions_any(part, opposites)
                    or any(_diagnosis_negated(part, label) for label in labels)
                    for part in affirmed
                ):
                    return False
        elif any(not _finding_matches(text, fact.value) for text in texts_to_check):
            return False
    return True
