"""Frozen published-literature findings and their FHIR R5 Evidence and Citation views."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, Literal

SNAPSHOT_VERSION = "v1"
DOI_SYSTEM = "https://doi.org"
PMID_SYSTEM = "https://pubmed.ncbi.nlm.nih.gov"
MESH_SYSTEM = "http://id.nlm.nih.gov/mesh"
VARIABLE_ROLE_SYSTEM = "http://hl7.org/fhir/variable-role"
USAGE_CONTEXT_SYSTEM = "http://terminology.hl7.org/CodeSystem/usage-context-type"
MAX_SEARCH_RESULTS = 5
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "than",
        "that",
        "the",
        "to",
        "was",
        "were",
        "which",
        "with",
    ]
)


@dataclass(frozen=True)
class EvidenceRecord:
    """One extracted finding with the GRADE certainty its source states."""

    id: str
    finding: str
    certainty: Literal["high", "moderate"]
    certainty_detail: tuple[Mapping[str, Any], ...]
    statistics: tuple[str, ...]
    focus: tuple[str, ...]
    variables: tuple[tuple[str, str], ...]
    title: str
    year: int
    doi: tuple[str, ...]
    pmid: tuple[str, ...]
    mesh: tuple[tuple[str, str], ...]
    publication_types: tuple[str, ...]
    appraisal: tuple[Mapping[str, Any], ...]

    @property
    def citation_id(self) -> str:
        """Return a Citation id shared by findings from the same publication."""
        source = (self.doi or self.pmid)[0].lower()
        return f"pub-{hashlib.sha256(source.encode()).hexdigest()[:16]}"

    def citation(self) -> dict[str, Any]:
        """Return the citation fields an agent sees in search results."""
        return {
            "title": self.title,
            "year": self.year,
            "doi": list(self.doi),
            "pmid": list(self.pmid),
        }


def _record(raw: Mapping[str, Any]) -> EvidenceRecord:
    citation = raw["citation"]
    return EvidenceRecord(
        id=raw["id"],
        finding=raw["finding"],
        certainty=raw["certainty"],
        certainty_detail=tuple(raw["certainty_detail"]),
        statistics=tuple(item["description"] for item in raw["statistic"]),
        focus=tuple(raw["focus"]),
        variables=tuple((item["role"], item["description"]) for item in raw["variables"]),
        title=citation["title"],
        year=citation["year"],
        doi=tuple(citation["doi"]),
        pmid=tuple(citation["pmid"]),
        mesh=tuple((item["code"], item["display"]) for item in citation["mesh"]),
        publication_types=tuple(citation.get("publication_type", ())),
        appraisal=tuple(raw["appraisal"]),
    )


def _snapshot_files() -> tuple[bytes, dict[str, Any]]:
    root = files("charcot_gym").joinpath("data", "evidence", SNAPSHOT_VERSION)
    manifest: dict[str, Any] = json.loads(root.joinpath("manifest.json").read_text())
    return root.joinpath(manifest["file"]).read_bytes(), manifest


@cache
def load_snapshot() -> dict[str, EvidenceRecord]:
    """Return the frozen snapshot by id after checking it against its manifest."""
    data, manifest = _snapshot_files()
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("evidence snapshot does not match its manifest sha256")
    lines = gzip.decompress(data).decode().splitlines()
    records = {record.id: record for record in map(_record, map(json.loads, lines))}
    if len(records) != manifest["records"]:
        raise ValueError("evidence snapshot record count does not match its manifest")
    return records


def _coding(system: str, code: str, display: str | None = None) -> dict[str, Any]:
    return {
        "coding": [{"system": system, "code": code} | ({"display": display} if display else {})]
    }


def to_fhir(record: EvidenceRecord) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the R5 Evidence for a finding and the Citation for its source."""
    citation_reference = {"reference": f"Citation/{record.citation_id}"}
    evidence = {
        "resourceType": "Evidence",
        "id": record.id,
        "status": "active",
        "description": record.finding,
        "useContext": [
            {
                "code": {"system": USAGE_CONTEXT_SYSTEM, "code": "focus"},
                "valueCodeableConcept": {"text": focus},
            }
            for focus in record.focus
        ],
        "citeAsReference": citation_reference,
        "relatedArtifact": [{"type": "cites", "resourceReference": citation_reference}],
        "variableDefinition": [
            {"description": description, "variableRole": _coding(VARIABLE_ROLE_SYSTEM, role)}
            for role, description in record.variables
        ],
        "certainty": [dict(item) for item in record.certainty_detail],
        "statistic": [{"description": description} for description in record.statistics],
    }
    identifiers = [
        *({"system": DOI_SYSTEM, "value": doi} for doi in record.doi),
        *({"system": PMID_SYSTEM, "value": pmid} for pmid in record.pmid),
    ]
    citation: dict[str, Any] = {
        "resourceType": "Citation",
        "id": record.citation_id,
        "status": "active",
        "title": record.title,
        "citedArtifact": {
            "identifier": identifiers,
            "title": [{"text": record.title}],
            "publicationForm": [{"articleDate": str(record.year)}],
            "classification": [
                {
                    "type": {"text": "MeSH heading"},
                    "classifier": [
                        _coding(MESH_SYSTEM, code, display) for code, display in record.mesh
                    ],
                }
            ]
            if record.mesh
            else [],
        },
    }
    if not citation["citedArtifact"]["classification"]:
        del citation["citedArtifact"]["classification"]
    return evidence, citation


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS}


@cache
def _searchable(record_id: str) -> frozenset[str]:
    record = load_snapshot()[record_id]
    parts = [
        record.finding,
        record.title,
        *record.focus,
        *(description for _, description in record.variables),
        *(part for pair in record.mesh for part in pair),
    ]
    return frozenset(_tokens(" ".join(parts)))


def search(ids: Iterable[str], query: str, limit: int = MAX_SEARCH_RESULTS) -> list[dict[str, Any]]:
    """Rank findings by query token overlap, breaking ties by id."""
    if type(limit) is not int or not 1 <= limit <= MAX_SEARCH_RESULTS:
        raise ValueError(f"limit must be an integer from 1 to {MAX_SEARCH_RESULTS}")
    wanted = _tokens(query)
    if not wanted:
        raise ValueError("query must contain a search term")
    snapshot = load_snapshot()
    ranked = sorted(
        ((len(wanted & _searchable(record_id)), record_id) for record_id in set(ids)),
        key=lambda item: (-item[0], item[1]),
    )
    return [
        {
            "id": record_id,
            "finding": snapshot[record_id].finding,
            "certainty": snapshot[record_id].certainty,
            "focus": list(snapshot[record_id].focus),
            "citation": snapshot[record_id].citation(),
        }
        for overlap, record_id in ranked[:limit]
        if overlap
    ]
