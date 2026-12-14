"""Derive image-modality task variants from Hard inbox tasks."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from charcot_gym.surfaces.scanned_pages import (
    Distribution,
    _fax_number,
    _footer_issuer,
    _paginate,
    render_page,
)


def prepare_multimodal_task(  # noqa: PLR0913
    task: dict[str, Any],
    root: Path,
    *,
    check: bool,
    distribution: Distribution | None = None,
    private_tasks_dir: Path | None = None,
    asset_pages: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Create an image-modality sibling and render its inbox pages."""
    if asset_pages:
        (document,) = task["environment"]["inbox"]["documents"]
        if task["family"] != "document_fhir" or "content" in document:
            raise ValueError("asset-backed pages require a document task without source text")
        return {
            **task,
            "modality": "image",
            "environment": {"inbox": {"documents": [document | {"pages": list(asset_pages)}]}},
        }
    if task.get("difficulty") != "hard" or task.get("family") not in {"claims", "document_fhir"}:
        raise ValueError("multimodal variants require a Hard claims or document_fhir task")
    variant = dict(task)
    split = task["split"]
    if split == "public" and distribution is not None:
        raise ValueError("distributions can only be used for private tasks")
    family = task["family"]
    source_id = task["id"]
    task_prefix = f"{family.replace('_', '-')}-hard-"
    prefix_index = source_id.find(task_prefix)
    if prefix_index < 0:
        raise ValueError(f"Hard task ID must start with {task_prefix}")
    source_prefix = source_id[:prefix_index]
    source_suffix = source_id[prefix_index + len(task_prefix) :]
    variant["id"] = f"{source_prefix}{family.replace('_', '-')}-hard-mm-{source_suffix}"
    variant["modality"] = "image"
    variant["environment"] = {
        "inbox": {"documents": []},
        "portal": task["environment"].get("portal", {}),
    }
    page_layouts: dict[str, str] = {}
    inbox = task["environment"]["inbox"]["documents"]
    for document in inbox:
        pages = []
        page_texts = _paginate(document["content"])
        layouts = (
            distribution.page_layouts.get(document["title"], ())
            if split == "private" and distribution is not None
            else ()
        )
        layout = layouts[0] if layouts else None
        if layout is not None:
            layout_index = int.from_bytes(
                hashlib.sha256(f"{source_id}:{document['document_id']}".encode()).digest()[:8],
                "big",
            ) % len(layouts)
            layout = layouts[layout_index]
            page_layouts[document["document_id"]] = layout.name
        document_seed = int.from_bytes(
            hashlib.sha256(f"{source_id}:{document['document_id']}".encode()).digest()[:8],
            "big",
        )
        for page_number, page_text in enumerate(page_texts, start=1):
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{source_id}:{document['document_id']}:{page_number}".encode()
                ).digest()[:8],
                "big",
            )
            mode_rng = random.Random(document_seed ^ 0x5CA7)
            fax = mode_rng.random() < 0.5
            renderer = layout.render if layout is not None else render_page
            rendered = renderer(
                page_text,
                received_at=document["received_at"],
                page_number=page_number,
                page_count=len(page_texts),
                sender_fax=_fax_number(document_seed),
                fax=fax,
                seed=seed,
                footer_issuer=_footer_issuer(document["content"]),
            )
            filename = (
                hashlib.sha256(
                    f"{variant['id']}:{document['document_id']}:{page_number}".encode()
                ).hexdigest()[:20]
                + ".png"
            )
            if split == "public":
                relative = Path("tasks") / family / "images" / filename
                target = root / "src" / "charcot_gym" / relative
                reference = relative.as_posix()
            else:
                relative = Path("private") / "tasks" / family / "images" / filename
                tasks_dir = private_tasks_dir or root / "private" / "tasks"
                target = tasks_dir / family / "images" / filename
                reference = relative.as_posix()
            if check:
                if not target.is_file() or target.read_bytes() != rendered.png:
                    raise ValueError(f"rendered image differs from artifact: {relative}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(rendered.png)
            pages.append(reference)
        variant["environment"]["inbox"]["documents"].append(
            {key: value for key, value in document.items() if key != "content"} | {"pages": pages}
        )
    variant["gold"] = {key: value for key, value in task["gold"].items() if key != "evidence"}
    variant["metadata"] = dict(task.get("metadata", {}))
    if page_layouts:
        variant["metadata"]["page_layouts"] = page_layouts
    return variant
