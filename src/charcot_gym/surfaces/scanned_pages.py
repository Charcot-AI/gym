"""Render inbox documents as deterministic scanned or faxed pages."""

from __future__ import annotations

import io
import math
import random
import re
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import PIL
from PIL import Image, ImageDraw, ImageFilter, ImageFont


class PageRenderer(Protocol):
    """Render one document page."""

    def __call__(  # noqa: PLR0913
        self,
        text: str,
        *,
        received_at: str,
        page_number: int,
        page_count: int,
        sender_fax: str,
        fax: bool,
        seed: int,
        footer_issuer: str | None = None,
    ) -> RenderedPage:
        """Return a rendered page."""


@dataclass(frozen=True)
class PageLayout:
    """Named page renderer."""

    name: str
    render: PageRenderer


@dataclass(frozen=True)
class Distribution:
    """Private task composition and rendering choices."""

    page_layouts: Mapping[str, tuple[PageLayout, ...]]
    document_trap_pairs: tuple[tuple[str, str], ...] = ()
    claim_pack_cycle: tuple[tuple[str, ...], ...] = ()


_PAGE_SIZE = (1300, 1680)
_LINE_HEIGHT = 30
_PILLOW_VERSION = "11.3.0"


@dataclass(frozen=True)
class RenderedPage:
    """PNG bytes and reserved layout bounding boxes."""

    png: bytes
    text_boxes: tuple[tuple[float, float, float, float], ...]
    header_box: tuple[float, float, float, float]
    stamp_box: tuple[float, float, float, float]
    table_row_drifts: tuple[tuple[float, float], ...]


def overlay_identity(
    png: bytes, boxes: tuple[tuple[int, int, int, int], ...], identity: str
) -> bytes:
    """Draw synthetic identity without modifying pixels outside approved slots."""
    if not boxes:
        return png
    # Pillow reduces high-bit-depth color PNGs when decoding them for drawing.
    if png[24] > 8:
        raise ValueError("identity slots require PNGs with at most 8 bits per channel")
    with Image.open(io.BytesIO(png)) as source:
        page = source.convert("RGBA")
    font_path = Path(__file__).parents[1] / "assets" / "fonts" / "DejaVuSans.ttf"
    for box in boxes:
        header = page.crop(box)
        draw = ImageDraw.Draw(header)
        for size in range(min(24, header.height), 5, -1):
            font = ImageFont.truetype(str(font_path), size)
            x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), identity, font=font)
            if x1 - x0 <= header.width and y1 - y0 <= header.height:
                draw.multiline_text((-x0, -y0), identity, font=font, fill=(0, 0, 0, 255))
                page.paste(header, box)
                break
        else:
            raise ValueError("synthetic identity does not fit its approved slot")
    target = io.BytesIO()
    page.info.clear()
    page.save(target, format="PNG")
    return target.getvalue()


def render_page(  # noqa: PLR0913
    text: str,
    *,
    received_at: str,
    page_number: int,
    page_count: int,
    sender_fax: str,
    fax: bool,
    seed: int,
    footer_issuer: str | None = None,
) -> RenderedPage:
    """Render a deterministic monochrome scan with collision-free margins."""
    if PIL.__version__ != _PILLOW_VERSION:
        raise ValueError(f"expected Pillow {_PILLOW_VERSION}, found {PIL.__version__}")
    rng = random.Random(seed)
    font_path = Path(__file__).parents[1] / "assets" / "fonts"
    dense = any(
        title in text
        for title in (
            "RESULTS",
            "COMPOUNDING WORKSHEET",
            "BILLED LINES",
            "MEDICARE SECONDARY",
        )
    )
    font_size = 20 if dense else 22
    font = ImageFont.truetype(str(font_path / "DejaVuSansMono.ttf"), font_size)
    bold = ImageFont.truetype(str(font_path / "DejaVuSans.ttf"), 24)
    image = Image.new("L", _PAGE_SIZE, 255)
    draw = ImageDraw.Draw(image)
    header = f"FAX {received_at}  PAGE {page_number}/{page_count}  FROM {sender_fax}"
    header_box = draw.textbbox((50, 38), header, font=bold)
    draw.text((50, 38), header, fill=25, font=bold)
    width = 98 if dense else 64
    max_lines = 32 if dense else 38
    text_x = 50 if dense else 92

    def wrap_paragraph(paragraph: str) -> list[str]:
        paragraph_width = width
        wrapped = textwrap.wrap(
            paragraph,
            width=paragraph_width,
            break_long_words=False,
        )
        while any(draw.textbbox((text_x, 0), line, font=font)[2] > 1200 for line in wrapped):
            paragraph_width -= 1
            if paragraph_width < 1:
                break
            wrapped = textwrap.wrap(
                paragraph,
                width=paragraph_width,
                break_long_words=False,
            )
        return wrapped or [""]

    lines = [
        line
        for paragraph in text.splitlines()
        for line in wrap_paragraph(paragraph)
        if not line.startswith(("Page ", "SYNTHETIC RECORD"))
    ]
    if len(lines) > max_lines:
        raise ValueError("document page exceeds the reserved text area")
    text_boxes = []
    top = 145
    row_pitch = 42 if dense else _LINE_HEIGHT
    for index, line in enumerate(lines):
        y = top + index * row_pitch
        box = draw.textbbox((text_x, y), line, font=font)
        if box[2] > 1200:
            raise ValueError("wrapped document line exceeds the text area")
        _draw_line(draw, line, text_x, y, font)
        text_boxes.append(box)
    stamp = f"RECEIVED {received_at}"
    stamp_box = (875, 1490, 1250, 1560)
    stamp_layer = Image.new("RGBA", _PAGE_SIZE, (255, 255, 255, 0))
    stamp_draw = ImageDraw.Draw(stamp_layer)
    stamp_draw.rectangle(stamp_box, outline=(130, 35, 35, 175), width=3)
    stamp_draw.text((895, 1510), stamp, fill=(130, 35, 35, 190), font=bold)
    image = Image.alpha_composite(image.convert("RGBA"), stamp_layer).convert("L")
    margin_draw = ImageDraw.Draw(image)
    if rng.random() < 0.35:
        offset = rng.randint(-5, 5)
        margin_draw.line([(42, 110), (45 + offset, 1550)], fill=185, width=2)
        margin_draw.line([(1255, 110), (1250 - offset, 1550)], fill=185, width=2)
    if rng.random() < 0.3:
        hole_draw = ImageDraw.Draw(image)
        for y in (250, 840, 1430):
            hole_draw.ellipse((16, y - 12, 39, y + 12), fill=208, outline=180, width=2)
    if rng.random() < 0.25:
        edge = Image.new("L", _PAGE_SIZE, 255)
        edge_draw = ImageDraw.Draw(edge)
        edge_draw.rectangle((0, 0, 12, _PAGE_SIZE[1]), fill=218)
        image = Image.blend(image, edge, 0.12)
    speckle_rng = random.Random(seed ^ 0xA5A5A5A5)
    speckle_draw = ImageDraw.Draw(image)
    for _ in range(100):
        x = speckle_rng.choice((speckle_rng.randrange(0, 42), speckle_rng.randrange(1255, 1300)))
        y = speckle_rng.randrange(100, 1580)
        speckle_draw.point((x, y), fill=speckle_rng.randrange(150, 220))
    if not fax and rng.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
    if fax:
        low_res = (int(_PAGE_SIZE[0] * 0.92), int(_PAGE_SIZE[1] * 0.92))
        image = image.resize(low_res, Image.Resampling.BILINEAR).resize(
            _PAGE_SIZE, Image.Resampling.BICUBIC
        )
    else:
        skew = rng.uniform(-0.008, 0.008)
        image = image.transform(
            _PAGE_SIZE,
            Image.Transform.AFFINE,
            (1, skew, -_PAGE_SIZE[1] * skew / 2, 0, 1, 0),
            resample=Image.Resampling.BICUBIC,
            fillcolor=255,
        )
    angle = rng.uniform(-0.5, 0.5)
    table_row_drifts = (
        tuple(
            (abs((box[2] - box[0]) * math.sin(math.radians(angle))), row_pitch)
            for box in text_boxes
        )
        if dense
        else ()
    )
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
    footer_draw = ImageDraw.Draw(image)
    footer_draw.text(
        (50, 1600),
        f"Page {page_number} of {page_count} | {footer_issuer or _footer_issuer(text)}",
        fill=30,
        font=font,
    )
    footer_draw.text(
        (50, 1635),
        "SYNTHETIC RECORD — NOT A REAL PATIENT",
        fill=30,
        font=font,
    )
    if fax:
        image = image.convert("1", dither=Image.Dither.NONE)
    else:
        image = image.quantize(colors=16, dither=Image.Dither.NONE)
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=False, compress_level=9)
    return RenderedPage(
        output.getvalue(), tuple(text_boxes), header_box, stamp_box, table_row_drifts
    )


def _footer_issuer(text: str) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    remittance_suffix = " — CLAIM REMITTANCE ADVICE"
    if first_line.endswith(remittance_suffix):
        return first_line.removesuffix(remittance_suffix)
    return first_line


def _paginate(text: str, max_lines: int | None = None) -> list[str]:
    dense = any(
        title in text
        for title in (
            "RESULTS",
            "COMPOUNDING WORKSHEET",
            "BILLED LINES",
            "MEDICARE SECONDARY",
        )
    )
    max_lines = max_lines or (32 if dense else 38)
    width = 98 if dense else 64
    lines = []
    for paragraph in text.splitlines():
        if dense and paragraph.startswith(("Test", "-")):
            lines.append(paragraph)
        else:
            lines.extend(textwrap.wrap(paragraph, width=width, break_long_words=False) or [""])
    return [
        "\n".join(lines[index : index + max_lines]) for index in range(0, len(lines), max_lines)
    ] or [""]


def _draw_line(
    draw: ImageDraw.ImageDraw, line: str, x: int, y: int, font: ImageFont.FreeTypeFont
) -> None:
    matches = list(re.finditer(r"\[([X ])\]", line))
    if not matches:
        draw.text((x, y), line, fill=20, font=font)
        return
    cursor = 0
    position = float(x)
    for match in matches:
        prefix = line[cursor : match.start()]
        draw.text((position, y), prefix, fill=20, font=font)
        position += draw.textlength(prefix, font=font)
        box = (round(position), y + 5, round(position + 15), y + 20)
        draw.rectangle(box, outline=20, width=2)
        if match.group(1) == "X":
            draw.line((box[0] + 3, box[1] + 7, box[0] + 6, box[1] + 11), fill=20, width=2)
            draw.line((box[0] + 6, box[1] + 11, box[0] + 12, box[1] + 3), fill=20, width=2)
        position += 20
        cursor = match.end()
    draw.text((position, y), line[cursor:], fill=20, font=font)


def _fax_number(seed: int) -> str:
    rng = random.Random(seed ^ 0xFACADE)
    return f"1-800-{rng.randrange(100, 1000)}-{rng.randrange(1000, 10000)}"
