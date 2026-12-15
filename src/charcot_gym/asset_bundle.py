"""Load reviewed, de-identified clinical PNG bundles."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from PIL import Image, ImageChops
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from charcot_gym.asset_taxonomy import AssetId, asset_category

Pixel = Annotated[int, Field(strict=True)]
_PNG_CHUNKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"sRGB", b"cHRM", b"pHYs"}


class _ManifestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class _Review(_ManifestModel):
    status: Literal["pending", "approved", "rejected"]
    reviewer: str | None
    at: datetime | None

    @model_validator(mode="after")
    def _record_decision(self) -> _Review:
        if self.status != "pending" and (
            not self.reviewer or not self.reviewer.strip() or self.at is None
        ):
            raise ValueError("completed reviews require a reviewer and timestamp")
        return self


class AssetPage(_ManifestModel):
    """Integrity and dimensions of one derivative."""

    file: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(strict=True, gt=0)
    height: int = Field(strict=True, gt=0)


class IdentitySlot(_ManifestModel):
    """Approved pixel bounds for synthetic identity text."""

    page: int = Field(strict=True, ge=1)
    bbox: tuple[Pixel, Pixel, Pixel, Pixel]


class BundleAsset(_ManifestModel):
    """Manifest metadata for a reviewed, ordered set of PNG pages."""

    asset_id: AssetId
    group_id: str = Field(min_length=1)
    category: str
    pages: tuple[AssetPage, ...] = Field(min_length=1)
    date_offset_applied: Literal[True]
    facts: dict[str, Any] = Field(min_length=1)
    identity_slots: tuple[IdentitySlot, ...]
    privacy_review: _Review
    clinical_review: _Review

    @field_validator("category")
    @classmethod
    def _known_category(cls, value: str) -> str:
        asset_category(value)
        return value

    @field_validator("date_offset_applied", mode="before")
    @classmethod
    def _shifted(cls, value: Any) -> bool:
        if value is not True:
            raise ValueError("asset dates must be shifted")
        return True

    @model_validator(mode="after")
    def _validate_slots(self) -> BundleAsset:
        for slot in self.identity_slots:
            if slot.page > len(self.pages):
                raise ValueError("identity slot refers to a missing page")
            page = self.pages[slot.page - 1]
            x0, y0, x1, y1 = slot.bbox
            if not (0 <= x0 < x1 <= page.width and 0 <= y0 < y1 <= page.height):
                raise ValueError("identity slot is outside the page")
        return self


class _Manifest(_ManifestModel):
    version: Literal[1]
    assets: tuple[BundleAsset, ...]

    @field_validator("version", mode="before")
    @classmethod
    def _version(cls, value: Any) -> int:
        if type(value) is not int or value != 1:
            raise ValueError("unsupported asset manifest version")
        return 1


@dataclass(frozen=True)
class LoadedAsset:
    """An asset and the verified bytes in manifest order."""

    manifest: BundleAsset
    pngs: tuple[bytes, ...]


def _validate_png_chunks(png: bytes) -> None:
    offset = 8
    while offset + 12 <= len(png):
        length = int.from_bytes(png[offset : offset + 4], "big")
        kind = png[offset + 4 : offset + 8]
        if kind not in _PNG_CHUNKS:
            raise ValueError("asset PNG contains unsupported metadata or animation")
        offset += length + 12
        if kind == b"IEND":
            if length == 0 and offset == len(png):
                return
            break
    raise ValueError("asset PNG has an invalid ending")


def _read_page(root: Path, page: AssetPage, slots: tuple[IdentitySlot, ...]) -> bytes:
    relative = PurePosixPath(page.file)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".png":
        raise ValueError("asset pages must be relative PNG paths")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("asset page is outside the bundle")
    try:
        png = path.read_bytes()
    except OSError:
        raise ValueError("asset PNG could not be read") from None
    if sha256(png).hexdigest() != page.sha256:
        raise ValueError("asset page SHA-256 does not match")
    _validate_png_chunks(png)
    try:
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            if image.size != (page.width, page.height) or image.n_frames != 1:
                raise ValueError("asset page dimensions or frame count do not match")
            image.verify()
        if png[24] > 8:
            raise ValueError("asset PNGs must have at most 8 bits per channel")
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            image.load()
            for slot in slots:
                crop = image.crop(slot.bbox).convert("RGBA")
                blank = Image.new("RGBA", crop.size, "white")
                if ImageChops.difference(crop, blank).getbbox(alpha_only=False) is not None:
                    raise ValueError("asset identity slot must be blank and white")
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError("invalid asset PNG") from error
    return png


def load_asset_bundle(directory: Path) -> tuple[LoadedAsset, ...]:
    """Verify the manifest and every page before returning any assets."""
    root = directory.resolve()
    try:
        manifest = _Manifest.model_validate_json((root / "manifest.json").read_bytes())
    except ValidationError:
        raise ValueError("invalid asset manifest") from None
    ids: set[str] = set()
    for asset in manifest.assets:
        if asset.asset_id in ids:
            raise ValueError("duplicate asset ID")
        ids.add(asset.asset_id)
        statuses = {asset.privacy_review.status, asset.clinical_review.status}
        if statuses != {"approved"}:
            raise ValueError("asset requires approved privacy and clinical reviews")
        privacy = asset.privacy_review.reviewer
        clinical = asset.clinical_review.reviewer
        assert privacy is not None and clinical is not None
        if privacy.strip().casefold() == clinical.strip().casefold():
            raise ValueError("asset privacy and clinical reviewers must be distinct")
    return tuple(
        LoadedAsset(
            asset,
            tuple(
                _read_page(
                    root, page, tuple(slot for slot in asset.identity_slots if slot.page == n)
                )
                for n, page in enumerate(asset.pages, start=1)
            ),
        )
        for asset in manifest.assets
    )


def validate_asset_splits(
    public: tuple[LoadedAsset, ...], held_out: tuple[LoadedAsset, ...]
) -> None:
    """Reject patient, asset, and byte-identical page overlap."""
    for key in ("group_id", "asset_id"):
        if {getattr(item.manifest, key) for item in public} & {
            getattr(item.manifest, key) for item in held_out
        }:
            raise ValueError("public and held-out asset groups must be disjoint")
    if {page.sha256 for item in public for page in item.manifest.pages} & {
        page.sha256 for item in held_out for page in item.manifest.pages
    }:
        raise ValueError("public and held-out PNGs must be disjoint")
