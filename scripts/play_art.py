"""Make art for the game page from a pokeemerald checkout.

Run with ``uv run --with pillow python``; the package does not depend on Pillow:

    play_art.py room EMERALD LAYOUT PRIMARY SECONDARY WIDTH OUT.png
    play_art.py screen TILES.png PALETTE.pal MAP.bin OUT.png
    play_art.py sprite SPRITE.png OUT.png

``room`` draws ``data/layouts/LAYOUT/map.bin`` of the checkout at EMERALD with its two tilesets,
named as their directories under ``data/tilesets``. ``screen`` draws a menu background from its
tiles, palette and tile map; use ``-`` as the palette to take the colours stored in the tiles.
``sprite`` makes the first colour of a sprite sheet transparent.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

from PIL import Image

Colour = tuple[int, int, int]
PRIMARY_TILES = 512
PRIMARY_METATILES = 512
PRIMARY_PALETTES = 6
SHARED_PALETTES = 13


def palette(path: Path) -> list[Colour]:
    # JASC palette: three header lines, then one "red green blue" line per colour.
    lines = path.read_text(encoding="utf-8").split("\n")[3:]
    return [
        (int(r), int(g), int(b)) for r, g, b in (line.split() for line in lines if line.strip())
    ]


def tiles(path: Path) -> list[list[list[int]]]:
    sheet = Image.open(path)
    pixels = sheet.load()
    return [
        [[pixels[x + i, y + j] for i in range(8)] for j in range(8)]
        for y in range(0, sheet.height, 8)
        for x in range(0, sheet.width, 8)
    ]


def paste(
    out: Image.Image,
    tile: list[list[int]],
    entry: int,
    colours: list[Colour | None],
    at: tuple[int, int],
) -> None:
    """Draw one tile of a tile map entry: bit 10 mirrors it, bit 11 flips it. None is clear."""
    for j in range(8):
        for i in range(8):
            colour = colours[tile[7 - j if entry & 0x800 else j][7 - i if entry & 0x400 else i]]
            if colour:
                out.putpixel((at[0] + i, at[1] + j), (*colour, 255))


def tileset(root: Path, name: str) -> Path:
    for kind in ("primary", "secondary"):
        if (root / "data/tilesets" / kind / name).is_dir():
            return root / "data/tilesets" / kind / name
    raise FileNotFoundError(name)


def room(root: Path, layout: str, tilesets: tuple[str, str], width: int, out: Path) -> None:
    first, second = (tileset(root, name) for name in tilesets)
    palettes = [
        palette(
            (first if n < PRIMARY_PALETTES or n >= SHARED_PALETTES else second)
            / f"palettes/{n:02d}.pal"
        )
        for n in range(16)
    ]
    sheet = tiles(first / "tiles.png")
    sheet += [[]] * (PRIMARY_TILES - len(sheet)) + tiles(second / "tiles.png")
    metatiles: list[tuple[int, ...]] = []
    for directory in (first, second):
        raw = (directory / "metatiles.bin").read_bytes()
        metatiles += [struct.unpack("<8H", raw[i : i + 16]) for i in range(0, len(raw) - 15, 16)]
        metatiles += [()] * (PRIMARY_METATILES - len(metatiles))
    raw = (root / "data/layouts" / layout / "map.bin").read_bytes()
    cells = struct.unpack(f"<{len(raw) // 2}H", raw)
    image = Image.new("RGBA", (width * 16, len(cells) // width * 16), (0, 0, 0, 255))
    for n, cell in enumerate(cells):
        # A metatile is two layers of four tiles; each entry is tile, mirror, flip and palette.
        for k, entry in enumerate(metatiles[cell & 0x3FF]):
            tile = sheet[entry & 0x3FF]
            if tile:
                colours = [None, *palettes[entry >> 12][1:16]]
                at = (n % width * 16 + k % 2 * 8, n // width * 16 + k % 4 // 2 * 8)
                paste(image, tile, entry, colours, at)
    image.save(out, optimize=True)


def screen(sheet_path: Path, palette_path: str, map_path: Path, out: Path) -> None:
    sheet = Image.open(sheet_path)
    if palette_path == "-":
        flat = sheet.getpalette() or []
        colours = [(flat[i], flat[i + 1], flat[i + 2]) for i in range(0, len(flat), 3)]
    else:
        colours = palette(Path(palette_path))
    colours += [(0, 0, 0)] * (272 - len(colours))
    sheet_tiles = tiles(sheet_path)
    raw = map_path.read_bytes()
    cells = struct.unpack(f"<{len(raw) // 2}H", raw)
    # Tile maps are 32 tiles wide; the screen shows the first 30 by 20.
    image = Image.new("RGBA", (240, 160), (*colours[0], 255))
    for n, entry in enumerate(cells):
        x, y = n % 32 * 8, n // 32 * 8
        if x < 240 and y < 160 and (entry & 0x3FF) < len(sheet_tiles):
            # Sixteen-colour tiles pick one of the palette's rows with the top bits of the entry.
            bank = [colours[(entry >> 12) * 16 + c % 16] for c in range(256)]
            chosen = colours if palette_path == "-" else bank
            paste(image, sheet_tiles[entry & 0x3FF], entry, chosen, (x, y))
    image.save(out, optimize=True)


def sprite(path: Path, out: Path) -> None:
    sheet = Image.open(path)
    index = sheet.load()
    image = sheet.convert("RGBA")
    for y in range(sheet.height):
        for x in range(sheet.width):
            if index[x, y] == 0:
                image.putpixel((x, y), (0, 0, 0, 0))
    image.save(out, optimize=True)


def main(arguments: list[str]) -> None:
    command, *rest = arguments
    if command == "room":
        root, layout, primary, secondary, width, out = rest
        room(Path(root), layout, (primary, secondary), int(width), Path(out))
    elif command == "screen":
        sheet, colours, tile_map, out = rest
        screen(Path(sheet), colours, Path(tile_map), Path(out))
    elif command == "sprite":
        sprite(Path(rest[0]), Path(rest[1]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
