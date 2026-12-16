# Art and font credits

Everything here is released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

| File | What it is | Author |
| --- | --- | --- |
| `indoor.png` | Roguelike Indoor pack, full tile sheet (16 px tiles, 1 px apart) | Kenney (www.kenney.nl) |
| `urban.png` | RPG Urban Pack, packed tile sheet (16 px tiles) | Kenney (www.kenney.nl) |
| `kenpixel.ttf` | KenPixel font, used for the logo | Kenney (www.kenney.nl) |
| `m5x7.ttf` | m5x7 font, used for all other text | Daniel Linssen (managore.itch.io/m5x7) |

## Scenes

Each file in `scenes/` is one room, and `scenes/campus.json` is the gym map. A tile is written
`i<column>,<row>` on `indoor.png` or `u<column>,<row>` on `urban.png`, and a block is
`[tile, x, y, width, height]` in room tiles (the room is 22 by 15; the text box covers rows 12 to 14).

- `families`: the task families played in this room. A family with no room plays in `general.json`.
- `floor`, `wall`: the floor tile and the two wall colours.
- `fills`: blocks that repeat one tile; `props`: blocks copied from the sheet as they are.
- `people`: characters that stand in the room, such as a patient.
- `places`: for each station of `stage.py`, the blocks that draw it and the tile where a trainer
  stands to use it. A station the room does not declare is drawn as a terminal on a free spot.
