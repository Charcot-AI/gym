# Art credits

The game page uses art from Pokémon Emerald, taken from the
[pret/pokeemerald](https://github.com/pret/pokeemerald) decompilation, and from the fan game
[Pokémon Helix](https://github.com/solanovisitor/pokemon-helix), which is built on it. Pokémon and
its art belong to Nintendo, Creatures and GAME FREAK. This art is not covered by the license of
this repository and is included for research and teaching, by decision of the project owner.

| File in `art/` | Source |
| --- | --- |
| `room.png` | Pokémon Helix, `rom-source/native-assets-batch1/HelixLaboratory-after.png` |
| `hero.png` | pokeemerald, `graphics/object_events/pics/people/brendan/walking.png` |
| `leader.png` | pokeemerald, `graphics/object_events/pics/people/scientist_1.png` |
| `font.png` | pokeemerald, `graphics/fonts/latin_normal.png`, recoloured: letters red, shadow blue, glyph width green |
| `frame.png` | pokeemerald, `graphics/text_window/1.png` |
| `bag.png`, `pack.png` | pokeemerald, `graphics/bag/` (`menu.png` laid out by `menu.bin`, and `bag_male.png`) |
| `chart_list.png`, `chart_entry.png` | pokeemerald, `graphics/pokedex/menu.png` laid out by `list.bin` and `info_screen.bin` |

## Rooms

Each file in `scenes/` is one room, and a task plays in the room named after its family, or in
`office.json` when there is none.

- `art`: the picture of the room in `art/`, a grid of 16 pixel tiles.
- `free`: one string per row of tiles; a space is a tile a trainer cannot step on.
- `door`, `leader`: the tile where a trainer enters and the tile where the leader stands.
- `spots`: for each station of `stage.py`, the tile where a trainer stands to use it, the way the
  trainer faces and the name of the thing used. `verifier` is where the case is handed in, and
  a station the room does not declare is used at `terminal`.

## Devices

Each file in `devices/` is one thing a trainer uses, such as the mail tray or the telephone. It
says which recorded actions it plays, turns each into beats (a walk, a line of dialog, a screen)
and draws its own screens. An action no device plays is told in the dialog box at `terminal`.

New art is made from a pokeemerald checkout with `scripts/play_art.py`.
