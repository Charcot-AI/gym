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
| `bedside_room.png` | pokeemerald, `data/layouts/SSTidalRooms` (first cabin), with the patient from `graphics/object_events/pics/people/wally.png` |
| `bedside_patient.png`, `bedside_trainer.png` | pokeemerald, `graphics/trainers/front_pics/wally.png` and `graphics/trainers/back_pics/brendan.png` |
| `bedside_ward.png`, `bedside_text.png` | pokeemerald, `graphics/battle_environment/building/` and `graphics/battle_interface/textbox.png` |
| `clock_dial.png` | pokeemerald, `graphics/wallclock/clock.png` laid out by `clock_view.bin`, cropped to the dial |
| `clock_ward.png` | pokeemerald, `data/layouts/SSTidalRooms` tiles, the wall clock of `LittlerootTown_BrendansHouse_2F` and heads from `graphics/object_events/pics/people/` |
| `computer_room.png` | pokeemerald, `data/layouts/RustboroCity_DevonCorp_2F` |
| `computer_desk.png`, `computer_hand.png` | pokeemerald, `graphics/pokemon_storage/` (`scrolling_bg.png`, `hand_cursor.png`) |
| `computer_disk.png` | pokeemerald, `graphics/items/icons/tm.png` |
| `computer_pc.png` | pokemon-helix, `rom-source/native-assets-batch1/lab_registration_terminal/native.png` |
| `lab_slip.png`, `lab_sheet.png` | pokeemerald, `graphics/mail/dream/` and `graphics/mail/mech/` |
| `lab_film.png` | pokeemerald, `graphics/pokedex/menu.png` laid out by `size_screen.bin` |
| `library_room.png` | pokeemerald, metatiles of `data/layouts/LittlerootTown_ProfessorBirchsLab` in a new layout |
| `library_card.png`, `library_page.png`, `library_record.png`, `library_journal.png`, `library_shelf.png` | pokeemerald, `graphics/mail/` (`dream`, `orange`, `wood`, `retro`, `tropic`) |
| `notes_clinic.png` | pokeemerald, `data/layouts/PokemonCenter_1F`, with `graphics/object_events/pics/people/nurse.png` behind the counter |
| `notes_colleague.png` | pokeemerald, `graphics/object_events/pics/people/nurse.png` |
| `notes_book.png`, `notes_memo.png`, `notes_slip.png` | pokeemerald, `graphics/mail/` (`dream`, `orange`, `tropic`) |
| `records_billing.png` | pokeemerald, `data/layouts/RustboroCity_DevonCorp_2F`; the cabinets, telephone and mail tray are drawn by hand |
| `records_archive.png` | pokeemerald, `data/layouts/Route114_LanettesHouse` |
| `records_summary.png` | pokeemerald, `graphics/summary_screen/tiles.png` laid out by `page_info.bin` |
| `map_town.png` | pokeemerald, a new ground layout of `data/tilesets/primary/general` and `data/tilesets/secondary/petalburg` metatiles |
| `map_center.png`, `map_mart.png`, `map_hall.png`, `map_harbor.png`, `map_museum.png`, `map_club.png`, `map_house.png`, and `map_lab.png` and `map_trial.png` (recoloured `map_house.png`) | pokeemerald, buildings of `data/layouts/SlateportCity` |
| `map_gym.png`, `map_school.png`, `map_arcade.png`, `map_cabin.png` | pokeemerald, buildings of `data/layouts/PetalburgCity`, `LilycoveCity`, `MauvilleCity` and `OldaleTown` |
| `score_card.png`, `score_card_silver.png`, `score_card_gold.png`, `score_card_back.png` | pokeemerald, `graphics/trainer_card/tiles.png` laid out by `front.bin`, `back.bin` and `bg.bin`, in the `green`, `silver` and `gold` palettes |
| `score_badges.png` | pokeemerald, `graphics/trainer_card/badges.png` |
| `score_balls.png` | pokeemerald, `graphics/battle_interface/ball_display.png` |
| `score_items.png` | pokeemerald, `graphics/items/icons/` (`poke_ball`, `great_ball`, `ultra_ball`, `master_ball`) in their `icon_palettes/` |
| `score_board.png` | pokeemerald, `graphics/contest/results_screen/tiles.png` laid out by `interface.bin`, over the trainer card background |

## Rooms

Each file in `scenes/` is one room, and a task plays in the room named after its family, or in
`office.json` when there is none.

- `art`: the picture of the room in `art/`, a grid of 16 pixel tiles.
- `free`: one string per row of tiles; a space is a tile a trainer cannot step on.
- `door`, `leader`: the tile where a trainer enters and the tile where the leader stands.
- `spots`: for each station of `stage.py`, the tile where a trainer stands to use it, the way the
  trainer faces and the name of the thing used. `verifier` is where the case is handed in, and
  a station the room does not declare is used at `terminal`.
- `nooks` (optional): more pieces of furniture one device walks to, in the same form as a spot.

`campus.json` is the town a page opens on, not a room: `start` is where the trainer stands,
`free` the tiles to walk on, `buildings` the picture, place and door of each family, and `spare`
the buildings given to families that have none.

## Devices

Each file in `devices/` is one thing a trainer uses, such as the mail tray or the telephone. It
says which recorded actions it plays, turns each into beats (a walk, a line of dialog, a screen)
and draws its own screens. An action no device plays is told in the dialog box at `terminal`.

New art is made from a pokeemerald checkout with `scripts/play_art.py`.
