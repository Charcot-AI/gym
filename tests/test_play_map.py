from __future__ import annotations

import json
import re
import struct
from collections import deque
from pathlib import Path
from typing import Any

import charcot_gym.play
from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html, render_live_html
from charcot_gym.play.viewer import scenes

ART = Path(charcot_gym.play.__file__).parent / "art"
CAMPUS = scenes()["campus"]
TASKS = {task.id: task for task in load_tasks() if task.split == "public"}


def tiles(art: str) -> tuple[int, int]:
    width, height = struct.unpack(">II", (ART / f"{art}.png").read_bytes()[16:24])
    assert width % 16 == 0 and height % 16 == 0
    return width // 16, height // 16


def footprint(lot: dict[str, Any]) -> set[tuple[int, int]]:
    columns, rows = tiles(lot["art"])
    left, top = lot["at"]
    # A building may sit half a tile off the grid so that a wide door faces one tile.
    return {
        (x, y)
        for x in range(int(left), int(-(-(left + columns) // 1)))
        for y in range(top, top + rows)
    }


def lots() -> list[dict[str, Any]]:
    return [*CAMPUS["buildings"].values(), *CAMPUS["spare"]]


def test_town_ground_matches_its_art() -> None:
    columns, rows = tiles(CAMPUS["art"])

    assert len(CAMPUS["free"]) == rows
    assert {len(row) for row in CAMPUS["free"]} == {columns}
    x, y = CAMPUS["start"]
    assert CAMPUS["free"][y][x] != " "


def test_every_public_family_has_its_own_building() -> None:
    assert {task.family for task in TASKS.values()} <= set(CAMPUS["buildings"])
    assert CAMPUS["spare"], "a family the town does not know still needs a building"
    arts = [lot["art"] for lot in CAMPUS["buildings"].values()]
    assert len(set(arts)) == len(arts)
    assert all(art.startswith("map_") for art in arts)


def test_buildings_stand_apart_with_a_door_on_the_street() -> None:
    taken: set[tuple[int, int]] = set()
    for lot in lots():
        ground = footprint(lot)
        assert not ground & taken
        assert all(CAMPUS["free"][y][x] != " " for x, y in ground)
        taken |= ground
    for lot in lots():
        x, y = lot["door"]
        assert (x, y) not in taken and CAMPUS["free"][y][x] != " "
        # The trainer enters by stepping up from the door tile into the building.
        assert (x, y - 1) in footprint(lot)


def test_every_door_can_be_walked_to_with_all_buildings_standing() -> None:
    blocked = set().union(*(footprint(lot) for lot in lots()))
    start = tuple(CAMPUS["start"])
    seen, queue = {start}, deque([start])
    while queue:
        x, y = queue.popleft()
        for step in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
            inside = 0 <= step[1] < len(CAMPUS["free"]) and 0 <= step[0] < len(CAMPUS["free"][0])
            if not inside or step in seen or step in blocked:
                continue
            if CAMPUS["free"][step[1]][step[0]] != " ":
                seen.add(step)
                queue.append(step)

    assert all(tuple(lot["door"]) in seen for lot in lots())


def test_page_carries_the_town_and_the_way_back_to_it() -> None:
    page = render_html(
        [
            reference_playthrough(TASKS[name])
            for name in ("smoke-precision", "claims-hard-public-001")
        ]
    )
    data = json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)[1]
    )

    assert data["scenes"]["campus"] == CAMPUS
    families = {case["task"]["family"] for case in data["cases"]}
    assert families == {"smoke", "claims"} and families <= set(CAMPUS["buildings"])
    art = json.loads(re.search(r"const ART = (\{.*?\});", page, re.S)[1])
    assert {CAMPUS["art"], *(lot["art"] for lot in lots())} <= set(art)
    assert '"MAP"' in page and '"CASES"' not in page


def test_live_page_starts_on_the_empty_town() -> None:
    page = render_live_html("/events")

    assert '"campus"' in page and "visit(RUNS[0])" in page
