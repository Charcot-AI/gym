"""Record the README GIF of the game page from reference solutions of public tasks.

Run with ``uv run --extra ehr-web --with pillow python scripts/record_play_gif.py``; the package
does not depend on Pillow. The page runs on a stepped clock, so the same commit gives the same GIF.
"""

from __future__ import annotations

import argparse
import base64
import io
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

from charcot_gym import load_tasks
from charcot_gym.play import reference_playthrough, render_html

# Each task with the beats shown from it, as (first, last) ranges of its beat list.
CUTS: list[tuple[str, list[tuple[int, int]]]] = [
    (
        "acute_care-hard-public-001",
        [
            (0, 4),
            (7, 11),
            (13, 15),
            (20, 20),
            (22, 22),
            (24, 25),
            (29, 31),
            (33, 35),
            (37, 39),
            (63, 66),
        ],
    ),
    (
        "claims-hard-mm-public-001",
        [(7, 10), (13, 14), (37, 42), (54, 56), (80, 81), (84, 85), (87, 90)],
    ),
    ("ehr-web-public-001", [(9, 14), (23, 26)]),
]
FRAME_MS = 50
# Milliseconds a beat stays on screen once it has finished drawing, by kind.
HOLD = {
    "enter": 200,
    "use": 900,
    "feed": 200,
    "wait": 600,
    "say": 700,
    "letter": 3000,
    "bedside": 700,
    "film": 2600,
    "scan": 2400,
    "inspect": 2000,
    "result": 2000,
}
DEFAULT_HOLD = 1000
END_HOLD = 1500

# The page reads time from animation frames only, so stepping them by hand sets its pace.
CLOCK = """
(() => {
  let time = 0, waiting = [];
  window.requestAnimationFrame = draw => waiting.push(draw);
  performance.now = () => time;
  window.advance = ms => {
    time += ms;
    const due = waiting;
    waiting = [];
    due.forEach(draw => draw(time));
  };
})();
"""
BEAT = "({ kind: current.beats[current.beat].kind, drawn: length(current.beats[current.beat]) })"


def record(out: Path, scale: int) -> None:
    tasks = {task.id: task for task in load_tasks()}
    html = render_html([reference_playthrough(tasks[task_id]) for task_id, _ in CUTS])
    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as playwright:
        source = Path(folder) / "play.html"
        source.write_text(html, encoding="utf-8")
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.add_init_script(CLOCK)
        page.goto(source.as_uri())
        page.wait_for_function("RUNS.length && document.getElementById('hint').textContent")

        def shoot(ms: float) -> None:
            for _ in range(max(1, round(ms / FRAME_MS))):
                page.evaluate(f"advance({FRAME_MS})")
                png = page.evaluate("canvas.toDataURL('image/png').split(',')[1]")
                frames.append(Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB"))

        state = page.evaluate

        for number, (_, ranges) in enumerate(CUTS):
            if number:
                state("showMap()")
            shoot(400)
            state(f"visit(RUNS[{number}])")
            while state(f"current !== RUNS[{number}] || menu !== null"):
                shoot(FRAME_MS)
            for first, last in ranges:
                for beat in range(first, last + 1):
                    if state("current.beat") != beat:
                        state(f"go({beat})")
                    # Scanned pages decode off the stepped clock; let them finish first.
                    state("advance(0)")
                    page.wait_for_timeout(80)
                    now = state(BEAT)
                    if now["kind"] == "walk":
                        while state("current.beat") == beat:
                            shoot(FRAME_MS)
                    else:
                        shoot(now["drawn"] + HOLD.get(now["kind"], DEFAULT_HOLD))
        shoot(END_HOLD)
        browser.close()
    save(frames, out, scale)


def save(frames: list[Image.Image], out: Path, scale: int) -> None:
    # One palette for the whole GIF, so a frame stores only what changed since the last one.
    step = max(1, len(frames) // 64)
    sample = frames[::step]
    sheet = Image.new("RGB", (frames[0].width * len(sample), frames[0].height))
    for n, frame in enumerate(sample):
        sheet.paste(frame, (n * frame.width, 0))
    palette = sheet.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    kept: list[Image.Image] = []
    shown: list[int] = []
    last = None
    for frame in frames:
        if last is not None and frame.tobytes() == last:
            shown[-1] += FRAME_MS
            continue
        last = frame.tobytes()
        small = frame.quantize(palette=palette, dither=Image.Dither.NONE)
        size = (frame.width * scale, frame.height * scale)
        kept.append(small.resize(size, Image.Resampling.NEAREST))
        shown.append(FRAME_MS)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept[0].save(out, save_all=True, append_images=kept[1:], duration=shown, loop=0)
    size = out.stat().st_size / 1e6
    print(f"{out}: {len(kept)} frames, {sum(shown) / 1000:.1f} s, {size:.2f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("docs/assets/play.gif"))
    parser.add_argument("--scale", type=int, default=2, help="screen pixels per game pixel")
    args = parser.parse_args()
    record(args.out, args.scale)
