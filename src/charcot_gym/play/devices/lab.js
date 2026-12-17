// The lab hatch: a test is ordered on a paper slip sent up the tube, and its result comes back
// later as a printed sheet, or as a film when the lab sends a picture.
{
  const hour = at => at == null ? "" : /T(\d\d:\d\d)/.exec(String(at))?.[1] || words(at);
  // A result promised within ten minutes is a rush order.
  const rush = (from, due) => Date.parse(due) - Date.parse(from) <= 600000;
  const words = v => typeof v === "string" ? v : tell(v);
  // Findings are tagged "[fact:id] words"; the id is what an assessment cites.
  const untag = s => { const tag = /^\s*\[fact:([^\]]*)\]\s*/.exec(s); return tag ? [tag[1], s.slice(tag[0].length)] : ["", s]; };
  const FILMS = {};
  // A live match brings its pictures with the frames, so a film is developed when it is first shown.
  const filmOf = ref => {
    if (!FILMS[ref] && DATA.images?.[ref]) { FILMS[ref] = new Image(); FILMS[ref].src = DATA.images[ref]; }
    return FILMS[ref];
  };
  const results = frame => (Array.isArray(frame.result?.updates) ? frame.result.updates : [])
    .filter(update => update && typeof update === "object" && update.type === "result");
  const stateOf = run => run.memo.lab ||= { out: [], seen: 0 };
  const tray = lab => ({ over: "lab", out: lab.out.length });
  // How long the capsule takes to ride the tube, in milliseconds.
  const RIDE = 1400;

  function pages(run, kind, body, width, per, extra) {
    const lines = wrap(body, width), of = Math.ceil(lines.length / per) || 1;
    for (let n = 0; n < Math.min(of, 3); n++) add(run, { kind, lines: lines.slice(n * per, n * per + per), page: n + 1, of, ...extra });
  }
  // Results reach the trainer on whatever frame the clock passes their due time.
  function arrive(run, frame) {
    const lab = stateOf(run), back = results(frame);
    if (lab.seen === run.frames.length) return;
    lab.seen = run.frames.length;
    if (!back.length) return;
    walk(run, "lab");
    say(run, "", `The LAB tube rattles. ${back.length === 1 ? "A result is" : `${back.length} results are`} back!`);
    add(run, { kind: "lab_tube", down: true, code: back.length === 1 ? words(back[0].code ?? "?") : "", note: "" });
    for (const update of back) {
      const code = words(update.code ?? "?"), n = lab.out.findIndex(order => order.code === code);
      const [fact, body] = untag(words(update.text ?? "")), sent = n < 0 ? "" : lab.out.splice(n, 1)[0].sent;
      const sheet = { code, fact, sent, at: hour(update.at) };
      if (typeof update.image_ref === "string")
        add(run, { kind: "film", ...sheet, ref: update.image_ref, lines: wrap(body, 224).slice(0, 2) });
      else pages(run, "report", body, 204, 5, sheet);
    }
    if (lab.out.length) say(run, "", `${lab.out.length === 1 ? "One slip is" : `${lab.out.length} slips are`} still out.`, tray(lab));
  }

  device({
    name: "lab",
    handles: frame => frame.action.name === "order_test",
    arrives: frame => results(frame).length > 0,
    arrive,
    play(run, frame, { args, asked, result }) {
      const lab = stateOf(run), code = words(args.code ?? "?");
      // Only an answer that is a record took the order, so only then is a slip counted as out.
      const taken = result && typeof result === "object" && !Array.isArray(result) ? result : {};
      const sent = hour(taken.clock), stat = rush(taken.clock, taken.result_due);
      if (taken === result) lab.out.push({ code, sent });
      say(run, "", `${run.name} fills in a LAB request slip.`);
      add(run, { kind: "request", code, sent, stat, why: wrap(words(args.reason ?? ""), 164).slice(0, 3),
        number: String(taken.service_request ?? "").split("/").pop(), note: `Lab request for ${code}.` });
      if (stat) say(run, "", `${run.name} rings the LAB: stat, please!`, tray(lab));
      add(run, { kind: "lab_tube", code, stat, note: "" });
      const due = "result_due" in taken ? hour(taken.result_due) : "";
      add(run, { kind: "lab_ticket", code, due, out: lab.out.length,
        lines: due ? [`Result ready at ${due}.`] : wrap(tell(result), 132).slice(0, 4) });
      arrive(run, frame);
    },
    takes: { lab_tube: () => RIDE },
    screens: {
      // The wait at the hatch: the capsule rides the tube up with the slip, or drops back with a result.
      lab_tube(beat) {
        const k = Math.min(1, elapsed() / RIDE), y = Math.round(beat.down ? 14 + k * 76 : 90 - k * 76);
        // A capsule that has landed rattles in its cradle.
        const shake = beat.down && k === 1 && elapsed() < RIDE + 500 ? Math.floor(now / 60) % 2 * 2 - 1 : 0;
        g.fillStyle = "#98a8c0"; g.fillRect(0, 0, W, H); g.fillStyle = "#8898b0"; g.fillRect(0, 112, W, 48);
        g.fillStyle = "#405060"; g.fillRect(104, 0, 32, 112); g.fillStyle = "#d8f0f0"; g.fillRect(107, 0, 26, 112);
        g.fillStyle = "#f8f8f8"; g.fillRect(110, 0, 3, 112);
        g.fillStyle = "#405060"; g.fillRect(96, 106, 48, 10); g.fillStyle = "#c8d0d8"; g.fillRect(98, 108, 44, 6);
        g.fillStyle = "#283848"; g.fillRect(113 + shake, y, 14, 20); g.fillStyle = "#f8f0d0"; g.fillRect(115 + shake, y + 4, 10, 12);
        g.fillStyle = beat.stat ? "#e03828" : "#4878c8"; g.fillRect(115 + shake, y + 2, 10, 3); g.fillRect(115 + shake, y + 15, 10, 3);
        box(146, 4, 44, 26); text("LAB", 156, 8, "blue");
        box(4, 122, 232, 34); text(fit(beat.code, 150), 16, 131);
        if (beat.stat) text("STAT", 224 - measure("STAT"), 131, "red");
      },
      // The lab's answer to an order: a ticket with what it said, the time promised when it gave one.
      lab_ticket(beat) {
        g.fillStyle = "#98a8c0"; g.fillRect(0, 0, W, H);
        g.fillStyle = "#687890"; g.fillRect(42, 18, 160, 128); g.fillStyle = "#fff8e0"; g.fillRect(40, 14, 160, 128);
        g.fillStyle = "#d8c898"; g.fillRect(40, 32, 160, 1); g.fillRect(40, 120, 160, 1);
        text("LAB", 48, 16, "red"); text(fit(beat.code, 100), 192 - measure(fit(beat.code, 100)), 16, "blue");
        if (beat.due) { text("Ready at", 48, 50, "faint"); text(beat.due, 48, 68); }
        else beat.lines.forEach((line, n) => text(line, 48, 40 + n * 16));
        const out = `${beat.out} out`; text(out, 192 - measure(out), 123, "faint");
      },
      request(beat) {
        g.drawImage(IMG.lab_slip, 0, 0);
        text("LAB REQUEST", 16, 8);
        if (beat.stat) text("STAT", 222 - measure("STAT"), 8, "red");
        text("Test", 16, 31, "blue"); text(fit(beat.code, 164), 60, 31);
        text("Why", 16, 47, "blue"); beat.why.forEach((line, n) => text(line, 60, 47 + n * 16));
        if (beat.sent) { text("Sent", 16, 95, "blue"); text(beat.sent, 60, 95); }
        text(fit(beat.number, 104), 118, 118, "faint");
      },
      report(beat) {
        g.drawImage(IMG.lab_sheet, 0, 0);
        g.fillStyle = "#f8f8e8"; g.fillRect(16, 30, 208, 86);
        text("LAB REPORT", 30, 12, "light"); pageMark(beat, 210, 12);
        beat.lines.forEach((line, n) => text(line, 18, 32 + n * 16));
        text(fit(beat.code, 60), 116, 121, "blue"); text(beat.at, 220 - measure(beat.at), 121);
        text(fit(beat.fact, 90), 16, 126, "light");
      },
      film(beat) {
        g.drawImage(IMG.lab_film, 0, 0);
        text("LAB FILM", 8, 2, "light"); text(beat.at, 232 - measure(beat.at), 2, "light");
        const film = filmOf(beat.ref), name = beat.ref.split("/").pop().replace(/\.\w+$/, "");
        if (film?.naturalWidth) {
          const k = Math.min(144 / film.naturalWidth, 64 / film.naturalHeight), w = film.naturalWidth * k, h = film.naturalHeight * k;
          g.drawImage(film, 120 - w / 2, 56 - h / 2, w, h);
        } else {
          g.fillStyle = "#283848"; g.fillRect(84, 30, 72, 52);
          g.fillStyle = "#506070"; for (let y = 33; y < 80; y += 8) { g.fillRect(87, y, 3, 4); g.fillRect(150, y, 3, 4); }
          text(fit(name, 52), 120 - measure(fit(name, 52)) / 2, 48, "light");
        }
        text(fit(beat.code, 110), 8, 96, "light"); text(fit(beat.fact, 110), 232 - measure(fit(beat.fact, 110)), 96, "light");
        beat.lines.forEach((line, n) => text(line, 8, 113 + n * 14));
      },
    },
    overlays: {
      lab(beat) {
        const count = `${beat.out} out`, w = 20 + Math.max(measure("LAB"), measure(count)), x = W - 4 - w;
        box(x, 4, w, 42); text("LAB", x + 10, 8, "blue"); text(count, x + 10, 24);
      },
    },
  });
}
