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
  for (const [ref, src] of Object.entries(DATA.images || {})) { FILMS[ref] = new Image(); FILMS[ref].src = src; }
  const results = frame => (Array.isArray(frame.result?.updates) ? frame.result.updates : [])
    .filter(update => update && typeof update === "object" && update.type === "result");
  const stateOf = run => run.memo.lab ||= { out: [], seen: 0 };
  const tray = lab => ({ over: "lab", out: lab.out.length });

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
    handles: frame => frame.action.name === "order_test" || frame.place === "clock" && results(frame).length > 0,
    arrive,
    play(run, frame, { args, asked, result }) {
      const lab = stateOf(run);
      if (frame.action.name !== "order_test") {
        say(run, "", "clock" in result ? `${run.name} waits. The clock reads ${hour(result.clock)}.` : `${run.name} waits.`);
      } else if (!result || typeof result !== "object" || Array.isArray(result)) {
        say(run, "", `${run.name} asks the LAB for ${asked}`); say(run, "LAB", tell(result));
      } else {
        const code = words(args.code ?? "?"), sent = hour(result.clock), stat = rush(result.clock, result.result_due);
        lab.out.push({ code, sent });
        say(run, "", `${run.name} fills in a LAB request slip.`);
        add(run, { kind: "request", code, sent, stat, why: wrap(words(args.reason ?? ""), 164).slice(0, 3),
          number: String(result.service_request ?? "").split("/").pop(), note: `Lab request for ${code}.` });
        say(run, "", stat ? `${run.name} rings the LAB: stat, please!` : "The slip shoots up the tube to the LAB.", tray(lab));
        say(run, "LAB", "result_due" in result ? `Got it. Result ready at ${hour(result.result_due)}.` : tell(result), tray(lab));
      }
      arrive(run, frame);
    },
    screens: {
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
        const film = FILMS[beat.ref], name = beat.ref.split("/").pop().replace(/\.\w+$/, "");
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
