// Tests: an order goes out on a paper slip and its result comes back later as a printed sheet, or as a
// film when it is a picture. Where it goes depends on the kind of test the frame names in "study": a
// sample rides the tube to the lab, a picture is taken in imaging, and any other study is done by a
// machine at the bedside. A test of no known kind goes up the tube under a plain name.
{
  const WARDS = {
    laboratory: { sign: "LAB", spots: ["lab"], sent: "a LAB request slip", back: "The LAB tube rattles.", rung: "rings the LAB" },
    imaging: { sign: "IMAGING", spots: ["imaging", "lab"], sent: "an IMAGING request", back: "IMAGING calls.", rung: "rings IMAGING" },
    clinical: { sign: "STUDY", spots: ["bedside", "lab"], sent: "a STUDY request", back: "The STUDY machine stops.", rung: "calls for the STUDY machine", picture: "RECORD" },
    none: { sign: "TEST", spots: ["lab"], sent: "a TEST request slip", back: "The tube rattles.", rung: "rings for the TEST" },
  };
  const wardOf = study => Object.hasOwn(WARDS, study) ? study : "none";
  // The first of a ward's places the room has; a room with none of them uses its terminal.
  const spotOf = (run, ward) => WARDS[ward].spots.find(spot => run.room.spots[spot]) || "terminal";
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
  const outIn = (lab, ward) => lab.out.filter(order => wardOf(order.study) === ward).length;
  const tray = (lab, ward) => ({ over: "lab", sign: WARDS[ward].sign, out: outIn(lab, ward) });
  // A flat line with a spike up and a dip down every twenty pixels.
  const trace = (x, y, length) => {
    for (let n = 0; n < length; n += 2) g.fillRect(x + n, n % 20 === 8 ? y - 6 : y, 2, n % 20 === 8 ? 7 : n % 20 === 10 ? 4 : 1);
  };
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
    // Results are told one ward at a time, in the order the first of each came back.
    const sheets = back.map(update => {
      const code = words(update.code ?? "?"), n = lab.out.findIndex(order => order.code === code);
      return { update, code, order: n < 0 ? null : lab.out.splice(n, 1)[0] };
    });
    for (const ward of [...new Set(sheets.map(sheet => wardOf(sheet.order?.study)))]) {
      const own = sheets.filter(sheet => wardOf(sheet.order?.study) === ward);
      walk(run, spotOf(run, ward));
      say(run, "", `${WARDS[ward].back} ${own.length === 1 ? "A result is" : `${own.length} results are`} back!`);
      add(run, { kind: "lab_tube", ward, down: true, code: own.length === 1 ? own[0].code : "", note: "" });
      for (const { update, code, order } of own) {
        const [fact, body] = untag(words(update.text ?? ""));
        const sheet = { ward, code, fact, sent: order ? order.sent : "", at: hour(update.at) };
        if (typeof update.image_ref === "string")
          add(run, { kind: "film", ...sheet, ref: update.image_ref, lines: wrap(body, 224).slice(0, 2) });
        else pages(run, "report", body, 204, 5, sheet);
      }
    }
    // Slips still out in more than one ward are counted under the plain name.
    const waiting = [...new Set(lab.out.map(order => wardOf(order.study)))];
    if (lab.out.length) say(run, "", `${lab.out.length === 1 ? "One slip is" : `${lab.out.length} slips are`} still out.`,
      waiting.length === 1 ? tray(lab, waiting[0]) : { over: "lab", sign: WARDS.none.sign, out: lab.out.length });
  }

  device({
    name: "lab",
    handles: frame => frame.action.name === "order_test",
    arrives: frame => results(frame).length > 0,
    arrive,
    spot: (run, frame) => spotOf(run, wardOf(frame.study)),
    play(run, frame, { args, asked, result }) {
      const lab = stateOf(run), code = words(args.code ?? "?"), ward = wardOf(frame.study), sign = WARDS[ward].sign;
      // Only an answer that is a record took the order, so only then is a slip counted as out.
      const taken = result && typeof result === "object" && !Array.isArray(result) ? result : {};
      const sent = hour(taken.clock), stat = rush(taken.clock, taken.result_due);
      if (taken === result) lab.out.push({ code, sent, study: frame.study });
      say(run, "", `${run.name} fills in ${WARDS[ward].sent}.`);
      add(run, { kind: "request", ward, code, sent, stat, why: wrap(words(args.reason ?? ""), 164).slice(0, 3),
        note: `${label(sign.toLowerCase())} request for ${code}.` });
      if (stat) say(run, "", `${run.name} ${WARDS[ward].rung}: stat, please!`, tray(lab, ward));
      add(run, { kind: "lab_tube", ward, code, stat, note: "" });
      const due = "result_due" in taken ? hour(taken.result_due) : "";
      add(run, { kind: "lab_ticket", ward, code, due, out: outIn(lab, ward),
        lines: due ? [`Result ready at ${due}.`] : wrap(tell(result), 132).slice(0, 4) });
      arrive(run, frame);
    },
    takes: { lab_tube: () => RIDE },
    screens: {
      // The wait for a test: the capsule rides the tube up with the slip or drops back with a result, the
      // scanner sweeps over its table, or the bedside machine feeds out its paper.
      lab_tube(beat) {
        const k = Math.min(1, elapsed() / RIDE), sign = WARDS[beat.ward].sign;
        g.fillStyle = "#98a8c0"; g.fillRect(0, 0, W, H); g.fillStyle = "#8898b0"; g.fillRect(0, 112, W, 48);
        if (beat.ward === "imaging") {
          // A ring over a table; the light crosses the table once, towards the ring or back from it.
          g.fillStyle = "#405060"; g.fillRect(40, 96, 160, 8); g.fillStyle = "#e8f0f0"; g.fillRect(44, 88, 152, 8);
          g.fillStyle = "#405060"; g.fillRect(140, 30, 56, 78); g.fillStyle = "#c8d0d8"; g.fillRect(144, 34, 48, 70);
          g.fillStyle = "#283848"; g.fillRect(152, 46, 32, 46); g.fillStyle = "#e8f0f0"; g.fillRect(152, 88, 32, 4);
          g.fillStyle = beat.stat ? "#e03828" : "#58c8e8"; g.fillRect(Math.round(beat.down ? 180 - k * 132 : 48 + k * 132), 76, 4, 12);
        } else if (beat.ward === "clinical") {
          // A machine on a cart; the paper feeds out with its trace as the study runs.
          g.fillStyle = "#405060"; g.fillRect(52, 40, 64, 72); g.fillStyle = "#c8d0d8"; g.fillRect(56, 44, 56, 40);
          g.fillStyle = "#283848"; g.fillRect(60, 48, 48, 24); g.fillStyle = "#405060"; g.fillRect(56, 112, 4, 6); g.fillRect(108, 112, 4, 6);
          const paper = Math.round(k * 84);
          g.fillStyle = "#fff8e0"; g.fillRect(116, 88, paper, 16);
          g.fillStyle = beat.stat ? "#e03828" : "#283848";
          trace(116, 97, paper); g.fillStyle = "#58e878"; trace(62, 62, 44);
        } else {
          const y = Math.round(beat.down ? 14 + k * 76 : 90 - k * 76);
          // A capsule that has landed rattles in its cradle.
          const shake = beat.down && k === 1 && elapsed() < RIDE + 500 ? Math.floor(now / 60) % 2 * 2 - 1 : 0;
          g.fillStyle = "#405060"; g.fillRect(104, 0, 32, 112); g.fillStyle = "#d8f0f0"; g.fillRect(107, 0, 26, 112);
          g.fillStyle = "#f8f8f8"; g.fillRect(110, 0, 3, 112);
          g.fillStyle = "#405060"; g.fillRect(96, 106, 48, 10); g.fillStyle = "#c8d0d8"; g.fillRect(98, 108, 44, 6);
          g.fillStyle = "#283848"; g.fillRect(113 + shake, y, 14, 20); g.fillStyle = "#f8f0d0"; g.fillRect(115 + shake, y + 4, 10, 12);
          g.fillStyle = beat.stat ? "#e03828" : "#4878c8"; g.fillRect(115 + shake, y + 2, 10, 3); g.fillRect(115 + shake, y + 15, 10, 3);
        }
        const w = 20 + measure(sign); box(W - 4 - w, 4, w, 26); text(sign, W - 4 - w + 10, 8, "blue");
        box(4, 122, 232, 34); text(fit(beat.code, 150), 16, 131);
        if (beat.stat) text("STAT", 224 - measure("STAT"), 131, "red");
      },
      // The lab's answer to an order: a ticket with what it said, the time promised when it gave one.
      lab_ticket(beat) {
        g.fillStyle = "#98a8c0"; g.fillRect(0, 0, W, H);
        g.fillStyle = "#687890"; g.fillRect(42, 18, 160, 128); g.fillStyle = "#fff8e0"; g.fillRect(40, 14, 160, 128);
        g.fillStyle = "#d8c898"; g.fillRect(40, 32, 160, 1); g.fillRect(40, 120, 160, 1);
        const sign = WARDS[beat.ward].sign, code = fit(beat.code, 136 - measure(sign));
        text(sign, 48, 16, "red"); text(code, 192 - measure(code), 16, "blue");
        if (beat.due) { text("Ready at", 48, 50, "faint"); text(beat.due, 48, 68); }
        else beat.lines.forEach((line, n) => text(line, 48, 40 + n * 16));
        const out = `${beat.out} out`; text(out, 192 - measure(out), 123, "faint");
      },
      request(beat) {
        g.drawImage(IMG.lab_slip, 0, 0);
        text(`${WARDS[beat.ward].sign} REQUEST`, 16, 8);
        if (beat.stat) text("STAT", 222 - measure("STAT"), 8, "red");
        text("Test", 16, 31, "blue"); text(fit(beat.code, 164), 60, 31);
        text("Why", 16, 47, "blue"); beat.why.forEach((line, n) => text(line, 60, 47 + n * 16));
        if (beat.sent) { text("Sent", 16, 95, "blue"); text(beat.sent, 60, 95); }
      },
      report(beat) {
        g.drawImage(IMG.lab_sheet, 0, 0);
        g.fillStyle = "#f8f8e8"; g.fillRect(16, 30, 208, 86);
        text(`${WARDS[beat.ward].sign} REPORT`, 30, 12, "light"); pageMark(beat, 210, 12);
        beat.lines.forEach((line, n) => text(line, 18, 32 + n * 16));
        text(fit(beat.code, 60), 116, 121, "blue"); text(beat.at, 220 - measure(beat.at), 121);
      },
      film(beat) {
        g.drawImage(IMG.lab_film, 0, 0);
        text(`${WARDS[beat.ward].sign} ${WARDS[beat.ward].picture || "FILM"}`, 8, 2, "light"); text(beat.at, 232 - measure(beat.at), 2, "light");
        const film = filmOf(beat.ref), name = beat.ref.split("/").pop().replace(/\.\w+$/, "");
        if (film?.naturalWidth) {
          const k = Math.min(144 / film.naturalWidth, 64 / film.naturalHeight), w = film.naturalWidth * k, h = film.naturalHeight * k;
          g.drawImage(film, 120 - w / 2, 56 - h / 2, w, h);
        } else {
          g.fillStyle = "#283848"; g.fillRect(84, 30, 72, 52);
          g.fillStyle = "#506070"; for (let y = 33; y < 80; y += 8) { g.fillRect(87, y, 3, 4); g.fillRect(150, y, 3, 4); }
          text(fit(name, 52), 120 - measure(fit(name, 52)) / 2, 48, "light");
        }
        text(fit(beat.code, 110), 8, 96, "light");
        beat.lines.forEach((line, n) => text(line, 8, 113 + n * 14));
      },
    },
    overlays: {
      lab(beat) {
        const count = `${beat.out} out`, w = 20 + Math.max(measure(beat.sign), measure(count)), x = W - 4 - w;
        box(x, 4, w, 42); text(beat.sign, x + 10, 8, "blue"); text(count, x + 10, 24);
      },
    },
  });
}
