// The bedside: the encounter with the patient plays as a battle screen, the patient across from the trainer.
(() => {
  const MOVES = ["ASK", "EXAM", "TREAT", "SCORE"];
  const PICK = { ask_patient: 0, examine: 1, intervene: 2, clinical_score: 3 };
  const SHORT = { blood_pressure: "BP", heart_rate: "HR", oxygen_saturation: "SAT", respiratory_rate: "RR", temperature: "TEMP" };
  const record = v => v && typeof v === "object" && !Array.isArray(v) ? v : {};
  const list = v => Array.isArray(v) ? v : v == null ? [] : [v];
  const words = v => typeof v === "string" ? v : tell(v);
  const names = v => list(v).map(item => label(words(item))).join(", ");
  const upper = v => label(words(v)).toUpperCase();
  // Facts carry a citation tag; it is kept as a note, apart from the sentence.
  const cited = v => { const m = /^\s*\[fact:([^\]]+)\]\s*/.exec(words(v)); return m ? [words(v).slice(m[0].length), m[1]] : [words(v), ""]; };
  // A reading without its unit, to fit the monitor.
  const figure = v => (/^[\d./]*\d%?/.exec(words(v)) || [words(v).split(" ")[0]])[0];
  const spaced = v => words(v).split("/")[0].replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();

  // Only what the environment reported so far: the phase, the vital signs, the end of the encounter.
  function reported(frames) {
    const state = { phase: "", vitals: [], over: false };
    for (const frame of frames) {
      const result = record(frame.result);
      if (typeof result.phase === "string") state.phase = result.phase;
      const vitals = Object.entries(record(result.vital_signs));
      if (vitals.length) state.vitals = vitals.slice(0, 6).map(([k, v]) => `${SHORT[k] || label(k)} ${figure(v)}`);
      if (result.episode_over) state.over = true;
    }
    return state;
  }

  // One sentence in the text box, a page of two lines at a time.
  function line(run, base, who, said, extra = {}) {
    const pages = pagesOf(wrap((who ? who + ": " : "") + said, 208), 2).slice(0, SHOWN);
    pages.forEach((lines, n) => add(run, { kind: "bedside", lines, more: n < pages.length - 1, page: n + 1, ...base, ...extra }));
  }

  // The case opens with the patient: the complaint in the patient's words, the vital signs on the monitor.
  function opens(run, frame) {
    const shown = record(frame.result);
    if (shown.chief_complaint == null && !Object.keys(record(shown.vital_signs)).length) return false;
    // What the last shift wrote about the patient comes as a note from the leader, not as speech.
    const note = [shown.chief_complaint, shown.context].filter(v => v != null).map(words).join("\n");
    if (note) {
      say(run, "", `The LEADER hands ${run.name} the note from the last shift.`); read(run, "letter", "HANDOFF NOTE", note);
    }
    walk(run, run.room.spots.bedside ? "bedside" : "terminal");
    const base = { state: reported(run.frames) };
    line(run, base, "", "A PATIENT is waiting.");
    const records = list(shown.prior_records).length;
    if (records) line(run, base, "", `${records} prior record${records === 1 ? " is" : "s are"} on file.`);
    return true;
  }

  function play(run, frame, { args, asked, result }) {
    // The move is chosen and made on the bedside as it stood; only the answer shows what the move changed.
    const move = PICK[frame.action.name], out = record(result), base = { move, state: reported(run.frames.slice(0, -1)) };
    const asks = wrap(`What will ${run.name} do?`, 104), ask = asks.length > 2 ? ["What will the", "trainer do?"] : asks;
    const say = (who, said, extra) => line(run, base, who, said, extra);
    const card = move === 3 ? { head: upper(args.score ?? "score"), rows: Object.entries(record(args.inputs)).map(([k, v]) => `${label(k)} ${words(v)}`) } : null;
    add(run, { kind: "bedside", menu: true, lines: ask, ...base, card });
    // The answer comes after a pause, on the bedside as the environment reported it afterwards.
    const reply = extra => { add(run, { kind: "bedside", wait: true, hold: 1500, lines: [], ...base, ...extra }); base.state = reported(run.frames); };
    if (move === 0) {
      say(run.name, args.question ? words(args.question) : `Tell me about ${names(args.topics ?? asked).toLowerCase()}.`);
      const answers = list(out.answers ?? result);
      reply();
      for (const item of answers) { const [said, note] = cited(record(item).answer ?? item); say("PATIENT", said, { note }); }
      if (!answers.length) say("", "The patient gave no answer.");
    } else if (move === 1) {
      say("", `${run.name} examines: ${names(args.systems ?? asked).toLowerCase()}.`);
      const findings = list(out.findings ?? result);
      reply();
      for (const item of findings) {
        const [found, note] = cited(record(item).finding ?? item), system = record(item).system;
        say(system ? label(words(system)) : "", found, { note });
      }
      if (!findings.length) say("", "The exam found nothing.");
    } else if (move === 2) {
      say("", `${run.name} used ${upper(args.kind ?? "intervene")}!`);
      if (args.reason ?? args.code) say(run.name, words(args.reason ?? args.code));
      reply();
      if (out.request) say("", `A ${spaced(out.request)} was written.`, { card: slip(out.request) });
      else if (!out.updates && !out.episode_over) say("", words(result));
    } else {
      const got = { ...card, value: out.value == null ? "" : `${words(out.value)} ${words(out.units ?? "")}`.trim(), band: out.band == null ? "" : label(words(out.band)) };
      say("", `${run.name} takes out the ${card.head} score card.`, { card });
      reply({ card });
      if (got.value) say("", `The card reads ${got.value}${got.band ? ": " + got.band.toLowerCase() : ""}.`, { card: got });
      else if (Array.isArray(out.fields)) say("", `The card asks for ${out.fields.length} values.`, { card: { head: card.head, rows: out.fields.map(f => label(words(record(f).name ?? f))) } });
      else say("", words(result), { card });
    }
    // What the environment reported as the effect: new facts, and the end of the encounter.
    for (const item of list(out.updates)) { const [said, note] = cited(record(item).text ?? record(item).finding ?? record(item).answer ?? item); say("", said, { note }); }
    if (out.episode_over) say("", `The encounter is over. ${words(record(out.episode_over).detail ?? record(out.episode_over).reason ?? "")}`.trim());
  }

  // What was written for an intervention, as a paper slip: the kind of request and the number it was given.
  function slip(request) {
    const [kind, ...rest] = spaced(request).split(" ");
    return { head: kind.toUpperCase(), rows: [label(rest.join(" "))].filter(Boolean) };
  }

  function plate(x, y, w, h) {
    g.fillStyle = "#506858"; g.fillRect(x, y + 2, w + 2, h); g.fillStyle = "#283830"; g.fillRect(x, y, w, h);
    g.fillStyle = "#f8f8d8"; g.fillRect(x + 2, y + 2, w - 4, h - 4);
  }
  function paper(card) {
    g.fillStyle = "#b8a878"; g.fillRect(134, 10, 98, 72); g.fillStyle = "#fff8e0"; g.fillRect(132, 6, 98, 72);
    g.fillStyle = "#d8c898"; g.fillRect(132, 22, 98, 1);
    text(fit(card.head, 90), 136, 7, "red");
    if (card.value) { text(fit(card.value, 90), 136, 28, "blue"); text(fit(card.band, 90), 136, 46); return; }
    const rows = card.rows.length > 3 ? [...card.rows.slice(0, 2), `+${card.rows.length - 2} more`] : card.rows;
    rows.forEach((row, n) => text(fit(row, 90), 136, 26 + n * 16));
  }

  function screen(beat) {
    const { state } = beat;
    g.drawImage(IMG.bedside_ward, 0, 0); g.drawImage(IMG.bedside_trainer, 24, 48); g.drawImage(IMG.bedside_text, 0, 112);
    const dots = beat.wait ? "\u2026".repeat(1 + Math.floor(elapsed() / 400) % 3) : "";
    if (beat.card) { paper(beat.card); text(dots, 12, 120, "light"); }
    else {
      g.drawImage(IMG.bedside_patient, 152, 8);
      plate(10, 12, 136, 20); text("PATIENT", 16, 14);
      const phase = fit(label(state.phase), 76);
      if (state.over) { g.fillStyle = "#e03828"; g.fillRect(112, 16, 28, 12); text("END", 115, 14, "light"); }
      else if (phase) text(phase, 140 - measure(phase), 14, "faint");
      // The monitor is drawn only once the environment has reported vital signs.
      if (state.vitals.length) {
        // Four readings fit; the monitor cycles through the rest.
        const from = Math.floor(now / 2500) % Math.ceil(state.vitals.length / 4) * 4, on = state.vitals.slice(from, from + 4);
        plate(110, 74, 126, state.vitals.length > 2 ? 36 : 20);
        on.forEach((vital, n) => text(fit(vital, 58), 115 + (n % 2) * 60, 76 + (n >> 1) * 16, n % 2 ? "blue" : "dark"));
      }
      if (beat.wait) { plate(114, 40, 34, 20); text(dots, 120, 40); }
    }
    let left = Math.floor(elapsed() / PACE.letter);
    beat.lines.forEach((row, n) => { text(beat.menu ? row : row.slice(0, Math.max(0, left)), 12, 120 + n * 16, "light"); left -= row.length; });
    if (beat.menu) {
      box(120, 112, 120, 48);
      MOVES.forEach((move, n) => {
        const x = 136 + (n % 2) * 52, y = 118 + (n >> 1) * 16;
        text(move, x, y, n === beat.move ? "dark" : "faint");
        if (n === beat.move) text("\u25b6", x - 9, y, "red");
      });
    } else if (beat.more && left >= 0 && Math.floor(now / 300) % 2) text("\u25b6", 222, 138, "light");
  }

  device({
    name: "bedside",
    handles: frame => frame.place === "bedside" && Object.hasOwn(PICK, frame.action?.name),
    opens,
    play,
    screens: { bedside: screen },
    takes: { bedside: beat => beat.menu ? 0 : beat.lines.join("").length * PACE.letter },
  });
})();
