// The notebook: each assessment is a page the trainer writes, and memos are loose sheets kept and read again.
(() => {
  // The pen is quicker than speech, and a page or a stamp takes about half a second.
  const PEN = PACE.letter / 2, FLIP = 500, STAMP = 500;
  // A screen with one word on it stays less than a page that is read.
  const HOLD = 1800;
  const penned = beat => beat.pen ? beat.rows.reduce((n, row) => n + row.text.length, 0) * PEN : 0;
  // A page lifted across the sheet from right to left, once for each page leafed: widest halfway over.
  const flip = (top, bottom, pages) => {
    const k = elapsed() / FLIP;
    if (k >= pages) return;
    const wide = Math.round(10 + 40 * Math.sin(Math.PI * (k % 1))), x = Math.round(216 - (k % 1) * 200), h = bottom - top;
    g.fillStyle = "rgba(82, 82, 82, .2)"; g.fillRect(x + wide, top, 6, h);
    g.fillStyle = "#f8f8f8"; g.fillRect(x, top, wide, h);
    g.fillStyle = "#525252"; g.fillRect(x, top, 1, h); g.fillRect(x + wide - 1, top, 1, h);
  };
  // A rubber stamp that lands once the sheet has been seen.
  const stamp = (word, y, ink) => {
    if (elapsed() < STAMP) return;
    const w = measure(word) + 16, x = (W - w) / 2, down = elapsed() < STAMP + 120 ? -3 : 0;
    g.fillStyle = INK[ink][0];
    for (const [sx, sy, sw, sh] of [[x, y, w, 1], [x, y + 21, w, 1], [x, y, 1, 22], [x + w - 1, y, 1, 22]]) g.fillRect(sx, sy + down, sw, sh);
    text(word, x + 8, y + 3 + down, ink);
  };
  device({
    name: "notes",
    handles: frame => frame.place === "notes",
    play(run, frame, { args, tool, result }) {
      const memo = run.memo.notes ||= { pages: 0, summary: "", findings: [], phase: null };
      const items = v => Array.isArray(v) ? v.filter(i => i && typeof i === "object") : [];
      const words = v => typeof v === "string" ? v.trim() : "";
      const got = result && typeof result === "object" && !Array.isArray(result) ? result : {};
      const sheets = (kind, head, rows, extra = {}) => {
        const all = pagesOf(rows, 6);
        all.slice(0, SHOWN).forEach((page, n) => add(run, { kind, head, rows: page, page: n + 1, of: all.length,
          lines: page.map(row => [row.text, row.right].filter(Boolean).join(" ")), ...extra }));
      };
      const plain = (s, ink = "dark") => wrap(s, 208).map(text => ({ text, ink }));
      const listed = (list, ink) => list.flatMap(item => wrap(item, 198).map((text, n) => ({ text, ink, indent: 10, dot: n === 0 })));
      if (frame.action.name === "memory_write") {
        const key = words(args.key) || "Memo";
        sheets("memo", key, plain(words(args.text) || tell(args.text)), { pen: true });
        awaits(run);
        if (got.written === true) add(run, { kind: "memo", head: key, rows: [], page: 1, of: 1, stamp: "KEPT", hold: HOLD, lines: ["Kept."] });
        else say(run, "", tell(result));
        return;
      }
      if (frame.action.name === "memory_read") {
        const key = words(args.key);
        add(run, { kind: "memo_seek", head: key || "MEMOS", hold: HOLD / 2, lines: [key ? `${run.name} looks for the memo ${key}.` : `${run.name} looks through the memos.`] });
        awaits(run);
        if (got.memory && typeof got.memory === "object") {
          const keys = Object.keys(got.memory);
          sheets("memo", "MEMOS", keys.map(key => ({ text: fit(key, 208), ink: "dark" })), keys.length ? { mark: `${keys.length} kept` }
            : { empty: "No memo", lines: ["No memo has been kept yet."] });
        } else if ("text" in got) {
          const head = words(got.key) || key || "Memo";
          if (got.text == null) sheets("memo", head, [], { empty: "No memo", lines: ["No memo is kept under that name."] });
          else sheets("memo", head, plain(tell(got.text)));
        } else read(run, "letter", label(tool), tell(result));
        return;
      }
      const page = ++memo.pages, head = `ASSESSMENT ${page}`;
      let written = 0;
      const write = (head, rows) => { written++; sheets("notebook", head, rows, { pen: true }); };
      add(run, { kind: "notebook_turn", head, hold: HOLD / 2, lines: [page === 1 ? `${run.name} opens the notebook.` : `${run.name} turns to a new page.`] });
      const summary = words(args.summary);
      if (summary && summary !== memo.summary) write(head, plain(summary));
      memo.summary = summary;
      const findings = items(args.findings).map(finding => words(finding.text)).filter(Boolean);
      const fresh = findings.filter(finding => finding !== summary && !memo.findings.includes(finding));
      if (fresh.length) write("NEW FINDINGS", listed(fresh, "dark"));
      memo.findings = findings;
      // Ranked diagnoses first, refuted ones last, the way a differential is read.
      const order = d => d.status === "refuted" ? 2e3 : typeof d.rank === "number" ? d.rank : 1e3;
      const INKS = { confirmed: "green", refuted: "red" };
      const rows = items(args.differential).sort((a, b) => order(a) - order(b)).slice(0, 4).map(d => {
        const right = words(d.status), rank = typeof d.rank === "number" ? `${d.rank}. ` : "";
        return { text: fit(rank + (words(d.display) || words(d.code) || "?"), 200 - measure(right)), ink: "dark", right,
          rightInk: INKS[right] || "blue", strike: right === "refuted" };
      });
      const next = words(args.next_step);
      if (next) rows.push(...plain(`Next: ${next}`, "blue").slice(0, Math.max(2, 6 - rows.length)));
      const plan = items(args.plan).flatMap(step => plain(`${label(words(step.kind) || "plan")}: ${words(step.text) || tell(step)}`));
      // A differential that did not change is only copied when the page would otherwise be empty.
      const same = JSON.stringify(rows) === memo.rows && (plan.length || written);
      if (rows.length && !same) write(rows[0].right != null ? "DIFFERENTIAL" : head, rows);
      memo.rows = JSON.stringify(rows);
      if (plan.length) write("PLAN", plan);
      if (!summary && !rows.length && !plan.length) read(run, "letter", head, tell(args));
      awaits(run);
      if (got !== result) { say(run, "", tell(result)); return; }
      // The time and the phase are the ones the environment answered with.
      const foot = (words(got.clock).match(/T(\d\d:\d\d)/) || [])[1] || "";
      // A fact id tags each update for citing; the journal's details keep it.
      const news = items(got.updates).map(update => words(update.text).replace(/^\[[^\]]*\]\s*/, "")).filter(Boolean);
      if (news.length) sheets("notebook", "UPDATE", listed(news, "blue"), { foot });
      const phase = words(got.phase), named = label(phase).toUpperCase();
      if (phase || foot) add(run, { kind: "notebook_phase", head, phase: named, fresh: phase !== memo.phase, foot, hold: HOLD,
        lines: phase ? [`Case phase: ${named}.`] : [] });
      memo.phase = phase || memo.phase;
    },
    takes: {
      notebook: penned,
      notebook_turn: () => FLIP,
      notebook_phase: beat => beat.fresh && beat.phase ? STAMP + 200 : 0,
      memo: beat => beat.stamp ? STAMP + 200 : penned(beat),
      memo_seek: () => 2 * FLIP,
    },
    screens: {
      notebook(beat) {
        g.drawImage(IMG.notes_book, 0, 0);
        text(beat.head, 30, 8, "light");
        const mark = `${beat.page}/${beat.of}`; text(mark, 224 - measure(mark), 8, "light");
        let left = beat.pen ? Math.floor(elapsed() / PEN) : Infinity;
        beat.rows.forEach((row, n) => {
          const x = 16 + (row.indent || 0), y = 32 + n * 16, done = left >= row.text.length;
          if (row.dot && left > 0) text("\u00b7", 16, y, "red");
          text(row.text.slice(0, Math.max(0, left)), x, y, row.ink);
          left -= row.text.length;
          if (!done) return;
          if (row.strike) { g.fillStyle = "#e03828"; g.fillRect(x, y + 8, measure(row.text), 1); }
          if (row.right) text(row.right, 224 - measure(row.right), y, row.rightInk);
        });
        if (beat.foot) text(beat.foot, 224 - measure(beat.foot), 134, "light");
      },
      notebook_turn(beat) {
        g.drawImage(IMG.notes_book, 0, 0);
        text(beat.head, 30, 8, "light");
        flip(26, 120, 1);
      },
      notebook_phase(beat) {
        g.drawImage(IMG.notes_book, 0, 0);
        text(beat.head, 30, 8, "light");
        if (beat.phase) {
          text("CASE PHASE", (W - measure("CASE PHASE")) / 2, 48, "faint");
          if (beat.fresh) stamp(beat.phase, 61, "blue"); else text(beat.phase, (W - measure(beat.phase)) / 2, 64, "blue");
        }
        if (beat.foot) text(beat.foot, 224 - measure(beat.foot), 134, "light");
      },
      memo(beat) {
        g.drawImage(IMG.notes_memo, 0, 0);
        text(fit(beat.head, 150), 16, 13, "light");
        const mark = beat.of > 1 ? `${beat.page}/${beat.of}` : beat.mark || "";
        text(mark, 224 - measure(mark), 13, "light");
        let left = beat.pen ? Math.floor(elapsed() / PEN) : Infinity;
        beat.rows.forEach((row, n) => { text(row.text.slice(0, Math.max(0, left)), 16, 34 + n * 16, row.ink); left -= row.text.length; });
        if (beat.empty) text(beat.empty, (W - measure(beat.empty)) / 2, 66, "faint");
        if (beat.stamp) stamp(beat.stamp, 62, "green");
      },
      memo_seek(beat) {
        g.drawImage(IMG.notes_memo, 0, 0);
        text(fit(beat.head, 150), 16, 13, "light"); text("?", 224 - measure("?"), 13, "light");
        flip(30, 136, 2);
      },
    },
  });
})();
