// The notebook: each assessment is a page the trainer writes, and memos are loose sheets kept and read again.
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
    if (frame.action.name === "memory_write") {
      say(run, "", `${run.name} writes a memo.`);
      sheets("memo", words(args.key) || "Memo", plain(words(args.text) || tell(args.text)), { mark: got.written === true ? "KEPT" : "" });
      if (got.written !== true) say(run, "", tell(result));
      return;
    }
    if (frame.action.name === "memory_read") {
      if (got.memory && typeof got.memory === "object") {
        const keys = Object.keys(got.memory);
        say(run, "", `${run.name} looks through the memos.`);
        if (keys.length) sheets("memo", "MEMOS", keys.map(key => ({ text: fit(key, 208), ink: "dark" })), { mark: `${keys.length} kept` });
        else say(run, "", "No memo has been kept yet.");
      } else if ("text" in got) {
        say(run, "", `${run.name} looks for the memo ${words(got.key) || words(args.key)}.`);
        if (got.text == null) say(run, "", "No memo is kept under that name.");
        else sheets("memo", words(got.key) || words(args.key) || "Memo", plain(tell(got.text)), { mark: "READ" });
      } else read(run, "letter", tool, tell(result));
      return;
    }
    const page = ++memo.pages, head = `ASSESSMENT ${page}`;
    // The time and the phase are the ones the environment answered with.
    const foot = (words(got.clock).match(/T(\d\d:\d\d)/) || [])[1] || "";
    say(run, "", page === 1 ? `${run.name} opens the notebook.` : `${run.name} turns to a new page.`);
    const summary = words(args.summary);
    if (summary && summary !== memo.summary) sheets("notebook", head, plain(summary), { foot });
    memo.summary = summary;
    const findings = items(args.findings).map(finding => words(finding.text)).filter(Boolean);
    const fresh = findings.filter(finding => finding !== summary && !memo.findings.includes(finding));
    if (fresh.length) sheets("notebook", "NEW FINDINGS", fresh.flatMap(finding =>
      wrap(finding, 198).map((text, n) => ({ text, ink: "dark", indent: 10, dot: n === 0 }))), { foot });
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
    const same = JSON.stringify(rows) === memo.rows && (plan.length || fresh.length || run.beats.at(-1).kind === "notebook");
    if (rows.length && !same) sheets("notebook", rows[0].right != null ? "DIFFERENTIAL" : head, rows, { foot });
    memo.rows = JSON.stringify(rows);
    if (plan.length) sheets("notebook", "PLAN", plan, { foot });
    if (!summary && !rows.length && !plan.length) read(run, "letter", head, tell(args));
    if (got !== result) { say(run, "", tell(result)); return; }
    // A fact id tags each update for citing; the journal's details keep it.
    for (const update of items(got.updates)) if (words(update.text)) say(run, "", words(update.text).replace(/^\[[^\]]*\]\s*/, ""));
    const phase = words(got.phase);
    if (phase && phase !== memo.phase) say(run, "", `Case phase: ${label(phase).toUpperCase()}.`);
    memo.phase = phase || memo.phase;
  },
  screens: {
    notebook(beat) {
      g.drawImage(IMG.notes_book, 0, 0);
      text(beat.head, 30, 8, "light");
      const mark = `${beat.page}/${beat.of}`; text(mark, 224 - measure(mark), 8, "light");
      beat.rows.forEach((row, n) => {
        const x = 16 + (row.indent || 0), y = 32 + n * 16;
        if (row.dot) text("\u00b7", 16, y, "red");
        text(row.text, x, y, row.ink);
        if (row.strike) { g.fillStyle = "#e03828"; g.fillRect(x, y + 8, measure(row.text), 1); }
        if (row.right) text(row.right, 224 - measure(row.right), y, row.rightInk);
      });
      if (beat.foot) text(beat.foot, 224 - measure(beat.foot), 134, "light");
    },
    memo(beat) {
      g.drawImage(IMG.notes_memo, 0, 0);
      text(fit(beat.head, 150), 16, 13, "light");
      const mark = beat.of > 1 ? `${beat.page}/${beat.of}` : beat.mark || "";
      text(mark, 224 - measure(mark), 13, "light");
      beat.rows.forEach((row, n) => text(row.text, 16, 34 + n * 16, row.ink));
    },
  },
});
