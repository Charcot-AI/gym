// The library: every lookup is a walk to a piece of furniture, and every hit is paper to read.
// Code systems are drawers of the card catalog, references are books on the wall shelves,
// prior records are folders in the archive and published findings are journals on the reading desk.
(() => {
  const NOOK = { terminology_search: "catalog", search_references: "shelf", review_prior: "records", evidence_search: "journals" };
  const BOOKS = { "icd-10-cm": "ICD-10-CM", "icd-10": "ICD-10", "loinc.org": "LOINC", "unitsofmeasure.org": "UCUM",
    hcpcsreleasecodesets: "HCPCS", brcid10: "CID-10", ["sno" + "med.info"]: "SCT", rxnorm: "RXNORM" };
  // The font has no accented letters.
  const plain = v => String(v ?? "").normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  const list = v => Array.isArray(v) ? v.filter(item => item && typeof item === "object") : null;
  const count = (n, thing) => `${n} ${thing}${n === 1 ? "" : "s"}`;
  function bookOf(system) {
    const parts = plain(system).split(/[/#]/).filter(Boolean), last = (parts.pop() || "").toLowerCase();
    return BOOKS[last] || BOOKS[(parts[1] || "").replace(/^www\./, "").toLowerCase()] || last.toUpperCase() || "CODE";
  }
  // The trainer goes straight to the furniture of this lookup when the room has it.
  function goTo(run, frame) {
    const nook = run.room.nooks?.[NOOK[frame.action.name]];
    if (!nook) return;
    const last = run.beats[run.beats.length - 1], here = run.frames.length - 1;
    const from = last?.kind === "walk" && last.frame === here ? run.beats.pop().path[0] : run.at;
    run.at = nook.at; run.face = nook.face;
    if (from[0] !== nook.at[0] || from[1] !== nook.at[1]) add(run, { kind: "walk", path: route(run.room, from, nook.at) });
  }
  // One long text as sheets of a few lines each.
  function sheets(run, kind, body, width, rows, extra) {
    const all = pagesOf(wrap(plain(body), width), rows);
    all.slice(0, SHOWN).forEach((lines, n) => add(run, { kind, lines, page: n + 1, of: all.length, ...extra }));
  }
  // Where each piece of furniture takes writing: its art, the first line of the request and the name of the paper.
  const PAPER = {
    catalog: { art: "library_card", at: [22, 31], head: [40, 7, 150, "dark"] },
    shelf: { art: "library_shelf", at: [24, 29], head: [132, 117, 96, "dark"] },
    records: { art: "library_record", at: [22, 34], head: [76, 14, 96, "light"], ink: "light", none: "light" },
    journals: { art: "library_journal", at: [20, 22], head: [120, 114, 100, "light"] },
    desk: { art: "library_page", at: [20, 34], head: [20, 12, 170, "light"] },
  };
  // The request is written on the paper of its furniture, and the answer comes after a wait.
  function ask(run, nook, head, words) {
    add(run, { kind: "lookup", nook, head, lines: wrap(plain(words), 190).slice(0, 3) });
    awaits(run);
  }
  // A lookup that found nothing hands the same paper back, with a word on it.
  const nothing = (run, nook, head, words, none) => add(run, { kind: "lookup", nook, head, lines: wrap(plain(words), 190).slice(0, 3), none });
  const heading = (beat, x, y, width, ink) => text(fit(beat.head, width), x, y, ink);
  const rows = (beat, x, y, ink) => beat.lines.forEach((line, n) => text(line, x, y + n * 16, ink));

  function terminology(run, { args, result }) {
    const book = bookOf(args.system), hits = list(result);
    ask(run, "catalog", book, args.query);
    if (!hits) { read(run, "letter", book, plain(tell(result))); return; }
    if (!hits.length) { nothing(run, "catalog", book, args.query, "No card."); return; }
    const exact = hits.findIndex(hit => plain(hit.code).toLowerCase() === plain(args.query).trim().toLowerCase());
    if (hits.length > 1) {
      // A long drawer opens at the card that was asked for.
      const all = pagesOf(hits, 6), first = all.length > SHOWN && exact >= 0 ? Math.floor(exact / 6) : 0;
      const note = count(hits.length, "card");
      all.slice(first, first + (exact < 0 ? SHOWN : 1)).forEach((cards, n) => add(run, { kind: "cards", head: book, cards,
        pick: exact - (first + n) * 6, page: first + n + 1, of: all.length, note, lines: [book, note] }));
    }
    const hit = hits.length === 1 ? hits[0] : hits[exact];
    if (!hit) return;
    const facts = [hit.status && `Status: ${hit.status}`, hit.unit && `Unit: ${hit.unit}`, hit.termination_date && `Ended: ${hit.termination_date}`];
    const lines = wrap(plain(hit.display ?? ""), 196).slice(0, 3);
    add(run, { kind: "codebook", head: book, code: plain(hit.code), lines, facts: facts.filter(Boolean).map(plain), retired: hit.status && hit.status !== "active" });
  }
  function references(run, { args, result }) {
    const books = list(result?.references);
    ask(run, "shelf", "BOOKS", args.query);
    if (!books) { read(run, "letter", "BOOKS", plain(tell(result))); return; }
    if (!books.length) { nothing(run, "shelf", "BOOKS", args.query, "No book."); return; }
    const titles = books.map(book => plain(book.title ?? book.id ?? "Untitled"));
    add(run, { kind: "shelf", rows: titles.map(title => [title, ""]), pick: -1, note: count(books.length, "book"), lines: titles });
    books.slice(0, SHOWN).forEach((book, n) => {
      add(run, { kind: "shelf", rows: titles.map(title => [title, ""]), pick: n, note: count(books.length, "book"), lines: [titles[n]] });
      sheets(run, "bookpage", typeof book.text === "string" ? book.text : tell(book.text), 196, 5, { head: titles[n] });
    });
  }
  function prior(run, { args, result }) {
    const id = args.resource_id ?? result?.resource_id, listed = run.frames[0]?.result?.prior_records;
    // A folder goes by what the case said it holds, when it said.
    const about = Array.isArray(listed) ? listed.find(record => record?.id === id)?.description : null;
    const folder = plain(typeof about === "string" && about ? about : id ?? "record").toUpperCase(), found = result?.contents;
    ask(run, "records", "FOLDER", folder);
    if (!Array.isArray(found)) { read(run, "letter", folder, plain(tell(result))); return; }
    if (!found.length) { nothing(run, "records", "FOLDER", folder, "Empty."); return; }
    found.slice(0, 4).forEach((entry, n) => {
      const words = entry && typeof entry === "object" ? entry.text ?? tell(entry) : entry;
      // A record can open with the tag the trainer cites it by; the card shows only what it says.
      const [, , body] = /^\s*\[(?:fact:)?([^\]]+)\]\s*([\s\S]*)$/.exec(String(words)) || [null, "", String(words)];
      sheets(run, "record", body, 196, 5, { head: folder, sheet: `${n + 1} of ${found.length}`, picture: Boolean(entry?.image_ref) });
    });
  }
  function evidence(run, { args, result }) {
    const found = list(result?.results);
    ask(run, "journals", "JOURNALS", args.query);
    if (!found) { read(run, "letter", "JOURNALS", plain(tell(result))); return; }
    if (!found.length) { nothing(run, "journals", "JOURNALS", args.query, "No journal."); return; }
    const named = found.map(item => [plain(item.citation?.title ?? item.id ?? "Untitled"), plain(item.citation?.year ?? "")]);
    const note = count(found.length, "finding");
    add(run, { kind: "shelf", rows: named, pick: -1, note, lines: named.map(row => row[0]) });
    found.slice(0, SHOWN).forEach((item, n) => {
      add(run, { kind: "shelf", rows: named, pick: n, note, lines: [named[n][0]] });
      sheets(run, "journal", item.finding ?? tell(item), 200, 4, { foot: [named[n][1], typeof item.certainty === "string" ? plain(item.certainty) : ""].filter(Boolean).join(" ") });
    });
  }
  const FLOWS = { terminology_search: terminology, search_references: references, review_prior: prior, evidence_search: evidence };

  device({
    name: "library",
    handles: frame => frame.place === "library",
    play(run, frame, call) {
      const flow = FLOWS[frame.action.name];
      goTo(run, frame);
      if (flow) { flow(run, call); return; }
      ask(run, "desk", label(call.tool), call.asked);
      read(run, "letter", label(call.tool), plain(tell(call.result)));
    },
    takes: { lookup: beat => beat.none ? 0 : beat.lines.join("").length * PACE.letter },
    screens: {
      // What the trainer asks for, written letter by letter, and the word that came back when nothing was found.
      lookup(beat) {
        const paper = PAPER[beat.nook], [x, y] = paper.at;
        g.drawImage(IMG[paper.art], 0, 0);
        heading(beat, ...paper.head);
        let left = beat.none ? Infinity : Math.floor(elapsed() / PACE.letter);
        beat.lines.forEach((line, n) => { text(line.slice(0, Math.max(0, left)), x, y + n * 16, paper.ink); left -= line.length; });
        if (beat.none) text(beat.none, x, y + beat.lines.length * 16, paper.none || "red");
      },
      // Index cards of one drawer: a code and its name per line.
      cards(beat) {
        g.drawImage(IMG.library_card, 0, 0);
        heading(beat, 40, 7, 150, "dark"); pageMark(beat, 222, 7);
        beat.cards.forEach((card, n) => {
          const code = plain(card.code ?? "?"), y = 31 + n * 16;
          if (n === beat.pick) text("\u25b6", 14, y, "red");
          text(code, 22, y, "blue"); text(fit(plain(card.display ?? ""), 196 - measure(code)), 28 + measure(code), y);
        });
        text(fit(beat.note, 120), 222 - measure(fit(beat.note, 120)), 128);
      },
      // The entry of one code in its code book.
      codebook(beat) {
        g.drawImage(IMG.library_page, 0, 0);
        heading(beat, 20, 12, 150, "light");
        text(beat.code, 20, 34, beat.retired ? "red" : "blue");
        rows(beat, 20, 50);
        beat.facts.slice(0, 2).forEach((fact, n) => text(fit(fact, 96), 20 + n * 104, 100, beat.retired ? "red" : "faint"));
      },
      // Spines on a shelf: one title per row.
      shelf(beat) {
        g.drawImage(IMG.library_shelf, 0, 0);
        beat.rows.slice(0, 5).forEach(([title, side], n) => {
          if (n === beat.pick) text("\u25b6", 12, 29 + n * 16, "red");
          text(side, 228 - measure(side), 29 + n * 16, "blue"); text(fit(title, 200 - measure(side)), 24, 29 + n * 16);
        });
        text(fit(beat.note, 96), 132, 117);
      },
      bookpage(beat) {
        g.drawImage(IMG.library_page, 0, 0);
        heading(beat, 20, 12, 170, "light"); pageMark(beat, 222, 12);
        rows(beat, 20, 34);
      },
      // A sheet of an old folder.
      record(beat) {
        g.drawImage(IMG.library_record, 0, 0);
        heading(beat, 76, 14, 96, "light");
        rows(beat, 22, 34, "light");
        if (beat.picture) text("A picture is clipped on.", 22, 116, "light");
        const mark = [beat.of > 1 ? `${beat.page}/${beat.of}` : ""].filter(Boolean).join("  ");
        text(mark, 222 - measure(mark), 122, "light");
      },
      // A finding in a journal, with its year and certainty.
      journal(beat) {
        g.drawImage(IMG.library_journal, 0, 0);
        rows(beat, 20, 22); pageMark(beat, 220, 92);
        text(fit(beat.foot, 100), 120, 114, "light");
      },
    },
  });
})();
