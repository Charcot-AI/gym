// The front desk: a question to a colleague is a paper slip handed over, and a message is answered on the intercom.
(() => {
  // A field name is written, a value is filled in, the intercom rings twice and a stamp lands: milliseconds each.
  const NAMED = 300, FILLED = 500, RING = 600, STAMP = 500;
  device({
    name: "desk",
    handles: frame => frame.place === "desk",
    play(run, frame, { args, tool, result }) {
      const words = v => typeof v === "string" ? v.trim() : "";
      const got = result && typeof result === "object" && !Array.isArray(result) ? result : {};
      if (frame.action.name === "ask_clinician") {
        const answers = got.answers && typeof got.answers === "object" ? got.answers : null;
        const asked = Array.isArray(args.fields) ? args.fields.map(String) : [];
        const fields = [...new Set([...asked, ...Object.keys(answers || {})])];
        const face = { over: "colleague", topic: "CLINICIAN" };
        say(run, run.name, words(args.question) || "A question, please.", face);
        if (!fields.length) { awaits(run); say(run, "CLINICIAN", tell(result), face); return; }
        const answer = v => v === true ? "Yes" : v === false ? "No" : v == null ? "-" : typeof v === "object" ? tell(v) : label(v);
        const slip = filled => {
          const rows = fields.map(field => ({ name: label(field), value: filled && field in answers ? answer(answers[field]) : null,
            missing: filled && answers[field] === "not available" }));
          const all = pagesOf(rows, 5);
          all.slice(0, SHOWN).forEach((page, n) => add(run, { kind: "slip", rows: page, page: n + 1, of: all.length, signed: filled,
            lines: page.map(row => row.value == null ? row.name : `${row.name}: ${row.value}`) }));
        };
        slip(false);
        awaits(run);
        if (answers) slip(true); else say(run, "CLINICIAN", tell(result), face);
        return;
      }
      if (frame.action.name !== "reply") { say(run, "", `${run.name} used ${tool} at the front desk.`); awaits(run); say(run, "", tell(result)); return; }
      // The message being answered arrived in an earlier frame.
      let event = null;
      for (const past of run.frames) for (const item of Array.isArray(past.result?.events) ? past.result.events : [])
        if (item && typeof item === "object" && item.id === args.event_id) event = item;
      const who = (words(event?.requester?.role) ? label(event.requester.role) : "Colleague").toUpperCase();
      const line = { over: "intercom", topic: who }, reason = words(args.refusal_reason);
      const call = (extra, told) => add(run, { kind: "desk_call", who, hold: 1800, lines: [told], ...extra });
      call({ rings: true, hold: 600 }, `${run.name} answers the intercom.`);
      if (words(event?.text)) say(run, who, event.text, line);
      if (words(args.text)) say(run, run.name, args.text, line);
      if (reason) {
        const rows = wrap(words(event?.text) || `Message ${tell(args.event_id)}`, 208).slice(0, 4);
        add(run, { kind: "declined", who, rows, reason: label(reason), lines: [...rows, `Declined: ${label(reason)}`] });
      }
      awaits(run);
      if (got.replied === true) call({ status: reason ? "DECLINED" : "DELIVERED", ink: "green" }, reason ? "The request was declined." : "The reply was delivered.");
      else if (got.resourceType === "OperationOutcome") {
        call({ status: "NOT ALLOWED", ink: "red" }, "The reply was not allowed.");
        say(run, "", words(got.issue?.[0]?.diagnostics) || tell(got.issue), line);
      } else say(run, "", tell(result), line);
    },
    takes: {
      slip: beat => beat.signed ? (beat.rows.length + 1) * FILLED : beat.rows.length * NAMED,
      declined: () => STAMP + 200,
      desk_call: beat => beat.rings ? 2 * RING : 0,
    },
    screens: {
      slip(beat) {
        g.drawImage(IMG.notes_slip, 0, 0);
        // The trainer writes the names one by one; the colleague then fills in each value and signs last.
        const done = Math.floor(elapsed() / (beat.signed ? FILLED : NAMED));
        beat.rows.forEach((row, n) => {
          const y = 32 + n * 16, blank = () => { g.fillStyle = "#7bb418"; g.fillRect(156, y + 12, 62, 1); };
          if (!beat.signed && n > done) return;
          if (row.value == null || n >= done) { text(fit(row.name, 130), 22, y); blank(); return; }
          const value = fit(row.value, 90);
          text(fit(row.name, 190 - measure(value)), 22, y); text(value, 218 - measure(value), y, row.missing ? "red" : "blue");
        });
        if (beat.signed && done > beat.rows.length) text("CLINICIAN", 218 - measure("CLINICIAN"), 120, "blue");
        if (beat.of > 1) text(`${beat.page}/${beat.of}`, 120, 120, "faint");
      },
      declined(beat) {
        g.drawImage(IMG.notes_memo, 0, 0);
        text(fit(`FROM ${beat.who}`, 200), 16, 13, "light");
        beat.rows.forEach((line, n) => text(line, 16, 34 + n * 16));
        if (elapsed() < STAMP) return;
        const stamp = fit(beat.reason.toUpperCase(), 150), w = Math.max(measure("DECLINED"), measure(stamp)) + 12, x = 222 - w;
        const y = elapsed() < STAMP + 120 ? 95 : 98;
        g.fillStyle = "#e03828";
        for (const [sx, sy, sw, sh] of [[x, y, w, 1], [x, y + 35, w, 1], [x, y, 1, 36], [x + w - 1, y, 1, 36]]) g.fillRect(sx, sy, sw, sh);
        text("DECLINED", x + (w - measure("DECLINED")) / 2, y + 1, "red"); text(stamp, x + (w - measure(stamp)) / 2, y + 17, "red");
      },
      // The intercom on the wall: its lamp blinks while it rings, then shows how the reply ended.
      desk_call(beat) {
        g.fillStyle = "#58789c"; g.fillRect(0, 0, W, H);
        box(60, 10, 120, 140);
        text("INTERCOM", (W - measure("INTERCOM")) / 2, 18, "blue");
        g.fillStyle = "#606068";
        for (let row = 0; row < 5; row++) for (let hole = 0; hole < 9; hole++) g.fillRect(86 + hole * 8, 42 + row * 6, 4, 2);
        const lit = beat.rings ? Math.floor(elapsed() / (RING / 2)) % 2 === 0 : true;
        g.fillStyle = "#383838"; g.fillRect(113, 80, 14, 14);
        g.fillStyle = !lit ? "#909090" : INK[beat.ink || "red"][0]; g.fillRect(115, 82, 10, 10);
        if (lit) { g.fillStyle = "#f8f8f8"; g.fillRect(116, 83, 3, 2); }
        const who = fit(beat.who, 100); text(who, (W - measure(who)) / 2, 100);
        if (beat.status) text(beat.status, (W - measure(beat.status)) / 2, 122, beat.ink);
      },
    },
    overlays: {
      colleague(beat) {
        const w = 36 + measure(beat.topic), x = W - 4 - w;
        box(x, 4, w, 42); person(IMG.notes_colleague, x + 8, 26, "down"); text(beat.topic, x + 28, 16, "blue");
      },
      intercom(beat) {
        const w = 20 + Math.max(measure("INTERCOM"), measure(beat.topic)), x = W - 4 - w;
        box(x, 4, w, 42); text("INTERCOM", x + 10, 8, "blue"); text(beat.topic, x + 10, 24);
      },
    },
  });
})();
