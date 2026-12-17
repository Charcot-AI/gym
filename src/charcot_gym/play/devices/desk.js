// The front desk: a question to a colleague is a paper slip handed over, and a message is answered on the intercom.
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
      if (!fields.length) { say(run, "CLINICIAN", tell(result), face); return; }
      const answer = v => v === true ? "Yes" : v === false ? "No" : v == null ? "-" : typeof v === "object" ? tell(v) : label(v);
      const slip = filled => {
        const rows = fields.map(field => ({ name: label(field), value: filled && field in answers ? answer(answers[field]) : null,
          missing: filled && answers[field] === "not available" }));
        const all = pagesOf(rows, 5);
        all.slice(0, SHOWN).forEach((page, n) => add(run, { kind: "slip", rows: page, page: n + 1, of: all.length, signed: filled,
          lines: page.map(row => row.value == null ? row.name : `${row.name}: ${row.value}`) }));
      };
      slip(false);
      if (!answers) { say(run, "CLINICIAN", tell(result), face); return; }
      say(run, "", "The CLINICIAN fills in the slip.", face);
      slip(true);
      return;
    }
    if (frame.action.name !== "reply") { say(run, "", `${run.name} used ${tool} at the front desk.`); say(run, "", tell(result)); return; }
    // The message being answered arrived in an earlier frame.
    let event = null;
    for (const past of run.frames) for (const item of Array.isArray(past.result?.events) ? past.result.events : [])
      if (item && typeof item === "object" && item.id === args.event_id) event = item;
    const who = (words(event?.requester?.role) ? label(event.requester.role) : "Colleague").toUpperCase();
    const line = { over: "intercom", topic: who }, reason = words(args.refusal_reason);
    say(run, "", `${run.name} answers the intercom.`, line);
    if (words(event?.text)) say(run, who, event.text, line);
    if (words(args.text)) say(run, run.name, args.text, line);
    if (reason) {
      const rows = wrap(words(event?.text) || `Message ${tell(args.event_id)}`, 208).slice(0, 4);
      add(run, { kind: "declined", who, rows, reason: label(reason), lines: [...rows, `Declined: ${label(reason)}`] });
    }
    if (got.replied === true) say(run, "", reason ? "The request was declined." : "The reply was delivered.", line);
    else if (got.resourceType === "OperationOutcome")
      say(run, "", `The reply was not allowed: ${words(got.issue?.[0]?.diagnostics) || tell(got.issue)}`, line);
    else say(run, "", tell(result), line);
  },
  screens: {
    slip(beat) {
      g.drawImage(IMG.notes_slip, 0, 0);
      beat.rows.forEach((row, n) => {
        const y = 32 + n * 16;
        if (row.value == null) { text(fit(row.name, 130), 22, y); g.fillStyle = "#7bb418"; g.fillRect(156, y + 12, 62, 1); return; }
        const value = fit(row.value, 90);
        text(fit(row.name, 190 - measure(value)), 22, y); text(value, 218 - measure(value), y, row.missing ? "red" : "blue");
      });
      if (beat.signed) text("CLINICIAN", 218 - measure("CLINICIAN"), 120, "blue");
      if (beat.of > 1) text(`${beat.page}/${beat.of}`, 120, 120, "faint");
    },
    declined(beat) {
      g.drawImage(IMG.notes_memo, 0, 0);
      text(fit(`FROM ${beat.who}`, 200), 16, 13, "light");
      beat.rows.forEach((line, n) => text(line, 16, 34 + n * 16));
      const stamp = fit(beat.reason.toUpperCase(), 150), w = Math.max(measure("DECLINED"), measure(stamp)) + 12, x = 222 - w;
      g.fillStyle = "#e03828";
      for (const [sx, sy, sw, sh] of [[x, 98, w, 1], [x, 133, w, 1], [x, 98, 1, 36], [x + w - 1, 98, 1, 36]]) g.fillRect(sx, sy, sw, sh);
      text("DECLINED", x + (w - measure("DECLINED")) / 2, 99, "red"); text(stamp, x + (w - measure(stamp)) / 2, 115, "red");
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
