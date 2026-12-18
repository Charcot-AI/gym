// The telephone: each question to the health plan is a short call, and its rules are a booklet kept by the phone.
{
  // Milliseconds the telephone rings before the health plan picks up, and a page of the booklet takes to turn.
  const RING = 1800, TURN = 900;
  const span = (from, to) => from && to ? `${from} to ${to}` : from ? `from ${from}` : to ? `until ${to}` : "";
  const some = v => v != null && v !== "" && typeof v !== "object";
  const is = v => !!v && typeof v === "object" && !Array.isArray(v);
  // What the trainer asks and what the health plan answers, one short sentence each.
  const CALLS = {
    portal_eligibility: (a, r) => [some(a.coverage_id) && `Is ${called(`coverage/${a.coverage_id}`)} active?`,
      [some(r.plan_name) && `${r.plan_name}${some(r.plan_type) ? `, a ${r.plan_type} plan` : ""}.`,
        is(r.active_dates) && span(r.active_dates.start, r.active_dates.end) && `Active ${span(r.active_dates.start, r.active_dates.end)}.`]],
    portal_prior_auth: (a, r) => [some(a.patient_id) && `Any prior approval for ${called(`patient/${a.patient_id}`)}?`,
      !Array.isArray(r.authorizations) ? [] : !r.authorizations.length ? ["None on file."] : r.authorizations.filter(is).flatMap(auth => [
        `${auth.reference ?? "One"} is ${auth.status ?? "on file"}${some(auth.authorized_units) ? ` for ${auth.authorized_units} units` : ""}.`,
        span(auth.valid_from, auth.valid_to) && `Valid ${span(auth.valid_from, auth.valid_to)}.`])],
    portal_fee_schedule: (a, r) => [some(a.code) && `What is the fee for ${a.code}${some(a.date_of_service) ? ` on ${a.date_of_service}` : ""}?`,
      [some(r.price) && `The fee is ${r.price}.`, span(r.effective_from, r.effective_to) && `In effect ${span(r.effective_from, r.effective_to)}.`]],
    portal_claim_status: (a, r) => [some(a.claim_id) && "How is the claim doing?",
      [some(r.status) && `It is ${r.status}.`, some(r.outcome) && `Outcome: ${r.outcome}.`]],
  };
  // The sections of a rule booklet, each a list of short lines.
  const sections = rules => {
    if (!is(rules)) return [["RULES", wrap(typeof rules === "string" ? rules : tell(rules), 98)]];
    const listed = v => Array.isArray(v) && v.every(some) ? v.join(", ") : tell(v);
    const pairs = v => is(v) ? Object.entries(v).map(([k, x]) => `${k}  ${listed(x)}`) : [listed(v)];
    const other = { cms_jw_jz: "Discarded drug amounts reported (JW/JZ)" }, yes = v => typeof v === "boolean" ? (v ? "yes" : "no") : tell(v);
    const known = { prior_auth_required: "APPROVAL", fee_schedule: "FEES", coverage_rules: "COVERED FOR", max_units_per_day: "DAILY LIMIT" };
    const out = Object.entries(known).filter(([key]) => rules[key] != null)
      .map(([key, name]) => [name, pairs(rules[key]).flatMap(line => wrap(line, 98))]);
    const rest = Object.keys(rules).filter(key => !(key in known) && key !== "name" && key !== "healthplan_id");
    if (rest.length) out.push(["OTHER RULES", rest.flatMap(key => wrap(`${other[key] ?? label(key)}: ${yes(rules[key])}`, 98))]);
    return out.filter(section => section[1].length);
  };
  const booklet = (run, head, rules) => {
    const all = sections(rules).slice(0, 5);
    for (const [section, lines] of all) {
      const spreads = pagesOf(lines, 14);
      // A booklet of one section is read through; of several, the first spread of each.
      spreads.slice(0, all.length === 1 ? SHOWN : 1).forEach((part, n) =>
        add(run, { kind: "booklet", head, section, lines: part, page: n + 1, of: spreads.length }));
    }
  };

  // A handset resting on its cradle, "k" screen pixels to each of its own.
  const telephone = (x, y, k = 1, shake = 0) => {
    const part = (ink, px, py, w, h, dx = 0) => { g.fillStyle = ink; g.fillRect(x + px * k + dx, y + py * k, w * k, h * k); };
    part("#c03030", 1, 0, 14, 3, shake); part("#c03030", 0, 0, 4, 7, shake); part("#c03030", 12, 0, 4, 7, shake);
    part("#585858", 2, 9, 12, 9); part("#e8e0c8", 3, 10, 10, 7);
    for (let n = 0; n < 6; n++) part("#585858", 5 + (n % 3) * 3, 12 + (n > 2) * 3, 1, 1);
  };
  const spread = () => {
    g.fillStyle = "#806848"; g.fillRect(0, 0, W, H);
    g.fillStyle = "#283860"; g.fillRect(4, 4, 232, 152);
    g.fillStyle = "#fff8e0"; g.fillRect(8, 7, 111, 146); g.fillRect(121, 7, 111, 146);
    g.fillStyle = "#d8c898"; g.fillRect(117, 7, 2, 146); g.fillRect(121, 7, 2, 146);
  };

  device({
    name: "payer",
    handles: frame => frame.place === "payer",
    play(run, frame, { args, asked, result }) {
      const name = frame.action.name, topic = label(name.replace(/^portal_/, "")), call = { over: "phone", topic };
      if (name === "healthplan_rules") {
        add(run, { kind: "booklet_cover", head: typeof args.healthplan_id === "string" ? called(`organization/${args.healthplan_id}`) : asked, note: `${run.name} opens the plan booklet by the telephone.` });
        add(run, { kind: "booklet_turn", hold: 300 });
        booklet(run, is(result) && some(result.name) ? result.name : asked, result);
        return;
      }
      // Questions asked one after the other share a single call.
      if (run.memo.onCall !== run.frames.length - 2) add(run, { kind: "ring", topic, hold: 300, note: `${run.name} dials the HEALTH PLAN\u2026` });
      run.memo.onCall = run.frames.length - 1;
      if (name === "portal_plan_rules" && typeof result === "string") {
        say(run, run.name, "Please read me the plan rules.", call);
        add(run, { kind: "booklet_turn", hold: 300 });
        const [head, ...rest] = result.split("\n");
        booklet(run, rest.length ? head.replace(/^Healthplan rules for /, "").replace(/\.$/, "") : asked, rest.length ? rest.join("\n") : result);
        return;
      }
      const [question, answers] = CALLS[name] && is(result) ? CALLS[name](args, result) : [];
      const said = (answers || []).filter(Boolean);
      say(run, run.name, question || `${topic}, please. ${asked}`, call);
      awaits(run);
      (said.length ? said : [tell(result)]).forEach(words => say(run, "HEALTH PLAN", words, call));
    },
    takes: { ring: () => RING, booklet_turn: () => TURN },
    screens: {
      // The telephone rings at the other end: the handset rattles in bursts until the health plan picks up.
      ring(beat) {
        const t = elapsed(), ringing = t < RING && t % 600 < 380, shake = ringing ? (Math.floor(t / 60) % 2 ? 2 : -2) : 0;
        g.fillStyle = "#806848"; g.fillRect(0, 0, W, H); box(56, 14, 128, 132);
        text("HEALTH PLAN", 120 - measure("HEALTH PLAN") / 2, 22, "blue");
        telephone(88, 46, 4, shake);
        g.fillStyle = "#c03030";
        if (ringing) for (const [x, lean] of [[74, -1], [164, 1]]) for (let n = 0; n < 3; n++) g.fillRect(x + lean * n * 4, 46 + n * 8, 4, 4);
        text(fit(beat.topic, 112), 120 - measure(fit(beat.topic, 112)) / 2, 122);
      },
      // The booklet as it lies by the telephone, closed, with the plan it was taken out for on its cover.
      booklet_cover(beat) {
        g.fillStyle = "#806848"; g.fillRect(0, 0, W, H);
        g.fillStyle = "#182848"; g.fillRect(62, 10, 120, 144); g.fillStyle = "#283860"; g.fillRect(60, 8, 120, 144);
        g.fillStyle = "#182848"; g.fillRect(60, 8, 6, 144);
        g.fillStyle = "#fff8e0"; g.fillRect(74, 30, 98, 54);
        text("PLAN RULES", 123 - measure("PLAN RULES") / 2, 34, "blue");
        wrap(beat.head, 90).slice(0, 2).forEach((line, n) => text(line, 123 - measure(line) / 2, 52 + n * 14));
      },
      // A page turns from the right side to the left.
      booklet_turn() {
        spread();
        const k = Math.min(1, elapsed() / TURN), w = Math.round(111 * Math.abs(1 - 2 * k));
        g.fillStyle = "#f0e4c0"; g.fillRect(k < .5 ? 121 : 119 - w, 7, w, 146);
        g.fillStyle = "#d8c898"; g.fillRect(k < .5 ? 121 + w - 1 : 119 - w, 7, 1, 146);
      },
      booklet(beat) {
        spread(); g.fillStyle = "#d8c898"; g.fillRect(8, 24, 109, 1); g.fillRect(123, 24, 109, 1);
        text(fit(beat.head, 104), 12, 8, "blue"); text(fit(beat.section, 80), 127, 8, "red");
        if (beat.of > 1) pageMark(beat, 228, 8);
        beat.lines.forEach((line, n) => text(line, n < 7 ? 12 : 127, 27 + (n % 7) * 17));
      },
    },
    overlays: {
      phone(beat) {
        const w = 36 + Math.max(measure("PHONE"), measure(beat.topic)), x = W - 4 - w;
        box(x, 4, w, 42); text("PHONE", x + 26, 8, "blue"); text(beat.topic, x + 26, 24);
        telephone(x + 7, 14);
      },
    },
  });
}
