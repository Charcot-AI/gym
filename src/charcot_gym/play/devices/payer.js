// The telephone: each question to the health plan is a short call, and its rules are a booklet kept by the phone.
{
  const span = (from, to) => from && to ? `${from} to ${to}` : from ? `from ${from}` : to ? `until ${to}` : "";
  const some = v => v != null && v !== "" && typeof v !== "object";
  const is = v => !!v && typeof v === "object" && !Array.isArray(v);
  // What the trainer asks and what the health plan answers, one short sentence each.
  const CALLS = {
    portal_eligibility: (a, r) => [some(a.coverage_id) && `Is coverage ${a.coverage_id} active?`,
      [some(r.plan_name) && `${r.plan_name}${some(r.plan_type) ? `, a ${r.plan_type} plan` : ""}.`,
        is(r.active_dates) && span(r.active_dates.start, r.active_dates.end) && `Active ${span(r.active_dates.start, r.active_dates.end)}.`]],
    portal_prior_auth: (a, r) => [some(a.patient_id) && `Any prior approval for ${a.patient_id}?`,
      !Array.isArray(r.authorizations) ? [] : !r.authorizations.length ? ["None on file."] : r.authorizations.filter(is).flatMap(auth => [
        `${auth.reference ?? "One"} is ${auth.status ?? "on file"}${some(auth.authorized_units) ? ` for ${auth.authorized_units} units` : ""}.`,
        span(auth.valid_from, auth.valid_to) && `Valid ${span(auth.valid_from, auth.valid_to)}.`])],
    portal_fee_schedule: (a, r) => [some(a.code) && `What is the fee for ${a.code}${some(a.date_of_service) ? ` on ${a.date_of_service}` : ""}?`,
      [some(r.price) && `The fee is ${r.price}.`, span(r.effective_from, r.effective_to) && `In effect ${span(r.effective_from, r.effective_to)}.`]],
    portal_claim_status: (a, r) => [some(a.claim_id) && `How is claim ${a.claim_id} doing?`,
      [some(r.status) && `It is ${r.status}.`, some(r.outcome) && `Outcome: ${r.outcome}.`]],
  };
  // The sections of a rule booklet, each a list of short lines.
  const sections = rules => {
    if (!is(rules)) return [["RULES", wrap(typeof rules === "string" ? rules : tell(rules), 98)]];
    const listed = v => Array.isArray(v) && v.every(some) ? v.join(", ") : tell(v);
    const pairs = v => is(v) ? Object.entries(v).map(([k, x]) => `${k}  ${listed(x)}`) : [listed(v)];
    const known = { prior_auth_required: "APPROVAL", fee_schedule: "FEES", coverage_rules: "COVERED FOR", max_units_per_day: "DAILY LIMIT" };
    const out = Object.entries(known).filter(([key]) => rules[key] != null)
      .map(([key, name]) => [name, pairs(rules[key]).flatMap(line => wrap(line, 98))]);
    const rest = Object.keys(rules).filter(key => !(key in known) && key !== "name" && key !== "healthplan_id");
    if (rest.length) out.push(["OTHER RULES", rest.flatMap(key => wrap(`${label(key)}: ${tell(rules[key])}`, 98))]);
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

  device({
    name: "payer",
    handles: frame => frame.place === "payer",
    play(run, frame, { args, asked, result }) {
      const name = frame.action.name, topic = label(name.replace(/^portal_/, "")), call = { over: "phone", topic };
      if (name === "healthplan_rules") {
        say(run, "", `${run.name} opens the plan booklet by the telephone.`);
        booklet(run, is(result) && some(result.name) ? result.name : asked, result);
        return;
      }
      // Questions asked one after the other share a single call.
      if (run.memo.onCall !== run.frames.length - 2) say(run, "", `${run.name} dials the HEALTH PLAN\u2026`, call);
      run.memo.onCall = run.frames.length - 1;
      if (name === "portal_plan_rules" && typeof result === "string") {
        say(run, run.name, "Please read me the plan rules.", call);
        const [head, ...rest] = result.split("\n");
        booklet(run, rest.length ? head.replace(/^Healthplan rules for /, "").replace(/\.$/, "") : asked, rest.length ? rest.join("\n") : result);
        return;
      }
      const [question, answers] = CALLS[name] && is(result) ? CALLS[name](args, result) : [];
      const said = (answers || []).filter(Boolean);
      say(run, run.name, question || `${topic}, please. ${asked}`, call);
      (said.length ? said : [tell(result)]).forEach(words => say(run, "HEALTH PLAN", words, call));
    },
    screens: {
      booklet(beat) {
        g.fillStyle = "#806848"; g.fillRect(0, 0, W, H);
        g.fillStyle = "#283860"; g.fillRect(4, 4, 232, 152);
        g.fillStyle = "#fff8e0"; g.fillRect(8, 7, 111, 146); g.fillRect(121, 7, 111, 146);
        g.fillStyle = "#d8c898"; g.fillRect(117, 7, 2, 146); g.fillRect(121, 7, 2, 146); g.fillRect(8, 24, 109, 1); g.fillRect(123, 24, 109, 1);
        text(fit(beat.head, 104), 12, 8, "blue"); text(fit(beat.section, 80), 127, 8, "red");
        if (beat.of > 1) pageMark(beat, 228, 8);
        beat.lines.forEach((line, n) => text(line, n < 7 ? 12 : 127, 27 + (n % 7) * 17));
      },
    },
    overlays: {
      phone(beat) {
        const w = 36 + Math.max(measure("PHONE"), measure(beat.topic)), x = W - 4 - w;
        box(x, 4, w, 42); text("PHONE", x + 26, 8, "blue"); text(beat.topic, x + 26, 24);
        // A handset resting on its cradle.
        g.fillStyle = "#c03030"; g.fillRect(x + 8, 14, 14, 3); g.fillRect(x + 7, 14, 4, 7); g.fillRect(x + 19, 14, 4, 7);
        g.fillStyle = "#585858"; g.fillRect(x + 9, 23, 12, 9); g.fillStyle = "#e8e0c8"; g.fillRect(x + 10, 24, 10, 7);
        g.fillStyle = "#585858"; for (let k = 0; k < 6; k++) g.fillRect(x + 12 + (k % 3) * 3, 26 + (k > 2) * 3, 1, 1);
      },
    },
  });
}
