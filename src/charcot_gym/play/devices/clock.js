// The wall clock, the duty roster beside it and the on-call cot: how the trainer lets time pass.
{
  const MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
  const two = n => String(n).padStart(2, "0");
  const record = v => v && typeof v === "object" && !Array.isArray(v) ? v : {};
  // Times are shown as the environment wrote them, without moving them to another time zone.
  const instant = v => {
    const m = typeof v === "string" && /^\d{4}-(\d\d)-(\d\d)T(\d\d):(\d\d)/.exec(v);
    return m && MONTHS[m[1] - 1] ? { day: `${MONTHS[m[1] - 1]} ${+m[2]}`, hour: +m[3], minute: +m[4] } : null;
  };
  const panelMinute = v => Number.isFinite(v) && v >= 0
    ? { day: `DAY ${Math.floor(v / 1440) + 1}`, hour: Math.floor(v / 60) % 24, minute: Math.floor(v % 60) } : null;
  const hhmm = t => `${two(t.hour)}:${two(t.minute)}`;
  const stamp = t => t ? `${t.day} ${hhmm(t)}` : "";
  // How long the hands take to run to a new time and the room takes to go dark and light again, in milliseconds.
  const SWEEP = 900, FADE = 1400;
  const plain = v => tell(v).replace(/\[[a-z_]+:[^\]]*\]\s*/g, "");

  // What was promised for later in earlier answers and is still ahead of the clock.
  function pending(run, clock) {
    const due = [];
    for (const past of run.frames) {
      const at = record(past.result).result_due, t = instant(at);
      if (!t || (typeof clock === "string" && Date.parse(at) <= Date.parse(clock))) continue;
      const what = Object.values(record(past.action?.arguments)).find(v => typeof v === "string") || "";
      due.push({ at: hhmm(t), what });
    }
    return due.slice(-3);
  }

  function arrivals(run, list, timeOf) {
    if (!Array.isArray(list)) { say(run, "", list == null ? "Nothing arrived." : plain(list)); return; }
    if (!list.length) say(run, "", "Nothing arrived.");
    list.slice(0, 4).forEach(item => {
      const it = record(item), kind = it.kind ?? it.type, words = typeof it.text === "string" ? it.text : item;
      say(run, kind ? label(kind).toUpperCase() : "", plain(words), { over: "clock_stamp", stamp: stamp(timeOf(it)) });
    });
    if (list.length > 4) say(run, "", `${list.length - 4} more arrived.`);
  }

  device({
    name: "clock",
    handles: frame => frame.place === "clock",
    // A panel opens at its starting time with the first events already waiting.
    opens(run, frame) {
      const out = record(frame.result), panel = record(record(frame.info).panel);
      if (!Array.isArray(out.events)) return false;
      const today = "minute" in panel ? panelMinute(panel.minute) : instant(out.clock);
      walk(run, "clock");
      if (today) add(run, { kind: "clock_dial", from: null, to: today, lines: [today.day, hhmm(today), ""], due: [] });
      arrivals(run, out.events, it => panelMinute(it.at_minutes));
      return true;
    },
    play(run, frame, { args, result }) {
      const out = record(result), info = record(frame.info), panel = record(info.panel), name = frame.action.name;
      const onPanel = "minute" in panel;
      if (name === "wait") {
        const before = run.frames.slice(0, -1).map(f => instant(record(record(f.info).case).clock)).filter(Boolean).pop();
        const clock = out.clock ?? record(info.case).clock, to = instant(clock);
        const spent = Number.isFinite(args.minutes) ? `+${args.minutes} min` : "";
        say(run, "", `${run.name} waits by the wall clock.`);
        // The time asked for is set on the clock as it stands, then the hands run to the time that came back.
        if (before || spent) add(run, { kind: "clock_dial", from: null, to: before, lines: [before?.day ?? "", before ? hhmm(before) : "", spent], due: [] });
        add(run, { kind: "clock_fade", note: "" });
        const due = pending(run, clock);
        add(run, { kind: "clock_dial", from: before, to, lines: [to?.day ?? "", to ? hhmm(to) : "", spent, ...due.map(d => `Due ${d.at} ${d.what}`)], due });
        // Test results come back through the device that ordered them, as printed sheets and films.
        const lab = DEVICES.find(d => d.arrives?.(frame));
        // What else the wait brought (the patient getting worse, a message) is still told at the clock.
        const rest = lab ? out.updates.filter(update => record(update).type !== "result") : [];
        if (lab) { lab.arrive(run, frame); if (rest.length) arrivals(run, rest, it => instant(it.at)); }
        else if (result == null || typeof result !== "object" || Array.isArray(result)) arrivals(run, result, () => null);
        else arrivals(run, "updates" in out ? out.updates : [], it => instant(it.at));
        return;
      }
      // The panel clock is the minute the environment recorded for this step, not the time of the wake that follows.
      const today = onPanel ? panelMinute(panel.minute) : instant(out.clock);
      if (name === "schedule_wake") {
        const roster = run.memo.roster = [...(run.memo.roster || []), { when: stamp(instant(args.at)) || plain(args.at), why: plain(args.reason) }];
        say(run, "", `${run.name} writes on the duty roster.`);
        add(run, { kind: "clock_roster", rows: roster.slice(-3), today: stamp(today), written: true, lines: [roster.at(-1).when, roster.at(-1).why] });
        if (result == null) return;
      } else if (today) add(run, { kind: "clock_dial", from: null, to: today, lines: [today.day, hhmm(today), ""], due: [] });
      say(run, "", `${run.name} lies down on the on-call cot.`);
      add(run, { kind: "clock_fade", note: "Zzz" });
      if (result != null && typeof result === "object" && !Array.isArray(result)) arrivals(run, "events" in out ? out.events : [], it => panelMinute(it.at_minutes));
      else if (result == null && info.termination === "no_pending_wake") add(run, { kind: "clock_roster", rows: [], today: "", lines: ["The roster is empty. Nobody calls."] });
      else arrivals(run, result, () => null);
    },
    takes: {
      clock_dial: beat => beat.from && beat.to ? SWEEP : 0,
      clock_fade: () => FADE,
      clock_roster: beat => beat.written ? beat.lines.join("").length * PACE.letter : 0,
    },
    screens: {
      clock_dial(beat) {
        g.fillStyle = "#4ab4bd"; g.fillRect(0, 0, W, H); g.drawImage(IMG.clock_dial, 2, 16);
        const k = Math.min(1, elapsed() / SWEEP), at = t => t.hour * 60 + t.minute;
        if (beat.to) {
          let start = beat.from ? at(beat.from) : at(beat.to);
          if (start > at(beat.to)) start -= 1440;
          const minutes = start + (at(beat.to) - start) * k;
          const hand = (turn, reach, ink) => {
            g.fillStyle = ink;
            for (let r = 0; r <= reach; r++)
              g.fillRect(Math.round(65 + Math.sin(turn) * r), Math.round(79 - Math.cos(turn) * r), 2, 2);
          };
          hand(minutes / 720 * 2 * Math.PI, 26, "#383838"); hand(minutes / 60 * 2 * Math.PI, 40, "#e03828");
        }
        const due = beat.due.length ? 20 + Math.min(beat.due.length, 2) * 16 : 0;
        box(132, 16, 104, 60);
        text(beat.lines[0], 142, 20, "blue"); text(beat.lines[1], 142, 36); text(beat.lines[2], 142, 52, "faint");
        if (due) {
          box(132, 80, 104, due + 4); text("DUE", 142, 84, "red");
          beat.due.slice(-2).forEach((d, n) => text(fit(`${d.at} ${d.what}`, 84), 142, 100 + n * 16));
        }
      },
      clock_fade(beat) {
        world(beat);
        const k = elapsed() / FADE, dark = Math.max(0, Math.min(1, k < .5 ? k * 3 : (1 - k) * 3));
        g.fillStyle = `rgba(0,0,0,${dark})`; g.fillRect(0, 0, W, H);
        if (dark === 1 && beat.note) text(beat.note, (W - measure(beat.note)) >> 1, 72, "light");
      },
      clock_roster(beat) {
        g.fillStyle = "#4ab4bd"; g.fillRect(0, 0, W, H); box(8, 4, 224, 152);
        text("DUTY ROSTER", 20, 10, "blue"); text(beat.today, 220 - measure(beat.today), 10, "faint");
        // The row just asked for is written letter by letter.
        let left = beat.written ? Math.floor(elapsed() / PACE.letter) : Infinity;
        beat.rows.forEach((row, n) => {
          const y = 34 + n * 38, last = n === beat.rows.length - 1;
          const pen = words => { const shown = last ? words.slice(0, Math.max(0, left)) : words; if (last) left -= words.length; return shown; };
          if (last) text("\u25b6", 18, y, "red");
          text(pen(fit(row.when, 190)), 30, y, last ? "red" : "dark"); text(pen(fit(row.why, 190)), 30, y + 16);
        });
        if (!beat.rows.length) wrap(beat.lines.join(" "), 190).forEach((line, n) => text(line, 30, 62 + n * 16, "faint"));
      },
    },
    overlays: {
      clock_stamp(beat) {
        if (!beat.stamp) return;
        const w = 20 + measure(beat.stamp);
        box(W - 4 - w, 4, w, 26); text(beat.stamp, W - w + 6, 8, "blue");
      },
    },
  });
}
