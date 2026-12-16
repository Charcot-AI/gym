// The telephone: every question to the health plan is a call.
device({
  name: "payer",
  handles: frame => frame.place === "payer",
  play(run, frame, { asked, result }) {
    const topic = label(frame.action.name.replace(/^portal_/, "")), call = { over: "phone", topic };
    say(run, "", `${run.name} dials the HEALTH PLAN\u2026`, call);
    say(run, run.name, `${topic}, please. ${asked}.`, call);
    say(run, "HEALTH PLAN", tell(result), call);
  },
  overlays: {
    phone(beat) {
      const w = 20 + Math.max(measure("PHONE"), measure(beat.topic)), x = W - 4 - w;
      box(x, 4, w, 42); text("PHONE", x + 10, 8, "blue"); text(beat.topic, x + 10, 24);
    },
  },
});
