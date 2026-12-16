// The mail tray: documents that arrive for the trainer, listed like a bag and read as letters.
device({
  name: "inbox",
  handles: frame => frame.place === "inbox",
  play(run, frame, { args, asked, tool, result }) {
    if (Array.isArray(result)) {
      run.memo.mail = result.filter(doc => doc && typeof doc === "object");
      const count = `${result.length} document${result.length === 1 ? "" : "s"} in the tray.`;
      add(run, { kind: "mail", docs: run.memo.mail, pick: -1, note: count });
      return;
    }
    const mail = run.memo.mail || [], pick = mail.findIndex(doc => doc.document_id === args.document_id), doc = mail[pick];
    if (doc) add(run, { kind: "mail", docs: mail, pick, note: `${label(doc.source ?? "")}, received ${doc.received_at ?? "?"}.` });
    read(run, "letter", doc?.title || asked || tool, tell(result));
  },
  screens: {
    mail(beat) {
      g.drawImage(IMG.bag, 0, 0); g.drawImage(IMG.pack, 22, 30); text("MAIL TRAY", 30, 8);
      beat.docs.slice(0, 8).forEach((doc, n) => {
        if (n === beat.pick) text("\u25b6", 113, 10 + n * 16, "red");
        text(fit(doc.title ?? doc.document_id ?? "Document", 108), 122, 10 + n * 16);
      });
      wrap(beat.note, 96).slice(0, 3).forEach((line, n) => text(line, 6, 106 + n * 16));
    },
  },
});
