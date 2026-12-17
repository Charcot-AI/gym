// The mail tray: documents that arrive for the trainer, listed like a bag. A scanned page is studied under a
// magnifier; words come on the paper of their sender, fed in blank first: a fax roll, a lab printout or a letter.
{
  // Milliseconds a blank sheet takes to come in.
  const FEED = 1000;
  const is = v => !!v && typeof v === "object" && !Array.isArray(v);
  const listOf = result => Array.isArray(result) ? result : Array.isArray(result?.items) ? result.items : null;
  const paperOf = source => /fax/i.test(source) ? "fax" : /lab|interface/i.test(source) ? "printout" : "mailed";
  const PER = { fax: 7, printout: 8, mailed: 7 }, WIDE = { fax: 184, printout: 196, mailed: 216 };
  // The scanned pages of an answer: paths or pictures, under "pages" or as the answer itself.
  const scansOf = result => {
    const picture = v => typeof v === "string" ? /\.(png|jpe?g|gif|webp)$/i.test(v) || v.startsWith("data:image/")
      : is(v) && /^image\//.test(v.content_type || v.contentType || "") && typeof v.data === "string";
    const all = Array.isArray(result?.pages) ? result.pages : Array.isArray(result) ? result : [result];
    return all.length && all.every(picture) ? all : [];
  };
  const DESK = { fax: "#484858", printout: "#586068", mailed: "#b8a878" };
  const SHEET = {
    // Thermal paper torn at the bottom.
    fax() {
      g.fillStyle = "#f0f0e4"; g.fillRect(22, 10, 196, 142);
      g.fillStyle = "#d0d0c4"; g.fillRect(22, 10, 196, 3); g.fillRect(22, 28, 196, 1);
      for (let x = 22; x < 218; x += 8) { g.fillStyle = "#f0f0e4"; g.beginPath(); g.moveTo(x, 152); g.lineTo(x + 4, 156); g.lineTo(x + 8, 152); g.fill(); }
    },
    // Continuous green-bar paper with its feed holes.
    printout() {
      g.fillStyle = "#f8f8f0"; g.fillRect(8, 0, 224, H);
      g.fillStyle = "#d8ecd8"; for (let y = 22; y < H; y += 34) g.fillRect(20, y, 200, 17);
      g.fillStyle = "#a8b0a8"; for (let y = 4; y < H; y += 10) { g.fillRect(12, y, 3, 3); g.fillRect(225, y, 3, 3); }
      g.fillStyle = "#c8d0c8"; g.fillRect(19, 0, 1, H); g.fillRect(220, 0, 1, H);
    },
    mailed() {
      g.fillStyle = "#fff8e0"; g.fillRect(6, 4, 228, 152); g.fillStyle = "#d8c898"; g.fillRect(6, 20, 228, 1);
    },
  };
  // The sender's paper with nothing on it yet, "down" pixels short of its place.
  const blank = (paper, down = 0) => {
    g.fillStyle = DESK[paper]; g.fillRect(0, 0, W, H);
    g.save(); g.translate(0, down); SHEET[paper](); g.restore();
    // The fax machine stays put while its paper rolls out from under it.
    if (paper === "fax") { g.fillStyle = "#282830"; g.fillRect(12, 0, 216, 12); g.fillStyle = "#787888"; g.fillRect(16, 9, 208, 2); }
  };
  const dots = () => "\u2026".repeat(1 + Math.floor(elapsed() / 300) % 3);
  const sheets = {};
  // A page is drawn twice: small as the paper on the desk and larger inside the lens.
  const sheetOf = src => {
    const key = typeof src === "string" ? src : src.data.slice(0, 64) + src.data.length;
    if (sheets[key]) return sheets[key];
    const sheet = sheets[key] = { image: new Image() };
    sheet.image.onload = () => {
      const scaled = width => {
        const c = document.createElement("canvas"); c.width = width; c.height = Math.round(width * sheet.image.height / sheet.image.width);
        const x = c.getContext("2d"); x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);
        x.imageSmoothingQuality = "high"; x.drawImage(sheet.image, 0, 0, c.width, c.height); return c;
      };
      sheet.near = scaled(600); sheet.far = scaled(204);
    };
    sheet.image.src = typeof src !== "string" ? `data:${src.content_type || src.contentType};base64,${src.data}`
      : src.startsWith("data:") ? src : DATA.images?.[src] || src;
    return sheet;
  };

  device({
    name: "inbox",
    handles: frame => frame.place === "inbox",
    play(run, frame, { args, asked, tool, result }) {
      const docs = listOf(result);
      if (docs && frame.action.name === "inbox_list") {
        const looking = { kind: "mail", docs: [], pick: -1, note: typeof args.patient_id === "string" ? `Mail for ${called(`patient/${args.patient_id}`)}?` : "Any mail?" };
        add(run, looking); add(run, { ...looking, seeking: true, hold: 1200 });
        run.memo.mail = docs.filter(is);
        add(run, { kind: "mail", docs: run.memo.mail, pick: -1, note: `${docs.length} document${docs.length === 1 ? "" : "s"} in the tray.` });
        return;
      }
      const mail = run.memo.mail || [], pick = mail.findIndex(doc => doc.document_id === args.document_id), doc = mail[pick];
      const source = doc && doc.source != null ? String(doc.source) : "", head = doc?.title || "Document";
      const clipped = frame.action.name === "inbox_attachment_get" && args.attachment_id != null;
      const clip = clipped ? run.memo.clips?.[`${args.document_id}/${args.attachment_id}`] : "";
      const note = clipped ? (clip ? `Attachment: ${clip}.` : "An attachment.")
        : [source && `By ${source}.`, doc?.received_at && `Received ${doc.received_at}.`].filter(Boolean).join(" ");
      const kind = paperOf(source);
      add(run, { kind: "mail", docs: mail, pick, note: note || head });
      add(run, { kind: "feed", paper: kind, hold: 400 });
      const scans = scansOf(result);
      if (scans.length) {
        scans.slice(0, SHOWN).forEach((src, n) => add(run, { kind: "scan", hold: 8000, head, src, page: n + 1, of: scans.length, note: `${head}, scanned page ${n + 1}.` }));
        return;
      }
      const words = [result, result?.content, result?.text].find(v => typeof v === "string") ?? tell(result);
      const all = pagesOf(wrap(words, WIDE[kind]), PER[kind]);
      all.slice(0, SHOWN).forEach((lines, n) => add(run, { kind, head, lines, source, page: n + 1, of: all.length }));
      const clips = Array.isArray(result?.attachments) ? result.attachments.filter(is).map(a => String(a.title ?? "Attachment")) : [];
      if (clips.length) {
        result.attachments.filter(is).forEach(a => { if (a.title != null) (run.memo.clips ||= {})[`${args.document_id}/${a.attachment_id}`] = String(a.title); });
      }
      if (clips.length) add(run, { kind: "clips", head, clips, note: `${clips.length} attachment${clips.length === 1 ? " is" : "s are"} clipped to it.` });
    },
    takes: { feed: () => FEED },
    screens: {
      mail(beat) {
        g.drawImage(IMG.bag, 0, 0); g.drawImage(IMG.pack, 22, 30); text("MAIL TRAY", 30, 8);
        if (beat.seeking) text(dots(), 122, 10);
        beat.docs.slice(0, 8).forEach((doc, n) => {
          if (n === beat.pick) text("\u25b6", 113, 10 + n * 16, "red");
          text(fit(doc.title || "Document", 108), 122, 10 + n * 16);
        });
        wrap(beat.note, 96).slice(0, 3).forEach((line, n) => text(line, 6, 106 + n * 16));
      },
      // The sheet rolls out of the fax machine, feeds up from the printer or is slid across the desk.
      feed(beat) { blank(beat.paper, Math.round((1 - Math.min(1, elapsed() / FEED)) * (beat.paper === "fax" ? -H : H))); },
      // What is clipped to a document: one paperclip for each attachment, with its name.
      clips(beat) {
        blank("mailed"); text(fit(beat.head, 210), 12, 5, "red");
        beat.clips.slice(0, 7).forEach((name, n) => {
          const y = 27 + n * 18;
          g.fillStyle = "#788090"; g.fillRect(13, y, 7, 14); g.fillStyle = "#fff8e0"; g.fillRect(14, y + 1, 5, 12);
          g.fillStyle = "#788090"; g.fillRect(15, y + 3, 3, 9); g.fillStyle = "#fff8e0"; g.fillRect(16, y + 3, 1, 8);
          text(fit(name, 204), 26, y - 1);
        });
      },
      // A sheet of thermal paper still hanging from the fax machine.
      fax(beat) {
        blank("fax");
        text("FAX", 28, 13, "blue"); text(fit(beat.head, 120), 52, 13, "faint"); pageMark(beat, 212, 13);
        beat.lines.forEach((line, n) => text(line, 28, 31 + n * 17));
      },
      // Paper from the laboratory's printer.
      printout(beat) {
        blank("printout");
        text(fit(beat.head, 150), 24, 5, "green"); pageMark(beat, 216, 5);
        beat.lines.forEach((line, n) => text(line, 24, 22 + n * 17));
      },
      // A letter, signed off with who sent it.
      mailed(beat) {
        letter(beat);
        if (beat.source) { const from = `From the ${beat.source}`; text(from, 228 - measure(from), 138, "blue"); }
      },
      // The page stays up long enough for the lens to reach its last line.
      scan(beat) {
        const sheet = sheetOf(beat.src), t = elapsed() / 1000;
        g.fillStyle = "#806848"; g.fillRect(0, 0, W, H);
        // The lens reads the page line by line, and the paper slides up under it.
        const tall = sheet.far ? sheet.far.height : 264, row = Math.floor(t / 1.5), down = Math.min(1, row * 0.2 + 0.1);
        const across = Math.min(1, t / 1.5 - row), slide = Math.round(Math.max(0, Math.min(tall - 136, down * tall - 80)));
        g.fillStyle = "#504030"; g.fillRect(20, 20 - slide + 2, 204, tall);
        g.fillStyle = "#fff"; g.fillRect(18, 20 - slide, 204, tall);
        if (sheet.far) g.drawImage(sheet.far, 18, 20 - slide);
        else text("The scan is not in this replay.", 30, 70, "faint");
        g.fillStyle = "#283848"; g.fillRect(0, 0, W, 15); text(fit(beat.head, 190), 6, -1, "light");
        const mark = `${beat.page}/${beat.of}`; text(mark, 234 - measure(mark), -1, "light");
        if (!sheet.far) return;
        const r = 44, cx = Math.round(18 + r * 0.5 + across * (204 - r)), cy = Math.round(20 - slide + down * tall);
        g.fillStyle = "#383840"; g.fillRect(cx + r - 14, cy + r - 14, 30, 8); g.fillRect(cx + r - 6, cy + r - 6, 30, 8); g.fillRect(cx + r + 2, cy + r + 2, 30, 8);
        g.save(); g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.clip();
        g.fillStyle = "#fff"; g.fillRect(cx - r, cy - r, r * 2, r * 2);
        if (sheet.near) {
          const k = sheet.near.width / 204;
          g.drawImage(sheet.near, Math.round((cx - 18) * k - r), Math.round((cy - 20 + slide) * k - r), r * 2, r * 2, cx - r, cy - r, r * 2, r * 2);
        }
        g.restore();
        g.strokeStyle = "#383840"; g.lineWidth = 4; g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.stroke();
        g.strokeStyle = "#c8d0d8"; g.lineWidth = 1; g.beginPath(); g.arc(cx, cy, r - 2, 0, Math.PI * 2); g.stroke();
      },
    },
  });
}
