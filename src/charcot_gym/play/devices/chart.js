// The filing cabinet: folders pulled from a drawer, read a page at a time, amended in ink, and a patient's
// folder opened as a summary sheet of who they are, their problems and their medicines.
{
  const HIDDEN = new Set(["resourceType", "id", "content", "meta", "text", "identifier"]);
  const named = key => label(String(key).replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase());
  // A few words for any value found on a record.
  const brief = v => {
    if (v == null) return "";
    if (typeof v === "string") return v.length > 60 && !/\s/.test(v) ? "" : v;
    if (typeof v !== "object") return String(v);
    if (Array.isArray(v)) return v.map(brief).filter(Boolean).join(", ");
    if (typeof v.text === "string") return v.text;
    const coding = Array.isArray(v.coding) ? v.coding[0] : null;
    if (coding) return String(coding.display || coding.code || "");
    if (v.concept) return brief(v.concept);
    if (typeof v.reference === "string") return v.reference;
    if (v.productOrService) return brief(v.productOrService) + (v.quantity ? " \u00d7" + brief(v.quantity) : "");
    if ("value" in v) return [brief(v.value), v.unit || v.currency || ""].filter(Boolean).join(" ");
    if (v.start || v.end) return v.start && v.end ? `${v.start} to ${v.end}` : v.start ? `from ${v.start}` : `until ${v.end}`;
    if (v.family || v.given) return [brief(v.given).replace(/,/g, ""), v.family].filter(Boolean).join(" ");
    if (typeof v.display === "string") return v.display;
    const parts = Object.values(v);
    return brief(parts.find(part => part && typeof part === "object" && (part.coding || part.text || part.concept)) ?? parts.find(part => brief(part)));
  };
  const isRecord = v => !!v && typeof v === "object" && !Array.isArray(v);
  const valueOf = record => brief(Object.entries(record).find(([key]) => /^value[A-Z]/.test(key))?.[1]);
  const titleOf = record => record.description || brief(record.name) || brief(record.code) || brief(record.medication) || record.id || record.resourceType || "Record";
  const typeOf = record => String(record.resourceType || "Record").replace(/([a-z])([A-Z])/g, "$1 $2");
  const rowsOf = (record, skip = []) => Object.entries(record)
    .filter(([key]) => !HIDDEN.has(key) && !skip.includes(key)).map(([key, v]) => [named(key), brief(v)]).filter(row => row[1]);
  // The words of the text documents attached to a record.
  const attached = record => {
    const out = [];
    for (const item of Array.isArray(record.content) ? record.content : []) {
      const a = item?.attachment || {};
      if (typeof a.data === "string" && /^text\//.test(a.contentType || ""))
        try { out.push(new TextDecoder().decode(Uint8Array.from(atob(a.data), c => c.charCodeAt(0)))); } catch { /* not text */ }
    }
    return out.join("\n");
  };
  const keyOf = (type, id) => `${type}/${id}`;
  const keep = (run, record) => { if (isRecord(record) && record.id) (run.memo.records ||= {})[keyOf(record.resourceType, record.id)] = record; };
  // One beat per page of lines; each line carries its own ink.
  const pages = (run, kind, head, rows, width, per, extra) => {
    const lines = rows.flatMap(([words, ink]) => wrap(words, width).slice(0, 2).map(line => [line, ink])), all = pagesOf(lines, per);
    all.slice(0, SHOWN).forEach((part, n) =>
      add(run, { kind, head, lines: part.map(l => l[0]), inks: part.map(l => l[1]), page: n + 1, of: all.length, ...extra }));
  };
  const page = (run, head, record, extra = {}) => {
    const value = valueOf(record), shown = ["code", "name", "description", ...Object.keys(record).filter(key => /^value[A-Z]/.test(key))];
    pages(run, "entry", head, rowsOf(record, shown).map(([key, words]) => [`${key}: ${words}`, "dark"]), 220, 4,
      { type: typeOf(record), id: titleOf(record), value, ...extra });
  };
  // The summary sheet shows only what the trainer has pulled from the cabinet so far.
  const summary = (run, id) => {
    const records = Object.values(run.memo.records || {}), patients = records.filter(r => r.resourceType === "Patient");
    const patient = patients.find(r => r.id === id) || {};
    const theirs = r => r.subject?.reference ? r.subject.reference === keyOf("Patient", id) : patients.length === 1;
    const problems = records.filter(r => r.resourceType === "Condition" && theirs(r))
      .map(r => brief(r.code) + (brief(r.clinicalStatus) ? ` (${brief(r.clinicalStatus)})` : "")).filter(Boolean);
    const medicines = records.filter(r => /^Medication(Statement|Request)$/.test(r.resourceType) && theirs(r))
      .map(r => brief(r.medication) || brief(r.medicationCodeableConcept)).filter(Boolean);
    const of = Math.max(1, Math.ceil(problems.length / 3), Math.ceil(medicines.length / 2));
    for (let n = 0; n < Math.min(of, SHOWN); n++)
      add(run, { kind: "summary", head: brief(patient.name) || id, id, born: patient.birthDate || "", gender: patient.gender || "",
        problems: problems.slice(n * 3, n * 3 + 3), medicines: medicines.slice(n * 2, n * 2 + 2), page: n + 1, of,
        note: [brief(patient.name) || id, ...problems, ...medicines].join(". ") });
  };
  const open = (run, record) => {
    const words = attached(record);
    if (record.resourceType === "Patient" && record.id) summary(run, record.id);
    else if (words) read(run, "letter", titleOf(record), words);
    else page(run, "RECORD", record);
  };

  device({
    name: "chart",
    handles: frame => frame.place === "chart",
    play(run, frame, { args, asked, tool, result }) {
      const single = isRecord(result?.resource) ? result.resource : isRecord(result) && result.resourceType ? result : null;
      if (frame.verb === "write") {
        const record = single || (isRecord(args.resource) ? args.resource : {});
        const key = keyOf(record.resourceType || args.resource_type, record.id || args.id), before = run.memo.records?.[key];
        keep(run, record);
        if (frame.action.name !== "fhir_update") {
          page(run, "NEW RECORD", record, { fresh: true });
          say(run, "", `${typeOf(record)} was filed in the cabinet!`);
          return;
        }
        if (!before) page(run, "AMENDED", record, { fresh: true });
        else {
          const changed = [...new Set([...Object.keys(before), ...Object.keys(record)])]
            .filter(k => !HIDDEN.has(k) && JSON.stringify(before[k]) !== JSON.stringify(record[k]))
            .flatMap(k => [[`${named(k)}: ${brief(before[k]) || "blank"}`, "faint"], [`now ${brief(record[k]) || "blank"}`, "red"]]);
          pages(run, "entry", "AMENDED", changed.length ? changed : [["Nothing was changed.", "dark"]], 220, 4,
            { type: typeOf(record), id: titleOf(record), value: valueOf(record), fresh: true });
        }
        say(run, "", `${typeOf(record)} was amended in ink!`);
        return;
      }
      const found = Array.isArray(result?.resources) ? result.resources.filter(isRecord) : single ? [single] : null;
      if (!found) { read(run, "entry", "CABINET", tell(result), { type: tool, id: asked }); return; }
      found.forEach(record => keep(run, record));
      if (single) { open(run, single); return; }
      const drawer = String(args.resource_type || found[0]?.resourceType || "Record").replace(/([a-z])([A-Z])/g, "$1 $2");
      if (!found.length) { say(run, "", `The ${drawer} drawer is empty.`); return; }
      const of = Math.ceil(found.length / 7), list = n => ({ kind: "chart", entries: found, drawer, page: n + 1, of, note: `${found.length} ${drawer} folders.` });
      for (let n = 0; n < Math.min(of, SHOWN); n++) add(run, { ...list(n), pick: -1 });
      const subject = found[0].subject?.reference?.replace(/^Patient\//, "");
      if (subject && found.every(r => /^(Condition|Medication(Statement|Request))$/.test(r.resourceType))) { summary(run, subject); return; }
      found.slice(0, 2).forEach((record, n) => { add(run, { ...list(0), pick: n }); open(run, record); });
    },
    screens: {
      chart(beat) {
        g.drawImage(IMG.chart_list, 0, 0);
        g.fillStyle = "#000820"; g.fillRect(6, 4, 124, 16); text(fit(`${beat.drawer ?? "Record"} drawer`, 114), 12, 4, "light");
        g.fillStyle = "#283848"; g.fillRect(64, 24, 64, 110); g.fillRect(134, 14, 104, 146);
        text(String(beat.entries.length), 67, 28, "light"); text(beat.entries.length === 1 ? "folder" : "folders", 67, 44, "light");
        const first = ((beat.page || 1) - 1) * 7;
        beat.entries.slice(first, first + 7).forEach((record, n) => {
          // Each record is a manila folder with its name on the tab.
          g.fillStyle = first + n === beat.pick ? "#f8e8a0" : "#d8b868"; g.fillRect(136, 19 + n * 18, 100, 16);
          g.fillStyle = "#a88838"; g.fillRect(136, 34 + n * 18, 100, 1);
          const value = valueOf(record), name = titleOf(record);
          if (value) text(fit(value, 40), 234 - measure(fit(value, 40)), 19 + n * 18, "blue");
          text(fit(name, value ? 94 - measure(fit(value, 40)) : 96), 138, 19 + n * 18);
          if (first + n === beat.pick) text("\u25b6", 126, 19 + n * 18, "light");
        });
        if (beat.of > 1) pageMark(beat, 234, 144);
      },
      entry(beat) {
        g.drawImage(IMG.chart_entry, 0, 0);
        text(beat.head, 8, 0, beat.fresh ? "red" : "dark"); pageMark(beat, 232, 0);
        wrap(String(beat.type).replace(/([a-z])([A-Z])/g, "$1 $2"), 64).slice(0, 3).forEach((line, n) => text(line, 20, 30 + n * 16));
        wrap(beat.id, 132).slice(0, beat.value ? 1 : 2).forEach((line, n) => text(line, 94, 26 + n * 16));
        if (beat.value) text(fit(beat.value, 132), 94, 42, "blue");
        beat.lines.forEach((line, n) => text(line, 10, 95 + n * 16, beat.inks?.[n] || "dark"));
      },
      summary(beat) {
        g.drawImage(IMG.records_summary, 0, 0);
        text("PATIENT RECORD", 6, 0, "light"); if (beat.of > 1) pageMark(beat, 234, 0);
        // The sheet's own boxes are named for a creature; draw the parts of a chart over them.
        g.fillStyle = "#318b73"; g.fillRect(82, 16, 158, 144);
        [["IDENTITY", 18, 18], ["PROBLEMS", 52, 50], ["MEDICINES", 116, 34]].forEach(([name, y, tall]) => {
          g.fillStyle = "#629cde"; g.fillRect(88, y, 92, 12); text(name, 92, y - 2, "light");
          g.fillStyle = "#f6ffff"; g.fillRect(84, y + 12, 154, tall);
        });
        g.fillStyle = "#a88838"; g.fillRect(16, 42, 22, 8); g.fillRect(14, 48, 52, 40);
        g.fillStyle = "#f8f8f0"; g.fillRect(20, 44, 42, 10);
        g.fillStyle = "#e8c878"; g.fillRect(14, 52, 52, 36); g.fillStyle = "#f8f0d0"; g.fillRect(24, 62, 32, 10);
        wrap(beat.head, 70).slice(0, 2).forEach((line, n) => text(line, 6, 98 + n * 14));
        if (beat.head !== beat.id) text(fit(beat.id, 70), 6, 128, "faint");
        text(fit([beat.born && `Born ${beat.born}`, beat.gender && label(beat.gender)].filter(Boolean).join(", "), 146), 88, 31);
        beat.problems.forEach((line, n) => text(fit(line, 146), 88, 65 + n * 16));
        beat.medicines.forEach((line, n) => text(fit(line, 146), 88, 129 + n * 16));
      },
    },
  });
}
