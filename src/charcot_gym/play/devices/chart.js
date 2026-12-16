// The chart: a shelf of records, browsed like an encyclopedia, where new records are filed.
device({
  name: "chart",
  handles: frame => frame.place === "chart",
  play(run, frame, { args, asked, tool, result }) {
    const brief = v => v && typeof v === "object"
      ? (v.reference || v.display || v.text || v.coding?.[0]?.code || v.value || (Array.isArray(v) ? `${v.length} listed` : "\u2026")) : v;
    const sheetOf = resource => Object.entries(resource)
      .filter(([k]) => !["resourceType", "id", "content"].includes(k)).map(([k, v]) => `${label(k)}: ${brief(v)}`).join("\n");
    const attached = resource => {
      const out = [];
      for (const item of Array.isArray(resource.content) ? resource.content : []) {
        const a = item?.attachment || {};
        if (typeof a.data === "string" && /^text\//.test(a.contentType || ""))
          try { out.push(new TextDecoder().decode(Uint8Array.from(atob(a.data), c => c.charCodeAt(0)))); } catch { /* not text */ }
      }
      return out.join("\n");
    };
    if (frame.verb === "write") {
      const resource = result?.resource || args.resource || {};
      read(run, "entry", "NEW ENTRY", sheetOf(resource), { type: resource.resourceType || "Record", id: resource.id || "", fresh: true });
      say(run, "", `${resource.resourceType || "The record"} was filed in the chart!`);
      return;
    }
    const found = Array.isArray(result?.resources) ? result.resources : result?.resourceType ? [result] : null;
    if (!found) { read(run, "entry", "CHART", tell(result), { type: tool, id: asked }); return; }
    add(run, { kind: "chart", entries: found, pick: -1, asked });
    found.slice(0, 2).forEach((resource, n) => {
      add(run, { kind: "chart", entries: found, pick: n, asked });
      const words = attached(resource), name = resource.description || resource.id || resource.resourceType;
      if (words) read(run, "letter", name, words);
      else read(run, "entry", "CHART ENTRY", sheetOf(resource), { type: resource.resourceType, id: name });
    });
  },
  screens: {
    chart(beat) {
      g.drawImage(IMG.chart_list, 0, 0);
      g.fillStyle = "#000820"; g.fillRect(6, 4, 124, 16); text("CHART", 12, 4, "light");
      g.fillStyle = "#283848"; g.fillRect(64, 24, 64, 110); g.fillRect(134, 14, 104, 146);
      wrap(beat.asked, 58).slice(0, 6).forEach((line, n) => text(line, 67, 28 + n * 16, "light"));
      beat.entries.slice(0, 7).forEach((resource, n) => {
        if (n === beat.pick) text("\u25b6", 126, 20 + n * 16, "light");
        text(fit(resource?.description || resource?.id || resource?.resourceType || "Record", 96), 138, 20 + n * 16, "light");
      });
      text(`${beat.entries.length} found`, 138, 142, "light");
    },
    entry(beat) {
      g.drawImage(IMG.chart_entry, 0, 0);
      text(beat.head, 8, 0, beat.fresh ? "red" : "dark"); pageMark(beat, 232, 0);
      wrap(String(beat.type).replace(/([a-z])([A-Z])/g, "$1 $2"), 64).slice(0, 3).forEach((line, n) => text(line, 20, 30 + n * 16));
      wrap(beat.id, 132).slice(0, 2).forEach((line, n) => text(line, 94, 26 + n * 16));
      beat.lines.forEach((line, n) => text(line, 10, 95 + n * 16));
    },
  },
});
