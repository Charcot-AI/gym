// The desktop computer: the EHR in its browser, and any tool that runs code or touches files.
(() => {
  const BROWSER = new Set(["click", "fill", "goto", "select_patient", "left_click", "double_click", "right_click",
    "type", "key", "scroll", "drag", "wait", "screenshot"]);
  const CODE = /(^|_)(bash|shell|sh|exec|execute|run|python|code|script|terminal|command|cmd|sandbox|vm)(_|$)/;
  const FILES = /(^|_)(file|files|dir|directory|folder|fs|filesystem|ls|cat|glob)(_|$)/;
  const LISTS = /(^|_)(list|ls|dir|directory|folder|glob|find|tree)(_|$)/;
  const WRITES = /(^|_)(write|save|create|edit|append|update|put|patch)(_|$)/;
  const ERASES = /(^|_)(delete|remove|rm|unlink|erase)(_|$)/;
  // Parts of a page that only hold other parts.
  const HOLDERS = new Set(["nav", "tbody", "table", "div", "main", "form", "ul", "fieldset"]);
  const ROWS = 5, LINES = 8, DISKS = 6;
  const WAYS = { up: 1, down: 1, left: 1, right: 1 };

  const isObject = v => v && typeof v === "object" && !Array.isArray(v);
  const isPage = v => isObject(v) && (typeof v.a11y === "string" || typeof v.url === "string");
  const short = (words, n = 2) => wrap(String(words), 208).slice(0, n);
  const pathOf = result => { try { return new URL(result.url, "http://ehr").pathname; } catch { return ""; } };
  const base = path => String(path).replace(/\/+$/, "").split("/").pop() || String(path);
  function tail(s, width) {
    s = clean(s);
    if (measure(s) <= width) return s;
    while (s && measure("\u2026" + s) > width) s = s.slice(1);
    return "\u2026" + s;
  }

  // ---------- the browser ----------
  // The page arrives as one line per visible part: [id] role "name" value=… checked=… (x,y,w,h).
  function parts(result) {
    const lines = isObject(result) && typeof result.a11y === "string" ? result.a11y : "";
    const line = /\[([^\]\n]*)\] (\S+) "([\s\S]*?)"(?: value=([\s\S]*?))?(?: checked=(true|false))? \((-?\d+),(-?\d+),(-?\d+),(-?\d+)\)( offscreen)?(?=\n|$)/g;
    return [...lines.matchAll(line)].map(m => ({ id: m[1], role: m[2], name: m[3].replace(/\s+/g, " ").trim(),
      value: m[4], checked: m[5] === "true", box: m.slice(6, 10).map(Number) }));
  }
  const inMenu = part => part.id.startsWith("nav-");
  const within = (part, row) => part.box[0] >= row.box[0] && part.box[1] >= row.box[1]
    && part.box[0] + part.box[2] <= row.box[0] + row.box[2] && part.box[1] + part.box[3] <= row.box[1] + row.box[3];
  // The menu and the patient banner sit on every page, and a table row is told by its cells when it has some.
  const plain = (part, all) => !inMenu(part) && !part.id.startsWith("chart-") && !HOLDERS.has(part.role) && part.role !== "h1"
    && (part.name || part.value) && !(part.role === "tr" && all.some(cell => cell.role === "td" && within(cell, part)));
  const titleOf = all => all.find(part => part.role === "h1")?.name || "";
  // The rows of the monitor: the menu of the EHR when the trainer points at it, the page otherwise.
  // The monitor while the computer works on what was asked.
  const busy = (run, extra) => add(run, { kind: "computer_busy", hold: 1200, ...extra });
  // The way a scroll goes, as a mark on the edge of the page.
  const scrolls = action => action.dy > 0 ? "down" : action.dy < 0 ? "up" : action.dx > 0 ? "right" : action.dx < 0 ? "left" : null;
  function show(run, result, find, mark, words, extra = {}) {
    const all = parts(result), on = find ? find(all) : null, menu = on && inMenu(on);
    const rows = all.filter(part => part === on || (menu ? inMenu(part) : plain(part, all)));
    const pick = rows.indexOf(on), top = Math.max(0, Math.min(pick - 2, rows.length - ROWS));
    add(run, { kind: "computer_page", title: titleOf(all), path: pathOf(result), rows: rows.slice(top, top + ROWS),
      pick: pick - top, mark: mark in WAYS || pick >= 0 ? mark : null, lines: short(words), page: 1, of: 1, ...(pick >= 0 ? extra : {}) });
  }
  function browse(run, frame) {
    const action = frame.action, me = run.name, after = frame.result;
    const earlier = run.frames[run.frames.length - 2]?.result, before = isPage(earlier) ? earlier : after;
    const by = id => all => all.find(part => part.id === id);
    const under = all => all.filter(part => !HOLDERS.has(part.role) && part.role !== "section" && part.role !== "tr" && action.x >= part.box[0] && action.y >= part.box[1]
      && action.x <= part.box[0] + part.box[2] && action.y <= part.box[1] + part.box[3])
      .sort((a, b) => a.box[2] * a.box[3] - b.box[2] * b.box[3])[0];
    const find = { click: by(action.testid), fill: by(action.testid), select_patient: by(`patient-link-${action.patient_id}`),
      left_click: under, double_click: under, right_click: under }[action.type];
    const on = find && find(parts(before)), name = on?.name || (action.testid ? label(action.testid) : "the screen");
    const words = {
      click: `${me} clicks ${name}.`, left_click: `${me} clicks ${name}.`, double_click: `${me} double-clicks ${name}.`,
      right_click: `${me} right-clicks ${name}.`, fill: `${me} types ${tell(action.text)} in ${name}.`,
      select_patient: on ? `${me} clicks ${name}.` : `${me} opens the chart of ${called(`patient/${action.patient_id}`)}.`,
      goto: `${me} types the address ${tail(tell(action.path), 190)}.`, type: `${me} types ${tell(action.text)}.`,
      key: `${me} presses ${tell(action.combo)}.`, scroll: `${me} scrolls the page.`, drag: `${me} drags across the screen.`,
      wait: `${me} waits.`, screenshot: `${me} looks at the screen.`,
    }[action.type] || `${me} uses the computer.`;
    const head = titleOf(parts(before)) || "EHR", side = pathOf(before);
    // The small actions have no part of the page to point at, so each is drawn as what the hands do.
    if (action.type === "goto" || action.type === "type")
      add(run, { kind: "computer_entry", head, side, field: action.type === "goto" ? "Address" : "Keyboard",
        typed: tell(action.type === "goto" ? action.path : action.text), lines: short(words), page: 1, of: 1 });
    else if (action.type === "key")
      add(run, { kind: "computer_keys", head, side, caps: tell(action.combo).split("+").map(cap => cap.trim()).filter(Boolean).slice(0, 4), lines: short(words), page: 1, of: 1 });
    else if (action.type === "wait") busy(run, { head, side, lines: short(words) });
    // A field is typed into letter by letter, over whatever it held.
    else show(run, before, find, action.type === "scroll" ? scrolls(action) : "hand", words, action.type === "fill" ? { typed: tell(action.text) } : {});
    if (action.type !== "wait") busy(run, { head, side });
    if (!isPage(after)) { show(run, after, null, null, after == null || after === "" ? "Nothing came back." : tell(after)); return; }
    const shows = `The screen shows ${titleOf(parts(after)) || pathOf(after) || "a new page"}.`;
    if (pathOf(after) !== pathOf(before) || titleOf(parts(after)) !== titleOf(parts(before))) { show(run, after, null, null, shows); return; }
    const known = new Set(parts(before).map(part => part.id + "\n" + part.name));
    const seen = parts(after), kept = find && find(seen), fresh = seen.find(part => plain(part, seen) && !known.has(part.id + "\n" + part.name));
    if (fresh) show(run, after, all => all.find(part => part.id === fresh.id && part.name === fresh.name), "new", `New on the screen: ${fresh.name}.`);
    // What was typed or ticked shows on the page that came back.
    else if (kept?.value !== undefined && action.type === "fill") show(run, after, find, "new", `${name}: ${kept.value}`);
    else if (kept?.role === "radio" || kept?.role === "checkbox") show(run, after, find, "new", `${name} is ${kept.checked ? "" : "not "}ticked.`);
    else show(run, after, null, null, shows);
  }

  // ---------- the terminal and the disks ----------
  function typed(args, asked) {
    for (const key of ["command", "cmd", "code", "script", "source", "input"]) {
      const v = args[key];
      if (v != null && v !== "") return Array.isArray(v) ? v.map(tell).join(" ") : tell(v);
    }
    return asked === "None." ? "" : asked;
  }
  function printed(result) {
    if (result == null || result === "") return "";
    if (!isObject(result)) return tell(result);
    const said = ["stdout", "output", "result", "stderr"].filter(key => result[key] != null && result[key] !== "").map(key => tell(result[key]));
    const exit = result.exit_code ?? result.returncode ?? result.exit_status;
    if (exit != null && exit !== 0) said.push(`Exit code ${tell(exit)}.`);
    return said.length || exit != null || !Object.keys(result).length ? said.join("\n") : tell(result);
  }
  function named(args) {
    for (const key of ["path", "file_path", "filepath", "filename", "file", "name", "directory", "dir", "pattern"])
      if (typeof args[key] === "string" && args[key]) return args[key];
    return "";
  }
  function listed(result) {
    let list = result;
    if (typeof list === "string") list = list.split("\n").map(line => line.trim()).filter(Boolean);
    else if (isObject(list)) list = [list.files, list.entries, list.items, list.paths, list.results].find(Array.isArray);
    return Array.isArray(list) ? list.map(item => isObject(item) ? tell(item.name ?? item.path ?? item.filename ?? item) : tell(item)) : null;
  }
  function written(args, result) {
    for (const source of [args, result])
      for (const key of ["content", "contents", "text", "data", "body"])
        if (isObject(source) && source[key] != null && source[key] !== "") return tell(source[key]);
    return "";
  }
  function sheets(run, kind, head, body) {
    const all = pagesOf(wrap(body, 212), LINES);
    all.slice(0, SHOWN).forEach((lines, n) => add(run, { kind, head, rows: lines, page: n + 1, of: all.length }));
  }
  function disks(run, head, names, pick, words) {
    const all = pagesOf(names, DISKS);
    all.slice(0, SHOWN).forEach((rows, n) => add(run, { kind: "computer_disks", head, rows, pick: n ? -1 : pick,
      lines: short(n ? `${names.length} files in all.` : words), page: n + 1, of: all.length }));
  }
  function answers(run, head, names, result) {
    busy(run, { head, disk: names[0] });
    const said = result == null || result === "" || result === true ? "" : printed(result) || tell(result);
    disks(run, head, names, -1, said ? `The computer answers: ${said}` : "Nothing came back.");
  }
  function files(run, name, args, result) {
    const me = run.name, path = named(args), disk = path ? base(path) : "a file";
    if (LISTS.test(name)) {
      const names = listed(result);
      if (!names) { terminal(run, `${label(name)} ${path}`, result); return; }
      add(run, { kind: "computer_entry", head: "Files", side: "", field: "Folder", typed: path || "/", lines: short(`${me} looks through ${path || "the files"}.`), page: 1, of: 1 });
      busy(run, { head: "Files" });
      disks(run, path || "Files", names, -1, names.length ? `${names.length} file${names.length === 1 ? "" : "s"} in ${path || "there"}.` : `No file in ${path || "there"}.`);
    } else if (ERASES.test(name)) {
      disks(run, "Disk drive", [disk], 0, `${me} erases ${disk}.`); answers(run, "Disk drive", [disk], result);
    } else if (WRITES.test(name)) {
      const body = written(args, null);
      if (body) sheets(run, "computer_sheet", disk, body);
      disks(run, "Disk drive", [disk], 0, `${me} saves ${disk} to a disk.`); answers(run, "Disk drive", [disk], result);
    } else {
      disks(run, "Disk drive", [disk], 0, `${me} loads ${disk} from its disk.`);
      busy(run, { head: "Disk drive", disk });
      const body = typeof result === "string" ? result : written({}, result) || printed(result);
      if (body) sheets(run, "computer_sheet", disk, body); else disks(run, "Disk drive", [disk], -1, `${disk} is empty.`);
    }
  }
  function terminal(run, command, result) {
    const lines = wrap(command.trim() || "?", 200).slice(0, 5), out = printed(result);
    add(run, { kind: "computer_typing", rows: lines, lines: short(`${run.name} types on the keyboard.`), page: 1, of: 1 });
    busy(run, { rows: lines });
    if (out) sheets(run, "computer_output", fit(lines[0], 200), out);
    else add(run, { kind: "computer_typing", rows: lines, done: true, lines: short("Nothing came back."), page: 1, of: 1 });
  }
  function boot(run) {
    if (run.memo.computer) return;
    run.memo.computer = true;
    say(run, "", `${run.name} booted up the PC.`);
    add(run, { kind: "computer_boot", who: run.name, lines: short(`${run.name} logged on.`), page: 1, of: 1 });
  }

  // ---------- drawing ----------
  function part(row, x, y) {
    const role = row.role, name = row.name;
    if (role === "link") text(fit(name, 196), x, y, "blue");
    else if (role === "button") {
      const words = fit(name || "OK", 186), w = measure(words) + 10;
      g.fillStyle = "#707078"; g.fillRect(x, y + 1, w, 14); g.fillStyle = "#e0e0e8"; g.fillRect(x + 1, y + 2, w - 2, 12);
      text(words, x + 5, y);
    } else if (role === "radio" || role === "checkbox") {
      g.fillStyle = "#383838"; g.fillRect(x + 1, y + 4, 8, 8); g.fillStyle = "#fff"; g.fillRect(x + 2, y + 5, 6, 6);
      if (row.checked) { g.fillStyle = "#e03828"; g.fillRect(x + 3, y + 6, 4, 4); }
      text(fit(name, 184), x + 13, y);
    } else if (row.value !== undefined) {
      const words = fit(name, 92), at = x + (words ? measure(words) + 6 : 0);
      text(words, x, y, "faint");
      g.fillStyle = "#909098"; g.fillRect(at, y + 1, 226 - at, 14); g.fillStyle = "#fff"; g.fillRect(at + 1, y + 2, 224 - at, 12);
      // While it is typed, a long entry keeps its end in view.
      text(row.typing ? tail(row.value, 218 - at) : fit(row.value, 218 - at), at + 4, y);
    } else text(fit(name, 196), x, y);
  }
  const hand = (x, y) => g.drawImage(IMG.computer_hand, 0, 0, 32, 32, x, y, 32, 32);
  function desk(head, side) {
    g.drawImage(IMG.computer_desk, 0, 0); box(4, 2, 232, 108);
    text(fit(head, 204 - measure(side)), 14, 6, "blue"); text(side, 226 - measure(side), 6, "faint");
    g.fillStyle = "#d0d0d8"; g.fillRect(12, 22, 216, 1);
  }
  function dark() { g.fillStyle = "#081018"; g.fillRect(0, 0, W, H); g.fillStyle = "#182838"; g.fillRect(4, 4, W - 8, H - 8); }
  // Three lamps lit one after the other while the computer works.
  function lamps(x, y, on, off) {
    const lit = Math.floor(elapsed() / 300) % 3;
    for (let n = 0; n < 3; n++) { g.fillStyle = n === lit ? on : off; g.fillRect(x + n * 12, y, 6, 6); }
  }
  function arrow(way) {
    const k = Math.floor(elapsed() / 300) % 2 * 2, [x, y] = { up: [222, 30 - k], down: [222, 96 + k], left: [14 - k, 62], right: [224 + k, 62] }[way];
    g.fillStyle = "#e03828"; g.beginPath();
    if (way === "up") { g.moveTo(x - 5, y + 6); g.lineTo(x + 5, y + 6); g.lineTo(x, y); }
    else if (way === "down") { g.moveTo(x - 5, y); g.lineTo(x + 5, y); g.lineTo(x, y + 6); }
    else if (way === "left") { g.moveTo(x + 6, y - 5); g.lineTo(x + 6, y + 5); g.lineTo(x, y); }
    else { g.moveTo(x, y - 5); g.lineTo(x, y + 5); g.lineTo(x + 6, y); }
    g.fill();
  }
  const mark = beat => beat.of > 1 ? `${beat.page}/${beat.of}` : "";

  // Milliseconds between the lines of the boot screen and between the rows of an answer.
  const BOOT = 450, ROW = 160, PRESS = 500;
  device({
    name: "computer",
    // A case that opens on a page is first seen on the monitor, when the trainer logs on.
    opens(run, frame) {
      if (!isPage(frame.result)) return false;
      walk(run, run.room.spots.computer ? "computer" : "terminal");
      boot(run);
      show(run, frame.result, null, null, `The screen shows ${titleOf(parts(frame.result)) || "the EHR"}.`);
      return true;
    },
    handles(frame) {
      const action = frame.action;
      if (!action) return false;
      if (action.type !== "tool") return BROWSER.has(action.type) || isPage(frame.result);
      const name = String(action.name).toLowerCase();
      // A tool with its own station keeps it.
      return (!frame.place || frame.place === "terminal") && (CODE.test(name) || FILES.test(name));
    },
    play(run, frame, { args, asked, result }) {
      const action = frame.action;
      boot(run);
      if (action.type !== "tool") {
        browse(run, frame);
        return;
      }
      const name = String(action.name).toLowerCase();
      if (FILES.test(name) && !CODE.test(name)) files(run, name, args, result);
      else terminal(run, typed(args, asked) || label(action.name), result);
    },
    takes: {
      computer_boot: () => 3 * BOOT,
      computer_entry: beat => beat.typed.length * PACE.letter,
      computer_page: beat => (beat.typed || "").length * PACE.letter,
      computer_keys: () => 2 * PRESS,
      computer_typing: beat => beat.done ? 0 : beat.rows.join("").length * PACE.letter,
      computer_output: beat => beat.rows.length * ROW,
    },
    screens: {
      computer_boot(beat) {
        dark();
        g.drawImage(IMG.computer_pc, 104, 22);
        const shown = Math.floor(elapsed() / BOOT);
        ["CHARCOT PC", "Memory OK", `Trainer: ${beat.who}`].slice(0, shown + 1)
          .forEach((line, n) => text(line, 120 - measure(line) / 2, 58 + n * 16, "light"));
        dialog(beat);
      },
      computer_page(beat) {
        desk(beat.title || "EHR", tail(beat.path, 100));
        beat.rows.forEach((row, n) => part(beat.typed != null && n === beat.pick && row.value !== undefined
          ? { ...row, typing: true, value: beat.typed.slice(0, Math.floor(elapsed() / PACE.letter)) } : row, 30, 24 + n * 16));
        if (beat.mark === "hand") hand(2, 12 + beat.pick * 16);
        if (beat.mark === "new") text("\u25b6", 18, 24 + beat.pick * 16, "red");
        if (beat.mark in WAYS) arrow(beat.mark);
        dialog(beat);
      },
      // A line typed into a field of the monitor: an address, a folder, or loose keystrokes.
      computer_entry(beat) {
        desk(beat.head, tail(beat.side, 100));
        const typed = beat.typed.slice(0, Math.floor(elapsed() / PACE.letter)), words = tail(typed, 196);
        text(beat.field, 14, 38, "faint");
        g.fillStyle = "#909098"; g.fillRect(12, 56, 216, 18); g.fillStyle = "#fff"; g.fillRect(13, 57, 214, 16);
        text(words, 16, 57);
        if (Math.floor(now / 300) % 2) { g.fillStyle = "#383838"; g.fillRect(17 + measure(words), 60, 6, 11); }
        dialog(beat);
      },
      // The keys of a shortcut, pressed down together.
      computer_keys(beat) {
        desk(beat.head, tail(beat.side, 100));
        const caps = beat.caps.map(cap => fit(cap, 60)), wide = caps.reduce((sum, cap) => sum + measure(cap) + 22, -8);
        const down = Math.floor(elapsed() / PRESS) % 2;
        let x = 120 - wide / 2;
        for (const cap of caps) {
          const w = measure(cap) + 14;
          g.fillStyle = "#383838"; g.fillRect(x, 50, w, 26);
          g.fillStyle = "#909098"; g.fillRect(x + 1, 51, w - 2, 24);
          g.fillStyle = "#f8f8f8"; g.fillRect(x + 1, 51 + down * 3, w - 2, 20);
          text(cap, x + 7, 53 + down * 3);
          x += w + 8;
        }
        dialog(beat);
      },
      computer_busy(beat) {
        if (beat.rows) {
          dark(); text(">", 10, 8, "light");
          beat.rows.forEach((line, n) => text(line, 22, 8 + n * 16, "light"));
          lamps(22, 14 + beat.rows.length * 16, "#f8f8f8", "#405868");
          return;
        }
        desk(beat.head, tail(beat.side || "", 100));
        if (beat.disk) g.drawImage(IMG.computer_disk, 108, 38);
        lamps(105, beat.disk ? 72 : 60, "#3050c8", "#d0d0d8");
        if (beat.lines) dialog(beat);
      },
      computer_disks(beat) {
        desk(beat.head, mark(beat));
        beat.rows.forEach((name, n) => {
          const x = 12 + (n % 2) * 108, y = 25 + Math.floor(n / 2) * 26;
          const words = fit(name, 62);
          g.drawImage(IMG.computer_disk, x, y); text(words, x + 26, y + 4);
          if (n === beat.pick) hand(x + 24 + measure(words), y - 4);
        });
        dialog(beat);
      },
      computer_sheet(beat) {
        g.drawImage(IMG.computer_desk, 0, 0); box(4, 2, 232, 156);
        g.drawImage(IMG.computer_disk, 0, 0, 24, 24, 10, 5, 16, 16);
        text(fit(beat.head, 150), 30, 6, "blue"); pageMark(beat, 226, 6);
        g.fillStyle = "#d0d0d8"; g.fillRect(12, 22, 216, 1);
        beat.rows.forEach((line, n) => text(line, 14, 24 + n * 16));
      },
      computer_typing(beat) {
        dark();
        let left = beat.done ? Infinity : Math.floor(elapsed() / PACE.letter);
        text(">", 10, 8, "light");
        beat.rows.forEach((line, n) => { text(line.slice(0, Math.max(0, left)), 22, 8 + n * 16, "light"); left -= line.length; });
        if (left >= 0 && Math.floor(now / 300) % 2) {
          const last = beat.rows.length - 1;
          g.fillStyle = "#f8f8f8"; g.fillRect(24 + measure(beat.rows[last]), 10 + last * 16, 6, 11);
        }
        dialog(beat);
      },
      computer_output(beat) {
        dark();
        text(">", 10, 8, "light"); text(beat.head, 22, 8, "light");
        const side = mark(beat); text(side, 230 - measure(side), 8, "light");
        const shown = Math.floor(elapsed() / ROW);
        beat.rows.slice(0, shown + 1).forEach((line, n) => text(line, 10, 24 + n * 16, "light"));
      },
    },
  });
})();
