(function () {
  "use strict";

  const FORBIDDEN_KEYS = new Set([
    "runs",
    "mapping",
    "run_id",
    "answer_key",
    "engine",
    "model_id",
    "source_run",
    "key_sha256"
  ]);
  const DEFAULT_AXES = [
    ["intelligibility", "Intelligibility (1–5)"],
    ["breathing_emotion", "Breathing & Emotion (1–5)"],
    ["timing_phrasing", "Timing & Phrasing (1–5)"],
    ["voice_match", "Voice Match (1–5)"],
    ["artifacts", "Cleanliness / No Artifacts (1–5)"]
  ];
  const DEFAULT_DEFECTS = [
    "dropped_word",
    "repeated_word",
    "tag_read_aloud",
    "voice_drift",
    "clipped_breath",
    "robotic"
  ];

  const app = document.getElementById("app");
  const statusNotice = document.getElementById("statusNotice");
  const deckTitleEl = document.getElementById("deckTitle");
  const progBar = document.getElementById("progBar");
  const progText = document.getElementById("progText");
  const cardCounter = document.getElementById("cardCounter");
  const raterInput = document.getElementById("raterInput");
  const copyBtn = document.getElementById("copyBtn");
  const exportBtn = document.getElementById("exportBtn");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");
  const jumpBtn = document.getElementById("jumpBtn");
  const resetBtn = document.getElementById("resetBtn");
  const deckFileInput = document.getElementById("deckFileInput");

  let deck = null;
  let state = null;
  let storeKey = "";
  let idx = 0;
  let activeAudios = [];
  let lastAudio = null;
  let autoAdvance = false;
  let advanceTimer = null;
  let resetArmed = false;
  let resetTimer = null;

  const ord = (n) => (n === 1 ? "1st" : n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`);

  const showNotice = (msg, isError) => {
    if (!msg) {
      statusNotice.textContent = "";
      statusNotice.classList.add("hidden");
      statusNotice.classList.remove("error");
      return;
    }
    statusNotice.textContent = msg;
    statusNotice.classList.remove("hidden");
    statusNotice.classList.toggle("error", Boolean(isError));
  };

  const scanForbiddenKeys = (obj, path) => {
    if (!obj || typeof obj !== "object") return null;
    if (Array.isArray(obj)) {
      for (let i = 0; i < obj.length; i++) {
        const hit = scanForbiddenKeys(obj[i], `${path}[${i}]`);
        if (hit) return hit;
      }
      return null;
    }
    for (const k of Object.keys(obj)) {
      if (FORBIDDEN_KEYS.has(k)) return `${path}.${k}`;
      const hit = scanForbiddenKeys(obj[k], `${path}.${k}`);
      if (hit) return hit;
    }
    return null;
  };

  const isSafeAudioSrc = (src) => {
    if (typeof src !== "string" || !src) return false;
    if (src.startsWith("data:audio/wav;base64,")) return true;
    if (src.startsWith("audio/") && !src.includes("..") && !src.includes("\\")) return true;
    if (src.startsWith("./audio/") && !src.includes("..") && !src.includes("\\")) return true;
    return false;
  };

  const validateDeck = (raw) => {
    if (!raw || typeof raw !== "object") throw new Error("Deck must be a JSON object.");
    const leak = scanForbiddenKeys(raw, "deck");
    if (leak) throw new Error(`Refusing deck with potential answer-key field: ${leak}`);
    if (!Array.isArray(raw.groups) || raw.groups.length === 0) {
      throw new Error("Deck must contain a non-empty 'groups' array.");
    }
    if (typeof raw.version !== "string" || raw.version.length < 8) {
      throw new Error("Deck must include a valid string 'version' hash.");
    }
    for (const grp of raw.groups) {
      if (!grp || typeof grp.id !== "string" || typeof grp.text !== "string" || !Array.isArray(grp.clips) || grp.clips.length < 2) {
        throw new Error("Each deck group must have string id, text, and at least 2 clips.");
      }
      for (const clip of grp.clips) {
        if (!clip || typeof clip.id !== "string" || typeof clip.label !== "string") {
          throw new Error(`Invalid clip entry in group ${grp.id}.`);
        }
        const src = clip.audio_url || clip.wav || null;
        if (src !== null && !isSafeAudioSrc(src)) {
          throw new Error(`Unsafe or unsupported audio source in clip ${clip.id}.`);
        }
      }
    }
    return raw;
  };

  const initState = (loadedDeck) => {
    deck = loadedDeck;
    storeKey = "voiceai_podium_space_" + String(deck.version).slice(0, 16);
    idx = 0;
    state = {
      schema: "voiceai.blind_podium_answers/1",
      version: deck.version,
      seed: deck.seed ?? null,
      rater_alias: null,
      source: "hf_space_podium_static",
      answers: {}
    };
    try {
      const saved = localStorage.getItem(storeKey);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && parsed.version === deck.version && parsed.answers && typeof parsed.answers === "object") {
          state = parsed;
        }
      }
    } catch (_err) {
      // Ignore storage access errors in strict privacy modes.
    }
    if (!state.answers || typeof state.answers !== "object") state.answers = {};
    for (const grp of deck.groups) {
      if (!state.answers[grp.id] || typeof state.answers[grp.id] !== "object") {
        state.answers[grp.id] = { best: "", best_multi: [], ranks: {}, cue_hit: null, clips: {} };
      }
      const ans = state.answers[grp.id];
      if (!ans.ranks || typeof ans.ranks !== "object") ans.ranks = {};
      if (!ans.clips || typeof ans.clips !== "object") ans.clips = {};
      for (const c of grp.clips) {
        if (!ans.clips[c.label] || typeof ans.clips[c.label] !== "object") {
          ans.clips[c.label] = { ratings: {}, defects: [] };
        }
        if (!ans.clips[c.label].ratings) ans.clips[c.label].ratings = {};
        if (!Array.isArray(ans.clips[c.label].defects)) ans.clips[c.label].defects = [];
      }
    }
    raterInput.value = typeof state.rater_alias === "string" ? state.rater_alias : "";
    deckTitleEl.textContent = deck.title || "ZONOS3-Mini V1.5 — Blind Podium Listening Room";
    if (deck.staging_required) {
      showNotice(
        "Sample metadata deck loaded (no audio staged in git). Run build_space_deck.py to stage approved clips into deck.json + audio/, or click 'Load local deck.json'.",
        false
      );
    } else {
      showNotice("", false);
    }
    render();
  };

  const save = () => {
    try {
      localStorage.setItem(storeKey, JSON.stringify(state));
    } catch (_err) {
      // Ignore storage quota / privacy errors.
    }
  };

  const cancelAdvance = () => {
    if (advanceTimer !== null) {
      clearTimeout(advanceTimer);
      advanceTimer = null;
    }
  };

  const stopAll = (except) => {
    for (const a of activeAudios) {
      if (a !== except) {
        a.pause();
        if (a.parentElement) a.parentElement.classList.remove("playing");
      }
    }
  };

  const appendHighlightedPrompt = (parent, text) => {
    const tagRe = /\[[^\]]+\]/g;
    let last = 0;
    let m = tagRe.exec(text);
    while (m !== null) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const span = document.createElement("span");
      span.className = "cue";
      span.textContent = m[0];
      parent.appendChild(span);
      last = tagRe.lastIndex;
      m = tagRe.exec(text);
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  };

  const isCardDone = (grp) => {
    const a = state.answers[grp.id];
    if (!a || !a.ranks) return false;
    return grp.clips.every((c) => typeof a.ranks[c.label] === "number" && Number.isFinite(a.ranks[c.label]));
  };

  const updateProgress = () => {
    if (!deck) return;
    const total = deck.groups.length;
    const voted = deck.groups.filter(isCardDone).length;
    const expGroups = deck.groups.filter((g) => g.bucket === "expressive");
    const cueRated = expGroups.filter((g) => {
      const ch = state.answers[g.id] && state.answers[g.id].cue_hit;
      return ch === "yes" || ch === "partial" || ch === "no";
    }).length;
    progBar.value = total > 0 ? Math.round((voted / total) * 100) : 0;
    progText.textContent = `${voted} / ${total} voted · Cue Hit ${cueRated} / ${expGroups.length}`;
    cardCounter.textContent = `Card ${idx + 1} of ${total}`;
  };

  const syncBestFromRanks = (grp, ans) => {
    const valid = grp.clips.map((c) => c.label);
    const ranks = ans.ranks || {};
    const ranked = valid.filter((l) => typeof ranks[l] === "number" && Number.isFinite(ranks[l]));
    if (ranked.length === 0) {
      ans.best = "";
      ans.best_multi = [];
      return;
    }
    const minRank = Math.min(...ranked.map((l) => ranks[l]));
    const top = valid.filter((l) => ranks[l] === minRank);
    if (top.length === valid.length) {
      ans.best = "Tie";
      ans.best_multi = [];
    } else {
      ans.best = top.join("+");
      ans.best_multi = top;
    }
  };

  const maybeAutoAdvance = (grp, ans) => {
    const allRanked = grp.clips.every((c) => typeof ans.ranks[c.label] === "number");
    const cueDone = grp.bucket !== "expressive" || ans.cue_hit !== null;
    if (autoAdvance && allRanked && cueDone && idx < deck.groups.length - 1) {
      advanceTimer = setTimeout(() => {
        advanceTimer = null;
        if (idx < deck.groups.length - 1) {
          idx++;
          render();
        }
      }, 220);
    }
  };

  const setRank = (label, rankNum) => {
    cancelAdvance();
    const grp = deck.groups[idx];
    const ans = state.answers[grp.id];
    if (ans.ranks[label] === rankNum) delete ans.ranks[label];
    else ans.ranks[label] = rankNum;
    syncBestFromRanks(grp, ans);
    save();
    render();
    maybeAutoAdvance(grp, ans);
  };

  const setAllTied = () => {
    cancelAdvance();
    const grp = deck.groups[idx];
    const ans = state.answers[grp.id];
    ans.ranks = {};
    for (const c of grp.clips) ans.ranks[c.label] = 1;
    syncBestFromRanks(grp, ans);
    save();
    render();
    maybeAutoAdvance(grp, ans);
  };

  const clearRanks = () => {
    cancelAdvance();
    const grp = deck.groups[idx];
    const ans = state.answers[grp.id];
    ans.ranks = {};
    syncBestFromRanks(grp, ans);
    save();
    render();
  };

  const setCueHit = (val) => {
    cancelAdvance();
    const grp = deck.groups[idx];
    const ans = state.answers[grp.id];
    ans.cue_hit = ans.cue_hit === val ? null : val;
    save();
    render();
    maybeAutoAdvance(grp, ans);
  };

  const buildExportPayload = () => {
    const alias = raterInput.value.trim();
    return {
      schema: "voiceai.blind_podium_answers/1",
      version: deck.version,
      seed: deck.seed ?? null,
      rater_alias: alias || null,
      exported_at_utc: new Date().toISOString(),
      source: "hf_space_podium_static",
      answers: state.answers
    };
  };

  const render = () => {
    stopAll(null);
    activeAudios = [];
    lastAudio = null;
    while (app.firstChild) app.removeChild(app.firstChild);
    if (!deck) return;

    const grp = deck.groups[idx];
    const ans = state.answers[grp.id];
    const ranks = ans.ranks || {};
    const rankedVals = grp.clips.map((c) => ranks[c.label]).filter((v) => typeof v === "number");
    const minRank = rankedVals.length ? Math.min(...rankedVals) : null;
    const axes = Array.isArray(deck.axes) && deck.axes.length ? deck.axes : DEFAULT_AXES;
    const defects = Array.isArray(deck.defects) && deck.defects.length ? deck.defects : DEFAULT_DEFECTS;

    const card = document.createElement("section");
    card.className = "card";

    const meta = document.createElement("div");
    meta.className = "meta";
    const badges = [
      `#${grp.number || idx + 1}`,
      String(grp.voice || "voice"),
      String(grp.bucket || "neutral") + (grp.custom ? " · custom" : "")
    ];
    for (const text of badges) {
      const sp = document.createElement("span");
      sp.className = "badge";
      sp.textContent = text;
      meta.appendChild(sp);
    }
    if (deck.staging_required) {
      const sp = document.createElement("span");
      sp.className = "badge sample";
      sp.textContent = "Sample metadata only";
      meta.appendChild(sp);
    }
    card.appendChild(meta);

    const prompt = document.createElement("p");
    prompt.className = "prompt";
    appendHighlightedPrompt(prompt, grp.text);
    card.appendChild(prompt);

    const grid = document.createElement("div");
    grid.className = "clips";
    grp.clips.forEach((clip, ci) => {
      const box = document.createElement("div");
      const isPicked = minRank !== null && ranks[clip.label] === minRank;
      box.className = "clip" + (isPicked ? " picked" : "");

      const hdr = document.createElement("div");
      hdr.className = "clip-hdr";
      const h = document.createElement("h3");
      h.textContent = `Clip ${clip.label}`;
      hdr.appendChild(h);

      const pbtn = document.createElement("button");
      pbtn.type = "button";
      pbtn.className = "play-btn";
      pbtn.textContent = `Play [${ci + 1}]`;
      hdr.appendChild(pbtn);
      box.appendChild(hdr);

      const src = clip.audio_url || clip.wav || null;
      if (src) {
        const audio = document.createElement("audio");
        audio.controls = true;
        audio.preload = "metadata";
        audio.src = src;
        audio.addEventListener("play", () => {
          stopAll(audio);
          lastAudio = audio;
          box.classList.add("playing");
        });
        audio.addEventListener("pause", () => box.classList.remove("playing"));
        audio.addEventListener("ended", () => box.classList.remove("playing"));
        pbtn.addEventListener("click", () => {
          stopAll(audio);
          audio.currentTime = 0;
          const pr = audio.play();
          if (pr && typeof pr.catch === "function") pr.catch(() => {});
        });
        box.appendChild(audio);
        activeAudios.push(audio);
      } else {
        pbtn.disabled = true;
        const placeholder = document.createElement("div");
        placeholder.className = "audio-missing";
        placeholder.textContent = "Audio not staged yet. Run build_space_deck.py or load a local deck.json.";
        box.appendChild(placeholder);
      }

      const rrow = document.createElement("div");
      rrow.className = "rank-row";
      for (let r = 1; r <= grp.clips.length; r++) {
        const rb = document.createElement("button");
        rb.type = "button";
        rb.className = `rank-btn rank-${r}` + (ranks[clip.label] === r ? " selected" : "");
        rb.textContent = ord(r);
        rb.addEventListener("click", () => setRank(clip.label, r));
        rrow.appendChild(rb);
      }
      box.appendChild(rrow);

      const pills = document.createElement("div");
      pills.className = "pills";
      const darr = ans.clips[clip.label].defects;
      for (const d of defects) {
        const pillBtn = document.createElement("button");
        pillBtn.type = "button";
        pillBtn.className = "pill" + (darr.includes(d) ? " on" : "");
        pillBtn.textContent = String(d).replaceAll("_", " ");
        pillBtn.addEventListener("click", () => {
          const pos = darr.indexOf(d);
          if (pos >= 0) darr.splice(pos, 1);
          else darr.push(d);
          pillBtn.classList.toggle("on");
          save();
        });
        pills.appendChild(pillBtn);
      }
      box.appendChild(pills);

      const det = document.createElement("details");
      det.className = "details-toggle";
      const sum = document.createElement("summary");
      sum.textContent = "Detailed 5-axis (optional)";
      det.appendChild(sum);
      for (const [k, lbl] of axes) {
        const row = document.createElement("label");
        row.className = "axis";
        const span = document.createElement("span");
        span.textContent = lbl;
        row.appendChild(span);
        const sel = document.createElement("select");
        for (const optVal of ["", "1", "2", "3", "4", "5"]) {
          const opt = document.createElement("option");
          opt.value = optVal;
          opt.textContent = optVal || "-";
          sel.appendChild(opt);
        }
        if (ans.clips[clip.label].ratings[k]) {
          sel.value = String(ans.clips[clip.label].ratings[k]);
        }
        sel.addEventListener("change", () => {
          ans.clips[clip.label].ratings[k] = sel.value ? Number(sel.value) : null;
          save();
        });
        row.appendChild(sel);
        det.appendChild(row);
      }
      box.appendChild(det);
      grid.appendChild(box);
    });
    card.appendChild(grid);

    const vr = document.createElement("div");
    vr.className = "vote-row";
    const vl = document.createElement("span");
    vl.className = "vote-label";
    vl.textContent = "Podium:";
    vr.appendChild(vl);

    const allTiedNow = grp.clips.every((c) => ranks[c.label] === 1);
    const tieBtn = document.createElement("button");
    tieBtn.type = "button";
    tieBtn.className = "vote-btn" + (allTiedNow ? " selected" : "");
    tieBtn.textContent = "All Tied [T]";
    tieBtn.addEventListener("click", setAllTied);
    vr.appendChild(tieBtn);

    const clrBtn = document.createElement("button");
    clrBtn.type = "button";
    clrBtn.className = "ghost";
    clrBtn.textContent = "Clear";
    clrBtn.addEventListener("click", clearRanks);
    vr.appendChild(clrBtn);

    const st = document.createElement("span");
    st.className = "podium-status";
    const parts = grp.clips.filter((c) => typeof ranks[c.label] === "number").map((c) => `${c.label}=${ranks[c.label]}`);
    st.textContent = parts.length ? parts.join(", ") : "Select 1st / 2nd / 3rd (ties allowed)";
    vr.appendChild(st);

    const aaLbl = document.createElement("label");
    aaLbl.className = "auto-adv";
    const aaChk = document.createElement("input");
    aaChk.type = "checkbox";
    aaChk.checked = autoAdvance;
    aaChk.addEventListener("change", () => {
      autoAdvance = aaChk.checked;
      if (!autoAdvance) cancelAdvance();
    });
    aaLbl.appendChild(aaChk);
    aaLbl.appendChild(document.createTextNode(" Auto-advance"));
    vr.appendChild(aaLbl);
    card.appendChild(vr);

    if (grp.bucket === "expressive") {
      const cr = document.createElement("div");
      cr.className = "cue-row";
      const cl = document.createElement("span");
      cl.className = "vote-label";
      cl.textContent = "Cue Hit?:";
      cr.appendChild(cl);
      for (const [val, lbl] of [["yes", "Yes [Y]"], ["partial", "Partial [P]"], ["no", "No [N]"]]) {
        const cb = document.createElement("button");
        cb.type = "button";
        cb.className = "cue-btn" + (ans.cue_hit === val ? " selected" : "");
        cb.textContent = lbl;
        cb.addEventListener("click", () => setCueHit(val));
        cr.appendChild(cb);
      }
      card.appendChild(cr);
    }

    app.appendChild(card);
    updateProgress();
  };

  raterInput.addEventListener("input", () => {
    if (!state) return;
    state.rater_alias = raterInput.value.trim() || null;
    save();
  });

  prevBtn.addEventListener("click", () => {
    cancelAdvance();
    if (deck && idx > 0) {
      idx--;
      render();
    }
  });

  nextBtn.addEventListener("click", () => {
    cancelAdvance();
    if (deck && idx < deck.groups.length - 1) {
      idx++;
      render();
    }
  });

  jumpBtn.addEventListener("click", () => {
    cancelAdvance();
    if (!deck) return;
    const u = deck.groups.findIndex((g) => !isCardDone(g));
    if (u >= 0) {
      idx = u;
      render();
    }
  });

  exportBtn.addEventListener("click", () => {
    if (!deck || !state) return;
    const payload = buildExportPayload();
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `podium_answers_${deck.seed ?? "community"}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  copyBtn.addEventListener("click", async () => {
    if (!deck || !state) return;
    const txt = JSON.stringify(buildExportPayload(), null, 2);
    try {
      await navigator.clipboard.writeText(txt);
      copyBtn.textContent = "Copied!";
      setTimeout(() => {
        copyBtn.textContent = "Copy JSON";
      }, 1400);
    } catch (_err) {
      showNotice("Clipboard copy blocked by browser — use Download JSON instead.", true);
    }
  });

  resetBtn.addEventListener("click", () => {
    if (!deck) return;
    if (!resetArmed) {
      resetArmed = true;
      resetBtn.textContent = "Confirm reset?";
      resetBtn.classList.add("danger-confirm");
      resetTimer = setTimeout(() => {
        resetArmed = false;
        resetBtn.textContent = "Reset ratings";
        resetBtn.classList.remove("danger-confirm");
      }, 3500);
      return;
    }
    if (resetTimer !== null) clearTimeout(resetTimer);
    resetArmed = false;
    resetBtn.textContent = "Reset ratings";
    resetBtn.classList.remove("danger-confirm");
    try {
      localStorage.removeItem(storeKey);
    } catch (_err) {
      // Ignore storage errors.
    }
    initState(deck);
    showNotice("Local ratings cleared for this deck.", false);
  });

  deckFileInput.addEventListener("change", async () => {
    const file = deckFileInput.files && deckFileInput.files[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = validateDeck(JSON.parse(text));
      initState(parsed);
      showNotice(`Loaded local deck '${file.name}' (${parsed.groups.length} cards).`, false);
    } catch (err) {
      showNotice(`Could not load deck: ${err && err.message ? err.message : String(err)}`, true);
    } finally {
      deckFileInput.value = "";
    }
  });

  document.addEventListener("keydown", (e) => {
    if (!deck || !state) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = e.target && e.target.tagName;
    if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA") return;
    const k = e.key.toLowerCase();
    const grp = deck.groups[idx];
    if (k >= "1" && k <= "9") {
      const ci = Number(k) - 1;
      if (activeAudios[ci]) {
        stopAll(activeAudios[ci]);
        activeAudios[ci].currentTime = 0;
        const pr = activeAudios[ci].play();
        if (pr && typeof pr.catch === "function") pr.catch(() => {});
      }
    } else if (k === " ") {
      e.preventDefault();
      if (lastAudio) {
        if (lastAudio.paused) {
          const pr = lastAudio.play();
          if (pr && typeof pr.catch === "function") pr.catch(() => {});
        } else {
          lastAudio.pause();
        }
      }
    } else if (k === "arrowright") {
      cancelAdvance();
      if (idx < deck.groups.length - 1) {
        idx++;
        render();
      }
    } else if (k === "arrowleft") {
      cancelAdvance();
      if (idx > 0) {
        idx--;
        render();
      }
    } else if (k === "t") {
      setAllTied();
    } else if (
      grp.bucket === "expressive" &&
      (k === "y" || k === "p" || k === "n") &&
      !grp.clips.some((c) => c.label === k.toUpperCase())
    ) {
      setCueHit(k === "y" ? "yes" : k === "p" ? "partial" : "no");
    } else {
      const lbl = k.toUpperCase();
      if (grp.clips.some((c) => c.label === lbl)) {
        const cur = (state.answers[grp.id].ranks || {})[lbl];
        const next = typeof cur === "number" ? (cur < grp.clips.length ? cur + 1 : 1) : 1;
        setRank(lbl, next);
      }
    }
  });

  const boot = async () => {
    for (const url of ["./deck.json", "./deck.sample.json"]) {
      try {
        const res = await fetch(url, { cache: "no-store" });
        if (!res.ok) continue;
        const parsed = validateDeck(await res.json());
        initState(parsed);
        return;
      } catch (_err) {
        // Fall back to next candidate manifest.
      }
    }
    showNotice("No deck.json or deck.sample.json found. Click 'Load local deck.json' to open a staged deck.", true);
  };

  boot();
})();
