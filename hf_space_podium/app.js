(function () {
  "use strict";

  const STORAGE_KEY = "zonos3_vibrant_blind_ear_v1";
  const ENGINE_ORDER = ["stock", "vibrant", "teacher_61b"];
  const LETTERS = ["A", "B", "C"];
  const BUCKET_LABELS = {
    featured: "Featured",
    all: "All",
    expressive: "Expressive & Whispers",
    short_ack: "Short Acks",
    neutral: "Neutral",
    literal_negative: "Literal Negative",
    adversarial: "Adversarial",
  };

  const state = {
    deck: null,
    mode: "showcase", // "showcase" | "blind"
    filter: "featured",
    activeAudio: null,
    activeSlot: null,
    blindOrders: {}, // cardId -> ["stock"|"vibrant"|"teacher_61b", ...]
    picks: {}, // cardId -> "A"|"B"|"C"|"tie"
    revealed: {}, // cardId -> true
  };

  const elNotice = document.getElementById("statusNotice");
  const elFilters = document.getElementById("filterBar");
  const elScoreboard = document.getElementById("blindScoreboard");
  const elScoreVibrant = document.getElementById("scoreVibrant");
  const elScoreTeacher = document.getElementById("scoreTeacher");
  const elScoreStock = document.getElementById("scoreStock");
  const elScoreTies = document.getElementById("scoreTies");
  const elScoreTotal = document.getElementById("scoreTotal");
  const elCards = document.getElementById("cardsContainer");
  const elTabShowcase = document.getElementById("tabShowcase");
  const elTabBlind = document.getElementById("tabBlind");
  const elReshuffle = document.getElementById("reshuffleBtn");
  const elRevealAll = document.getElementById("revealAllBtn");

  function showNotice(msg) {
    if (!msg) {
      elNotice.textContent = "";
      elNotice.classList.add("hidden");
      return;
    }
    elNotice.textContent = msg;
    elNotice.classList.remove("hidden");
  }

  function shuffleArray(arr) {
    const out = arr.slice();
    for (let i = out.length - 1; i > 0; i -= 1) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = out[i];
      out[i] = out[j];
      out[j] = tmp;
    }
    return out;
  }

  function initBlindOrders(force) {
    if (!state.deck) return;
    if (!force && Object.keys(state.blindOrders).length === state.deck.cards.length) return;
    const orders = {};
    for (const card of state.deck.cards) {
      orders[String(card.id)] = shuffleArray(ENGINE_ORDER);
    }
    state.blindOrders = orders;
    state.picks = {};
    state.revealed = {};
    saveBlindState();
  }

  function loadBlindState() {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        state.blindOrders = parsed.blindOrders || {};
        state.picks = parsed.picks || {};
        state.revealed = parsed.revealed || {};
      }
    } catch (_err) {
      // Ignore storage errors (private browsing, etc.).
    }
  }

  function saveBlindState() {
    try {
      window.localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          blindOrders: state.blindOrders,
          picks: state.picks,
          revealed: state.revealed,
        })
      );
    } catch (_err) {
      // Ignore storage errors.
    }
  }

  function stopCurrentAudio() {
    if (state.activeAudio) {
      state.activeAudio.pause();
      state.activeAudio = null;
    }
    if (state.activeSlot) {
      state.activeSlot.classList.remove("playing");
      state.activeSlot = null;
    }
  }

  function attachAudioListeners(audio, slot) {
    audio.addEventListener("play", function () {
      if (state.activeAudio && state.activeAudio !== audio) {
        stopCurrentAudio();
      }
      state.activeAudio = audio;
      state.activeSlot = slot;
      slot.classList.add("playing");
    });
    audio.addEventListener("pause", function () {
      if (state.activeAudio === audio) {
        state.activeSlot && state.activeSlot.classList.remove("playing");
        state.activeAudio = null;
        state.activeSlot = null;
      }
    });
    audio.addEventListener("ended", function () {
      if (state.activeAudio === audio) {
        state.activeSlot && state.activeSlot.classList.remove("playing");
        state.activeAudio = null;
        state.activeSlot = null;
      }
    });
  }

  function renderPromptWithCues(container, text) {
    const re = /\[([^\]]+)\]/g;
    let lastIdx = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > lastIdx) {
        container.appendChild(document.createTextNode(text.slice(lastIdx, m.index)));
      }
      const span = document.createElement("span");
      span.className = "cue-tag";
      span.textContent = m[0];
      container.appendChild(span);
      lastIdx = m.index + m[0].length;
    }
    if (lastIdx < text.length) {
      container.appendChild(document.createTextNode(text.slice(lastIdx)));
    }
  }

  function getFilteredCards() {
    if (!state.deck) return [];
    const cards = state.deck.cards || [];
    if (state.filter === "all") return cards;
    if (state.filter === "featured") return cards.filter((c) => Boolean(c.featured));
    return cards.filter((c) => c.bucket === state.filter);
  }

  function renderFilters() {
    elFilters.textContent = "";
    if (!state.deck) return;
    const cards = state.deck.cards || [];
    const counts = {
      featured: cards.filter((c) => Boolean(c.featured)).length,
      all: cards.length,
    };
    for (const c of cards) {
      counts[c.bucket] = (counts[c.bucket] || 0) + 1;
    }
    const keys = ["featured", "all", "expressive", "short_ack", "neutral", "literal_negative", "adversarial"].filter(
      (k) => counts[k] > 0
    );
    for (const key of keys) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-pill" + (state.filter === key ? " active" : "");
      btn.textContent = BUCKET_LABELS[key] + " (" + counts[key] + ")";
      btn.addEventListener("click", function () {
        state.filter = key;
        renderFilters();
        renderCards();
      });
      elFilters.appendChild(btn);
    }
  }

  function updateScoreboard() {
    if (!state.deck) return;
    let vibrant = 0;
    let teacher = 0;
    let stock = 0;
    let ties = 0;
    let total = 0;
    for (const card of state.deck.cards) {
      const cid = String(card.id);
      const pick = state.picks[cid];
      if (!pick) continue;
      total += 1;
      if (pick === "tie") {
        ties += 1;
        continue;
      }
      const order = state.blindOrders[cid] || ENGINE_ORDER;
      const idx = LETTERS.indexOf(pick);
      const eng = order[idx];
      if (eng === "vibrant") vibrant += 1;
      else if (eng === "teacher_61b") teacher += 1;
      else if (eng === "stock") stock += 1;
    }
    elScoreVibrant.textContent = String(vibrant);
    elScoreTeacher.textContent = String(teacher);
    elScoreStock.textContent = String(stock);
    elScoreTies.textContent = String(ties);
    elScoreTotal.textContent = String(total) + " / " + String(state.deck.cards.length);
  }

  function slotClassForEngine(engineKey) {
    if (engineKey === "vibrant") return "vibrant";
    if (engineKey === "teacher_61b") return "teacher";
    return "stock";
  }

  function createAudioSlot(meta, engineKey, isBlind, letter, isRevealed, isPicked) {
    const slot = document.createElement("div");
    slot.className = "slot";
    if (!isBlind || isRevealed) {
      slot.classList.add(slotClassForEngine(engineKey));
    }
    if (isPicked) {
      slot.classList.add("picked");
    }

    const head = document.createElement("div");
    head.className = "slot-head";

    const left = document.createElement("div");
    const title = document.createElement("div");
    title.className = "slot-title";
    title.textContent = isBlind ? "Clip " + letter : meta.label;
    left.appendChild(title);

    const sub = document.createElement("div");
    sub.className = "slot-sub";
    if (isBlind) {
      sub.textContent = isRevealed ? meta.label + " · " + meta.subtitle : "Hidden engine";
    } else {
      sub.textContent = meta.subtitle;
    }
    left.appendChild(sub);

    if (isBlind && isRevealed) {
      const badge = document.createElement("span");
      badge.className = "reveal-tag " + slotClassForEngine(engineKey);
      badge.textContent = meta.label;
      left.appendChild(badge);
    }

    const dur = document.createElement("span");
    dur.className = "dur";
    dur.textContent = Number(meta.duration_s || 0).toFixed(2) + "s";

    head.appendChild(left);
    head.appendChild(dur);
    slot.appendChild(head);

    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "metadata";
    audio.src = meta.src;
    attachAudioListeners(audio, slot);
    slot.appendChild(audio);

    return slot;
  }

  function renderCards() {
    stopCurrentAudio();
    elCards.textContent = "";
    const cards = getFilteredCards();
    const isBlind = state.mode === "blind";

    elScoreboard.classList.toggle("hidden", !isBlind);
    elTabShowcase.classList.toggle("active", !isBlind);
    elTabBlind.classList.toggle("active", isBlind);
    if (isBlind) updateScoreboard();

    for (const card of cards) {
      const cid = String(card.id);
      const art = document.createElement("article");
      art.className = "card";

      const meta = document.createElement("div");
      meta.className = "card-meta";

      const num = document.createElement("span");
      num.className = "chip";
      num.textContent = "#" + cid;
      meta.appendChild(num);

      const voice = document.createElement("span");
      voice.className = "chip voice";
      voice.textContent = card.voice;
      meta.appendChild(voice);

      const bucket = document.createElement("span");
      bucket.className = "chip bucket";
      bucket.textContent = BUCKET_LABELS[card.bucket] || card.bucket;
      meta.appendChild(bucket);

      if (card.featured) {
        const feat = document.createElement("span");
        feat.className = "chip featured";
        feat.textContent = "Featured";
        meta.appendChild(feat);
      }

      art.appendChild(meta);

      const p = document.createElement("p");
      p.className = "prompt-text";
      renderPromptWithCues(p, card.text);
      art.appendChild(p);

      const grid = document.createElement("div");
      grid.className = "audio-grid";

      const order = isBlind ? (state.blindOrders[cid] || ENGINE_ORDER) : ENGINE_ORDER;
      const isRevealed = Boolean(state.revealed[cid]);
      const pick = state.picks[cid] || null;

      order.forEach(function (engKey, idx) {
        const letter = LETTERS[idx];
        const clipMeta = card.clips[engKey];
        const slot = createAudioSlot(clipMeta, engKey, isBlind, letter, isRevealed, pick === letter);
        grid.appendChild(slot);
      });

      art.appendChild(grid);

      if (isBlind) {
        const row = document.createElement("div");
        row.className = "blind-row";

        const group = document.createElement("div");
        group.className = "pick-group";

        const lbl = document.createElement("span");
        lbl.className = "pick-label";
        lbl.textContent = "Pick favorite:";
        group.appendChild(lbl);

        ["A", "B", "C", "tie"].forEach(function (choice) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "pick-btn" + (pick === choice ? " selected" : "");
          btn.textContent = choice === "tie" ? "Tie" : "Clip " + choice;
          btn.addEventListener("click", function () {
            state.picks[cid] = choice;
            state.revealed[cid] = true;
            saveBlindState();
            updateScoreboard();
            renderCards();
          });
          group.appendChild(btn);
        });

        row.appendChild(group);

        if (isRevealed) {
          const pill = document.createElement("span");
          pill.className = "reveal-pill";
          if (pick === "tie") {
            pill.textContent = "Revealed · Marked as Tie";
          } else {
            const winEng = order[LETTERS.indexOf(pick)];
            pill.textContent = "Revealed · You picked " + card.clips[winEng].label;
          }
          row.appendChild(pill);
        } else {
          const revBtn = document.createElement("button");
          revBtn.type = "button";
          revBtn.className = "btn";
          revBtn.textContent = "Reveal";
          revBtn.addEventListener("click", function () {
            state.revealed[cid] = true;
            saveBlindState();
            renderCards();
          });
          row.appendChild(revBtn);
        }

        art.appendChild(row);
      }

      elCards.appendChild(art);
    }
  }

  elTabShowcase.addEventListener("click", function () {
    state.mode = "showcase";
    renderCards();
  });

  elTabBlind.addEventListener("click", function () {
    state.mode = "blind";
    initBlindOrders(false);
    renderCards();
  });

  elReshuffle.addEventListener("click", function () {
    initBlindOrders(true);
    updateScoreboard();
    renderCards();
  });

  elRevealAll.addEventListener("click", function () {
    if (!state.deck) return;
    for (const card of state.deck.cards) {
      state.revealed[String(card.id)] = true;
    }
    saveBlindState();
    renderCards();
  });

  document.addEventListener("keydown", function (ev) {
    if (ev.code === "Space" && ev.target.tagName !== "BUTTON" && ev.target.tagName !== "INPUT") {
      if (state.activeAudio) {
        ev.preventDefault();
        stopCurrentAudio();
      }
    }
  });

  async function boot() {
    loadBlindState();
    try {
      const resp = await fetch("deck.json", { cache: "no-store" });
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status);
      }
      const doc = await resp.json();
      if (!doc || !Array.isArray(doc.cards)) {
        throw new Error("Invalid showcase deck schema");
      }
      state.deck = doc;
      initBlindOrders(false);
      showNotice("");
      renderFilters();
      renderCards();
    } catch (err) {
      showNotice("Could not load showcase deck.json (" + (err && err.message ? err.message : String(err)) + ").");
    }
  }

  boot();
})();
