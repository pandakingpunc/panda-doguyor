// Panda.App: uygulama arayüzü ve orkestrasyon.
//
// Panda artık sayfada doğup eğitilmiyor: bir kez, uzun uzun eğitildi (dev/train/) ve ağırlıkları sayfaya gömülü geliyor
// (Panda.WEIGHTS, float16). Sayfa açılınca bu eğitilmiş beyin yüklenir; her açılışta aynı Panda'dır, sıfırlanmaz.
// GPU eğitim motoru yok; konuşma CPU'da (Panda.CPUModel), 3B beyin WebGL2'de (yoksa beyin olmadan da çalışır).
//
// Akış (tek rAF döngüsü):
//   1. konuşma  : tek "talker" CPUModel'i, iş kuyruğu (sohbet > canlı örnek), kare başına <= ~3 ms'lik dilim
//   2. düşünme  : ayrı "thinker" CPUModel'i korpustan karakter karakter okur, trace -> brain.pushTrace (10-15 tok/sn)
//
// URL parametreleri: ?nobrain=1  ?debug=1  ?mobil=1|0 (telefon modunu zorla aç/kapat)
//
// Telefon modu: dar ekranda (ya da dokunmatik yatay telefonda) <html class="phone" data-tab="chat|brain|talk">.
// Tek ekran + alt sekme çubuğu; klavye açılınca arayüz görünür pencereye (visualViewport) sığdırılır.
(function (root) {
  'use strict';
  const Panda = (root.Panda = root.Panda || {});

  // ------------------------------------------------------------------------------------------------
  // TUNE: bütün ayar sabitleri burada.
  // ------------------------------------------------------------------------------------------------
  const TUNE = {
    maxFrameDt: 100,         // ms; büyük kare aralıkları (arka plan, takılma) buna kırpılır
    lossFloor: 1.0,          // beyin görünümü için "iyi" kayıp (nat)
    // -- konuşma
    temperature: 0.7,        // sohbet + canlı örnek sıcaklığı (kaydırıcı başlangıcı)
    tempMin: 0.2, tempMax: 1.5,
    topK: 0, topP: 0.92,
    talkEntries: 5,          // canlı konuşma akışında tutulan örnek sayısı
    talkSliceMs: 3,          // kare başına üretim dilimi
    liveChars: 150,          // canlı örnek uzunluğu (karakter)
    liveTokPerSec: 55,       // canlı örnek akış hızı (daktilo etkisi); 0 = sınırsız
    liveHoldMs: 2200,        // örnek bittikten sonra ekranda kalma süresi
    livePrompts: ['Merhaba!', 'Sen kimsin?', 'Bugün ne yaptın?', 'Ne seversin?', 'Hava nasıl?', 'Bana bir şey anlat.'],
    scoreWindow: 6,          // Türkçe skoru son kaç örnekten hesaplanır
    scoreEase: 0.07,         // gösterilen skorun hedefe yaklaşma hızı (kare başına)
    // -- sohbet
    chatMaxChars: 180,
    chatTokPerSec: 45,       // cevap akış hızı (beyin de bu hızda düşünür)
    chatHistoryTurns: 3,     // isteme eklenen önceki tur sayısı
    chatMaxLen: 160,
    // -- beyin "düşünme" akışı
    thinkTokPerSec: 12,
    // -- arayüz
    uiEveryMs: 250,
    brainStatusEveryMs: 250,
    insetPad: 14,            // beyne bildirilen panel boşluğu (px)
    toastMs: 4700,
    hintDelayMs: 4000,
    minSplashMs: 700,
    // -- telefon
    phoneQuery: '(max-width: 700px), (pointer: coarse) and (max-height: 500px)',
    phoneMaxDpr: 1.5,        // telefonda beyin çözünürlüğü (pil ve ısı için)
  };

  if (typeof document === 'undefined') { Panda.App = { TUNE }; if (typeof module !== 'undefined' && module.exports) module.exports = Panda; return; }

  // ------------------------------------------------------------------------------------------------
  // Yardımcılar
  // ------------------------------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);
  const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const nextPaint = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const params = new URLSearchParams(location.search);
  const DEBUG = params.get('debug') === '1';
  const reduceMotion = !!(root.matchMedia && root.matchMedia('(prefers-reduced-motion: reduce)').matches);

  // Türkçe sayı biçimi: 12.345,67
  function nf(n, d) {
    if (!isFinite(n)) return '-';
    const s = Math.abs(n).toFixed(d || 0); const p = s.split('.');
    const i = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, '.');
    return (n < 0 ? '-' : '') + i + (p[1] ? ',' + p[1] : '');
  }
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  function cloneTrace(t) { // CPUModel tamponları yeniden kullanır; beyne kopya ver
    const c = { pos: t.pos, token: t.token, layers: new Array(t.layers.length) };
    for (let i = 0; i < t.layers.length; i++) {
      const L = t.layers[i], o = {};
      for (const k in L) o[k] = L[k] && L[k].slice ? L[k].slice() : L[k];
      c.layers[i] = o;
    }
    for (const k of ['xFinal', 'logits', 'probs']) if (t[k]) c[k] = t[k].slice();
    return c;
  }

  // Gömülü float16 ağırlıkları Float32Array'e aç (Panda.Layout sırası)
  function decodeWeights(W) {
    const bin = atob(W.f16), n = bin.length >> 1, out = new Float32Array(n);
    const tab = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      tab[h] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + m / 1024);
    }
    for (let i = 0; i < n; i++) out[i] = tab[bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8)];
    return out;
  }

  // ------------------------------------------------------------------------------------------------
  // Durum
  // ------------------------------------------------------------------------------------------------
  const S = {
    phone: false, tab: 'chat', unread: false,
    booted: false, appT: 0, score: 0, shownScore: 0, scoreWords: 0, scoreKnown: 0,
    temp: TUNE.temperature, weights: null, fps: 0, frameMs: 0, errors: 0, chatCount: 0, userPanel: {},
  };
  let cfg = null, brain = null, talker = null, thinker = null, probe = null, lastNow = 0;
  let uiT = 0, brainT = 0, scoreWin = [];
  let chat = null;
  let dom = {};

  // ------------------------------------------------------------------------------------------------
  // Konuşmayı kelime kelime boyayan çizici: gerçek (bilinen) / uydurma
  // ------------------------------------------------------------------------------------------------
  const LETTERS = /\p{L}+/gu;
  function wordsHtml(text, final) {
    const Data = Panda.Data, known = Data.knownWords, lower = Panda.Util.lowerTR;
    let out = '', last = 0, m; LETTERS.lastIndex = 0;
    while ((m = LETTERS.exec(text))) {
      out += esc(text.slice(last, m.index));
      const w = m[0], end = m.index + w.length;
      if (w.length < 2 || (!final && end === text.length)) out += esc(w);
      else out += '<span class="w ' + (known.has(lower(w)) ? 'k' : 'u') + '">' + esc(w) + '</span>';
      last = end;
    }
    return out + esc(text.slice(last));
  }

  // ------------------------------------------------------------------------------------------------
  // Konuşma motoru: tek CPUModel + iş kuyruğu, kare başına küçük dilimler
  // ------------------------------------------------------------------------------------------------
  function makeTalker(model) {
    const T = {
      model, queue: [], cur: null, hold: 0, liveIdx: 0,
      enqueue(job, front) { if (front) this.queue.unshift(job); else this.queue.push(job); },
      abort(pred) { // pred(job) doğruysa iptal (çalışan dahil)
        this.queue = this.queue.filter((j) => { if (pred(j)) { if (j.onAbort) j.onAbort(j); return false; } return true; });
        if (this.cur && pred(this.cur)) { const j = this.cur; this.cur = null; if (j.onAbort) j.onAbort(j); }
      },
      start(j) {
        const Data = Panda.Data, m = this.model;
        j.started = true; j.credit = 1; j.out = []; j.text = '';
        let ids = Data.encode(j.prompt);
        if (!ids.length) ids = Data.encode('\n');
        if (ids.length > cfg.T - 1) ids = ids.slice(ids.length - (cfg.T - 1));
        m.reset();
        if (ids.length > 1) m.prefill(ids.subarray(0, ids.length - 1));
        const r = m.feed(ids[ids.length - 1], !!j.trace);
        j.logits = r.logits;
        if (j.trace && r.trace && j.onTrace) j.onTrace(cloneTrace(r.trace));
        if (j.onStart) j.onStart(j);
      },
      finish(j, stopped) { this.cur = null; if (j.onDone) j.onDone(j, j.text, stopped); },
      pump(dt, sliceMs) {
        if (!this.cur) {
          let j = this.queue.shift();
          if (!j) {
            this.hold -= dt; if (this.hold > 0 || !this.liveFactory) return;
            j = this.liveFactory();
          }
          this.cur = j;
        }
        const j = this.cur;
        if (!j.started) this.start(j);
        if (j.rate) j.credit = Math.min(j.credit + dt * j.rate / 1000, 4);
        const t0 = performance.now(), Data = Panda.Data, m = this.model;
        const sopts = { temperature: j.temp, topK: j.topK, topP: j.topP, rng: j.rng };
        for (let n = 0; ; n++) {
          if (j.rate && j.credit < 1) return;
          if (n > 0 && performance.now() - t0 > sliceMs) return;
          const id = Panda.CPUModel.sample(j.logits, sopts);
          if (j.stopIds && j.stopIds.indexOf(id) >= 0) return this.finish(j, true);
          j.out.push(id); j.text += Data.decode([id]);
          if (j.onToken) j.onToken(j, j.text);
          if (j.out.length >= j.maxNew) return this.finish(j, false);
          const r = m.feed(id, !!j.trace);
          j.logits = r.logits;
          if (j.trace && r.trace && j.onTrace) j.onTrace(cloneTrace(r.trace));
          if (j.rate) j.credit -= 1;
        }
      },
    };
    return T;
  }

  // Beynin "okuma/düşünme" akışı: korpustan kısa metni karakter karakter besler
  function makeThinker(model) {
    return {
      model, ids: null, i: 0, acc: 0, rng: null,
      pump(dt) {
        if (!brain) return;
        this.acc = Math.min(this.acc + dt * TUNE.thinkTokPerSec / 1000, 3);
        while (this.acc >= 1) {
          this.acc -= 1;
          if (!this.ids || this.i >= this.ids.length) {
            this.ids = Panda.Data.encode('\n' + Panda.Data.randomSnippet(this.rng)); this.i = 0; this.model.reset();
          }
          const r = this.model.feed(this.ids[this.i++], true);
          if (r.trace) brain.pushTrace(cloneTrace(r.trace));
        }
      },
    };
  }

  function genSync(model, prompt, maxNew, temp, rng, stop) { // __panda.sample için
    const Data = Panda.Data;
    let ids = Data.encode(prompt); if (!ids.length) ids = Data.encode('\n');
    if (ids.length > cfg.T - 1) ids = ids.slice(ids.length - (cfg.T - 1));
    const out = model.generate(ids, { maxNew, temperature: temp, topK: TUNE.topK, topP: TUNE.topP, rng, stopIds: stop || [] });
    return Data.decode(out);
  }

  // ------------------------------------------------------------------------------------------------
  // Türkçe skoru: canlı örneklerdeki kelimelerin ne kadarı gerçek Türkçe kelime
  // ------------------------------------------------------------------------------------------------
  function addScoreSample(text) {
    const r = Panda.Data.turkishScore(text);
    scoreWin.push({ w: r.words, k: r.known });
    if (scoreWin.length > TUNE.scoreWindow) scoreWin.shift();
    let w = 0, k = 0; for (const e of scoreWin) { w += e.w; k += e.k; }
    S.scoreWords = w; S.scoreKnown = k;
    S.score = w >= 3 ? k / w : 0;
  }

  // ------------------------------------------------------------------------------------------------
  // Canlı serbest konuşma
  // ------------------------------------------------------------------------------------------------
  function liveJob() {
    const Data = Panda.Data;
    const q = TUNE.livePrompts[talker.liveIdx++ % TUNE.livePrompts.length];
    return {
      kind: 'live', prompt: Data.chatPrompt([], q), maxNew: TUNE.liveChars, temp: S.temp, topK: TUNE.topK, topP: TUNE.topP,
      stopIds: [Data.encode('\n')[0]], rate: TUNE.liveTokPerSec, rng: Math.random,
      onStart(j) { j.entry = newTalkEntry(q); },
      onToken(j, text) { if (j.entry) renderTalk(j.entry, text, false); },
      // sohbet araya girip yarıda keserse: imleç kalksın, yarım kalan son kelime boyanmasın
      onAbort(j) { if (j.entry) renderTalk(j.entry, j.text.trimStart() || '...', false, true); },
      onDone(j, text) {
        if (!j.entry) return;
        text = text.trim() || '...';
        renderTalk(j.entry, text, true); addScoreSample(text); talker.hold = TUNE.liveHoldMs;
      },
    };
  }
  function newTalkEntry(q) {
    const e = document.createElement('div'); e.className = 'talk-entry';
    e.style.setProperty('--g', '0');
    e.innerHTML = '<div class="talk-prompt"></div><div class="talk-line"><span class="who">Panda</span><p class="says"><span class="cur"></span></p></div>';
    dom.talkFeed.appendChild(e);
    while (dom.talkFeed.children.length > TUNE.talkEntries) dom.talkFeed.removeChild(dom.talkFeed.firstChild);
    e.firstChild.textContent = q;
    return e;
  }
  // final: konuşma bitti (son kelime de boyanır); cut: yarıda kesildi (imleç yok, son kelime yarım olabilir, boyanmaz)
  function renderTalk(entry, text, final, cut) {
    const el = entry.querySelector('.says');
    el.innerHTML = wordsHtml(text, final) + (final || cut ? '' : '<span class="cur"></span>');
    el.classList.toggle('done', !!(final || cut));
  }

  // ------------------------------------------------------------------------------------------------
  // Sohbet
  // ------------------------------------------------------------------------------------------------
  function initChat() { chat = { history: [], queue: [], busy: false }; }
  function addMsg(who, text) {
    const m = document.createElement('div'); m.className = 'msg ' + (who === 'Sen' ? 'me' : 'li');
    const b = document.createElement('div'); b.className = 'bubble'; b.textContent = text; m.appendChild(b);
    dom.chatLog.appendChild(m); dom.chatLog.scrollTop = dom.chatLog.scrollHeight;
    return m;
  }
  function submitChat(text) {
    text = String(text || '').replace(/\s+/g, ' ').trim().slice(0, TUNE.chatMaxLen);
    if (!text) return Promise.resolve(null);
    if (dom.chatNote) { dom.chatNote.remove(); dom.chatNote = null; }
    dom.suggest.classList.add('gone');
    addMsg('Sen', text);
    S.chatCount++;
    return new Promise((resolve) => { chat.queue.push({ text, resolve }); runChat(); });
  }
  function runChat() {
    if (chat.busy || !chat.queue.length || !talker) return;
    chat.busy = true; const item = chat.queue.shift();
    dom.typing.hidden = false;
    const fail = () => { chat.busy = false; dom.typing.hidden = true; item.resolve(null); runChat(); };
    const Data = Panda.Data;
    const hist = chat.history.slice(-TUNE.chatHistoryTurns * 2);
    const prompt = Data.chatPrompt(hist, item.text, cfg.T - 24);
    let bubble = null;
    talker.abort((j) => j.kind === 'live'); talker.hold = 0;
    talker.enqueue({
      kind: 'chat', prompt, maxNew: TUNE.chatMaxChars, temp: S.temp, topK: TUNE.topK, topP: TUNE.topP,
      stopIds: [Data.encode('\n')[0]], rate: TUNE.chatTokPerSec, rng: Math.random, trace: !!brain,
      onTrace(t) { brain.pushTrace(t); },
      onToken(j, text) {
        if (!bubble) { dom.typing.hidden = true; bubble = addMsg('Panda', '').firstChild; bubble.classList.add('stream'); }
        bubble.textContent = text.replace(/^\s+/, ''); dom.chatLog.scrollTop = dom.chatLog.scrollHeight;
      },
      onAbort() { fail(); },
      onDone(j, text) {
        text = text.replace(/\s+/g, ' ').trim() || '...';
        if (!bubble) { dom.typing.hidden = true; bubble = addMsg('Panda', text).firstChild; }
        bubble.textContent = text; bubble.classList.remove('stream');
        dom.chatLog.scrollTop = dom.chatLog.scrollHeight;
        chat.history.push({ who: 'Sen', text: item.text }, { who: 'Panda', text });
        if (S.phone && S.tab !== 'chat') setUnread(true);
        chat.busy = false; item.resolve(text); runChat();
      },
    }, true);
  }

  // ------------------------------------------------------------------------------------------------
  // Arayüz güncellemeleri
  // ------------------------------------------------------------------------------------------------
  function updateUI() {
    dom.wordStat.textContent = S.scoreWords ? 'Son örneklerde gerçek kelime: ' + S.scoreKnown + ' / ' + S.scoreWords : 'İlk örnek bekleniyor';
  }
  function updateScoreAnim() {
    S.shownScore += (S.score - S.shownScore) * (reduceMotion ? 1 : TUNE.scoreEase);
    if (Math.abs(S.score - S.shownScore) < 0.0005) S.shownScore = S.score;
    const p = Math.round(S.shownScore * 100);
    if (String(p) !== dom.scoreVal.textContent) {
      dom.scoreVal.textContent = p; dom.ringArc.style.strokeDashoffset = String(263.9 * (1 - S.shownScore));
      dom.ring.setAttribute('aria-label', 'Türkçe skoru yüzde ' + p);
    }
  }
  // ------------------------------------------------------------------------------------------------
  // Telefon modu
  // ------------------------------------------------------------------------------------------------
  const html = document.documentElement;
  const store = { get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch (_) { /* gizli sekme */ } } };
  function wantPhone() {
    const f = params.get('mobil');
    if (f === '1') return true;
    if (f === '0') return false;
    return !!(root.matchMedia && root.matchMedia(TUNE.phoneQuery).matches);
  }
  function brainDpr() { const d = root.devicePixelRatio || 1; return Math.min(d, S.phone ? TUNE.phoneMaxDpr : 2); }
  function applyPhone() {
    const on = wantPhone();
    if (on === S.phone && html.classList.contains('phone') === on) return false;
    S.phone = on; html.classList.toggle('phone', on);
    if (on) { setCollapsed('pLeft', false); setCollapsed('pRight', false); setOnlyBrain(false); setTab(S.tab, true); }
    else { html.removeAttribute('data-tab'); html.classList.remove('kb'); }
    return true;
  }
  function setTab(t, quiet) {
    if (!/^(chat|brain|talk)$/.test(t)) t = 'chat';
    S.tab = t; html.dataset.tab = t; store.set('panda.tab', t);
    for (const b of dom.tabs) b.setAttribute('aria-selected', b.dataset.tab === t ? 'true' : 'false');
    if (t === 'chat') setUnread(false);
    if (t !== 'chat' && document.activeElement === dom.chatInput) dom.chatInput.blur();
    insetKey = ''; updateInsets();
    if (!quiet && t === 'chat') dom.chatLog.scrollTop = dom.chatLog.scrollHeight;
  }
  function setUnread(on) {
    S.unread = on;
    let d = dom.tabChat.querySelector('.dot');
    if (on && !d) { d = document.createElement('i'); d.className = 'dot'; d.setAttribute('aria-hidden', 'true'); dom.tabChat.appendChild(d); }
    if (!on && d) d.remove();
    dom.tabChat.setAttribute('aria-label', on ? 'Sohbet (yeni cevap)' : 'Sohbet');
  }
  // Klavye: iOS düzen penceresini küçültmez; arayüzü görünür pencereye oturt, klavye açıkken sekmeleri gizle
  function syncViewport() {
    const vv = root.visualViewport;
    if (!S.phone || !vv) { html.style.removeProperty('--vvh'); html.style.removeProperty('--vvt'); html.classList.remove('kb'); return; }
    html.style.setProperty('--vvh', Math.round(vv.height) + 'px');
    html.style.setProperty('--vvt', Math.round(vv.offsetTop) + 'px');
    const typing = document.activeElement === dom.chatInput;
    html.classList.toggle('kb', typing && (vv.height < root.innerHeight * 0.82 || root.innerHeight < (screen.height || 0) * 0.62));
    if (root.scrollY) root.scrollTo(0, 0);
    if (typing) dom.chatLog.scrollTop = dom.chatLog.scrollHeight;
  }

  // Panellerin kapladığı yerleri beyne bildir: beyin, arayüzün örtmediği pencerenin ortasına yerleşsin
  let insetKey = '';
  function updateInsets() {
    if (!brain) return;
    const only = dom.ui.classList.contains('only-brain'), W = root.innerWidth, H = root.innerHeight, g = TUNE.insetPad;
    const r = (id) => $(id).getBoundingClientRect();
    let ins = { l: 0, r: 0, t: 0, b: 0 };
    if (S.phone) { // tek ekran: beyin sekmesinde araçlarla dock arasına, diğerlerinde başlıkla sekmeler arasına
      const top = S.tab === 'brain' ? r('tools').bottom : r('top').bottom, tabs = r('tabs');
      const bot = S.tab === 'brain' ? r('dock').top : (tabs.height ? tabs.top : H);
      ins = { l: 0, r: 0, t: Math.round(top + g * 0.5), b: Math.round(Math.max(0, H - bot) + g * 0.5) };
    } else if (!only) {
      const pl = r('pLeft'), pr = r('pRight'), tools = r('tools'), dock = r('dock');
      if (pr.top >= pl.bottom - 1) { // dar ekran: paneller alt alta dizilir
        const dockTop = dock.height > 0 ? dock.top : H;
        ins = { l: g, r: g, t: Math.round(tools.bottom + g), b: Math.round(H - Math.min(dockTop, pr.top) + g) };
      } else {
        ins = { l: Math.round(pl.right + g), r: Math.round(W - pr.left + g), t: Math.round(tools.bottom + g), b: Math.round(H - dock.top + g) };
      }
    }
    const key = ins.l + ',' + ins.r + ',' + ins.t + ',' + ins.b;
    if (key !== insetKey) { insetKey = key; brain.setOptions({ insets: ins }); }
  }
  function brainStatus() {
    if (!brain) return;
    const W = Panda.WEIGHTS, top = Math.log(cfg.V), loss = W.valLoss || TUNE.lossFloor;
    brain.setStatus({ step: W.steps || 0, loss, lossNorm: clamp((loss - TUNE.lossFloor) / (top - TUNE.lossFloor), 0, 1), stage: 5, tokensPerSec: 0 });
  }

  function toast(msg, kind) {
    const el = document.createElement('div'); el.className = 'toast' + (kind ? ' ' + kind : ''); el.textContent = msg;
    dom.toasts.appendChild(el);
    while (dom.toasts.children.length > 3) dom.toasts.removeChild(dom.toasts.firstChild);
    setTimeout(() => el.remove(), TUNE.toastMs + 600);
  }
  function report(e) {
    S.errors++;
    if (S.errors <= 3 || DEBUG) console.error('[panda]', e);
  }

  function fatal(code, extra) {
    const map = {
      NO_WEIGHTS: ['Panda\'nın beyni eksik', 'Bu sayfada eğitilmiş ağırlıklar yok. Proje klasöründe "node build.mjs" ile sayfayı yeniden üret.'],
      MISSING: ['Panda eksik parçayla açıldı', 'Uygulamanın bazı parçaları yüklenemedi. Sayfayı yeniden yüklemeyi dene.'],
    };
    const [title, msg] = map[code] || ['Panda açılamadı', 'Başlatma sırasında beklenmedik bir sorun çıktı.'];
    $('fatalTitle').textContent = title; $('fatalMsg').textContent = msg;
    const tips = $('fatalTips'); tips.innerHTML = '';
    ['Sayfayı yenile.', 'Chrome, Edge, Firefox ya da Safari\'nin güncel bir sürümünü dene.']
      .forEach((t) => { const li = document.createElement('li'); li.textContent = t; tips.appendChild(li); });
    $('fatalCode').textContent = [code, extra && (extra.reason || extra.message)].filter(Boolean).join(': ');
    $('fatal').hidden = false; $('splash').classList.add('gone');
    root.__pandaFatal = code;
  }

  // ------------------------------------------------------------------------------------------------
  // Kontroller
  // ------------------------------------------------------------------------------------------------
  function setToggle(btn, on) { btn.setAttribute('aria-pressed', on ? 'true' : 'false'); }
  function brainOpts() {
    if (!brain) return;
    brain.setOptions({
      autoRotate: dom.tRot.getAttribute('aria-pressed') === 'true',
      showSynapses: dom.tSyn.getAttribute('aria-pressed') === 'true',
      showLetters: dom.tLet.getAttribute('aria-pressed') === 'true',
      showAttention: dom.tAtt.getAttribute('aria-pressed') === 'true',
    });
  }
  function setOnlyBrain(on) {
    dom.ui.classList.toggle('only-brain', on);
    dom.btnShow.hidden = !on;
    dom.btnHide.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  function setCollapsed(id, on) {
    const p = $(id); p.classList.toggle('collapsed', on);
    dom.ui.classList.toggle(id === 'pLeft' ? 'lc' : 'rc', on);
    const b = p.querySelector('.collapse'); b.setAttribute('aria-expanded', on ? 'false' : 'true'); b.setAttribute('aria-label', on ? 'Paneli aç' : 'Paneli daralt');
  }

  function bindUI() {
    for (const b of [dom.tSyn, dom.tLet, dom.tAtt, dom.tRot]) b.addEventListener('click', () => { setToggle(b, b.getAttribute('aria-pressed') !== 'true'); brainOpts(); });
    dom.btnHide.addEventListener('click', () => setOnlyBrain(true));
    dom.btnShow.addEventListener('click', () => setOnlyBrain(false));
    document.querySelectorAll('.collapse').forEach((b) => b.addEventListener('click', () => { S.userPanel[b.dataset.collapse] = true; setCollapsed(b.dataset.collapse, !$(b.dataset.collapse).classList.contains('collapsed')); }));
    dom.rTemp.addEventListener('input', () => { S.temp = clamp(+dom.rTemp.value, TUNE.tempMin, TUNE.tempMax); dom.oTemp.textContent = nf(S.temp, 2); });
    dom.chatForm.addEventListener('submit', (e) => { e.preventDefault(); const v = dom.chatInput.value; dom.chatInput.value = ''; submitChat(v); });
    dom.suggest.addEventListener('click', (e) => { const b = e.target.closest('.pill'); if (b) submitChat(b.textContent); });
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target, typing = t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable);
      if (e.key === 'Escape' && typing) { t.blur(); return; }
      if (typing) return;
      if (e.key === 'h' || e.key === 'H') { setOnlyBrain(!dom.ui.classList.contains('only-brain')); e.preventDefault(); }
    });
    for (const b of dom.tabs) b.addEventListener('click', () => setTab(b.dataset.tab));
    dom.tabsNav.addEventListener('keydown', (e) => { // sekme listesi: sol/sağ ok ile gezin
      const i = dom.tabs.indexOf(document.activeElement); if (i < 0) return;
      const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0; if (!d) return;
      const n = dom.tabs[(i + d + dom.tabs.length) % dom.tabs.length]; n.focus(); setTab(n.dataset.tab); e.preventDefault();
    });
    dom.chatInput.addEventListener('focus', () => setTimeout(syncViewport, 60));
    dom.chatInput.addEventListener('blur', () => setTimeout(syncViewport, 60));
    if (root.visualViewport) { root.visualViewport.addEventListener('resize', syncViewport); root.visualViewport.addEventListener('scroll', syncViewport); }
    root.addEventListener('resize', onResize);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) lastNow = 0; }); // dönünce dt sıçraması olmasın
  }
  // Dar pencerede paneller kendiliğinden daralır, pencere büyüyünce açılır; kullanıcı elle dokunduysa ona karışılmaz
  function autoPanels() {
    if (S.phone) return; // telefonda paneller sekmelerle yönetilir
    const W = root.innerWidth, want = { pRight: W < 900, pLeft: W < 760 };
    for (const id in want) if (!S.userPanel[id] && $(id).classList.contains('collapsed') !== want[id]) setCollapsed(id, want[id]);
  }
  function onResize() {
    applyPhone(); syncViewport();
    if (brain) brain.resize(root.innerWidth, root.innerHeight, brainDpr());
    autoPanels(); updateInsets();
  }

  // ------------------------------------------------------------------------------------------------
  // Ana döngü
  // ------------------------------------------------------------------------------------------------
  function frame(now) {
    requestAnimationFrame(frame);
    const f0 = performance.now();
    const dt = lastNow ? clamp(now - lastNow, 0, TUNE.maxFrameDt) : 16; lastNow = now;
    S.appT += dt;
    S.fps += ((dt > 0 ? 1000 / dt : 60) - S.fps) * 0.05;
    try {
      talker.pump(dt, TUNE.talkSliceMs);
      if (!chat.busy) thinker.pump(dt);
      updateScoreAnim();
      if (S.appT - uiT >= TUNE.uiEveryMs) { uiT = S.appT; updateUI(); }
      if (S.appT - brainT >= TUNE.brainStatusEveryMs) { brainT = S.appT; brainStatus(); updateInsets(); }
      if (brain) brain.render(now / 1000);
    } catch (e) { report(e); }
    S.frameMs += ((performance.now() - f0) - S.frameMs) * 0.05;
    if (DEBUG && dom.debug && (S.appT - (dom.dbgT || 0)) > 500) {
      dom.dbgT = S.appT;
      dom.debug.textContent = 'fps ' + S.fps.toFixed(0) + '  kare ' + S.frameMs.toFixed(1) + ' ms';
    }
  }

  // ------------------------------------------------------------------------------------------------
  // Açılış
  // ------------------------------------------------------------------------------------------------
  function grabDom() {
    dom = {
      ui: $('ui'), splash: $('splash'), toasts: $('toasts'), brainCv: $('brain'),
      paramCount: $('paramCount'), trainInfo: $('trainInfo'),
      talk: $('talk'), talkFeed: $('talkFeed'),
      ring: $('ring'), ringArc: $('ringArc'), scoreVal: $('scoreVal'), wordStat: $('wordStat'),
      tSyn: $('tSyn'), tLet: $('tLet'), tAtt: $('tAtt'), tRot: $('tRot'), btnHide: $('btnHide'), btnShow: $('btnShow'),
      mParams: $('mParams'), mLayers: $('mLayers'), mCtx: $('mCtx'), mBpc: $('mBpc'),
      rTemp: $('rTemp'), oTemp: $('oTemp'),
      chatLog: $('chatLog'), chatNote: $('chatNote'), typing: $('typing'), suggest: $('suggest'),
      chatForm: $('chatForm'), chatInput: $('chatInput'),
      tabsNav: $('tabs'), tabs: Array.from(document.querySelectorAll('#tabs .tab')), tabChat: $('tabChat'),
    };
    if (DEBUG) {
      dom.debug = document.createElement('div');
      dom.debug.style.cssText = 'position:fixed;left:8px;bottom:4px;z-index:99;font:11px ui-monospace,monospace;color:#9f9;pointer-events:none';
      document.body.appendChild(dom.debug);
    }
  }

  async function boot() {
    grabDom(); bindUI(); initChat();
    S.tab = store.get('panda.tab') || 'chat'; applyPhone(); syncViewport();
    dom.rTemp.value = String(TUNE.temperature); dom.oTemp.textContent = nf(S.temp, 2);
    dom.talk.style.setProperty('--g', '0'); dom.talk.dataset.g = '0';
    setToggle(dom.tRot, !reduceMotion);
    await nextPaint(); // "Panda uyanıyor" ekranı boyansın
    const t0 = performance.now();
    try {
      for (const k of ['Data', 'CPUModel', 'Layout', 'Util']) if (!Panda[k]) throw Object.assign(new Error('Panda.' + k + ' yok'), { code: 'MISSING' });
      const W = Panda.WEIGHTS;
      if (!W || !W.f16 || !W.cfg) return fatal('NO_WEIGHTS');
      const Data = Panda.Data;
      cfg = Object.assign({}, W.cfg, { V: Data.V });
      if (W.cfg.V !== Data.V) return fatal('NO_WEIGHTS', { message: 'vocab uyuşmuyor (' + W.cfg.V + ' / ' + Data.V + ')' });
      const w = decodeWeights(W);
      if (w.length !== Panda.Layout.paramCount(cfg)) return fatal('NO_WEIGHTS', { message: 'ağırlık sayısı uyuşmuyor' });
      S.weights = w;
      Data.knownWords; // kelime kümesini perde arkasında kur (ilk kullanımda takılma olmasın)
      const seed = 1 + Math.floor(Math.random() * 1e6);
      thinker = makeThinker(new Panda.CPUModel(cfg)); thinker.rng = Panda.Util.rng(seed);
      talker = makeTalker(new Panda.CPUModel(cfg)); talker.liveFactory = liveJob;
      thinker.model.setWeights(w); talker.model.setWeights(w);
      if (params.get('nobrain') !== '1' && Panda.Brain) {
        try {
          brain = new Panda.Brain(dom.brainCv, cfg);
          brain.resize(root.innerWidth, root.innerHeight, brainDpr());
          brain.setWeights(w); brainOpts(); brainStatus();
        } catch (e) { report(e); brain = null; toast('3B beyin bu tarayıcıda açılamadı; sohbet yine çalışıyor.', 'info'); }
      }
      const pc = w.length, pcTxt = pc >= 1e6 ? nf(pc / 1e6, 2) + ' milyon' : nf(Math.round(pc / 1000)) + ' bin';
      dom.paramCount.textContent = pcTxt + ' parametre';
      dom.trainInfo.textContent = W.steps ? nf(W.steps) + ' adım eğitildi' : 'eğitilmiş';
      dom.mParams.textContent = pcTxt; dom.mLayers.textContent = cfg.L + ' × ' + cfg.H + ' head'; dom.mCtx.textContent = nf(cfg.T) + ' harf';
      dom.mBpc.textContent = W.valLoss > 0 ? nf(W.valLoss / Math.LN2, 2) : '-';
      onResize(); updateUI();
      S.booted = true;
      root.addEventListener('pagehide', () => { try { if (brain) brain.dispose(); } catch (_) { /* kapanıyor */ } });
      requestAnimationFrame(frame);
      const need = TUNE.minSplashMs - (performance.now() - t0); if (need > 0) await sleep(need);
      dom.splash.classList.add('gone'); document.body.classList.add('ready');
      if (brain) brain.birth();
      setTimeout(() => toast(S.phone
        ? 'Beyin sekmesinde tek parmakla döndür, iki parmakla yakınlaştır.'
        : 'Beyni tutup döndür, tekerlekle yakınlaştır. H tuşu panelleri gizler.', 'info'), TUNE.hintDelayMs);
      root.__pandaReady = true;
    } catch (e) {
      report(e); fatal(e && e.code, e);
    }
  }

  // ------------------------------------------------------------------------------------------------
  // Dış API (test/hata ayıklama)
  // ------------------------------------------------------------------------------------------------
  root.__panda = {
    state: S, TUNE,
    stats() {
      return { score: S.score, shownScore: S.shownScore, fps: S.fps, frameMs: S.frameMs, chats: S.chatCount, errors: S.errors, brain: !!brain, phone: S.phone, tab: S.tab, cfg };
    },
    sample(prompt, n, temp) {
      if (!probe) { probe = new Panda.CPUModel(cfg); probe.setWeights(S.weights); }
      return genSync(probe, prompt == null ? '\n' : prompt, n == null ? 120 : n, temp == null ? S.temp : temp, Panda.Util.rng(7), [Panda.Data.encode('\n')[0]]);
    },
    chat: submitChat,
    tab: (t) => setTab(t),
    get parts() { return { cfg, brain, talker, thinker }; },
  };
  root.__pandaReady = false;
  Panda.App = { TUNE, state: S };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot); else boot();
  if (typeof module !== 'undefined' && module.exports) module.exports = Panda;
})(typeof window !== 'undefined' ? window : globalThis);
