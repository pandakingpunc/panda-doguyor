// Eğitim sayfası denetleyicisi: headless Chrome'da gerçek GPU motoruyla (Panda.GPU.Trainer) uzun eğitim.
// Node tarafı (train.mjs) CDP üzerinden TRAIN.start / status / sample / weightsB64 çağırır.
(function () {
  'use strict';
  let cfg, tr, sampler, valB, probe, run = null;
  const st = { step: 0, loss: NaN, ema: NaN, val: NaN, bestVal: Infinity, bestStep: 0, tps: 0, t0: 0, done: false, err: null, renderer: '' };

  function piecewise(table, x) {
    if (x <= table[0][0]) return table[0][1];
    for (let i = 1; i < table.length; i++) if (x <= table[i][0]) { const a = table[i - 1], b = table[i]; return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]); }
    return table[table.length - 1][1];
  }
  const tick = () => new Promise((r) => { const c = new MessageChannel(); c.port1.onmessage = r; c.port2.postMessage(0); });

  function b64ToF32(s) { const bin = atob(s); const u = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i); return new Float32Array(u.buffer); }
  function f32ToB64(f) {
    const u = new Uint8Array(f.buffer, f.byteOffset, f.byteLength); let s = '';
    for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
    return btoa(s);
  }

  async function loop(o) {
    // devam (resume): adım sayacı startStep'ten sürer; Adam durumu sıfırlandığı için kısa bir yeniden ısınma yapılır
    const s0 = o.startStep || 0, G = () => s0 + tr.stepCount;
    const lrAt = (s) => {
      if (s0 && s - s0 < 200) return lrCos(s) * (s - s0 + 1) / 200;
      return lrCos(s);
    };
    const lrCos = (s) => {
      if (s < o.warmup) return o.lrPeak * (s + 1) / o.warmup;
      const p = Math.min(1, (s - o.warmup) / Math.max(1, o.steps - o.warmup));
      return o.lrMin + (o.lrPeak - o.lrMin) * 0.5 * (1 + Math.cos(Math.PI * p));
    };
    const N = cfg.B * cfg.T, bufs = [0, 1, 2, 3].map(() => ({ x: new Int32Array(N), y: new Int32Array(N) }));
    let bi = 0, lastLossT = 0, lastValStep = s0, tpsStep = 0, tpsT = performance.now();
    st.t0 = performance.now();
    while (G() < o.steps && !run.stop) {
      while (tr.inFlight() < 3 && G() < o.steps) {
        const s = G();
        if ((s & 63) === 0) sampler.setSynthShare(piecewise(o.synth, s));
        const b = bufs[bi]; bi = (bi + 1) & 3;
        sampler.next(b.x, b.y);
        tr.step(b.x, b.y, lrAt(s), { wd: o.wd });
      }
      const now = performance.now();
      if (now - lastLossT > 200) {
        lastLossT = now;
        const r = await tr.readLossAsync();
        if (r && isFinite(r.loss)) { st.loss = r.loss; st.ema = isFinite(st.ema) ? st.ema + (r.loss - st.ema) * 0.02 : r.loss; }
        if (now - tpsT > 2000) { st.tps = (tr.stepCount - tpsStep) * N / ((now - tpsT) / 1000); tpsStep = tr.stepCount; tpsT = now; }
      }
      if (G() - lastValStep >= o.valEvery) {
        lastValStep = G();
        const v = await tr.evalLoss(valB.x, valB.y);
        st.val = v;
        if (v < st.bestVal) { st.bestVal = v; st.bestStep = G(); run.best = await tr.readWeightsAsync(); }
      }
      st.step = G();
      await tick();
    }
    while (tr.inFlight() > 0) await tick();
    st.val = await tr.evalLoss(valB.x, valB.y);
    run.last = await tr.readWeightsAsync();
    st.step = G(); st.done = true;
  }

  window.TRAIN = {
    start(o) {
      cfg = Object.assign({}, Panda.CONFIG, o.cfg || {}, { V: Panda.Data.V });
      tr = new Panda.GPU.Trainer(cfg, { seed: o.seed });
      st.renderer = (tr.info && tr.info.renderer) || '';
      tr.init(o.initB64 ? b64ToF32(o.initB64) : null, o.seed);
      sampler = Panda.Data.createSampler({ B: cfg.B, T: cfg.T, seed: o.seed, synthShare: piecewise(o.synth, 0) });
      valB = Panda.Data.valBatch(cfg.B, cfg.T);
      run = { stop: false, best: null, last: null };
      if (o.bestVal) { st.bestVal = o.bestVal; st.bestStep = o.bestStep || 0; }
      st.step = o.startStep || 0;
      loop(o).catch((e) => { st.err = String(e && e.stack || e); st.done = true; });
      return { cfg, params: Panda.Layout.paramCount(cfg), renderer: st.renderer };
    },
    stop() { if (run) run.stop = true; },
    status() { return Object.assign({ elapsed: (performance.now() - st.t0) / 1000 }, st); },
    async snapshotB64(which) {
      const w = which === 'best' ? run.best : which === 'last' ? run.last : await tr.readWeightsAsync();
      if (which === 'current') return { step: st.step, b64: f32ToB64(w) };
      return w ? f32ToB64(w) : null;
    },
    async sample(prompt, n, temp, which) {
      const w = which === 'best' && run.best ? run.best : await tr.readWeightsAsync();
      if (!probe) probe = new Panda.CPUModel(cfg);
      probe.setWeights(w);
      const ids = Panda.Data.encode(prompt);
      const rng = Panda.Util.rng(7);
      const nl = Panda.Data.encode('\n')[0];
      const out = probe.generate(ids, { maxNew: n, temperature: temp, topP: 0.95, rng, stopIds: [nl] });
      return Panda.Data.decode(out);
    },
  };
  window.__trainReady = true;
})();
