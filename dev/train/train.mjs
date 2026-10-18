// Panda'yı bir kez, uzun uzun, gerçek GPU'da (headless Chrome + Panda.GPU.Trainer) eğitir ve ağırlıkları kaydeder.
//   node dev/train/train.mjs --steps 60000 [--cfg '{"D":128}'] [--seed 7] [--out dev/train/out] [--init file.bin] [--probe] [--resume]
// Çıktı: <out>/best.bin (en iyi doğrulama kaybı), <out>/last.bin, <out>/meta.json.
// Ara kayıt (1,5 dk'da bir): <out>/current.bin + current.json (o anki ağırlıklar ve adım) ve <out>/best.bin.
// --resume: elektrik kesintisi vb. sonrası current.bin'den, aynı adım sayacı ve öğrenme oranı çizelgesiyle devam eder
//           (Adam durumu kaydedilmez; kısa bir yeniden ısınma yapılır). Diğer seçenekler ilk çalıştırmadakiyle aynı verilmeli.
import { readFileSync, writeFileSync, mkdirSync, existsSync, renameSync } from 'node:fs';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { launch } from './cdp.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '..', '..');
const a = process.argv.slice(2);
const opt = (k, d) => { const i = a.indexOf('--' + k); return i >= 0 && a[i + 1] !== undefined ? a[i + 1] : d; };
const flag = (k) => a.includes('--' + k);

const steps = +opt('steps', 60000);
const seed = +opt('seed', 7);
const cfgOver = JSON.parse(opt('cfg', '{}'));
const outDir = resolve(opt('out', join(HERE, 'out')));
const probeOnly = flag('probe');
mkdirSync(outDir, { recursive: true });

const O = {
  steps, seed, cfg: cfgOver,
  lrPeak: +opt('lr', 2e-3), lrMin: +opt('lrmin', 1e-4), warmup: 300,
  synth: JSON.parse(opt('synth', JSON.stringify([[0, 0.6], [4000, 0.45], [15000, 0.3], [steps, 0.25]]))),
  valEvery: 1000, wd: +opt('wd', 0.01),
};
if (opt('init')) O.initB64 = readFileSync(resolve(opt('init'))).toString('base64');
if (flag('resume') && existsSync(join(outDir, 'current.json'))) {
  const c = JSON.parse(readFileSync(join(outDir, 'current.json'), 'utf8'));
  O.initB64 = readFileSync(join(outDir, 'current.bin')).toString('base64');
  Object.assign(O, { startStep: c.step, bestVal: c.bestVal, bestStep: c.bestStep, seed: seed + c.step });
}

// eğitim sayfası: build'in betikleri (corpus.gen.js dahil) + denetleyici
const scripts = ['layout.js', 'corpus.gen.js', 'gen.js', 'data.js', 'cpu_model.js', 'gpu_engine.js'].map((f) => readFileSync(join(ROOT, 'src', f), 'utf8'));
scripts.push(readFileSync(join(HERE, 'page.js'), 'utf8'));
const html = '<!doctype html><meta charset="utf-8"><body>' + scripts.map((s) => '<script>' + s.replace(/<\/script/gi, '<\\/script') + '</script>').join('\n');
const pagePath = join(outDir, 'train.html');
writeFileSync(pagePath, html);

function writeAtomic(p, data) { writeFileSync(p + '.tmp', data); renameSync(p + '.tmp', p); } // kesintide yarım dosya kalmasın
const f3 = (x) => (x == null || !isFinite(x) ? "-" : x.toFixed(3));
const log = (m) => { const s = new Date().toISOString().slice(11, 19) + ' ' + m; console.log(s); };
const b = await launch({ url: pathToFileURL(pagePath).href, headless: !flag('show') });
try {
  for (let i = 0; i < 200; i++) { if (await b.evaluate('!!window.__trainReady').catch(() => false)) break; await new Promise((r) => setTimeout(r, 100)); }
  const info = await b.evaluate(`TRAIN.start(${JSON.stringify(O)})`);
  log(`renderer: ${info.renderer} | cfg ${JSON.stringify(info.cfg)} | ${info.params} parametre | ${steps} adım`);
  if (O.startStep) log(`devam: adım ${O.startStep}'ten`);
  writeFileSync(join(outDir, 'meta.json'), JSON.stringify({ cfg: info.cfg, params: info.params, opts: { ...O, initB64: undefined } }, null, 1));
  const prompts = ['Sen: Merhaba!\nPanda:', 'Sen: Sen kimsin?\nPanda:', 'Sen: Ne seversin?\nPanda:', 'Sen: Bugün hava nasıl?\nPanda:'];
  let lastCk = Date.now(), lastSample = Date.now();
  for (;;) {
    await new Promise((r) => setTimeout(r, probeOnly ? 3000 : 10000));
    const s = await b.evaluate('TRAIN.status()', 90000);
    log(`adım ${s.step} | kayıp ${f3(s.ema)} | doğrulama ${f3(s.val)} (en iyi ${f3(s.bestVal)} @${s.bestStep}) | ${Math.round(s.tps)} tok/sn | ${Math.round(s.elapsed)} sn`);
    for (const l of b.logs.splice(0)) log('konsol: ' + l);
    if (s.err) throw new Error(s.err);
    if (probeOnly && s.elapsed > 25) { await b.evaluate('TRAIN.stop()'); }
    if (Date.now() - lastSample > 120000 || s.done) {
      lastSample = Date.now();
      for (const p of prompts) log('  ' + p.replace('\n', ' ') + (await b.evaluate(`TRAIN.sample(${JSON.stringify(p)}, 160, 0.7)`, 90000)));
    }
    if (Date.now() - lastCk > 90000 && !s.done) {
      lastCk = Date.now();
      const w = await b.evaluate(`TRAIN.snapshotB64('best')`, 90000);
      if (w) writeAtomic(join(outDir, 'best.bin'), Buffer.from(w, 'base64'));
      const c = await b.evaluate(`TRAIN.snapshotB64('current')`, 90000);
      writeAtomic(join(outDir, 'current.bin'), Buffer.from(c.b64, 'base64'));
      writeAtomic(join(outDir, 'current.json'), JSON.stringify({ step: c.step, bestVal: s.bestVal, bestStep: s.bestStep }));
    }
    if (s.done) {
      for (const k of ['best', 'last']) { const w = await b.evaluate(`TRAIN.snapshotB64('${k}')`, 90000); if (w) writeFileSync(join(outDir, k + '.bin'), Buffer.from(w, 'base64')); }
      const meta = JSON.parse(readFileSync(join(outDir, 'meta.json'), 'utf8'));
      Object.assign(meta, { finalStep: s.step, finalVal: s.val, bestVal: s.bestVal, bestStep: s.bestStep, trainLoss: s.ema, seconds: s.elapsed });
      writeFileSync(join(outDir, 'meta.json'), JSON.stringify(meta, null, 1));
      log('bitti: ' + outDir);
      break;
    }
  }
} catch (e) {
  log('HATA: ' + (e && e.message || e) + ' (son kayıttan devam için --resume)');
  for (const l of b.logs.splice(0)) log('konsol: ' + l);
  process.exitCode = 3;
} finally { await b.close(); setTimeout(() => process.exit(), 1000); }
