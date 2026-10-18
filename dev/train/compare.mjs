// Eğitim çıktılarını (best/last/...) aynı sorularla CPU'da karşılaştırır.
//   node dev/train/compare.mjs dev/train/final best last
import { readFileSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const run = resolve(process.argv[2]); const which = process.argv.slice(3);
const ctx = vm.createContext({ console });
for (const f of ['layout.js', 'corpus.gen.js', 'gen.js', 'data.js', 'cpu_model.js']) vm.runInContext(readFileSync(join(ROOT, 'src', f), 'utf8'), ctx);
const P = ctx.Panda, meta = JSON.parse(readFileSync(join(run, 'meta.json'), 'utf8'));
const qs = ['Merhaba!', 'Sen kimsin?', 'Nasılsın?', 'Ne seversin?', 'Bugün çok yorgunum.', 'Kedim hasta, ne yapayım?', 'Bana bir hikaye anlat.', 'İstanbul nerede?', 'Matematik sever misin?', 'En sevdiğin renk ne?', 'Benim adım Mustafa.', 'Uyumak istiyorum.', 'Bilgisayarlar nasıl çalışır?', 'Yarın sınavım var, çok heyecanlıyım.', 'Bir bilmece sor.'];
for (const w of which) {
  const buf = readFileSync(join(run, w + '.bin')); const W = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  const m = new P.CPUModel(meta.cfg); m.setWeights(W);
  const nl = P.Data.encode('\n')[0]; let words = 0, known = 0;
  console.log(`\n===== ${w} =====`);
  for (const q of qs) {
    const outs = [];
    for (let k = 0; k < 2; k++) {
      const ids = P.Data.encode(P.Data.chatPrompt([], q));
      const o = P.Data.decode(m.generate(ids, { maxNew: 160, temperature: 0.7, topP: 0.92, rng: P.Util.rng(11 + k), stopIds: [nl] })).trim();
      const s = P.Data.turkishScore(o); words += s.words; known += s.known; outs.push(o);
    }
    console.log(`${q}\n   1) ${outs[0]}\n   2) ${outs[1]}`);
  }
  console.log(`--> gerçek kelime oranı: ${(100 * known / words).toFixed(1)}%`);
}
