// Eğitim çıktısını uygulamanın gömeceği yere koyar: <run>/<best|last>.bin -> src/weights/panda.bin + panda.json
//   node dev/train/export.mjs dev/train/run1 [best|last]
// Vocab, eğitimde kullanılan src/corpus.gen.js'ten okunur; build.mjs bunu korpus vocab'ıyla karşılaştırır.
import { readFileSync, writeFileSync, mkdirSync, copyFileSync, existsSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const run = resolve(process.argv[2] || join(ROOT, 'dev', 'train', 'run1'));
const which = process.argv[3] || 'best';
const meta = JSON.parse(readFileSync(join(run, 'meta.json'), 'utf8'));
// yarıda kalmış (kesintiye uğramış) koşu: en iyi kaydın bilgisi current.json'da
if (meta.bestVal == null && existsSync(join(run, 'current.json'))) {
  const c = JSON.parse(readFileSync(join(run, 'current.json'), 'utf8'));
  Object.assign(meta, { bestVal: c.bestVal, bestStep: c.bestStep });
}
const ctx = vm.createContext({});
vm.runInContext(readFileSync(join(ROOT, 'src', 'corpus.gen.js'), 'utf8'), ctx);
const vocab = ctx.Panda.CORPUS.vocab;
if (vocab.length !== meta.cfg.V) throw new Error(`vocab uzunluğu (${vocab.length}) eğitimdeki V (${meta.cfg.V}) ile aynı değil`);

const out = join(ROOT, 'src', 'weights');
mkdirSync(out, { recursive: true });
const bin = join(run, which + '.bin');
const n = readFileSync(bin).length / 4;
if (n !== meta.params) throw new Error(`${bin}: ${n} sayı, beklenen ${meta.params}`);
copyFileSync(bin, join(out, 'panda.bin'));
const { B, ...cfg } = meta.cfg; // B yalnızca eğitimde anlamlı
const info = {
  cfg, vocab, params: meta.params,
  steps: (which === 'best' ? meta.bestStep : meta.finalStep) ?? null,
  valLoss: +(+(which === 'best' ? meta.bestVal : meta.finalVal)).toFixed(4) || null,
  trainLoss: +(+meta.trainLoss).toFixed(4) || null,
  trainedAt: new Date().toISOString().slice(0, 10),
  opts: meta.opts,
};
writeFileSync(join(out, 'panda.json'), JSON.stringify(info, null, 1) + '\n');
console.log(`src/weights/panda.bin <- ${bin} | ${n} parametre | adım ${info.steps} | doğrulama ${info.valLoss}`);
