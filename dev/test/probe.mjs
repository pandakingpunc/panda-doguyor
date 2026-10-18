// Sayfayı headless Chrome'da açar, hazır olmasını bekler, sohbet dener, ekran görüntüsü alır.
//   node dev/test/probe.mjs <html> <out.png>
import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { launch } from '../train/cdp.mjs';
const html = resolve(process.argv[2] || 'index.html'), png = resolve(process.argv[3] || 'shot.png');
const b = await launch({ url: pathToFileURL(html).href, port: 9444, args: ['--window-size=' + (process.argv[4] || '1600,900')] });
try {
  let ok = false;
  for (let i = 0; i < 100 && !ok; i++) { await new Promise((r) => setTimeout(r, 200)); ok = await b.evaluate('window.__pandaReady === true || !!window.__pandaFatal').catch(() => false); }
  console.log('hazır:', await b.evaluate('JSON.stringify({ready: window.__pandaReady, fatal: window.__pandaFatal || null})'));
  for (const p of ['Sen: Merhaba!\nPanda:', 'Sen: Sen kimsin?\nPanda:', 'Sen: Ne yemeyi seversin?\nPanda:', 'Sen: Bana bir bilmece sor.\nPanda:', 'Sen: Ankara nerede?\nPanda:'])
    console.log(p.replace('\n', ' '), await b.evaluate(`__panda.sample(${JSON.stringify(p)}, 160, 0.7)`));
  const t0 = Date.now();
  const ans = await b.evaluate(`__panda.chat('Merhaba Panda, nasılsın?')`);
  console.log('sohbet cevabı:', ans, (Date.now() - t0) + ' ms');
  await new Promise((r) => setTimeout(r, 6000));
  console.log('stats:', await b.evaluate('JSON.stringify(__panda.stats())'));
  writeFileSync(png, await b.screenshot());
  for (const l of b.logs) console.log('konsol:', l);
} finally { await b.close(); }
