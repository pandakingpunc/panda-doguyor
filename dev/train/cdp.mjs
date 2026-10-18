// Minimal Chrome DevTools Protocol sürücüsü (bağımlılık yok, Node >= 22: yerleşik WebSocket).
// launch({ headless, args }) -> { evaluate(expr), close() }
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

const CHROME_PATHS = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
];

export async function launch({ url = 'about:blank', headless = true, args = [], port = 9333 } = {}) {
  const exe = CHROME_PATHS.find((p) => existsSync(p));
  if (!exe) throw new Error('Chrome bulunamadı');
  const profile = mkdtempSync(join(process.env.PANDA_TMP || tmpdir(), 'panda-chrome-'));
  const flags = [
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', '--no-default-browser-check',
    '--ignore-gpu-blocklist', '--enable-gpu', '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows', '--allow-file-access-from-files',
    ...(headless ? ['--headless=new'] : []), ...args, url,
  ];
  const proc = spawn(exe, flags, { stdio: 'ignore' });
  let ws = null;
  for (let i = 0; i < 100 && !ws; i++) {
    await new Promise((r) => setTimeout(r, 150));
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === 'page');
      if (page) ws = page.webSocketDebuggerUrl;
    } catch (_) { /* henüz açılmadı */ }
  }
  if (!ws) { proc.kill(); throw new Error('CDP bağlantısı kurulamadı'); }
  const sock = new WebSocket(ws);
  await new Promise((res, rej) => { sock.onopen = res; sock.onerror = rej; });
  let id = 0; const pend = new Map(); const logs = [];
  sock.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pend.has(m.id)) { const p = pend.get(m.id); pend.delete(m.id); m.error ? p.rej(new Error(m.error.message)) : p.res(m.result); }
    else if (m.method === 'Runtime.consoleAPICalled') logs.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
    else if (m.method === 'Inspector.targetCrashed') logs.push('SEKME ÇÖKTÜ');
    else if (m.method === 'Runtime.exceptionThrown') logs.push('EXC ' + (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text));
  };
  const send = (method, params = {}) => new Promise((res, rej) => { const i = ++id; pend.set(i, { res, rej }); sock.send(JSON.stringify({ id: i, method, params })); });
  await send('Runtime.enable');
  await send('Page.enable');
  return {
    send, logs,
    async navigate(u) { await send('Page.navigate', { url: u }); },
    // timeoutMs: sekme çökerse/takılırsa CDP cevabı hiç gelmez; sonsuza dek beklememek için
    async evaluate(expr, timeoutMs = 0) {
      const p = send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
      const r = !timeoutMs ? await p : await Promise.race([p, new Promise((_, rej) => setTimeout(() => rej(new Error('CDP zaman aşımı: ' + expr.slice(0, 40))), timeoutMs))]);
      if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
      return r.result.value;
    },
    async screenshot() { return Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).data, 'base64'); },
    async close() {
      try { await Promise.race([send('Browser.close'), new Promise((r) => setTimeout(r, 3000))]); } catch (_) { /* kapandı */ }
      try { sock.close(); } catch (_) { /* kapandı */ }
      try { if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { stdio: 'ignore' }); else proc.kill(); } catch (_) { /* kapandı */ }
    },
  };
}
