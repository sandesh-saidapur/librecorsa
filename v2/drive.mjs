// Drives the circuit in the real game in a headless Chrome on the graphics chip. node v2/drive.mjs lap|shots [night] name...
import { createRequire } from 'node:module'; import fs from 'node:fs'; import path from 'node:path';
const LC = process.env.LC || path.join(process.env.HOME, 'Documents/librecorsa'), R = path.dirname(path.dirname(new URL(import.meta.url).pathname)); const { chromium } = createRequire(LC + '/package.json')('playwright-core');
const [mode, ...rest] = process.argv.slice(2), night = rest[0] === 'night', names = night ? rest.slice(1) : rest, car = process.env.CAR || 'lc26', out = `${R}/refs/game`; const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--mute-audio', '--disable-background-timer-throttling'] });
const pg = await (await b.newContext({ viewport: { width: +process.env.W || 1280, height: Math.round((+process.env.W || 1280) * 9 / 16) } })).newPage(), errs = []; pg.on('console', m => m.type() === 'error' && errs.push(m.text().slice(0, 200))); pg.on('response', r => r.status() >= 400 && errs.push(r.status() + ' ' + r.url().slice(0, 160))); pg.on('pageerror', e => errs.push('page: ' + String(e).slice(0, 300)));
await pg.addInitScript(([n, t]) => { if (localStorage.getItem('bugesera.onboarded')) return; localStorage.setItem('bugesera.onboarded', '1'); if (n) localStorage.setItem('bugesera.settings.v1', JSON.stringify({ conditions: { weather: 'clear', timeOfDay: t, timeScale: 0 }, timeOfDayChosen: true })); }, [night, process.env.TOD || 'night']);
const t0 = Date.now(), T = () => ((Date.now() - t0) / 1000).toFixed(0) + 's', url = `http://localhost:3123/play?track=bathurst&car=${car}&profile=${process.env.Q || ''}`; await pg.goto(url, { waitUntil: 'domcontentloaded' });
if (night) console.log(await pg.evaluate(() => localStorage.getItem('bugesera.settings.v1')?.slice(0, 60)));
const btn = pg.getByRole('button', { name: /^Drive/ }).first(); await btn.waitFor({ timeout: 60000 }); await pg.waitForTimeout(4000);
for (let i = 0; i < 8; i++) { await btn.click({ timeout: 4000 }).catch(() => {}); await pg.waitForTimeout(3000); if (await pg.evaluate(() => !!window.__lcSim?.session && !document.querySelector('nav[aria-label="Main menu"]'))) break; }
await pg.waitForTimeout(9000); await pg.keyboard.press('r'); console.log(T(), 'in the car', await pg.evaluate(() => document.body.innerText.slice(0, 90).replace(/\n/g, ' ')));
if (mode === 'shots') {
  const P = JSON.parse(fs.readFileSync(`${out}/poses.json`)).filter(p => !names.length || names.includes(p.name));
  for (const p of P) { await pg.evaluate(p => window.__lcPlaceCamera(...p.p, ...p.t), p); await pg.waitForTimeout(700); const d = await pg.evaluate(async w => { const b = await window.__lcSim.session.captureFrame(w); const a = new Uint8Array(await b.arrayBuffer()); let s = ''; for (let i = 0; i < a.length; i += 32768) s += String.fromCharCode(...a.subarray(i, i + 32768)); return btoa(s); }, +process.env.W || 960); fs.writeFileSync(`${out}/${process.env.PRE ?? (night ? 'n_' : '')}${p.name}.png`, Buffer.from(d, 'base64')); }
  console.log(T(), P.length, 'pictures');
} else {
  await pg.evaluate(() => { window.__lcSim.session.toggleAutopilot(); window.__fps = []; let n = 0, t = performance.now(), mx = 0, last = t; const f = () => { const q = performance.now(); n++; mx = Math.max(mx, q - last); last = q; if (q - t > 5000) { window.__fps.push([Math.round(n * 1000 / (q - t)), Math.round(mx)]); n = 0; t = q; mx = 0; } requestAnimationFrame(f); }; requestAnimationFrame(f); });
  fs.mkdirSync(`${out}/lap`, { recursive: true }); let k = 0, lap = null; const s0 = Date.now();
  while (Date.now() - s0 < 160000) { await pg.waitForTimeout(4000); await pg.screenshot({ path: `${out}/lap/${String(k++).padStart(2, '0')}.jpg`, type: 'jpeg', quality: 70 }); const tx = await pg.evaluate(() => document.body.innerText); lap = tx.match(/LAST\s+(\d:\d\d\.\d{3})/); if (/LAP 2/.test(tx) && lap) break; }
  console.log(T(), 'lap', lap && lap[1], 'limits', (await pg.evaluate(() => document.body.innerText)).match(/LIMITS\s+\S+/)?.[0], 'frames per second, longest frame ms:', JSON.stringify(await pg.evaluate(() => window.__fps)), k, 'pictures');
}
console.log('errors', JSON.stringify([...new Set(errs)].slice(0, 6))); await b.close();
