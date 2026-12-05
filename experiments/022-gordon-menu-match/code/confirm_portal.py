"""Local page for confirming which Gordon menu items are in each photo (runs only on this computer).

Usage (repository root):
    .venv/Scripts/python.exe experiments/022-gordon-menu-match/code/confirm_portal.py
then open http://127.0.0.1:8539 in a browser. Stop with Ctrl+C.

Shows each photo (the copies without location data made by gordon_photo_matching.py) with the items CLIP found.
Click to keep the right ones, search the pooled menu to add missing ones, set servings, then save. Answers are saved
after every photo to ../data/Picture/labels.json (outside the repository). Photos are served only to 127.0.0.1.
"""
import json
import os
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT.parent / "data" / "Picture"
MATCHES = BASE / "matching" / "matches.json"
PHOTOS = BASE / "matching" / "photos"
LABELS = BASE / "labels.json"
MENU = ROOT.parent / "data" / "gordon-menus" / "pooled_menu.json"
BARS = ROOT.parent / "data" / "gordon-menus" / "bar_items.json"
USDA_ITEMS = ROOT.parent / "data" / "gordon-menus" / "usda_items.json"   # fallback when not on Gordon's menu
PORT = 8539
# Regular menu items that are served at the Que Rico station; searching "que rico" also finds them.
QUE_RICO_FILLINGS = ("taco meat", "carnita", "tinga", "spanish rice", "refried", "taco filling", "chorizo crumbles",
                     "chicken taco", "fajita", "black beans")


def load_labels():
    return json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}


def save_labels(labels):
    tmp = LABELS.with_suffix(".tmp")
    tmp.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    os.replace(tmp, LABELS)


def serving_text(size):
    """'1' + '4 oz' -> '4 oz'; '2' + 'oz' -> '2 oz' (avoids '1 1 cup')."""
    amount, unit = str(size.get("amount") or "").strip(), str(size.get("unit") or "").strip()
    if not unit:
        return amount
    if unit[0].isdigit() and amount in ("", "1", "1.0"):
        return unit
    return f"{amount} {unit}".strip()


def page_data():
    photos = json.loads(MATCHES.read_text(encoding="utf-8"))["photos"]
    menu = json.loads(MENU.read_text(encoding="utf-8"))["items"]
    if BARS.exists():   # build-your-own stations (bar_items.py), selectable like menu items
        menu = menu + json.loads(BARS.read_text(encoding="utf-8"))["items"]
    if USDA_ITEMS.exists():   # listed after Gordon's items, so Gordon's value is used whenever it exists
        menu = menu + json.loads(USDA_ITEMS.read_text(encoding="utf-8"))["items"]
    return {
        "photos": [{"photo": p["photo"], "image": Path(p["photo"]).stem + ".jpg", "taken": p["taken"],
                    "meal": p["meal"], "suggested": [m["item"] for m in p["matches"]]} for p in photos],
        "menu": [{"name": i["clean_name"], "meals": i["meals"], "kcal": i["nutrients"]["energy_kcal"],
                  "fat": i["nutrients"]["fat_g"], "protein": i["nutrients"]["protein_g"],
                  "carbs": i["nutrients"]["carbohydrate_g"],
                  "serving": serving_text(i["serving_size"]),
                  "check": i["check_serving"],
                  "aka": "que rico" if any(w in i["clean_name"].lower() for w in QUE_RICO_FILLINGS) else ""}
                 for i in menu],
        "labels": load_labels(),
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/data":
            self.send(json.dumps(page_data()).encode("utf-8"), "application/json")
        elif self.path.startswith("/photos/"):
            name = Path(self.path[len("/photos/"):]).name           # no folder traversal
            path = PHOTOS / name
            if path.suffix == ".jpg" and path.exists():
                self.send(path.read_bytes(), "image/jpeg")
            else:
                self.send(b"not found", "text/plain", 404)
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        if self.path != "/api/label":
            self.send(b"not found", "text/plain", 404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        labels = load_labels()
        labels[body["photo"]] = {"status": body["status"], "items": body["items"],
                                 "suggested": body["suggested"], "note": body.get("note", ""),
                                 "saved": datetime.now().isoformat(timespec="seconds")}
        save_labels(labels)
        self.send(json.dumps({"saved": len(labels)}).encode("utf-8"), "application/json")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gordon Plate Check</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1b;--muted:#6b6a65;--line:#dedcd6;--accent:#2f6f4f;--accent-soft:#e3efe8;--warn:#a5521b;}
@media (prefers-color-scheme:dark){:root{--bg:#171716;--card:#222220;--ink:#ecebe7;--muted:#a3a29c;--line:#3a3936;--accent:#7cc49c;--accent-soft:#25362c;--warn:#e39a62;}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:2;flex-wrap:wrap}
header h1{font-size:16px;margin:0 8px 0 0}.bar{flex:1;min-width:120px;height:6px;background:var(--line);border-radius:3px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent)}
main{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(320px,1fr);gap:16px;padding:16px;max-width:1300px;margin:auto}
@media (max-width:820px){main{grid-template-columns:1fr}}
.photo{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px}.photo img{width:100%;max-height:78vh;object-fit:contain;display:block;border-radius:6px}
.meta{color:var(--muted);font-size:13px;margin:6px 4px 0}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:12px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted);margin:0}
.chips{display:flex;flex-wrap:wrap;gap:6px}.chip{border:1px solid var(--line);background:transparent;color:var(--ink);border-radius:16px;padding:5px 10px;cursor:pointer;font:inherit;font-size:14px}
.chip.on{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:600}.chip small{color:var(--muted);font-weight:400}
input[type=search],textarea{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);font:inherit}
.results{max-height:180px;overflow:auto;border:1px solid var(--line);border-radius:8px}.results div{padding:6px 10px;cursor:pointer;border-bottom:1px solid var(--line)}.results div:hover{background:var(--accent-soft)}
.results small,.sel small{color:var(--muted)}
.sel{display:flex;flex-direction:column;gap:6px}.row{display:flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:8px;padding:6px 8px}.row .n{flex:1;min-width:0}
.approx{width:auto!important;padding:0 8px;font-size:12px!important;white-space:nowrap}.approx.on{background:var(--accent-soft)!important;color:var(--warn)!important;border-color:var(--warn)!important}
.row button,.step button{border:1px solid var(--line);background:var(--bg);color:var(--ink);border-radius:6px;width:28px;height:28px;cursor:pointer;font:inherit}
.step{display:flex;align-items:center;gap:4px}.step span{width:34px;text-align:center;font-variant-numeric:tabular-nums}
.total{font-variant-numeric:tabular-nums;color:var(--muted);font-size:14px}.warn{color:var(--warn)}
.actions{display:flex;gap:8px;flex-wrap:wrap}.actions button{padding:9px 14px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer;font:inherit}
.actions .primary{background:var(--accent);border-color:var(--accent);color:var(--card);font-weight:600}
.nav{display:flex;gap:6px;align-items:center}.nav button{padding:6px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.status{font-size:13px;color:var(--muted)}kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:12px}
</style></head><body>
<header><h1>Gordon plate check</h1><div class="nav"><button id="prev">&larr;</button><span id="pos"></span><button id="next">&rarr;</button>
<button id="jump">Next unchecked</button></div><div class="bar"><i id="prog"></i></div><span class="status" id="count"></span></header>
<main><section class="photo"><img id="img" alt="plate photo"><div class="meta" id="meta"></div></section>
<section class="panel">
<div><h2>Found by the model: click the ones on the plate</h2><div class="chips" id="sugg"></div></div>
<div><h2>Missing something? Search the Gordon menu</h2><input type="search" id="q" placeholder="e.g. rice, penne, salad bar ranch, que rico (Gordon first, then USDA)" autocomplete="off">
<label class="status"><input type="checkbox" id="allmeals"> include other meals</label><div class="results" id="res" hidden></div></div>
<div><h2>On this plate <small style="text-transform:none;letter-spacing:0">(click “exact” to mark an item as only a close match)</small></h2><div class="sel" id="sel"></div><div class="total" id="total"></div></div>
<div><h2>Note (optional)</h2><textarea id="note" rows="2" placeholder="e.g. salad bar items, drink not on menu"></textarea></div>
<div class="actions"><button class="primary" id="save">Save &amp; next <kbd>Enter</kbd></button><button id="unsure">Not sure / skip</button><button id="notgordon">Not Gordon food</button></div>
<div class="status" id="saved"></div></section></main>
<script>
let D, i = 0, chosen = [];
const $ = id => document.getElementById(id);
const menuBy = {};
async function init(){ D = await (await fetch('/api/data')).json(); D.menu.forEach(m => menuBy[m.name] = m);
  i = D.photos.findIndex(p => !D.labels[p.photo]); if (i < 0) i = 0; show(); }
function show(){ const p = D.photos[i]; const lab = D.labels[p.photo];
  $('img').src = '/photos/' + encodeURIComponent(p.image);
  $('meta').textContent = `${p.photo} · ${p.taken ? p.taken.replace(/:/, '-').replace(/:/, '-') : 'no date'} · ${p.meal || 'meal unknown'}` + (lab ? ` · saved as ${lab.status}` : '');
  chosen = lab ? lab.items.map(x => ({...x})) : []; $('note').value = lab ? (lab.note || '') : ''; $('q').value = ''; $('res').hidden = true;
  $('pos').textContent = `${i + 1} / ${D.photos.length}`; const done = Object.keys(D.labels).length;
  $('count').textContent = `${done} checked`; $('prog').style.width = (100 * done / D.photos.length) + '%'; render(); }
function has(n){ return chosen.some(c => c.item === n); }
function toggle(n){ if (has(n)) chosen = chosen.filter(c => c.item !== n); else chosen.push({item: n, servings: 1}); render(); }
function render(){ const p = D.photos[i];
  $('sugg').innerHTML = ''; p.suggested.forEach(n => { const m = menuBy[n] || {}; const b = document.createElement('button');
    b.className = 'chip' + (has(n) ? ' on' : ''); b.innerHTML = `${esc(n)} <small>${m.kcal != null ? Math.round(m.kcal) + ' kcal' : ''}</small>`;
    b.onclick = () => toggle(n); $('sugg').appendChild(b); });
  $('sel').innerHTML = ''; let t = {kcal: 0, fat: 0, protein: 0, carbs: 0}, flag = false;
  chosen.forEach(c => { const m = menuBy[c.item] || {}; ['kcal','fat','protein','carbs'].forEach(k => t[k] += (m[k] || 0) * c.servings); flag = flag || m.check;
    const r = document.createElement('div'); r.className = 'row';
    r.innerHTML = `<div class="n">${esc(c.item)}<br><small>per serving${m.serving ? ' (' + esc(m.serving) + ')' : ''}: ${Math.round(m.kcal)} kcal, ${m.fat} g fat${m.check ? ' · <span class=warn>menu values look wrong</span>' : ''}${p.suggested.includes(c.item) ? '' : ' · added by search'}</small></div>
      <button class="approx${c.approx ? ' on' : ''}" title="the real item is not on today's menu; this is the closest one">${c.approx ? '&asymp; close match' : 'exact'}</button>
      <div class="step"><button>&minus;</button><span>${c.servings}</span><button>+</button></div><button title="remove">&times;</button>`;
    const [approx, minus, plus, rm] = r.querySelectorAll('button');
    approx.onclick = () => { c.approx = !c.approx; render(); };
    minus.onclick = () => { c.servings = Math.max(0.5, c.servings - 0.5); render(); };
    plus.onclick = () => { c.servings = c.servings + 0.5; render(); };
    rm.onclick = () => toggle(c.item); $('sel').appendChild(r); });
  $('total').innerHTML = chosen.length ? `Menu estimate: ${Math.round(t.kcal)} kcal · protein ${t.protein.toFixed(1)} g · carbs ${t.carbs.toFixed(1)} g · fat ${t.fat.toFixed(1)} g` + (flag ? ' <span class=warn>(includes a doubtful menu entry)</span>' : '') : 'Nothing selected yet.'; }
function esc(s){ return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
$('q').oninput = () => { const q = $('q').value.trim().toLowerCase(); const p = D.photos[i];
  if (!q) { $('res').hidden = true; return; }
  const words = q.split(/\s+/); const hits = D.menu.filter(m => words.every(w => (m.name + ' ' + m.aka).toLowerCase().includes(w)) &&
      ($('allmeals').checked || !p.meal || m.meals.includes(p.meal))).slice(0, 60);
  $('res').innerHTML = hits.length ? '' : '<div>No match. Try another word, or tick “include other meals”.</div>';
  hits.forEach(m => { const d = document.createElement('div'); d.innerHTML = `${esc(m.name)} <small>${Math.round(m.kcal)} kcal · ${m.fat} g fat</small>`;
    d.onclick = () => { if (!has(m.name)) toggle(m.name); $('q').value = ''; $('res').hidden = true; $('q').focus(); }; $('res').appendChild(d); });
  $('res').hidden = false; };
$('allmeals').onchange = () => $('q').oninput();
async function save(status){ const p = D.photos[i];
  const body = {photo: p.photo, status, items: status === 'confirmed' ? chosen : [], suggested: p.suggested, note: $('note').value};
  if (status === 'confirmed' && !chosen.length) { $('saved').textContent = 'Select at least one item, or use “Not sure / skip”.'; return; }
  const r = await fetch('/api/label', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!r.ok) { $('saved').textContent = 'Could not save. Is the portal still running?'; return; }
  D.labels[p.photo] = {...body, saved: new Date().toISOString()}; $('saved').textContent = `Saved ${p.photo}.`;
  if (i < D.photos.length - 1) i++; show(); }
$('save').onclick = () => save('confirmed'); $('unsure').onclick = () => save('unsure'); $('notgordon').onclick = () => save('not_gordon');
$('prev').onclick = () => { if (i > 0) { i--; show(); } }; $('next').onclick = () => { if (i < D.photos.length - 1) { i++; show(); } };
$('jump').onclick = () => { const j = D.photos.findIndex((p, k) => k > i && !D.labels[p.photo]); if (j >= 0) { i = j; show(); } };
document.addEventListener('keydown', e => { if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'Enter') save('confirmed'); if (e.key === 'ArrowLeft') $('prev').onclick(); if (e.key === 'ArrowRight') $('next').onclick(); });
init();
</script></body></html>"""


if __name__ == "__main__":
    if not MATCHES.exists():
        sys.exit("Run gordon_photo_matching.py first.")
    print(f"Gordon plate check: http://127.0.0.1:{PORT}  (answers saved to {LABELS}; Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
