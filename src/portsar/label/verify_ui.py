"""Local, dependency-free web UI for verifying vessel candidates (stdlib http.server + PIL).

    uv run python -m portsar.label.verify_ui --manifest data/verify/<set> [--port 8765]

then open http://127.0.0.1:8765 . Annotations are appended to <manifest>/annotations.jsonl (one line
per saved tile; the last line for a seq wins), so stopping and restarting resumes where you left off.

Protocol (shown on the page): judge only what is visible in the radar image. Each circle is a
candidate of unknown origin. Click a circle to cycle: vessel -> not a vessel -> unsure -> vessel.
Shift-click on water to add a vessel the circles missed; click an added point to remove it.
Keys: Enter = save and next, B = back, V = VV/VH, C = hide circles while looking.
Binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SCALE = 5      # tile pixels -> screen pixels
CTX = 384      # context window (tile pixels) around the tile

PAGE = """<!doctype html><html><head><meta charset=utf-8><title>PortSAR verification</title><style>
body{font:14px system-ui;margin:12px;background:#111;color:#ddd}#wrap{display:flex;gap:16px}
#tile{position:relative;width:640px;height:640px;cursor:crosshair}#tile img{width:640px;height:640px;image-rendering:pixelated}
svg{position:absolute;left:0;top:0}#ctx{width:420px;height:420px}button{font-size:14px;margin-right:6px}
.k{color:#8cf}#help{max-width:420px;line-height:1.45}</style></head><body>
<div><b>PortSAR vessel verification</b> &nbsp; <span id=prog></span> &nbsp; <span id=info></span></div>
<div id=wrap><div id=tile><img id=im><svg id=sv width=640 height=640></svg></div>
<div><img id=ctx><div id=help><p>Judge only what you see in the radar image. Circles are candidates of
unknown origin.</p><p><span style=color:#3f6>green</span> vessel &middot; <span style=color:#f44>red</span>
not a vessel &middot; <span style=color:#fc3>yellow</span> unsure &middot; <span style=color:#3cf>blue</span>
added by you &middot; white = not yet judged.</p><p>Click circle: cycle state. Shift-click: add a missed
vessel (click it again to remove). A vessel is a compact bright return on water or alongside a quay;
cranes, quay edges, buoys, platforms and land are <i>not</i> vessels. If two circles sit on the same vessel, mark the one nearer its centre as vessel and the other as not a vessel.</p><p><span class=k>Enter</span> save
&amp; next &middot; <span class=k>B</span> back &middot; <span class=k>V</span> VV/VH &middot;
<span class=k>C</span> hide circles &middot; <span class=k>A</span> mark all unjudged as vessel (use only after
looking at each)</p><button onclick=save()>Save &amp; next</button><button onclick=back()>Back</button></div></div></div>
<script>
let T=null,band='vv',hide=false,S=5;
async function load(seq){const r=await fetch('/api/tile'+(seq===undefined?'':'?seq='+seq));T=await r.json();
 if(T.done){document.body.innerHTML='<h2>All tiles done. Thank you.</h2>';return}
 for(const c of T.cands) if(c.state===undefined) c.state=null; draw();}
function draw(){document.getElementById('im').src='/img/'+T.seq+'?band='+band;
 document.getElementById('ctx').src='/ctx/'+T.seq+'?band='+band;
 document.getElementById('prog').textContent=T.n_done+' / '+T.n_total+' saved';
 document.getElementById('info').textContent='tile '+(T.seq+1)+' ['+band.toUpperCase()+']';
 const col={null:'#fff',1:'#3f6',0:'#f44',2:'#fc3'};let s='';
 if(!hide){for(const c of T.cands) s+=`<circle data-id="${c.id}" cx="${(c.c+.5)*S}" cy="${(c.r+.5)*S}" r=13 fill=none stroke="${col[c.state]}" stroke-width=2.5 />`;
 T.added.forEach((a,i)=>s+=`<circle data-add="${i}" cx="${(a.c+.5)*S}" cy="${(a.r+.5)*S}" r=10 fill=none stroke="#3cf" stroke-width=2.5 stroke-dasharray="4 3"/>`);}
 document.getElementById('sv').innerHTML=s;}
document.getElementById('sv').addEventListener('click',e=>{const t=e.target;
 if(t.dataset.id){const c=T.cands.find(x=>x.id===t.dataset.id);c.state=c.state===null?1:c.state===1?0:c.state===0?2:1;draw();return}
 if(t.dataset.add!==undefined){T.added.splice(+t.dataset.add,1);draw();return}
 if(e.shiftKey){const b=document.getElementById('sv').getBoundingClientRect();
  T.added.push({r:(e.clientY-b.top)/S-.5,c:(e.clientX-b.left)/S-.5});draw();}});
async function save(){const un=T.cands.filter(c=>c.state===null).length;
 if(un){alert(un+' circle(s) not judged yet');return}
 await fetch('/api/save',{method:'POST',body:JSON.stringify({seq:T.seq,tile_id:T.tile_id,
  cands:T.cands.map(c=>({id:c.id,state:c.state})),added:T.added})});load();}
function back(){if(T.seq>0) load(T.seq-1)}
document.addEventListener('keydown',e=>{if(e.key==='Enter')save();else if(e.key==='b')back();
 else if(e.key==='v'){band=band==='vv'?'vh':'vv';draw()}else if(e.key==='c'){hide=!hide;draw()}
 else if(e.key==='a'){for(const c of T.cands) if(c.state===null) c.state=1;draw()}});
load();
</script></body></html>"""


class Store:
    def __init__(self, d: Path):
        self.d = d
        self.tiles = pd.read_parquet(d / "tiles.parquet").sort_values("seq").reset_index(drop=True)
        self.cands = pd.read_parquet(d / "candidates.parquet")
        self.by_tile = {k: g for k, g in self.cands.groupby("tile_id")}
        self.ann_path = d / "annotations.jsonl"
        self.ann: dict[int, dict] = {}
        if self.ann_path.exists():
            for line in self.ann_path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.ann[r["seq"]] = r
        self.lock = threading.Lock()
        self._chips: dict = {}

    def tile(self, seq: int | None) -> dict:
        if seq is None:
            todo = [s for s in self.tiles.seq if s not in self.ann]
            if not todo:
                return {"done": True}
            seq = int(todo[0])
        t = self.tiles.iloc[seq]
        prev = self.ann.get(seq, {})
        st = {c["id"]: c["state"] for c in prev.get("cands", [])}
        g = self.by_tile.get(t.tile_id, self.cands.iloc[:0])
        return {"seq": int(seq), "tile_id": t.tile_id, "n_done": len(self.ann), "n_total": len(self.tiles),
                "cands": [{"id": r.cand_id, "r": float(r.r), "c": float(r.c), "state": st.get(r.cand_id)}
                          for r in g.itertuples()],
                "added": prev.get("added", [])}

    def save(self, rec: dict) -> None:
        with self.lock:
            tid = self.tiles.iloc[rec["seq"]].tile_id  # trust the manifest, not the client
            want = set(self.by_tile[tid].cand_id) if tid in self.by_tile else set()
            got = {c["id"] for c in rec["cands"]}
            if got != want or any(c["state"] not in (0, 1, 2) for c in rec["cands"]):
                raise ValueError("every candidate of the tile must be judged exactly once (0/1/2)")
            rec["tile_id"] = tid
            self.ann[rec["seq"]] = rec
            with open(self.ann_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def _read(self, chip: str, band: int, r0: int, c0: int, size: int) -> np.ndarray:
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(chip) as src:
            a = src.read(band, window=Window(c0, r0, size, size), boundless=True, fill_value=-32768)
        return a

    def png(self, seq: int, band: str, ctx: bool) -> bytes:
        t = self.tiles.iloc[seq]
        b = 1 if band == "vv" else 2
        if ctx:
            r0, c0 = t.row0 - (CTX - 128) // 2, t.col0 - (CTX - 128) // 2
            a = self._read(t.chip, b, r0, c0, CTX)
        else:
            a = self._read(t.chip, b, t.row0, t.col0, 128)
        v = a.astype(float) / 100.0
        ok = a != -32768
        lo, hi = (-25.0, 5.0) if band == "vv" else (-32.0, -5.0)
        g = np.clip((v - lo) / (hi - lo), 0, 1) ** 0.8
        g = np.where(ok, g, 0.0)
        im = Image.fromarray((g * 255).astype(np.uint8))
        if ctx:
            im = im.convert("RGB")
            o = (CTX - 128) // 2
            ImageDraw.Draw(im).rectangle([o, o, o + 127, o + 127], outline=(0, 200, 255))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()


def make_handler(store: Store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/":
                    return self._send(PAGE.encode(), "text/html; charset=utf-8")
                if u.path == "/api/tile":
                    seq = int(q["seq"][0]) if "seq" in q else None
                    return self._send(json.dumps(store.tile(seq)).encode(), "application/json")
                if u.path.startswith(("/img/", "/ctx/")):
                    seq = int(u.path.split("/")[2])
                    band = q.get("band", ["vv"])[0]
                    return self._send(store.png(seq, band, u.path.startswith("/ctx/")), "image/png")
            except (KeyError, ValueError, IndexError) as e:
                return self._send(str(e).encode(), "text/plain", 400)
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if self.path != "/api/save":
                return self._send(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                rec = json.loads(self.rfile.read(n))
                rec = {"seq": int(rec["seq"]),
                       "cands": [{"id": str(c["id"]), "state": int(c["state"])} for c in rec["cands"]],
                       "added": [{"r": float(p["r"]), "c": float(p["c"])} for p in rec.get("added", [])]}
                store.save(rec)
            except (KeyError, ValueError, TypeError, IndexError) as e:
                return self._send(str(e).encode(), "text/plain", 400)
            self._send(b"ok", "text/plain")

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    store = Store(Path(a.manifest))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    print(f"open http://127.0.0.1:{a.port}  ({len(store.ann)}/{len(store.tiles)} tiles saved)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
