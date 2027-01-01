"""
SAM 3 demo in the browser (local only, no extra packages needed).

Usage:
    python sam3_app.py                          # then open http://127.0.0.1:7860
    python sam3_app.py --samples E:\\sam3_data   # also list the media files in a folder

The page is only reachable from this computer. All GPU work runs in one worker
thread, one request at a time, and only one model (image or video) is loaded.
"""
import argparse
import gc
import json
import os
import queue
import re
import shutil
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import torch
from PIL import Image, ImageOps

import sam3_image_demo as image_demo
import sam3_video_demo as video_demo
from sam3_video_demo import OOM_HELP, DemoError, safe_name

try:                                # optional: iPhone photos (pip install pillow-heif)
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC = {".heic", ".heif"}
except ImportError:
    HEIC = set()

TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".jfif": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp",
         ".webp": "image/webp", ".mp4": "video/mp4", ".mov": "video/quicktime",
         ".avi": "video/x-msvideo", ".mkv": "video/x-matroska", ".webm": "video/webm"}
CONVERT = {".avif", ".gif", ".tif", ".tiff"} | HEIC     # photos saved as JPEG on upload
ACCEPT = {k: ",".join(e for e, m in TYPES.items() if m.startswith(k)) for k in ("image", "video")}
ACCEPT["image"] += "," + ",".join(sorted(CONVERT))
MAX_UPLOAD = 500 * 1024**2


def kind_of(name):
    mime = TYPES.get(os.path.splitext(name)[1].lower(), "")
    return mime.split("/")[0] or None


class Worker:
    """Owns the GPU: loads one model at a time and runs one job at a time."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.kind = self.model = None
        self.jobs = queue.Queue()
        self.lock = threading.Lock()
        self.status = dict(state="idle", message="Ready", progress=None, result=None)
        # One dedicated thread, because the video model switches on bfloat16
        # autocast only for the thread that loads it.
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, job):
        with self.lock:
            if self.status["state"] == "running":
                return False
            self.status = dict(state="running", message="Starting...", progress=None, result=None)
        self.jobs.put(job)
        return True

    def _set(self, **changes):
        with self.lock:
            self.status = {**self.status, **changes}

    def _unload(self):
        if self.kind == "video":
            self.model.shutdown()
        self.kind = self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def _get_model(self, kind):
        if self.kind != kind:
            self._set(message=f"Loading the SAM 3 {kind} model (only needed once per tab)...")
            self._unload()
            self.model = (image_demo.load_image_model if kind == "image"
                          else video_demo.load_video_predictor)()
            self.kind = kind
        return self.model

    def _loop(self):
        while True:
            job = self.jobs.get()
            error = None
            try:
                result = (self._image if job["kind"] == "image" else self._video)(job)
                self._set(state="done", message="Done", progress=None, result=result)
            except DemoError as e:
                error = str(e).replace(job["path"], "the chosen file")
            except torch.OutOfMemoryError:
                error = OOM_HELP
            except Exception as e:
                traceback.print_exc()
                error = f"Unexpected error: {type(e).__name__}. See the terminal for details."
            if error:
                gc.collect()
                torch.cuda.empty_cache()
                self._set(state="error", message=error, progress=None)

    def _out(self, prompt, ext):
        return os.path.join(self.out_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{safe_name(prompt)}{ext}")

    def _image(self, job):
        frame = image_demo.read_image(job["path"])
        processor = self._get_model("image")
        self._set(message="Segmenting...")
        encode_s, (r,) = image_demo.segment_prompts(processor, frame, [job["prompt"]])
        out = self._out(job["prompt"], ".png")
        image_demo.save_png(out, image_demo.draw_results(frame, r))
        n = len(r["scores"])
        return dict(kind="image", url="/out/" + os.path.basename(out), empty=n == 0,
                    stats=[["Objects found", n], ["Time", f"{encode_s + r['seconds']:.2f} s"]])

    def _progress(self, done, total):
        # SAM 3 watches the first 15 frames before it confirms an object
        self._set(message=f"Tracking: frame {done} of {total}" if done
                  else "Tracking: confirming objects in the first frames...",
                  progress=done / total if done else None)

    def _video(self, job):
        predictor = self._get_model("video")
        self._set(message="Preparing frames...")
        out = self._out(job["prompt"], ".mp4")
        s = video_demo.track_video(
            predictor, job["path"], job["prompt"], out, seconds=job["seconds"], fps=job["fps"],
            progress=self._progress)
        return dict(kind="video", url="/out/" + os.path.basename(out), empty=s["objects_total"] == 0,
                    stats=[["Objects tracked", s["objects_total"]], ["Frames", s["frames"]],
                           ["Time per frame", f"{s['ms_per_frame'] / 1000:.2f} s"],
                           ["Peak VRAM", f"{s['peak_vram_gb']:.1f} GB"]])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    worker = samples = uploads = out_dir = port = None      # set in main()

    def log_message(self, *args):
        pass

    def _local(self):
        """Only accept requests made by our own page (blocks other web sites)."""
        hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (origin is None or urlparse(origin).netloc in hosts):
            return True
        self.close_connection = True
        self._log("blocked", "Host", self.headers.get("Host"), "Origin", origin)
        self._json(dict(error="forbidden"), 403)
        return False

    def _send(self, body, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code=200):
        self._send(json.dumps(data).encode(), "application/json", code)

    def _resolve(self, url_path):
        """Map /out/, /upload/ or /sample/ + file name to a real file, or None."""
        folder, _, name = unquote(url_path).lstrip("/").partition("/")
        root = {"out": self.out_dir, "upload": self.uploads, "sample": self.samples}.get(folder)
        if not root or name not in os.listdir(root) or not kind_of(name):
            return None
        return os.path.join(root, name)

    def do_GET(self):
        if not self._local():
            return
        path = urlparse(self.path).path
        if path == "/":
            self._send(PAGE.replace("__ACCEPT__", json.dumps(ACCEPT)).encode(), "text/html; charset=utf-8")
        elif path == "/api/status":
            self._json(self.worker.status)
        elif path == "/api/samples":
            names = sorted(os.listdir(self.samples)) if self.samples else []
            self._json([dict(name=n, kind=kind_of(n)) for n in names if kind_of(n)])
        else:
            file = self._resolve(path)
            if file:
                self._file(file)
            else:
                self._json(dict(error="not found"), 404)

    def _file(self, file):
        size = os.path.getsize(file)
        start, end, code = 0, size - 1, 200
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if m and int(m[1]) < size:              # needed to seek in a video
            start, end, code = int(m[1]), min(int(m[2] or end), end), 206
        self.send_response(code)
        self.send_header("Content-Type", TYPES[os.path.splitext(file)[1].lower()])
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(file, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0 and (chunk := f.read(min(left, 1 << 20))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except ConnectionError:
            self.close_connection = True        # the browser stopped loading; normal for video

    def _log(self, *parts):
        """Add a line to app_log.txt (file type and size only, no file names)."""
        try:
            with open(os.path.join(self.out_dir, "app_log.txt"), "a", encoding="utf-8") as f:
                f.write(" | ".join([time.strftime("%Y-%m-%d %H:%M:%S"), *map(str, parts)]) + "\n")
        except OSError:
            pass

    def _upload(self, name, length):
        start = (os.path.splitext(name)[1].lower() or "no extension", f"{length} bytes")
        self._log("upload started", *start)
        try:
            self._receive(name, length)
            self._log("upload answered", *start)
        except Exception as e:
            self._log("upload crashed", *start, type(e).__name__, e)
            raise

    def _receive(self, name, length):
        ext = os.path.splitext(name)[1].lower()
        ok = (kind_of(name) or ext in CONVERT) and 0 < length <= MAX_UPLOAD
        os.makedirs(self.uploads, exist_ok=True)
        stored = os.path.join(self.uploads, f"{time.time_ns()}{ext}") if ok else os.devnull
        # Always read the whole body. If we answer and close too early, the browser
        # only sees a broken connection and cannot show our error message.
        with open(stored, "wb") as f:
            while length > 0 and (chunk := self.rfile.read(min(length, 1 << 20))):
                f.write(chunk)
                length -= len(chunk)
        if not ok:
            self._log("not supported", ext)
            return self._json(dict(error=f"{ext or 'This file type'} is not supported. Use a photo (jpg, png, "
                                         f"webp, avif{', heic' if HEIC else ''}) or a video (mp4, mov) up to 500 MB."), 400)
        if ext in CONVERT:
            jpg = os.path.splitext(stored)[0] + ".jpg"
            try:
                with Image.open(stored) as im:
                    ImageOps.exif_transpose(im).convert("RGB").save(jpg, quality=95)
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                self._log("cannot decode", ext, type(e).__name__)
                return self._json(dict(error="Cannot read this photo. Save it as jpg or png and try again."), 400)
            stored = jpg
        return self._json(dict(url="/upload/" + os.path.basename(stored)))

    def do_POST(self):
        if not self._local():
            return
        url = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        if url.path == "/api/upload":
            return self._upload(os.path.basename(parse_qs(url.query).get("name", [""])[0]), length)
        if url.path == "/api/run":
            try:
                req = json.loads(self.rfile.read(min(length, 10000)))
                job = dict(kind=req["kind"], prompt=str(req["prompt"]).strip()[:100],
                           path=self._resolve(str(req["file"])),
                           seconds=min(max(float(req.get("seconds", 5)), 1), 30),
                           fps=min(max(float(req.get("fps", 10)), 1), 30))
            except (ValueError, KeyError, TypeError):
                return self._json(dict(error="Bad request"), 400)
            if not job["path"] or kind_of(job["path"]) != job["kind"]:
                return self._json(dict(error=f"Choose a {'photo' if job['kind'] == 'image' else 'video'} first."), 400)
            if not job["prompt"]:
                return self._json(dict(error='Type a prompt first, for example "person".'), 400)
            if not self.worker.submit(job):
                return self._json(dict(error="Still working on the previous request. Please wait."), 409)
            return self._json(dict(ok=True))
        self._json(dict(error="not found"), 404)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SAM 3 Demo</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--ink:#14213d;--muted:#5b6478;--line:#d5dae3;--accent:#0b63ce;--bg:#f4f6fa}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:20px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:1560px;margin:0 auto;padding:22px 32px}
header{display:flex;align-items:center;gap:32px;flex-wrap:wrap;margin-bottom:16px}
h1{font-size:34px;margin:0}
button,input,select{font:inherit;color:inherit}
:focus-visible{outline:3px solid #ffb703;outline-offset:2px}
.tabs{display:flex;border:2px solid var(--ink);border-radius:10px;overflow:hidden}
.tabs button{border:0;background:#fff;padding:8px 30px;font-weight:600;cursor:pointer}
.tabs button[aria-selected=true]{background:var(--ink);color:#fff}
.controls{display:flex;gap:16px;align-items:flex-end;flex-wrap:wrap;background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 20px}
label{display:block;font-size:17px;color:var(--muted);margin-bottom:4px}
input[type=text],select,.pick{height:52px;border:2px solid var(--line);border-radius:8px;background:#fff;padding:0 14px}
.grow{flex:1;min-width:280px}.grow input{width:100%;font-size:26px;font-weight:600}
.pick{display:flex;align-items:center;cursor:pointer;color:var(--ink);font-size:20px;margin:0;max-width:300px;white-space:nowrap;overflow:hidden}
.pick:focus-within{outline:3px solid #ffb703}
#file{position:absolute;opacity:0;width:1px;height:1px}
#run{height:52px;border:0;border-radius:8px;background:var(--accent);color:#fff;font-weight:700;padding:0 44px;font-size:24px;cursor:pointer}
button:disabled{opacity:.5;cursor:default!important}
#msg{min-height:60px;padding:14px 4px 10px;font-size:22px}
#msg.error{color:#b00020;font-weight:600}
progress{width:100%;height:14px;display:block;margin-top:6px;accent-color:var(--accent)}
.stats{display:flex;gap:44px;flex-wrap:wrap}.stats b{font-size:32px;margin-right:10px}.stats span{color:var(--muted)}
.panels{display:grid;grid-template-columns:1fr 1fr;gap:20px}
figure{margin:0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:12px}
figcaption{font-weight:600;font-size:22px;margin-bottom:8px}
.view{height:calc(100vh - 385px);min-height:320px;display:flex;align-items:center;justify-content:center;background:#e9edf4;border-radius:6px;color:var(--muted);text-align:center}
.view img,.view video{max-width:100%;max-height:100%;width:100%;height:100%;object-fit:contain}
[hidden]{display:none!important}
@media(max-width:900px){.panels{grid-template-columns:1fr}}
</style></head><body><main>
<header><h1>SAM 3: Segment Anything with Concepts</h1>
<div class="tabs" role="tablist"><button role="tab" id="tab-image">Image</button><button role="tab" id="tab-video">Video</button></div></header>
<div class="controls">
<div><label id="flabel" for="file"></label><label class="pick" for="file" id="fname"></label><input type="file" id="file"></div>
<div id="sbox"><label for="sample">or a sample</label><select id="sample"></select></div>
<div class="grow"><label for="prompt">Text prompt</label><input type="text" id="prompt" maxlength="100" placeholder="person" autocomplete="off" spellcheck="false"></div>
<div class="v"><label for="seconds">Length</label><select id="seconds"><option value="2">2 s</option><option value="5" selected>5 s</option><option value="10">10 s</option><option value="20">20 s</option></select></div>
<div class="v"><label for="fps">Frames/s</label><select id="fps"><option>5</option><option selected>10</option><option>15</option></select></div>
<button id="run">Run</button></div>
<div id="msg" role="status" aria-live="polite"></div>
<div class="panels"><figure><figcaption>Original</figcaption><div class="view" id="left"></div></figure>
<figure><figcaption id="rcap">Result</figcaption><div class="view" id="right"></div></figure></div>
</main><script>
const $=id=>document.getElementById(id);let samples=[],busy=false;
const tabs={image:{file:null,name:"",prompt:"",msg:null,result:null},video:{file:null,name:"",prompt:"",msg:null,result:null}};
const ACCEPT=__ACCEPT__;
let tab="image";
function el(t,p={},...kids){const e=Object.assign(document.createElement(t),p);e.append(...kids);return e}
function media(kind,url,auto){
  if(kind==="image")return el("img",{src:url,alt:""});
  const v=el("video",{src:url,controls:true,loop:true,muted:true,autoplay:auto});
  v.onerror=()=>v.replaceWith("This browser cannot preview the file, but it can still be processed.");return v}
function showMsg(){const m=tabs[tab].msg,box=$("msg");box.className=m&&m.error?"error":"";box.replaceChildren();
  if(!m)return;
  if(m.stats){box.append(el("div",{className:"stats"},...m.stats.map(([k,v])=>el("div",{},el("b",{textContent:v}),el("span",{textContent:k})))));return}
  box.append(m.text);
  if(m.running){const p=el("progress");if(m.progress!=null)p.value=m.progress;box.append(p)}}
function showRight(){const r=tabs[tab].result;$("rcap").textContent=r?`Result: "${r.prompt}"`:"Result";
  $("right").replaceChildren(r?media(tab,r.url,true):"The result will appear here")}
function showLeft(){const t=tabs[tab];$("left").replaceChildren(t.file?media(tab,t.file,false):"Choose a "+(tab==="image"?"photo":"video")+" to start");
  $("fname").textContent=t.file&&t.file.startsWith("/upload/")?t.name:"Choose file…"}
function select(k){tabs[tab].prompt=$("prompt").value;tab=k;const t=tabs[k];
  for(const n of ["image","video"])$("tab-"+n).setAttribute("aria-selected",n===k);
  document.querySelectorAll(".v").forEach(e=>e.hidden=k!=="video");
  $("flabel").textContent=k==="image"?"Photo":"Video";$("file").accept=ACCEPT[k];$("file").value="";$("prompt").value=t.prompt;
  const s=samples.filter(x=>x.kind===k);$("sbox").hidden=!s.length;
  $("sample").replaceChildren(el("option",{value:"",textContent:"Select…"}),...s.map(x=>el("option",{value:x.name,textContent:x.name})));
  $("sample").value=t.file&&t.file.startsWith("/sample/")?t.name:"";showLeft();showRight();showMsg()}
function setFile(k,url,name){Object.assign(tabs[k],{file:url,name,result:null,msg:null});if(k===tab){showLeft();showRight();showMsg()}}
function fail(k,text){tabs[k].msg={error:true,text};if(k===tab)showMsg()}
$("file").onchange=async()=>{const f=$("file").files[0],k=tab;if(!f)return;
  try{await f.slice(0,1).arrayBuffer()}catch(e){return fail(k,`The browser cannot read this file (${e.name}). Copy it to a folder on this computer first.`)}
  try{const r=await fetch("/api/upload?name="+encodeURIComponent(f.name),{method:"POST",body:f}),d=await r.json();
    if(r.ok){setFile(k,d.url,f.name);$("sample").value=""}else fail(k,d.error)}
  catch(e){fail(k,`Upload failed (${e.name}: ${e.message}). Is the program still running in the terminal?`)}};
$("sample").onchange=()=>{const n=$("sample").value;if(n)setFile(tab,"/sample/"+encodeURIComponent(n),n)};
$("prompt").onkeydown=e=>{if(e.key==="Enter"&&!busy)$("run").click()};
$("run").onclick=async()=>{const k=tab,t=tabs[k],prompt=$("prompt").value.trim();
  if(!t.file)return fail(k,"Choose a "+(k==="image"?"photo":"video")+" first.");
  if(!prompt)return fail(k,'Type a prompt first, for example "person".');
  busy=true;$("run").disabled=true;t.result=null;t.msg={text:"Starting...",running:true};showRight();showMsg();
  try{let r=await fetch("/api/run",{method:"POST",body:JSON.stringify({kind:k,file:t.file,prompt,seconds:+$("seconds").value,fps:+$("fps").value})});
    if(!r.ok)fail(k,(await r.json()).error);
    else for(;;){await new Promise(s=>setTimeout(s,300));const s=await(await fetch("/api/status")).json();
      if(s.state==="running"){t.msg={text:s.message,running:true,progress:s.progress};if(k===tab)showMsg();continue}
      if(s.state==="error")fail(k,s.message);
      else{t.result={url:s.result.url,prompt};
        t.msg=s.result.empty?{text:`No objects found for "${prompt}". SAM 3 reports nothing when the concept is not there.`}:{stats:s.result.stats};
        if(k===tab){showMsg();showRight()}}
      break}}
  catch{fail(k,"Lost the connection. Is the program still running in the terminal?")}
  busy=false;$("run").disabled=false};
$("tab-image").onclick=()=>select("image");$("tab-video").onclick=()=>select("video");
fetch("/api/samples").then(r=>r.json()).then(s=>{samples=s;select(tab)});select("image");
</script></body></html>"""


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows the default (True) lets a second copy share the port without an
    # error, and the browser may then still talk to the old copy.
    allow_reuse_address = os.name != "nt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=None, help="folder with photos / videos to offer in the page")
    ap.add_argument("--out-dir", default=os.path.join("outputs", "app"), help="folder for the results")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args()
    if args.samples and not os.path.isdir(args.samples):
        print(f"[warning] sample folder not found, ignoring it: {args.samples}")
        args.samples = None
    os.makedirs(args.out_dir, exist_ok=True)

    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(f"[error] The demo is already running (port {args.port} is in use). Press Ctrl+C in its "
                         f"PowerShell window first, or add --port {args.port + 1}")
    Handler.out_dir, Handler.samples, Handler.port = args.out_dir, args.samples, args.port
    Handler.uploads = tempfile.mkdtemp(prefix="sam3_uploads_")
    Handler.worker = Worker(args.out_dir)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[info] SAM 3 demo is running at {url}  (press Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(Handler.uploads, ignore_errors=True)


if __name__ == "__main__":
    main()
