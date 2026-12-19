"""Web demo:  uvicorn app:app --port 8000   then open http://127.0.0.1:8000
Choose the model with   CKPT=runs/bilstm_f10/best.pt   and the site name with   APP_NAME=MyName"""
import base64
import io
import os
import tempfile

import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

import faces
from faces import extract_face_frames
from model import load_checkpoint
from predict import analyse

APP_NAME = os.environ.get("APP_NAME", "DeepGuard")      # <- change the name shown in the logo here
TAGLINE = "Deepfake video detector"

app = FastAPI(title=APP_NAME)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, cfg = load_checkpoint(os.environ.get("CKPT", "runs/bilstm_f10/best.pt"), dev)

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__NAME__ - __TAGLINE__</title>
<style>
  :root{
    --bg:#eef2f7; --card:#ffffff; --ink:#0f172a; --muted:#475569; --line:#cbd5e1;
    --primary:#1d4ed8; --primary-dark:#1e40af; --real:#15803d; --fake:#b91c1c; --warn:#b45309;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:Segoe UI,Roboto,Helvetica,Arial,sans-serif;line-height:1.45}
  header{background:var(--card);border-bottom:1px solid var(--line);padding:18px 16px;display:flex;justify-content:center}
  .logo{display:flex;align-items:center;gap:12px}
  .logo svg{width:46px;height:46px;flex:none}
  .logo .name{font-size:28px;font-weight:800;letter-spacing:.5px;color:var(--primary)}
  .logo .tag{font-size:13px;color:var(--muted);margin-top:-2px}
  main{max-width:760px;margin:24px auto;padding:0 16px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:22px;margin-bottom:18px}
  h2{margin:0 0 6px;font-size:20px}
  p.hint{margin:0 0 16px;color:var(--muted);font-size:15px}
  .drop{border:2px dashed var(--line);border-radius:10px;padding:26px 14px;text-align:center;background:#f8fafc;cursor:pointer}
  .drop.over{border-color:var(--primary);background:#eff6ff}
  .drop strong{display:block;font-size:17px;margin-bottom:4px}
  .drop span{color:var(--muted);font-size:14px}
  video{width:100%;max-height:340px;border-radius:8px;background:#000;margin-top:14px;display:none}
  .fileinfo{margin-top:10px;font-size:14px;color:var(--muted);display:none}
  .row{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
  button{font:inherit;font-weight:700;border:0;border-radius:8px;padding:12px 22px;cursor:pointer;color:#fff}
  button:focus-visible{outline:3px solid #93c5fd;outline-offset:2px}
  #upload{background:var(--primary)} #upload:hover{background:var(--primary-dark)}
  #analyze{background:var(--real)} #analyze:hover:not(:disabled){background:#166534}
  #cancel{background:#fff;color:var(--fake);border:2px solid var(--fake)} #cancel:hover:not(:disabled){background:#fef2f2}
  button:disabled{background:#cbd5e1;color:#64748b;border-color:#cbd5e1;cursor:not-allowed}
  #status{display:none;align-items:center;gap:10px;margin-top:16px;font-weight:600;color:var(--primary)}
  .spinner{width:20px;height:20px;border:3px solid #bfdbfe;border-top-color:var(--primary);border-radius:50%;animation:spin 1s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  .msg{display:none;margin-top:16px;padding:12px 14px;border-radius:8px;font-size:15px}
  .msg.error{background:#fef2f2;border:1px solid #fecaca;color:#7f1d1d}
  .msg.info{background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a}
  #result{display:none}
  .verdict{display:inline-block;color:#fff;font-weight:800;font-size:30px;padding:8px 28px;border-radius:10px;letter-spacing:1px}
  .verdict.real{background:var(--real)} .verdict.fake{background:var(--fake)}
  .bar{height:16px;background:#e2e8f0;border-radius:8px;overflow:hidden;margin:16px 0 6px}
  .bar div{height:100%;background:var(--fake)}
  .scale{display:flex;justify-content:space-between;font-size:13px;color:var(--muted)}
  .stats{margin-top:12px;font-size:16px}
  .heat{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
  .heat img{width:calc(33.33% - 6px);border-radius:6px;border:1px solid var(--line)}
  @media(max-width:520px){.heat img{width:calc(50% - 4px)} button{width:100%}}
  .note{font-size:13px;color:var(--muted);margin-top:14px}
  footer{text-align:center;color:var(--muted);font-size:13px;padding:6px 16px 28px}
</style></head>
<body>
<header>
  <div class="logo" aria-label="__NAME__ logo">
    <svg viewBox="0 0 48 48" aria-hidden="true">
      <path d="M24 3 6 10v13c0 11.2 7.7 18.8 18 22 10.3-3.2 18-10.8 18-22V10L24 3z" fill="#1d4ed8"/>
      <path d="M9 24c4-6.5 9-9.5 15-9.5S35 17.5 39 24c-4 6.5-9 9.5-15 9.5S13 30.5 9 24z" fill="#ffffff"/>
      <circle cx="24" cy="24" r="6.5" fill="#1d4ed8"/><circle cx="24" cy="24" r="2.6" fill="#ffffff"/>
    </svg>
    <div><div class="name">__NAME__</div><div class="tag">__TAGLINE__</div></div>
  </div>
</header>
<main>
  <section class="card">
    <h2>1. Upload a video</h2>
    <p class="hint">Use a short clip (3 to 10 seconds) where one face is clearly visible and well lit.</p>
    <div class="drop" id="drop" tabindex="0" role="button" aria-label="Choose a video file">
      <strong>Drag and drop a video here</strong><span>or click the Upload button (MP4, AVI, MOV, WEBM, up to 100 MB)</span>
    </div>
    <input type="file" id="file" accept="video/*" hidden>
    <video id="preview" controls></video>
    <div class="fileinfo" id="fileinfo"></div>
    <div class="row">
      <button id="upload" type="button">Upload video</button>
      <button id="analyze" type="button" disabled>Analyze</button>
      <button id="cancel" type="button" disabled>Cancel</button>
    </div>
    <div id="status" role="status" aria-live="polite"><div class="spinner"></div><span>Analysing the video. This can take up to a minute...</span></div>
    <div class="msg error" id="error" role="alert"></div>
    <div class="msg info" id="info" role="status"></div>
  </section>

  <section class="card" id="result" aria-live="polite">
    <h2>2. Result</h2>
    <div><span class="verdict" id="verdict"></span></div>
    <div class="bar"><div id="barfill"></div></div>
    <div class="scale"><span>0% fake</span><span>100% fake</span></div>
    <div class="stats" id="stats"></div>
    <h2 style="margin-top:20px;font-size:17px">Where the model looked</h2>
    <p class="hint" style="margin-bottom:0">Warmer (red and yellow) areas had more influence on the decision.</p>
    <div class="heat" id="heat"></div>
    <p class="note">This is a research prototype trained on a small dataset. Treat the result as a hint, not as proof.</p>
  </section>
</main>
<footer>__NAME__ &middot; EfficientNet-B0 + BiLSTM deepfake detector</footer>

<script>
const $ = id => document.getElementById(id);
const MAX_MB = 100;
let file = null, ctrl = null, busy = false, previewUrl = null;

function show(el, on, display){ el.style.display = on ? (display || 'block') : 'none'; }
function clearMessages(){ show($('error'), false); show($('info'), false); }
function say(kind, text){ clearMessages(); const el = $(kind); el.textContent = text; show(el, true); }

function refresh(){
  $('upload').disabled = busy;
  $('analyze').disabled = busy || !file;
  $('cancel').disabled = !busy && !file;
  show($('status'), busy, 'flex');
}

function setFile(f){
  if(!f) return;
  if(!f.type.startsWith('video/')){ say('error', 'Please choose a video file (MP4, AVI, MOV or WEBM).'); return; }
  if(f.size > MAX_MB * 1024 * 1024){ say('error', 'This video is larger than ' + MAX_MB + ' MB. Please choose a shorter clip.'); return; }
  clearMessages(); show($('result'), false);
  file = f;
  if(previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(f);
  $('preview').src = previewUrl; show($('preview'), true);
  $('fileinfo').textContent = f.name + '  (' + (f.size / 1048576).toFixed(1) + ' MB)'; show($('fileinfo'), true);
  refresh();
}

function reset(){
  file = null; $('file').value = '';
  if(previewUrl){ URL.revokeObjectURL(previewUrl); previewUrl = null; }
  $('preview').removeAttribute('src'); show($('preview'), false); show($('fileinfo'), false);
  show($('result'), false); clearMessages(); refresh();
}

async function analyze(){
  if(!file || busy) return;
  busy = true; ctrl = new AbortController(); clearMessages(); show($('result'), false); refresh();
  const fd = new FormData(); fd.append('file', file);
  try{
    const res = await fetch('/predict', {method:'POST', body:fd, signal:ctrl.signal});
    const d = await res.json();
    if(d.error) say('error', d.error); else showResult(d);
  }catch(e){
    if(e.name === 'AbortError') say('info', 'Analysis cancelled. You can press Analyze to try again.');
    else say('error', 'Could not reach the server. Check that it is still running and try again.');
  }
  busy = false; ctrl = null; refresh();
}

function cancel(){
  if(busy && ctrl) ctrl.abort();      // stop a running analysis
  else reset();                       // otherwise clear the chosen video
}

function showResult(d){
  const fake = d.verdict === 'FAKE';
  const v = $('verdict'); v.textContent = fake ? 'FAKE' : 'REAL'; v.className = 'verdict ' + (fake ? 'fake' : 'real');
  $('barfill').style.width = (d.probability_fake * 100).toFixed(1) + '%';
  $('stats').innerHTML = 'Probability the video is fake: <b>' + (d.probability_fake * 100).toFixed(1) + '%</b><br>Confidence in this verdict: <b>' + (d.confidence * 100).toFixed(1) + '%</b>';
  const heat = $('heat'); heat.innerHTML = '';
  d.heatmaps.forEach(b => { const i = new Image(); i.src = 'data:image/jpeg;base64,' + b; i.alt = 'Heatmap'; heat.appendChild(i); });
  show($('result'), true);
  $('result').scrollIntoView({behavior:'smooth', block:'start'});
}

$('upload').onclick = () => $('file').click();
$('drop').onclick = () => $('file').click();
$('drop').onkeydown = e => { if(e.key === 'Enter' || e.key === ' '){ e.preventDefault(); $('file').click(); } };
$('file').onchange = e => setFile(e.target.files[0]);
['dragenter','dragover'].forEach(t => $('drop').addEventListener(t, e => { e.preventDefault(); $('drop').classList.add('over'); }));
['dragleave','drop'].forEach(t => $('drop').addEventListener(t, e => { e.preventDefault(); $('drop').classList.remove('over'); }));
$('drop').addEventListener('drop', e => setFile(e.dataTransfer.files[0]));
$('analyze').onclick = analyze;
$('cancel').onclick = cancel;
refresh();
</script>
</body></html>"""
PAGE = PAGE.replace("__NAME__", APP_NAME).replace("__TAGLINE__", TAGLINE)


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
    try:
        found = extract_face_frames(tmp.name, cfg["frames"], cfg["img_size"])
        stats = dict(getattr(faces, "last_stats", {}))
    except Exception as e:                                   # unreadable or corrupt file
        return JSONResponse({"error": f"This video could not be read ({type(e).__name__}). Try an MP4 file."})
    finally:
        os.unlink(tmp.name)
    if not found:
        detail = ""
        if stats:
            detail = f" (read {stats.get('frames_read', 0)} frames, found a face in {stats.get('faces_found', 0)})"
        return JSONResponse({"error": "Could not find enough faces in this video" + detail +
                             ". Use a clip where one face is large, well lit and looks towards the camera."})
    prob, ov = analyse(model, cfg, found, dev)
    shots = []
    for i in range(0, len(ov), max(len(ov) // 6, 1)):
        buf = io.BytesIO()
        Image.fromarray(ov[i]).save(buf, "JPEG", quality=85)
        shots.append(base64.b64encode(buf.getvalue()).decode())
    return {"verdict": "FAKE" if prob > 0.5 else "REAL", "probability_fake": prob,
            "confidence": max(prob, 1 - prob), "heatmaps": shots[:6]}
