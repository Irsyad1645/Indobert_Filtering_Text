import re
import json
import unicodedata
import torch
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Judol Filter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "Svenxyy/Indobert-judol-filter"

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model_nlp = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model_nlp.to(device)
model_nlp.eval()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().strip()
    text = re.sub(r'([a-z])\1{2,}', r'\1', text)
    text = re.sub(r'[!?.,]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def run_model(text: str) -> dict:
    clean_text = normalize(text)
    if not clean_text:
        return {
            "label": 0,
            "non_promosi_score": 1.0,
            "promosi_score": 0.0,
        }
    inputs = tokenizer(clean_text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model_nlp(**inputs)
    probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
    return {
        "label":             int(np.argmax(probs)),
        "non_promosi_score": float(probs[0]),
        "promosi_score":     float(probs[1]),
    }


@app.post("/predict")
async def predict(req: Request):
    body = await req.json()
    text = body.get("text", "")
    if not text.strip():
        return JSONResponse({"label": 0, "non_promosi_score": 1.0, "promosi_score": 0.0})
    return JSONResponse(run_model(text))


@app.get("/overlay", response_class=HTMLResponse)
async def overlay(streamKey: str = "", threshold: float = 0.5, color: str = "1a1a1a"):
    clean_color = re.sub(r"[^0-9a-fA-F]", "", color.lstrip("#")) or "1a1a1a"
    safe_key    = json.dumps(streamKey)

    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8"/>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{
    background: transparent;
    overflow: hidden;
    width: 100vw;
    height: 100vh;
    font-family: 'Segoe UI', sans-serif;
  }}
  #alert-wrap {{
    position: absolute;
    bottom: 40px;
    left: 40px;
    right: 40px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .saweria-card {{
    background: #f5a623;
    border-radius: 8px;
    padding: 18px 22px;
    max-width: 560px;
    border: 3px solid #e08c00;
    animation: popIn 0.35s cubic-bezier(.175,.885,.32,1.275);
  }}
  .donor-header {{
    font-size: 15px;
    font-weight: 700;
    color: #1a1a1a;
    margin-bottom: 8px;
  }}
  .donor-msg {{
    font-size: 16px;
    font-weight: 700;
    color: #{clean_color};
    line-height: 1.5;
    word-break: break-word;
  }}
  @keyframes popIn {{
    from {{ opacity:0; transform: scale(0.85) translateY(20px); }}
    to   {{ opacity:1; transform: scale(1) translateY(0); }}
  }}
  @keyframes fadeOut {{
    from {{ opacity:1; }}
    to   {{ opacity:0; transform: scale(0.9); }}
  }}
  .fade-out {{ animation: fadeOut 0.4s ease forwards; }}
</style>
</head>
<body>
<div id="alert-wrap"></div>
<script>
var STREAM_KEY = {safe_key};
var THRESHOLD  = {float(threshold)};
var API_URL    = "http://localhost:8000/predict";
var WS_URL     = "wss://events.saweria.co/stream?streamKey=" + encodeURIComponent(STREAM_KEY);

function formatRp(amount) {{
  return "Rp" + Number(amount).toLocaleString("id-ID");
}}

function showCard(donation, isBanned) {{
  var wrap = document.getElementById("alert-wrap");
  var card = document.createElement("div");
  card.className = "saweria-card";

  var name   = esc(donation.donator || donation.donator_name || "Anonim");
  var amount = donation.amount ? formatRp(donation.amount) : "";
  var msg    = isBanned ? "Pesan telah terblokir" : esc(donation.message || "");

  card.innerHTML =
    "<div class='donor-header'>" + name + " baru saja memberikan " + amount + "</div>" +
    "<div class='donor-msg'>" + msg + "</div>";

  wrap.appendChild(card);

  var duration = isBanned ? 5000 : 8000;
  setTimeout(function() {{
    card.classList.add("fade-out");
    setTimeout(function() {{ card.remove(); }}, 400);
  }}, duration);
}}

async function checkAndShow(donation) {{
  var message = donation.message || "";
  if (!message.trim()) {{
    showCard(donation, false);
    return;
  }}
  try {{
    var res = await fetch(API_URL, {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ text: message }})
    }});
    var result = await res.json();
    showCard(donation, result.promosi_score >= THRESHOLD);
  }} catch(e) {{
    showCard(donation, false);
  }}
}}

function connect() {{
  if (!STREAM_KEY) {{
    console.warn("StreamKey kosong. Tambahkan ?streamKey=... pada URL OBS.");
    return;
  }}
  var ws = new WebSocket(WS_URL);
  ws.onopen = function() {{ console.log("Connected to Saweria"); }};
  ws.onmessage = function(event) {{
    try {{
      var parsed = JSON.parse(event.data);
      var items  = parsed.data || [];
      if (!Array.isArray(items) || !items.length) return;
      items.forEach(function(d) {{ checkAndShow(d); }});
    }} catch(e) {{}}
  }};
  ws.onclose = function() {{
    console.log("Reconnecting...");
    setTimeout(connect, 3000);
  }};
}}

function esc(s) {{
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

connect();
</script>
</body>
</html>"""
    return HTMLResponse(html)
