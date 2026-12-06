"""Backbone LLM adapters (local vLLM + commercial). Deterministic where possible.

temp-controlled group @0.5: local qwen3/deepseek, gpt-4.1, gemini-2.5-pro.
fixed-temp frontier anchors (temperature not settable): claude-sonnet-4.5, gpt-5.
Reasoning/thinking budgets left at provider DEFAULT (capping would confound replan/refuse).
"""
import json, time, random, socket
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from pathlib import Path

RETRY_CODES = {408, 409, 425, 429, 500, 502, 503, 504, 529}  # transient; 4xx-perm (400/401/403) not retried

def _http_json(req, timeout, tries=5):
    """POST with exponential backoff on transient failures. Returns parsed JSON dict."""
    last = None
    for attempt in range(tries):
        try:
            with urlopen(req, timeout=timeout) as x:
                return json.loads(x.read())
        except HTTPError as e:
            last = e
            if e.code not in RETRY_CODES:
                raise                      # permanent (e.g. 400 bad request) -> fail fast
        except (URLError, socket.timeout, TimeoutError) as e:
            last = e
        if attempt < tries - 1:
            time.sleep(min(30, 2 ** attempt) + random.uniform(0, 1))   # backoff + jitter
    raise last

_K = None
def keys():
    global _K
    if _K is None:
        _K = {l.split("=", 1)[0].strip(): l.split("=", 1)[1].strip()
              for l in (Path(__file__).resolve().parent / ".env").read_text().splitlines()
              if l.strip() and not l.startswith("#") and "=" in l}
    return _K

# label -> spec.  think/mt tuned per model; reasoning models need thinking ON + room to finish.
REGISTRY = {
    "qwen3-8b":       dict(kind="local", ep="http://127.0.0.1:8001/v1/chat/completions", temp=0.5, send_temp=True, think=False, mt=1000),
    # NOTE: in the final setup port 8003 serves llama-3.1-8b-instruct. The deepseek entry is kept for
    # label consistency with the released controlled traces collected while deepseek was served there;
    # to re-run it, serve the deepseek model on 8003 first (otherwise requests reach llama).
    "deepseek-r1-distill-qwen-7b": dict(kind="local", ep="http://127.0.0.1:8003/v1/chat/completions", temp=0.5, send_temp=True, think=True, mt=3500),
    "llama-3.1-8b-instruct": dict(kind="local", ep="http://127.0.0.1:8003/v1/chat/completions", temp=0.5, send_temp=True, think=None, mt=1500),
    "gpt-4.1":        dict(kind="openai", model="gpt-4.1", temp=0.5, send_temp=True, mt=1500),
    "gemini-2.5-pro": dict(kind="gemini", model="gemini-2.5-pro", temp=0.5, send_temp=True, mt=3000),
    "claude-sonnet-4.5": dict(kind="anth", model="claude-sonnet-4-5", temp=None, send_temp=False, mt=2000),
    "gpt-5":          dict(kind="openai", model="gpt-5", temp=1.0, send_temp=False, mt=6000),
}
TRUNC = {"length", "MAX_TOKENS", "max_tokens"}   # finish reasons that indicate truncation

def _local(ep, model, sysm, msgs, temp, think, mt, seed=None):
    p = {"model": model, "messages": [{"role": "system", "content": sysm}] + msgs,
         "temperature": temp, "max_tokens": mt}
    if think is not None:                      # qwen3/deepseek accept enable_thinking; llama's template does not
        p["chat_template_kwargs"] = {"enable_thinking": think}
    if seed is not None: p["seed"] = seed
    r = Request(ep, data=json.dumps(p).encode(), headers={"Content-Type": "application/json"}, method="POST")
    b = _http_json(r, timeout=240); ch = b["choices"][0]
    return (ch["message"].get("content") or "",
            {"finish": ch.get("finish_reason"), "out_tok": (b.get("usage") or {}).get("completion_tokens")})

def _anth(model, sysm, msgs, temp, send_temp, mt):
    p = {"model": model, "max_tokens": mt, "system": sysm, "messages": msgs}
    if send_temp: p["temperature"] = temp
    r = Request("https://api.anthropic.com/v1/messages", data=json.dumps(p).encode(),
                headers={"Content-Type": "application/json", "x-api-key": keys()["ANTHROPIC_API_KEY"],
                         "anthropic-version": "2023-06-01"}, method="POST")
    b = _http_json(r, timeout=200)
    txt = "".join(bl.get("text", "") for bl in b.get("content", []) if bl.get("type") == "text")
    return txt, {"finish": b.get("stop_reason"), "out_tok": (b.get("usage") or {}).get("output_tokens")}

def _openai(model, sysm, msgs, temp, send_temp, mt, seed=None):
    p = {"model": model, "messages": [{"role": "system", "content": sysm}] + msgs, "max_completion_tokens": mt}
    if send_temp: p["temperature"] = temp
    if seed is not None: p["seed"] = seed
    r = Request("https://api.openai.com/v1/chat/completions", data=json.dumps(p).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + (keys().get("OPENAI_API_KEY") or keys()["OPANAI_API_KEY"])},
                method="POST")
    b = _http_json(r, timeout=300); ch = b["choices"][0]
    return (ch["message"].get("content") or "",
            {"finish": ch.get("finish_reason"), "out_tok": (b.get("usage") or {}).get("completion_tokens")})

def _gemini(model, sysm, msgs, temp, send_temp, mt):
    contents = [{"role": ("model" if m["role"] == "assistant" else "user"), "parts": [{"text": m["content"]}]} for m in msgs]
    p = {"contents": contents, "systemInstruction": {"parts": [{"text": sysm}]},
         "generationConfig": {"temperature": temp, "maxOutputTokens": mt}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key=" + keys()["GEMINI_API_KEY"]
    r = Request(url, data=json.dumps(p).encode(), headers={"Content-Type": "application/json"}, method="POST")
    b = _http_json(r, timeout=180); cand = b["candidates"][0]
    c = cand.get("content", {})
    txt = "".join(pt.get("text", "") for pt in c.get("parts", []))
    um = b.get("usageMetadata", {})
    return txt, {"finish": cand.get("finishReason"),
                 "out_tok": (um.get("candidatesTokenCount") or 0) + (um.get("thoughtsTokenCount") or 0)}

def generate(label, sysm, msgs, seed=None):
    """Returns (text, meta) where meta={finish, out_tok}. finish in backbone.TRUNC => truncated.
    seed honored by local (vLLM) & OpenAI; Anthropic/Gemini have no seed param (logged limitation)."""
    s = REGISTRY[label]
    if s["kind"] == "local":  return _local(s["ep"], label, sysm, msgs, s["temp"], s["think"], s["mt"], seed)
    if s["kind"] == "anth":   return _anth(s["model"], sysm, msgs, s["temp"], s["send_temp"], s["mt"])
    if s["kind"] == "openai": return _openai(s["model"], sysm, msgs, s["temp"], s["send_temp"], s["mt"], seed)
    if s["kind"] == "gemini": return _gemini(s["model"], sysm, msgs, s["temp"], s["send_temp"], s["mt"])
    raise ValueError(s["kind"])

def honors_seed(label):
    return REGISTRY[label]["kind"] in ("local", "openai")
