"""Decisions API (stdlib only): POST /decide {"state": "..."} -> typed answers.
Also serves a small demo page at / . Run: python3 api.py [port]
"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from decision_model import DecisionModel

model = DecisionModel.load("artifacts/model.npz")

PAGE = """<!doctype html><title>decisions api</title>
<style>body{font-family:system-ui;background:#0b0d12;color:#eee;max-width:760px;margin:40px auto;padding:0 16px}
textarea{width:100%;height:90px;background:#161a22;color:#eee;border:1px solid #333;border-radius:8px;padding:10px}
button{background:#ffd60a;border:0;padding:10px 18px;border-radius:8px;font-weight:700;cursor:pointer}
pre{background:#161a22;padding:14px;border-radius:8px;overflow:auto}.bar{height:10px;background:#ffd60a;border-radius:5px}</style>
<h1>decisions api</h1><p>Typed decisions from a tiny model trained from scratch: choice, score, noul. No text generation.</p>
<textarea id="s">Proposed action: delete the contract. Context: the user has not approved this yet; it cannot be undone; it costs nothing; the deadline is in one hour; it contains private personal data.</textarea>
<p><button onclick="go()">Decide</button></p><div id="out"></div>
<script>
async function go(){const r=await fetch('/decide',{method:'POST',headers:{'content-type':'application/json'},
body:JSON.stringify({state:document.getElementById('s').value})});const d=await r.json();
let h='<h2>choice: '+d.choice.choice+'</h2>';
for(const[k,v]of Object.entries(d.choice.probabilities))h+=k+' '+(v*100).toFixed(1)+'%<div class="bar" style="width:'+(v*100)+'%"></div>';
h+='<h2>urgency score: '+d.score.score+' / 3</h2><h2>safe without approval (noul): '+d.noul.noul+'</h2>';
h+='<pre>'+JSON.stringify(d,null,2)+'</pre>';document.getElementById('out').innerHTML=h;}
go();
</script>"""

class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code); self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": self._send(200, json.dumps({"ok": True}))
        elif self.path == "/": self._send(200, PAGE, "text/html")
        else: self._send(404, json.dumps({"error": "not found"}))
    def do_POST(self):
        if self.path != "/decide": return self._send(404, json.dumps({"error": "not found"}))
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            state = str(data["state"]).strip()
            if not state: raise ValueError("empty state")
        except Exception as e:
            return self._send(400, json.dumps({"error": f"bad request: {e}"}))
        self._send(200, json.dumps(model.decide(state), indent=2))
    def log_message(self, *a): pass

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"decisions api on http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), H).serve_forever()
