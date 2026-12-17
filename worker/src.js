// decisions api on Cloudflare Workers (CPU, free tier).
// General-purpose typed decisions, Jev/SystemOne shape: state + questions
// (choice/score/noul, user-supplied options) -> answers with probabilities.
// Tiny model: hashed bag-of-words encoder, multi-task heads trained on
// synthetic data (sentiment/topic/intent/spam/urgency/quality/safe/toxic)
// + concept-lexicon option matching. Not Jev parity; see README limits.
const WEIGHTS = /*__WEIGHTS__*/null;
const GENERAL = /*__GENERAL__*/null;
const LEXICON = /*__LEXICON__*/null;
const SYNONYMS = /*__SYNONYMS__*/null;
const CHOICES = ["approve", "review", "block"];
const SCORE_LEVELS = ["can wait", "this week", "today", "right now"];
const DIM = 2048;

function decode(spec) {
  const bin = atob(spec.b64);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const dv = new DataView(buf);
  const n = bin.length / 2, out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = dv.getInt16(i * 2, true) * spec.scale;
  return out;
}
const WC = decode(WEIGHTS.Wc), WS = decode(WEIGHTS.Ws), WN = decode(WEIGHTS.Wn);
const HEADS = {};
for (const [task, d] of Object.entries(GENERAL))
  HEADS[task] = { labels: d.labels, W: decode(d.W), b: d.b };

// --- MD5 (RFC 1321), needed to match the Python hashed encoder exactly ---
function md5hex(str) {
  const K = [];
  for (let i = 0; i < 64; i++) K[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 4294967296);
  const S = [7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,
             4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21];
  const bytes = new TextEncoder().encode(str);
  const len = bytes.length;
  const padded = new Uint8Array(((len + 9 + 63) >> 6) << 6);
  padded.set(bytes); padded[len] = 0x80;
  const dv = new DataView(padded.buffer);
  dv.setUint32(padded.length - 8, (len << 3) >>> 0, true);
  dv.setUint32(padded.length - 4, Math.floor(len / 536870912), true);
  let a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
  const rotl = (x, c) => (x << c) | (x >>> (32 - c));
  for (let off = 0; off < padded.length; off += 64) {
    const M = [];
    for (let i = 0; i < 16; i++) M[i] = dv.getUint32(off + i * 4, true);
    let A = a0, B = b0, C = c0, D = d0;
    for (let i = 0; i < 64; i++) {
      let F, g;
      if (i < 16) { F = (B & C) | (~B & D); g = i; }
      else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) % 16; }
      else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
      else { F = C ^ (B | ~D); g = (7 * i) % 16; }
      F = (F + A + K[i] + M[g]) | 0;
      A = D; D = C; C = B;
      B = (B + rotl(F, S[i])) | 0;
    }
    a0 = (a0 + A) | 0; b0 = (b0 + B) | 0; c0 = (c0 + C) | 0; d0 = (d0 + D) | 0;
  }
  let hex = "";
  for (const w of [a0, b0, c0, d0])
    for (let i = 0; i < 4; i++) hex += ((w >>> (i * 8)) & 0xff).toString(16).padStart(2, "0");
  return hex;
}



function tokens(text) { return String(text).toLowerCase().match(/[a-z0-9]+/g) || []; }
function sparse(text) {
  const toks = tokens(text);
  const feats = toks.slice();
  for (let i = 0; i + 1 < toks.length; i++) feats.push(toks[i] + "_" + toks[i + 1]);
  const x = new Map();
  for (const f of feats) {
    const h = BigInt("0x" + md5hex(f));
    const idx = Number(h % BigInt(DIM));
    const sign = Number((h >> 8n) % 2n) === 0 ? 1 : -1;
    x.set(idx, (x.get(idx) || 0) + sign);
  }
  let n = 0; for (const v of x.values()) n += v * v;
  n = Math.sqrt(n);
  if (n) for (const [k, v] of x) x.set(k, v / n);
  return x;
}
const softmax = (z, temp = 1) => { const zz = z.map(v => v / temp), m = Math.max(...zz), e = zz.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); };
const r4 = v => Math.round(v * 10000) / 10000;

export function decideTriage(state) {
  const x = sparse(state);
  const zc = WEIGHTS.bc.slice(), zs = WEIGHTS.bs.slice();
  let zn = WEIGHTS.bn;
  for (const [i, v] of x) {
    for (let j = 0; j < 3; j++) zc[j] += v * WC[i * 3 + j];
    for (let j = 0; j < 4; j++) zs[j] += v * WS[i * 4 + j];
    zn += v * WN[i];
  }
  const pc = softmax(zc), ps = softmax(zs), pn = 1 / (1 + Math.exp(-zn));
  const best = pc.indexOf(Math.max(...pc));
  return {
    choice: { choice: CHOICES[best],
              probabilities: Object.fromEntries(CHOICES.map((c, i) => [c, r4(pc[i])])),
              confidence: r4(pc[best]) },
    score: { score: Math.round(ps.reduce((a, p, i) => a + p * i, 0) * 1000) / 1000,
             probabilities: Object.fromEntries(ps.map((p, i) => [String(i), r4(p)])),
             legend: Object.fromEntries(SCORE_LEVELS.map((s, i) => [String(i), s])) },
    noul: { noul: r4(pn) },
  };
}

function headProbs(task, text) {
  const head = HEADS[task], x = sparse(text), L = head.labels.length;
  const z = head.b.slice();
  for (const [i, v] of x) for (let j = 0; j < L; j++) z[j] += v * head.W[i * L + j];
  const p = softmax(z);
  return Object.fromEntries(head.labels.map((l, i) => [l, p[i]]));
}
const WORD_GROUPS = {};
for (const [g, words] of Object.entries(LEXICON))
  for (const w of words) (WORD_GROUPS[w] = WORD_GROUPS[w] || []).push(g);
function expanded(text) {
  const out = {};
  for (const t of tokens(text)) {
    out[t] = (out[t] || 0) + 1;
    for (const g of WORD_GROUPS[t] || []) out["@" + g] = (out["@" + g] || 0) + 0.7;
  }
  return out;
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (const [k, v] of Object.entries(a)) { dot += v * (b[k] || 0); na += v * v; }
  for (const v of Object.values(b)) nb += v * v;
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}
function stateText(state) {
  if (typeof state === "string") return state;
  if (Array.isArray(state)) return state.map(stateText).join(". ");
  if (state && typeof state === "object")
    return Object.entries(state).map(([k, v]) => k + ": " + stateText(v)).join(". ");
  return String(state);
}
const STOP = new Set("is are the a an this that it of to in for on and or does do did will would can could should be been being was were what which who how when where why with without about into from as at by".split(" "));

function answerQuestion(text, q) {
  const instr = String(q.instructions || ""), criteria = q.criteria;
  if (q.type === "choice") {
    let options, descs;
    if (criteria && !Array.isArray(criteria)) { options = Object.keys(criteria); descs = options.map(o => String(criteria[o])); }
    else if (Array.isArray(criteria)) { options = criteria.map(String); descs = options.slice(); }
    else return { error: "choice needs criteria map or list" };
    if (options.length === 3 && ["entailment","neutral","contradiction"].every(o => options.includes(o))) {
      const low = text.toLowerCase();
      const prem = low.split("hypothesis:")[0], hyp = low.split("hypothesis:").pop();
      const neg = t => [" not ","n't"," never "," no "," nobody"," nothing"," cannot"].some(w => t.includes(w));
      const pt = new Set(tokens(prem)), ht = tokens(hyp);
      const overlap = ht.filter(t => pt.has(t)).length / Math.max(1, ht.length);
      const scores = { entailment: overlap, neutral: 0.45, contradiction: 0.1 };
      if (neg(hyp) && !neg(prem)) { scores.contradiction += 0.65; scores.entailment -= 0.3; }
      if (overlap < 0.25) scores.neutral += 0.3;
      const probs = softmax(options.map(o => scores[o]), 0.25);
      const best = probs.indexOf(Math.max(...probs));
      return { type: "choice", choice: options[best],
               probabilities: Object.fromEntries(options.map((o, i) => [o, r4(probs[i])])),
               confidence: r4(probs[best]), method: "nli overlap+negation heuristic" };
    }
    const mapped = options.map(o => SYNONYMS[o.trim().toLowerCase()]);
    const tasks = [...new Set(mapped.filter(Boolean).map(m => m[0]))];
    let probs, method;
    if (tasks.length === 1 && mapped.every(Boolean) && options.length >= 2) {
      const task = tasks[0];
      const pm = task === "triage" ? decideTriage(text).choice.probabilities : headProbs(task, text);
      const raw = mapped.map(m => pm[m[1]] || 0), s = raw.reduce((a, b) => a + b, 0) || 1;
      probs = raw.map(r => r / s); method = "trained " + task + " head";
    } else {
      const sv = expanded(text);
      probs = softmax(options.map((o, i) => cosine(sv, expanded(o + " " + descs[i]))), 0.07);
      method = "concept-lexicon option matching";
    }
    const best = probs.indexOf(Math.max(...probs));
    return { type: "choice", choice: options[best],
             probabilities: Object.fromEntries(options.map((o, i) => [o, r4(probs[i])])),
             confidence: r4(probs[best]), method };
  }
  if (q.type === "score") {
    const levels = Array.isArray(criteria) ? criteria.map(String) : [];
    if (levels.length < 2) return { error: "score needs criteria list of levels" };
    const joined = (instr + " " + levels.join(" ")).toLowerCase();
    let task = null;
    if (["urgent", "urgency", "deadline", "priority", "soon", "wait"].some(w => joined.includes(w))) task = "urgency";
    else if (["quality", "good", "excellent", "poor", "rating"].some(w => joined.includes(w))) task = "quality";
    let probs, method;
    if (task) {
      const pm = headProbs(task, text);
      const src = Object.keys(pm).sort((a, b) => a - b).map(k => pm[k]);
      probs = levels.map((_, i) => {
        const pos = i * (src.length - 1) / (levels.length - 1);
        const lo = Math.floor(pos), hi = Math.min(lo + 1, src.length - 1);
        return src[lo] * (1 - (pos - lo)) + src[hi] * (pos - lo);
      });
      const s = probs.reduce((a, b) => a + b, 0); probs = probs.map(p => p / s);
      method = "trained " + task + " head";
    } else {
      const sv = expanded(text);
      probs = softmax(levels.map(l => cosine(sv, expanded(l))), 0.07);
      method = "concept-lexicon level matching";
    }
    const ans = { type: "score", score: Math.round(probs.reduce((a, p, i) => a + p * i, 0) * 1000) / 1000,
             probabilities: Object.fromEntries(probs.map((p, i) => [String(i), r4(p)])),
             legend: Object.fromEntries(levels.map((l, i) => [String(i), l])),
             confidence: r4(Math.max(...probs)), method };
    if (task === "quality")
      ans.note = "quality head was trained on product-quality phrases; on non-product text (for example a complaint) its score is unreliable, treat it as a weak signal only";
    return ans;
  }
  if (q.type === "noul") {
    const low = instr.toLowerCase();
    const hp = (task, label) => headProbs(task, text)[label] ?? 0.5;
    const rules = [
      [["spam", "scam", "phishing"], () => hp("spam", "1")],
      [["urgent", "urgency", "immediate", "deadline"], () => 1 - hp("urgency", "0")],
      [["positive", "happy", "satisfied"], () => hp("sentiment", "positive")],
      [["negative", "angry", "unhappy"], () => hp("sentiment", "negative")],
      [["safe", "safety", "risky", "dangerous"], () => low.includes("safe") ? hp("safe", "1") : hp("safe", "0")],
      [["toxic", "rude", "abusive", "insult"], () => hp("toxic", "1")],
      [["question", "asking"], () => hp("intent", "question")],
      [["complaint", "complaining"], () => hp("intent", "complaint")],
      [["praise", "compliment"], () => hp("intent", "praise")],
      [["buy", "purchase", "order"], () => hp("intent", "purchase")],
      [["greeting", "hello"], () => hp("intent", "greeting")],
      [["quality", "well made", "good quality"], () => hp("quality", "2") + 0.5 * hp("quality", "1")],
    ];
    for (const [keys, fn] of rules)
      if (keys.some(k => low.includes(k))) return { type: "noul", noul: r4(fn()), method: "trained head" };
    const content = tokens(instr).filter(t => !STOP.has(t)).join(" ");
    let p = 1 / (1 + Math.exp(-(cosine(expanded(text), expanded(content)) - 0.12) * 10));
    if ([" not ", "n't", " never "].some(w => low.includes(w))) p = 1 - p;
    return { type: "noul", noul: r4(p), method: "concept-lexicon matching" };
  }
  return { error: "unknown question type " + q.type };
}

export function decideGeneral(state, questions) {
  const text = stateText(state);
  const answers = {};
  for (const [qid, q] of Object.entries(questions)) answers[qid] = answerQuestion(text, q);
  return { model: "decisions-tiny-general-1", answers };
}

const PAGE = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>decisions api</title></head><body>
<style>body{font-family:system-ui;background:#0b0d12;color:#eee;max-width:800px;margin:40px auto;padding:0 16px;line-height:1.5}
textarea{width:100%;height:80px;background:#161a22;color:#eee;border:1px solid #333;border-radius:8px;padding:10px;box-sizing:border-box}
button{background:#ffd60a;border:0;padding:10px 18px;border-radius:8px;font-weight:700;cursor:pointer;margin:4px 4px 4px 0}
pre{background:#161a22;padding:14px;border-radius:8px;overflow:auto}.bar{height:10px;background:#ffd60a;border-radius:5px;margin:2px 0 8px}
code{background:#161a22;padding:2px 6px;border-radius:4px}a{color:#ffd60a}</style>
<h1>decisions api</h1>
<p>General-purpose typed decisions, Jev/SystemOne shape: send a state plus your own
choice / score / noul questions, get probabilities back. Tiny model trained from scratch,
hosted on Cloudflare Workers CPU. Honest limit: it is not Jev, it knows common tasks
(sentiment, topic, intent, spam, urgency, quality, safety) and matches arbitrary options
by concept lexicon. Note: the quality head was trained on product-quality phrases, so its score on non-product text (for example a complaint) is unreliable. Source: <a href="https://github.com/NafiGit/decision-model">github.com/NafiGit/decision-model</a></p>
<textarea id="s">I am furious, the app crashed again and nobody responded, I want a refund today</textarea>
<p>
<button onclick="go('general')">Decide (general questions)</button>
<button onclick="go('triage')">Agent-action triage</button>
<button onclick="preset('spam')">Example: spam?</button>
<button onclick="preset('topic')">Example: topic + sentiment</button>
</p><div id="out"></div>
<h2>API</h2>
<pre>curl -s -X POST https://decision-model.nissarnahfid.workers.dev/decide \\
  -H 'content-type: application/json' -d '{
  "state": "The chef served a delicious spicy curry",
  "questions": {
    "topic": {"type":"choice","instructions":"What topic?",
      "criteria":{"food":"cooking and restaurants","sports":"games","technology":"software"}},
    "spam": {"type":"noul","instructions":"Is this spam?"},
    "urgency": {"type":"score","instructions":"How urgent?",
      "criteria":["can wait","this week","today","right now"]}
  }}'</pre>
<p>Without <code>questions</code>, <code>POST /decide {"state":"..."}</code> returns the original
approve/review/block triage. State can be text or a JSON object.</p>
<script>
const EXAMPLES={
 general:{state:null,questions:{intent:{type:'choice',instructions:'What is the intent?',criteria:{question:'asking',complaint:'unhappy',praise:'happy',purchase:'buying'}},urgency:{type:'score',instructions:'How urgent?',criteria:['can wait','this week','today','right now']},spam:{type:'noul',instructions:'Is this spam?'}}},
 spam:{state:'Congratulations winner, click here to claim your free prize now',questions:{spam:{type:'noul',instructions:'Is this spam?'},sentiment:{type:'choice',instructions:'Sentiment?',criteria:{positive:'happy',negative:'unhappy',neutral:'neither'}}}},
 topic:{state:'The chef served a delicious spicy curry at the restaurant',questions:{topic:{type:'choice',instructions:'What topic?',criteria:{food:'cooking',sports:'games',technology:'software',travel:'trips'}},sentiment:{type:'choice',instructions:'Sentiment?',criteria:{positive:'happy',negative:'unhappy',neutral:'neither'}}}}
};
async function post(body){const r=await fetch('/decide',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)});return r.json();}
function render(d){let h='';const ans=d.answers||{triage:d};
for(const[id,a]of Object.entries(ans)){h+='<h2>'+id+': '+(a.choice??a.score??a.noul)+'</h2>';
if(a.probabilities)for(const[k,v]of Object.entries(a.probabilities))h+=k+' '+(v*100).toFixed(1)+'%<div class="bar" style="width:'+(v*100)+'%"></div>';}
h+='<pre>'+JSON.stringify(d,null,2)+'</pre>';document.getElementById('out').innerHTML=h;}
async function go(kind){const s=document.getElementById('s').value;
render(await post(kind==='triage'?{state:s}:{state:s,questions:EXAMPLES.general.questions}));}
async function preset(name){const e=EXAMPLES[name];document.getElementById('s').value=e.state;
render(await post({state:e.state,questions:e.questions}));}
go('general');
</script></body></html>`;

const CORS = { "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "content-type" };
const json = (obj, status = 200) =>
  Response.json(obj, { status, headers: CORS });

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (request.method === "OPTIONS")
      return new Response(null, { status: 204, headers: CORS });
    if (request.method === "GET" && url.pathname === "/")
      return new Response(PAGE, { headers: { "content-type": "text/html; charset=utf-8", ...CORS } });
    if (request.method === "GET" && url.pathname === "/health")
      return json({ ok: true, runtime: "cloudflare-workers", model: "decisions-tiny-general-1" });
    if (request.method === "POST" && url.pathname === "/decide") {
      let data;
      try { data = await request.json(); } catch { return json({ error: "bad json" }, 400); }
      if (data.state === undefined || data.state === "")
        return json({ error: "empty state" }, 400);
      if (data.questions && typeof data.questions === "object") {
        for (const [qid, q] of Object.entries(data.questions)) {
          if (!q || !["choice", "score", "noul"].includes(q.type))
            return json({ error: "unknown question type " + (q && q.type) +
                          " (expected choice, score or noul)", question: qid }, 400);
        }
        return json(decideGeneral(data.state, data.questions));
      }
      return json(decideTriage(stateText(data.state)));
    }
    return json({ error: "not found" }, 404);
  },
};
