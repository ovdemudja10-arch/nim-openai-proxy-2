const express = require('express');
const cors = require('cors');
const fetch = require('node-fetch'); // must be v2 (v3+ is ESM-only and breaks require())

const app = express();
app.use(cors());
app.use(express.json({ limit: '10mb' }));

const PORT = process.env.PORT || 8080;
const PROXY_KEY = process.env.PROXY_KEY || ''; // optional: your own private password
const NIM_BASE = 'https://integrate.api.nvidia.com/v1';

const DEFAULT_MODEL = 'moonshotai/kimi-k3.1-pro';
const MODEL_MAP = {
  'gpt-3.5-turbo': 'deepseek-ai/deepseek-v4.1-flash',
  'gpt-4':         'minimaxai/minimax-m3.1-flash',
  'gpt-4-turbo':  'z-ai/glm-5.3-flash',
  'gpt-4o':        'moonshotai/kimi-k3.1-pro'
};

/* ============================================================
 * MULTI-KEY POOL + ROTATION + AUTOMATIC FAILOVER
 * ------------------------------------------------------------
 * On Railway set ONE variable (comma-separated, spaces ignored):
 *   NIM_API_KEYS = nvapi-xxxxxxxx,nvapi-yyyyyyyy,nvapi-zzzzzzzz
 * A single old NIM_API_KEY still works as a 1-key pool.
 * ============================================================ */
const KEYS = (process.env.NIM_API_KEYS || process.env.NIM_API_KEY || '')
  .split(',')
  .map(k => k.trim())
  .filter(Boolean);

// 'round-robin' spreads load evenly; 'random' shuffles randomly
const KEY_STRATEGY = (process.env.KEY_STRATEGY || 'round-robin').toLowerCase();

const COOLDOWN_MS = Number(process.env.KEY_COOLDOWN_MS || 2000);   // park a key 2s after 429 / network error
const DEAD_KEY_MS = 10 * 60 * 1000;                                // park a dead key (401/402/403) 10 min
const RETRY_DELAY_MS = Number(process.env.RETRY_DELAY_MS || 300);  // pause between key attempts
const HEADER_TIMEOUT_MS = Number(process.env.UPSTREAM_TIMEOUT_MS || 150000); // 2.5 min per key for NIM to start answering
const TOTAL_BUDGET_MS = Number(process.env.TOTAL_BUDGET_MS || 540000);     // give up after 9 min total, before the client's 15 min limit
const MAX_ATTEMPTS_RAW = parseInt(process.env.MAX_KEY_ATTEMPTS, 10); // NaN when unset -> pool size

// statuses meaning "this key can't serve right now -> try another one"
const KEY_SPECIFIC = new Set([401, 402, 403]);            // invalid / out of credits / suspended
const TRANSIENT = new Set([408, 429, 500, 502, 503, 504]); // rate limit / upstream hiccup

const pool = KEYS.map((key, i) => ({
  id: i,
  key,
  tail: key.slice(-4), // masked id for logs - never log full keys
  cooldownUntil: 0,
  served: 0,
  failed: 0,
  lastError: ''
}));

let rr = 0; // round-robin cursor

// `tried` = key indices already used for THIS request, so the retry loop
// can never burn all its attempts on the same key.
function pickKey(tried) {
  const now = Date.now();
  const ready = [];
  pool.forEach((k, i) => { if (k.cooldownUntil <= now && !tried.has(i)) ready.push(i); });

  if (ready.length) {
    if (KEY_STRATEGY === 'random') {
      return ready[Math.floor(Math.random() * ready.length)];
    }
    for (let i = 0; i < pool.length; i++) {
      const idx = (rr + i) % pool.length;
      if (!tried.has(idx) && pool[idx].cooldownUntil <= now) {
        rr = (idx + 1) % pool.length;
        return idx;
      }
    }
  }
  // every untried key is cooling down -> use the untried one that frees up soonest
  let best = -1;
  for (let i = 0; i < pool.length; i++) {
    if (tried.has(i)) continue;
    if (best === -1 || pool[i].cooldownUntil < pool[best].cooldownUntil) best = i;
  }
  return best; // -1 only when every key was already tried this request
}
/* ============================================================ */

/* ============================================================
 * TOKEN USAGE - LOG ONLY (Railway deploy logs)
 * ------------------------------------------------------------
 * Token counts are console.logged for every request but are NEVER
 * injected into the chat messages anymore. If the model doesn't
 * report usage, a rough estimate (~4 chars/token) is used and
 * marked "(estimated)" in the log.
 * ============================================================ */
const estimateTokens = chars => Math.ceil(chars / 4);

function messagesChars(messages) {
  return (Array.isArray(messages) ? messages : []).reduce((sum, m) => {
    const c = m && m.content;
    return sum + (typeof c === 'string' ? c.length : JSON.stringify(c ?? '').length);
  }, 0);
}

function normalizeUsage(usage, inChars, outChars) {
  if (usage && (usage.prompt_tokens != null || usage.completion_tokens != null)) {
    const p = usage.prompt_tokens ?? 0;
    const c = usage.completion_tokens ?? 0;
    return { prompt: p, completion: c, total: usage.total_tokens ?? p + c, estimated: false };
  }
  const p = estimateTokens(inChars);
  const c = estimateTokens(outChars);
  return { prompt: p, completion: c, total: p + c, estimated: true };
}

function logUsage(u, model) {
  console.log(`[tokens] ${model} | input: ${u.prompt} | output: ${u.completion} | total: ${u.total}${u.estimated ? ' (estimated)' : ''}`);
}

// Streams NIM's SSE response to the client completely untouched, while
// quietly watching the chunks so token usage can be logged when done.
function pipeStreamWithUsage(nimRes, res, { model, inChars }) {
  startSSE(res); // no-op if already started

  const alive = () => !res.writableEnded && !res.destroyed; // client still there?
  const writeData = s => { if (alive()) res.write(`data: ${s}\n\n`); };

  let buf = '';
  let rawUsage = null;
  let outChars = 0;
  let logged = false;
  let doneSent = false;

  const logFinalUsage = () => {
    if (logged) return;
    logged = true;
    logUsage(normalizeUsage(rawUsage, inChars, outChars), model);
  };

  const finish = () => {
    logFinalUsage();
    if (doneSent) return;
    doneSent = true;
    writeData('[DONE]');
    if (alive()) res.end();
  };

  const handleEvent = block => {
    const dataLines = block.split('\n').filter(l => l.startsWith('data:'));
    if (!dataLines.length) { if (alive()) res.write(block + '\n\n'); return; } // comments / keep-alives

    for (const line of dataLines) {
      const raw = line.slice(5).trim();
      if (raw === '[DONE]') { finish(); return; }

      let parsed;
      try { parsed = JSON.parse(raw); } catch { writeData(raw); continue; }

      if (parsed.usage) rawUsage = parsed.usage;

      const choice = parsed.choices && parsed.choices[0];
      const d = (choice && choice.delta) || {};
      outChars += (typeof d.content === 'string' ? d.content.length : 0)
                + (typeof d.reasoning_content === 'string' ? d.reasoning_content.length : 0);

      writeData(raw); // pass the chunk through exactly as NIM sent it
    }
  };

  nimRes.body.setEncoding('utf8'); // safe handling of multi-byte characters across chunks
  nimRes.body.on('data', chunk => {
    buf = (buf + chunk).replace(/\r\n/g, '\n');
    let i;
    while ((i = buf.indexOf('\n\n')) !== -1) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      if (block.trim()) handleEvent(block);
    }
  });
  nimRes.body.on('end', () => {
    if (buf.trim()) handleEvent(buf);
    buf = '';
    finish();
  });
  nimRes.body.on('error', err => {
    console.log(`[stream] upstream stream error: ${err.message}`);
    finish();
    if (!res.writableEnded) res.end();
  });
  res.on('close', () => {
    logFinalUsage();            // client left mid-stream: still log what was used
    nimRes.body.destroy();      // client left -> stop pulling from NIM
  });
}
/* USAGE-END */

// Open the SSE response immediately and send keep-alive comments while NIM
// is still thinking, so the client/edge doesn't time out ("network error").
function startSSE(res) {
  if (res.sseStarted) return;
  res.sseStarted = true;
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();
  res.write(': connected\n\n');
  res.keepAlive = setInterval(() => {
    if (!res.writableEnded && !res.destroyed) res.write(': keep-alive\n\n');
  }, 10000);
  res.on('close', () => clearInterval(res.keepAlive));
}

// Report an error in whichever form the response can still take.
function sendError(res, status, text, fallbackMsg) {
  if (res.sseStarted) {
    if (!res.writableEnded && !res.destroyed) {
      let msg = fallbackMsg;
      try { msg = JSON.parse(text).error.message || msg; } catch {}
      res.write(`data: ${JSON.stringify({ error: { message: msg, code: status } })}\n\n`);
      res.write('data: [DONE]\n\n');
      res.end();
    }
    clearInterval(res.keepAlive);
    return;
  }
  res.status(status).type('application/json').send(text || JSON.stringify({ error: { message: fallbackMsg } }));
}

function checkAuth(req, res) {
  if (!PROXY_KEY) return true;
  const auth = req.headers.authorization || '';
  if (auth === `Bearer ${PROXY_KEY}`) return true;
  res.status(401).json({ error: { message: 'Invalid proxy key' } });
  return false;
}

app.get('/health', (req, res) => res.json({
  ok: true,
  keys: pool.length,
  keysReady: pool.filter(k => k.cooldownUntil <= Date.now()).length
}));

// live status of every key (masked) so you can see who is rate-limited
app.get('/keys', (req, res) => {
  if (!checkAuth(req, res)) return;
  const now = Date.now();
  res.json(pool.map(k => ({
    key: `...${k.tail}`,
    status: now < k.cooldownUntil ? 'cooldown' : 'ready',
    cooldownForMs: Math.max(0, k.cooldownUntil - now),
    served: k.served,
    failed: k.failed,
    lastError: k.lastError || null
  })));
});

app.get('/v1/models', (req, res) => {
  res.json({
    object: 'list',
    data: Object.keys(MODEL_MAP).map(id => ({ id, object: 'model', owned_by: 'nim-proxy' }))
  });
});

app.post('/v1/chat/completions', async (req, res) => {
  const startedAt = Date.now();
  if (!checkAuth(req, res)) return;
  if (!pool.length) {
    return res.status(500).json({ error: { message: 'No API keys configured - set NIM_API_KEYS (comma-separated) in Railway Variables' } });
  }

  const body = req.body || {};
  const nimModel = MODEL_MAP[body.model] || DEFAULT_MODEL;
  const isStream = !!body.stream;
  const inChars = messagesChars(body.messages); // used only for the fallback estimate
  console.log(`[request] JanitorAI asked for "${body.model}" -> using NIM model "${nimModel}"${isStream ? ' (stream)' : ''}`);

  const payload = {
    model: nimModel,
    messages: body.messages,
    temperature: body.temperature ?? 1,
    top_p: body.top_p ?? 0.95,
    max_tokens: body.max_tokens ?? 208000,
    stream: isStream,
    // ask NIM to send token counts at the end of a stream
    ...(isStream && { stream_options: { include_usage: true } })
  };
  const payloadStr = JSON.stringify(payload); // built once, reused on every retry

  if (isStream) startSSE(res);

  const attempts = Math.max(1, Math.min(pool.length,
    Number.isFinite(MAX_ATTEMPTS_RAW) ? MAX_ATTEMPTS_RAW : pool.length));
  const tried = new Set();
  let lastErr = '';

  for (let attempt = 1; attempt <= attempts; attempt++) {
    if (attempt > 1) await new Promise(r => setTimeout(r, RETRY_DELAY_MS));
    if (Date.now() - startedAt > TOTAL_BUDGET_MS) { lastErr = lastErr || 'time budget exceeded'; break; }

    const idx = pickKey(tried);
    if (idx === -1) break; // every key was already tried for this request
    tried.add(idx);
    const entry = pool[idx];
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), Math.min(HEADER_TIMEOUT_MS, Math.max(1000, TOTAL_BUDGET_MS - (Date.now() - startedAt))));

    try {
      const nimRes = await fetch(`${NIM_BASE}/chat/completions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${entry.key}`,
          'Content-Type': 'application/json'
        },
        body: payloadStr,
        signal: controller.signal
      });
      clearTimeout(timer);

      // key is rate-limited / dead -> park it and retry on the next key
      if (KEY_SPECIFIC.has(nimRes.status) || TRANSIENT.has(nimRes.status)) {
        const reason = KEY_SPECIFIC.has(nimRes.status)
          ? `key problem (HTTP ${nimRes.status})`
          : nimRes.status === 429 ? 'rate limited (429)' : `upstream error ${nimRes.status}`;
        const errText = await nimRes.text().catch(() => '');
        entry.cooldownUntil = Date.now() + (KEY_SPECIFIC.has(nimRes.status) ? DEAD_KEY_MS : COOLDOWN_MS);
        entry.failed += 1;
        entry.lastError = reason;
        lastErr = reason;
        console.log(`[keys] key #${idx} (...${entry.tail}) parked: ${reason} ${errText.slice(0, 120)} -> trying next key`);
        continue;
      }

      // payload-level error (400/413/422...): same for every key, forward it as JSON
      // instead of piping garbage into the event-stream (this caused JanitorAI "network error")
      if (!nimRes.ok) {
        const errText = await nimRes.text().catch(() => '');
        console.log(`[upstream] HTTP ${nimRes.status}: ${errText.slice(0, 200)}`);
        sendError(res, nimRes.status, errText, `NIM returned HTTP ${nimRes.status}`);
        return;
      }

      entry.served += 1;
      entry.lastError = '';
      console.log(`[keys] key #${idx} (...${entry.tail}) serving this request [HTTP ${nimRes.status}] after ${Date.now() - startedAt}ms`);

      if (isStream) {
        // headers are verified OK (not 429/5xx), so the stream is safe to pipe
        pipeStreamWithUsage(nimRes, res, { model: nimModel, inChars });
        return;
      }

      const data = await nimRes.json();
      console.log(`[timing] NIM responded in ${Date.now() - startedAt}ms`);

      const msg = data.choices && data.choices[0] && data.choices[0].message;
      const outChars = msg
        ? (typeof msg.content === 'string' ? msg.content.length : 0)
          + (typeof msg.reasoning_content === 'string' ? msg.reasoning_content.length : 0)
        : 0;
      logUsage(normalizeUsage(data.usage, inChars, outChars), nimModel); // Railway log only - reply stays untouched

      res.status(nimRes.status).json(data);
      return;

    } catch (err) {
      clearTimeout(timer);
      // network error / timeout -> this key gets parked, the next one takes over
      const reason = err.name === 'AbortError' ? `no response within ${HEADER_TIMEOUT_MS}ms` : err.message;
      entry.cooldownUntil = Date.now() + COOLDOWN_MS;
      entry.failed += 1;
      entry.lastError = reason;
      lastErr = reason;
      console.log(`[keys] key #${idx} (...${entry.tail}) failed: ${reason} -> trying next key`);
      continue;
    }
  }

  // every key failed - tell JanitorAI clearly instead of a broken stream
  sendError(res, 503, '', `All ${attempts} API key attempts failed. Last problem: ${lastErr || 'unknown'}`);
});

app.use((req, res) => res.status(404).json({ error: { message: `${req.path} not found` } }));

app.listen(PORT, () => console.log(`Proxy running on port ${PORT} with ${pool.length} API key(s) [strategy: ${KEY_STRATEGY}]`));
