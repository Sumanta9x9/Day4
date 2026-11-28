/* Care Notes Assistant front end. Vanilla JS; one namespace. All server text goes through textContent. */
(function () {
  'use strict';

  const App = {
    state: { abort: null, streaming: false, traceId: null, answer: '', rated: false },
    CITE_RE: /\[([^\[\]#]+)#([^\[\]]+)\]/g,
    SYSTEMS: [
      ['bm25', 'BM25', 'p-bm25'],
      ['dense', 'Dense', 'p-dense'],
      ['hybrid', 'Hybrid', 'p-hybrid'],
      ['hybrid+rerank', 'Hybrid + rerank', 'p-rerank']
    ],
    STAGES: ['chunking', 'dense', 'bm25', 'hnsw', 'retrieval', 'rerank', 'context', 'llm']
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function svg(pathD, extra) {
    const ns = 'http://www.w3.org/2000/svg';
    const s = document.createElementNS(ns, 'svg');
    s.setAttribute('viewBox', '0 0 24 24');
    s.setAttribute('aria-hidden', 'true');
    s.setAttribute('focusable', 'false');
    const p = document.createElementNS(ns, 'path');
    p.setAttribute('d', pathD);
    p.setAttribute('fill', 'currentColor');
    if (extra) p.setAttribute('fill-rule', 'evenodd');
    s.appendChild(p);
    return s;
  }
  const ICON_ALERT = 'M12 2 1 21h22zM11 9h2v6h-2zm0 8h2v2h-2z';
  const ICON_INFO = 'M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zm-1 5h2v2h-2zm0 4h2v6h-2z';

  function fmt(v, d) {
    if (v === null || v === undefined || Number.isNaN(v)) return '-';
    return typeof v === 'number' ? v.toFixed(d === undefined ? 3 : d) : String(v);
  }
  function ms(v) { return v === null || v === undefined ? '-' : Math.round(v) + ' ms'; }

  /* ---------- Tabs ---------- */
  App.showTab = function (name) {
    document.querySelectorAll('.tab').forEach((t) => {
      const on = t.dataset.tab === name;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      $('panel-' + t.dataset.tab).hidden = !on;
    });
    if (name === 'kpis') App.loadKpis();
    if (name === 'settings') App.loadSettings();
  };
  App.initTabs = function () {
    const tabs = Array.from(document.querySelectorAll('.tab'));
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => App.showTab(t.dataset.tab));
      t.addEventListener('keydown', (e) => {
        let j = null;
        if (e.key === 'ArrowRight') j = (i + 1) % tabs.length;
        else if (e.key === 'ArrowLeft') j = (i - 1 + tabs.length) % tabs.length;
        if (j !== null) { e.preventDefault(); tabs[j].focus(); App.showTab(tabs[j].dataset.tab); }
      });
    });
  };

  /* ---------- SSE parsing ---------- */
  App.parseFrame = function (frame) {
    let event = 'message';
    const data = [];
    frame.split(/\r?\n/).forEach((line) => {
      if (line.startsWith('event:')) event = line.slice(6).trim();
      else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
    });
    if (!data.length) return null;
    try { return { event, data: JSON.parse(data.join('\n')) }; } catch (e) { return null; }
  };

  App.readStream = async function (resp, onEvent) {
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let m;
      while ((m = buf.match(/\r?\n\r?\n/))) {
        const frame = buf.slice(0, m.index);
        buf = buf.slice(m.index + m[0].length);
        const ev = App.parseFrame(frame);
        if (ev) onEvent(ev.event, ev.data);
      }
    }
    if (buf.trim()) { const ev = App.parseFrame(buf); if (ev) onEvent(ev.event, ev.data); }
  };

  /* ---------- Answer rendering ---------- */
  App.renderAnswer = function (text, streaming) {
    const box = $('answer');
    box.textContent = '';
    let last = 0, m;
    const re = new RegExp(App.CITE_RE.source, 'g');
    while ((m = re.exec(text))) {
      if (m.index > last) box.appendChild(document.createTextNode(text.slice(last, m.index)));
      box.appendChild(App.makeChip(m[1].trim(), m[2].trim()));
      last = re.lastIndex;
    }
    if (last < text.length) box.appendChild(document.createTextNode(text.slice(last)));
    box.classList.toggle('cursor', !!streaming);
  };

  App.makeChip = function (doc, section) {
    const b = el('button', 'chip', doc + '#' + section);
    b.type = 'button';
    b.setAttribute('aria-label', 'Show evidence for ' + doc + ', section ' + section);
    b.addEventListener('click', () => App.focusEvidence(doc, section));
    return b;
  };

  App.focusEvidence = function (doc, section) {
    const items = Array.from(document.querySelectorAll('#evidence-list .ev'));
    const hit = items.find((n) => n.dataset.doc === doc && n.dataset.section === section) ||
                items.find((n) => n.dataset.doc === doc);
    if (!hit) { App.setFeedbackStatus('No matching evidence item for ' + doc); return; }
    if ($('chat-layout').classList.contains('drawer-closed')) App.toggleDrawer();
    items.forEach((n) => n.classList.remove('hl'));
    hit.classList.add('hl');
    const d = hit.querySelector('details');
    if (d) d.open = true;
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    hit.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'nearest' });
    hit.tabIndex = -1;
    hit.focus({ preventScroll: true });
  };

  /* ---------- Evidence ---------- */
  App.renderEvidence = function (items) {
    const list = $('evidence-list');
    list.textContent = '';
    if (!items || !items.length) {
      list.appendChild(el('p', 'muted', 'No passages were retrieved for this question.'));
      return;
    }
    items.forEach((it, i) => {
      const card = el('article', 'ev');
      card.dataset.doc = it.doc_id || '';
      card.dataset.section = it.section || '';
      card.setAttribute('aria-label', 'Evidence ' + (i + 1) + ': ' + (it.source_file || it.doc_id || ''));
      card.appendChild(el('div', 'ev-title', it.source_file || it.doc_id || 'Unknown source'));
      card.appendChild(el('div', 'ev-sec', it.section || ''));
      const sc = el('div', 'ev-scores');
      [['Dense rank', it.dense_rank, 0], ['BM25 rank', it.bm25_rank, 0],
       ['Fused', it.fused_score, 4], ['Rerank', it.rerank_score, 4]].forEach(([k, v, d]) => {
        const s = el('div', 'score', k);
        s.appendChild(el('b', null, fmt(v, d)));
        sc.appendChild(s);
      });
      card.appendChild(sc);
      const det = document.createElement('details');
      det.appendChild(el('summary', null, 'Passage text'));
      det.appendChild(el('div', 'ev-text', it.text || ''));
      card.appendChild(det);
      list.appendChild(card);
    });
  };

  App.toggleDrawer = function () {
    const lay = $('chat-layout');
    const closed = lay.classList.toggle('drawer-closed');
    $('drawer-toggle').textContent = closed ? 'Show' : 'Hide';
    $('drawer-toggle').setAttribute('aria-expanded', closed ? 'false' : 'true');
  };

  /* ---------- Banners ---------- */
  App.banner = function (kind, title, msg) {
    const b = el('div', 'banner ' + kind);
    b.setAttribute('role', kind === 'emergency' ? 'alert' : 'status');
    b.appendChild(svg(kind === 'info' ? ICON_INFO : ICON_ALERT));
    const body = el('div');
    body.appendChild(el('p', 'banner-title', title));
    body.appendChild(el('p', null, msg));
    b.appendChild(body);
    $('banners').appendChild(b);
    return b;
  };

  App.errorBanner = function (code, message) {
    if (code === 'missing_api_key') {
      App.banner('error', 'Answer generation is not configured',
        'The retrieved evidence is still shown in the Evidence panel, but no written answer can be generated until a language-model key is set up on the server.');
      return;
    }
    const titles = {
      llm_error: 'The answer could not be generated',
      invalid_question: 'That question cannot be used',
      rate_limited: 'Too many requests'
    };
    App.banner('error', titles[code] || 'Something went wrong', message || 'Please try again.');
  };

  /* ---------- Ask flow ---------- */
  App.setStreaming = function (on) {
    App.state.streaming = on;
    $('ask-btn').disabled = on;
    $('stop-btn').hidden = !on;
    $('answer').setAttribute('aria-busy', on ? 'true' : 'false');
  };

  App.resetForAsk = function () {
    $('banners').textContent = '';
    $('answer').textContent = '';
    $('answer').classList.remove('cursor');
    $('answer-card').classList.remove('insufficient');
    $('answer-meta').hidden = true;
    $('footer-stats').textContent = '';
    $('answer-card').hidden = false;
    $('empty-chat').hidden = true;
    $('evidence-list').textContent = '';
    $('evidence-list').appendChild(el('p', 'muted', 'Searching documents...'));
    App.state.answer = '';
    App.state.gotEvidence = false;
    App.state.emergency = false;
    App.state.traceId = null;
    App.state.rated = false;
    ['fb-up', 'fb-down'].forEach((id) => { $(id).disabled = false; $(id).setAttribute('aria-pressed', 'false'); });
    App.setFeedbackStatus('');
  };

  App.onEvent = function (type, d) {
    if (type === 'evidence') { App.state.gotEvidence = true; App.renderEvidence(d.items); }
    else if (type === 'token') {
      App.state.answer += d.text || '';
      App.renderAnswer(App.state.answer, true);
    } else if (type === 'emergency') {
      App.banner('emergency', 'This may be an emergency',
        d.message || 'Call your local emergency number now.');
      App.state.emergency = true;
    } else if (type === 'error') {
      App.errorBanner(d.code, d.message);
    } else if (type === 'final') App.onFinal(d);
  };

  App.onFinal = function (d) {
    if (typeof d.answer === 'string' && d.answer !== App.state.answer) App.state.answer = d.answer;
    App.renderAnswer(App.state.answer, false);
    if (d.evidence_sufficient === false) {
      $('answer-card').classList.add('insufficient');
      App.banner('info', 'Not enough evidence',
        'The documents do not contain enough information to answer this reliably. Treat the text below as incomplete and ask a clinician or pharmacist.');
    }
    if ((d.safety_flags || []).indexOf('truncated') >= 0) {
      App.banner('info', 'Answer may be cut off',
        'The answer reached the length limit and may be incomplete. Ask a narrower question, or read the evidence panel for the full passages.');
    }
    App.state.traceId = d.trace_id || null;
    const t = d.timings || {};
    const s = $('footer-stats');
    const cached = (d.safety_flags || []).indexOf('retrieval_cache_hit') >= 0;
    s.textContent = 'Evidence ' + ms(t.evidence) + (cached ? ' (cached)' : '') + ' | first token ' + ms(t.llm_ttft) +
      ' | total ' + ms(t.total) + (d.tokens_per_s ? ' | ' + fmt(d.tokens_per_s, 0) + ' tokens/s' : '') + ' | trace ';
    s.appendChild(el('code', null, d.trace_id || '-'));
    App.renderBreakdown($('perf-breakdown'), t);
    $('answer-meta').hidden = false;
  };

  // "Where the time went": one row per stage, each with its value printed (not colour only).
  App.renderBreakdown = function (host, t) {
    host.textContent = '';
    const total = t.total || 0;
    if (!total) return;
    const rows = [['Safety checks', t.safety], ['Dense search', t.dense], ['Keyword search', t.bm25], ['Fusion', t.fusion],
      ['Rerank', t.rerank], ['Context build', t.context]];
    if (t.llm_ttft !== undefined && t.evidence !== undefined) {
      rows.push(['Wait for first token', Math.max(0, t.llm_ttft - t.evidence)]);
      rows.push(['Generation', Math.max(0, total - t.llm_ttft)]);
    }
    const box = el('div', 'perf-rows');
    rows.forEach(([label, v]) => {
      if (v === undefined || v === null) return;
      const row = el('div', 'perf-row');
      row.appendChild(el('span', 'perf-label', label));
      const track = el('span', 'perf-track');
      const bar = el('span', 'perf-bar');
      bar.style.width = Math.max(1, Math.min(100, (v / total) * 100)) + '%';
      track.appendChild(bar);
      row.appendChild(track);
      row.appendChild(el('span', 'perf-val', ms(v)));
      box.appendChild(row);
    });
    host.appendChild(box);
  };

  App.ask = async function () {
    const q = $('question').value.trim();
    if (!q || App.state.streaming) return;
    App.resetForAsk();
    App.setStreaming(true);
    App.state.abort = new AbortController();
    let gotFinal = false;
    try {
      const resp = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify({ question: q }),
        signal: App.state.abort.signal
      });
      if (!resp.ok || !resp.body) throw new Error('Server returned status ' + resp.status);
      await App.readStream(resp, (t, d) => { if (t === 'final') gotFinal = true; App.onEvent(t, d); });
    } catch (e) {
      if (e.name === 'AbortError') {
        App.banner('info', 'Stopped', 'You stopped this answer. The text shown may be incomplete.');
      } else {
        App.banner('error', 'Connection problem', 'Could not reach the server or the stream was interrupted (' + (e.message || 'network error') + '). Try again.');
      }
    } finally {
      App.setStreaming(false);
      App.renderAnswer(App.state.answer, false);
      if (!App.state.answer && !gotFinal) $('answer-card').hidden = true;
      if (!App.state.gotEvidence) {
        $('evidence-list').textContent = '';
        $('evidence-list').appendChild(el('p', 'muted', 'No evidence was retrieved for this request.'));
      }
      App.state.abort = null;
    }
  };

  App.stop = function () { if (App.state.abort) App.state.abort.abort(); };

  /* ---------- Feedback ---------- */
  App.setFeedbackStatus = function (msg) { $('fb-status').textContent = msg; };
  App.sendFeedback = async function (rating) {
    if (!App.state.traceId || App.state.rated) return;
    App.state.rated = true;
    try {
      const r = await fetch('/api/feedback', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ trace_id: App.state.traceId, rating: rating, comment: null })
      });
      if (!r.ok) throw new Error('status ' + r.status);
      $(rating === 'up' ? 'fb-up' : 'fb-down').setAttribute('aria-pressed', 'true');
      ['fb-up', 'fb-down'].forEach((id) => { $(id).disabled = true; });
      $(rating === 'up' ? 'fb-up' : 'fb-down').disabled = false;
      App.setFeedbackStatus('Thanks, feedback saved.');
    } catch (e) {
      App.state.rated = false;
      App.setFeedbackStatus('Feedback could not be saved. Try again.');
    }
  };

  /* ---------- KPIs ---------- */
  App.getJson = async function (url, opts) {
    const r = await fetch(url, opts);
    let body = null;
    try { body = await r.json(); } catch (e) { /* non-JSON */ }
    return { ok: r.ok, status: r.status, body };
  };

  App.loadKpis = async function () {
    const host = $('kpi-body');
    host.textContent = 'Loading...';
    try {
      const r = await App.getJson('/api/kpis');
      if (!r.ok) throw new Error('status ' + r.status);
      host.textContent = '';
      App.renderKpis(host, r.body);
    } catch (e) {
      host.textContent = '';
      host.appendChild(App.msgCard('Could not load KPIs', 'Check that the server is running, then press Refresh.'));
    }
  };

  App.msgCard = function (title, text) {
    const c = el('div', 'card empty');
    c.appendChild(el('p', 'empty-title', title));
    c.appendChild(el('p', null, text));
    return c;
  };

  App.barChart = function (title, metric, systems) {
    const card = el('div', 'card');
    card.appendChild(el('h3', 'chart-title', title));
    App.SYSTEMS.forEach(([key, label, cls]) => {
      const v = systems[key] ? systems[key][metric] : null;
      const row = el('div', 'bar-row');
      row.appendChild(el('span', 'bar-name', label));
      const track = el('div', 'bar-track');
      const fill = el('div', 'bar-fill ' + cls);
      const pct = typeof v === 'number' ? Math.max(0, Math.min(1, v)) * 100 : 0;
      fill.style.width = pct + '%';
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(el('span', 'bar-val', fmt(v, 3)));
      card.appendChild(row);
    });
    return card;
  };

  App.renderKpis = function (host, data) {
    const ev = data && data.eval;
    if (!ev) {
      host.appendChild(App.msgCard('No evaluation results yet', 'Run the offline evaluation to compare BM25, dense, hybrid and hybrid + rerank retrieval. Live metrics are shown below when available.'));
    } else {
      host.appendChild(el('p', 'note', 'Evaluation run: ' + (ev.ts || 'unknown time')));
      const grid = el('div', 'grid-2');
      [['Recall@5', 'recall@5'], ['MRR', 'mrr'], ['nDCG@5', 'ndcg@5']].forEach(([t, m]) => {
        grid.appendChild(App.barChart(t, m, ev.systems || {}));
      });
      const lg = el('div', 'card');
      lg.appendChild(el('h3', 'chart-title', 'Key to bar patterns'));
      const legend = el('div', 'legend');
      App.SYSTEMS.forEach(([, label, cls]) => {
        const s = el('span');
        s.appendChild(el('i', 'sw ' + cls));
        s.appendChild(document.createTextNode(label));
        legend.appendChild(s);
      });
      lg.appendChild(legend);
      lg.appendChild(el('p', 'note', 'Every bar also shows its value. Higher is better.'));
      grid.appendChild(lg);
      host.appendChild(grid);
    }
    host.appendChild(App.liveCard(data && data.live));
    host.appendChild(App.benchCard(data && data.load_test));
    if (ev && ev.wer_by_category) host.appendChild(App.werCard(ev.wer_by_category));
  };

  App.liveCard = function (live) {
    const card = el('div', 'card');
    card.style.marginBottom = '24px';
    card.appendChild(el('h3', 'chart-title', 'Live traffic'));
    if (!live) { card.appendChild(el('p', 'muted', 'No live data yet.')); return card; }
    const lat = live.latency_ms || {}, tt = live.ttft_ms || {}, fb = live.feedback || {};
    const rows = [
      ['Requests', fmt(live.requests, 0)],
      ['Latency p50 / p95', ms(lat.p50) + ' / ' + ms(lat.p95)],
      ['Time to evidence p50 / p95', ms((live.tte_ms || {}).p50) + ' / ' + ms((live.tte_ms || {}).p95)],
      ['Time to first token p50 / p95', ms(tt.p50) + ' / ' + ms(tt.p95)],
      ['Answer speed (tokens/s)', live.tokens_per_s === null || live.tokens_per_s === undefined ? '-' : fmt(live.tokens_per_s, 0)],
      ['Throughput', live.throughput_qps === null || live.throughput_qps === undefined ? '-' : fmt(live.throughput_qps, 2) + ' queries/s'],
      ['Abstain rate', live.abstain_rate === undefined ? '-' : fmt(live.abstain_rate * 100, 1) + '%'],
      ['Emergency detections', fmt(live.emergency_count, 0)],
      ['Feedback (up / down)', fmt(fb.up, 0) + ' / ' + fmt(fb.down, 0)]
    ];
    const t = el('table', 'kt');
    const cap = el('caption', 'note', 'Measured on requests since the server started.');
    cap.style.textAlign = 'left';
    t.appendChild(cap);
    const tb = el('tbody');
    rows.forEach(([k, v]) => {
      const tr = el('tr');
      const th = el('td', null, k);
      tr.appendChild(th);
      tr.appendChild(el('td', null, v));
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    card.appendChild(t);
    return card;
  };

  // Targets agreed in the plan; shown with an icon AND words so status is never colour-only.
  App.TARGETS = { ttftP50: 1500, ttftP95: 3000, qps: 10 };
  App.status = function (ok) { return ok === null ? '-' : (ok ? '\u2714 Met' : '\u2716 Not met'); };

  App.benchCard = function (bench) {
    const card = el('div', 'card');
    card.style.marginBottom = '24px';
    card.appendChild(el('h3', 'chart-title', 'Load test: throughput and first-token latency'));
    if (!bench || !bench.levels) {
      card.appendChild(el('p', 'muted', 'No load test yet. Run: python -m eval.load_test --users 1,4,8'));
      return card;
    }
    const e2e = bench.mode === 'end_to_end';
    card.appendChild(el('p', 'note', (e2e ? 'End to end (includes the hosted LLM)' : 'Retrieval only (evidence ready, no LLM call)') +
      ' | reranker ' + (bench.reranker || '-') + ' | ' + (bench.candidates || '-') + ' candidates'));
    const t = el('table', 'kt bench');
    const head = el('tr');
    ['Users', 'Queries/s', e2e ? 'First token p50' : 'Evidence p50', e2e ? 'First token p95' : 'Evidence p95', 'Total p95', 'Target'].forEach((h) => head.appendChild(el('th', null, h)));
    t.appendChild(head);
    Object.keys(bench.levels).sort((a, b) => a - b).forEach((u) => {
      const L = bench.levels[u], tt = L.ttft_ms || {}, tot = L.total_ms || {};
      const ok = tt.p50 === undefined || tt.p50 === null ? null : (tt.p50 <= App.TARGETS.ttftP50 && tt.p95 <= App.TARGETS.ttftP95);
      const tr = el('tr');
      [u, fmt(L.queries_per_s, 2), ms(tt.p50), ms(tt.p95), ms(tot.p95), App.status(ok)].forEach((v) => tr.appendChild(el('td', null, String(v))));
      t.appendChild(tr);
    });
    card.appendChild(t);
    card.appendChild(el('p', 'note', 'Targets: first token p50 under ' + App.TARGETS.ttftP50 + ' ms and p95 under ' + App.TARGETS.ttftP95 + ' ms.'));
    return card;
  };

  App.werCard = function (wer) {
    const card = el('div', 'card');
    card.appendChild(el('h3', 'chart-title', 'Word error rate by category'));
    card.appendChild(el('p', 'note', 'Diagnostic only, not a quality gate.'));
    const ul = el('ul', 'wer-list');
    Object.keys(wer).forEach((k) => {
      const li = el('li');
      li.appendChild(el('span', null, k));
      li.appendChild(el('b', null, fmt(wer[k], 3)));
      ul.appendChild(li);
    });
    card.appendChild(ul);
    return card;
  };

  /* ---------- Settings ---------- */
  App.flatten = function (obj, prefix, out) {
    Object.keys(obj).forEach((k) => {
      const v = obj[k], path = prefix ? prefix + '.' + k : k;
      if (v && typeof v === 'object' && !Array.isArray(v)) App.flatten(v, path, out);
      else out.push([path, v]);
    });
    return out;
  };

  App.loadSettings = async function () {
    const host = $('settings-body');
    host.textContent = 'Loading...';
    try {
      const r = await App.getJson('/api/config');
      if (!r.ok) throw new Error('status ' + r.status);
      host.textContent = '';
      App.renderSettings(host, r.body);
    } catch (e) {
      host.textContent = '';
      host.appendChild(App.msgCard('Could not load settings', 'Check that the server is running, then press Reload.'));
    }
  };

  // ---- Settings tab: tweakable settings, each with a plain-language description and impact ----
  App.AFFECTS = { quality: 'Answer quality', speed: 'Speed', cost: 'Cost', safety: 'Safety' };
  App.GROUPS = [
    ['Search', ['retrieval'], 'How the two searches find and merge passages.'],
    ['Reranking', ['rerank'], 'How the best passages are picked and when the system declines to answer.'],
    ['Prompt and answer', ['context', 'llm'], 'What the language model sees and how it writes.']
  ];

  function sliderStep(spec) {
    if (spec.type === 'int') return (spec.max - spec.min) >= 1000 ? 50 : 1;
    return (spec.max - spec.min) <= 1 ? 0.05 : 0.5;
  }
  function showVal(v) { return v === null || v === undefined ? 'off' : String(v); }

  App.settingCard = function (path, spec, current, locked, inputs) {
    const card = el('div', 'setting-card');
    const head = el('div', 'setting-head');
    const id = 'set-' + path.replace(/\./g, '-');
    const lab = el('label', 'setting-label', spec.label);
    lab.htmlFor = id;
    head.appendChild(lab);
    const tags = el('span', 'setting-tags');
    (spec.affects || []).forEach((a) => tags.appendChild(el('span', 'aff', App.AFFECTS[a] || a)));
    head.appendChild(tags);
    const changed = el('span', 'tag edit changed-flag', 'changed');
    head.appendChild(changed);
    card.appendChild(head);
    card.appendChild(el('p', 'setting-desc', spec.description));

    const ctl = el('div', 'setting-ctl');
    const num = document.createElement('input');
    num.type = 'number'; num.id = id; num.min = spec.min; num.max = spec.max;
    num.step = spec.type === 'int' ? '1' : 'any';
    num.value = current === null || current === undefined ? '' : current;
    if (spec.nullable) num.placeholder = 'off';
    num.disabled = locked;
    let slider = null;
    if (!spec.nullable) {
      slider = document.createElement('input');
      slider.type = 'range'; slider.min = spec.min; slider.max = spec.max; slider.step = sliderStep(spec);
      slider.value = num.value; slider.disabled = locked;
      slider.setAttribute('aria-label', spec.label + ' slider');
      slider.addEventListener('input', () => { num.value = slider.value; refresh(); });
      ctl.appendChild(slider);
    }
    num.addEventListener('input', () => { if (slider && num.value !== '') slider.value = num.value; refresh(); });
    ctl.appendChild(num);
    const def = el('span', 'setting-default', 'Starting value: ' + showVal(spec.default));
    ctl.appendChild(def);
    const reset = el('button', 'btn btn-small', 'Use starting value');
    reset.type = 'button'; reset.disabled = locked;
    reset.addEventListener('click', () => {
      num.value = spec.default === null || spec.default === undefined ? '' : spec.default;
      if (slider && num.value !== '') slider.value = num.value;
      refresh();
    });
    ctl.appendChild(reset);
    card.appendChild(ctl);

    const imp = el('p', 'setting-impact');
    imp.appendChild(el('strong', null, 'What changes: '));
    imp.appendChild(document.createTextNode(spec.impact));
    card.appendChild(imp);

    function refresh() {
      const v = num.value.trim() === '' ? null : Number(num.value);
      changed.hidden = v === spec.default || (v === null && (spec.default === null || spec.default === undefined));
    }
    refresh();
    inputs.push({ path, inp: num, orig: current === undefined ? null : current, spec });
    return card;
  };

  App.renderSettings = function (host, cfg) {
    const locked = !!cfg.locked;
    const settings = cfg.settings || {};
    const editable = cfg.editable || {};
    const intro = el('div', 'card');
    intro.style.marginBottom = '20px';
    intro.appendChild(el('p', null, locked
      ? 'Settings are locked on this server, so they are shown but cannot be changed.'
      : 'Tune how the system searches and answers. Each setting says what it does and what raising or lowering it may change. Changes apply at once to this running server and are lost when it restarts; to keep them, edit config/default.yaml.'));
    const hash = el('p', 'note');
    hash.appendChild(document.createTextNode('Current configuration id: '));
    hash.appendChild(el('code', null, cfg.config_hash || '-'));
    hash.appendChild(document.createTextNode(' (it is stored with every answer, so results can be traced to the settings used).'));
    intro.appendChild(hash);
    intro.appendChild(el('p', 'note', 'Settings affect answer quality and safety. Make one change at a time, then compare the answers and the evidence panel.'));
    host.appendChild(intro);

    const inputs = [];
    App.GROUPS.forEach(([title, groups, blurb]) => {
      const paths = Object.keys(editable).filter((p) => groups.indexOf(p.split('.')[0]) >= 0);
      if (!paths.length) return;
      const g = el('div', 'card set-group');
      g.appendChild(el('h3', null, title));
      g.appendChild(el('p', 'note', blurb));
      paths.forEach((path) => {
        const [grp, key] = path.split('.');
        g.appendChild(App.settingCard(path, editable[path], (settings[grp] || {})[key], locked, inputs));
      });
      host.appendChild(g);
    });

    const bar = el('div', 'apply-row');
    const apply = el('button', 'btn btn-primary', 'Apply changes');
    apply.type = 'button'; apply.disabled = locked;
    const resetAll = el('button', 'btn btn-ghost', 'Reset all to starting values');
    resetAll.type = 'button'; resetAll.disabled = locked;
    const out = el('div');
    out.setAttribute('role', 'status');
    apply.addEventListener('click', () => App.applyConfig(inputs, out, apply));
    resetAll.addEventListener('click', () => App.resetConfig(out, resetAll));
    bar.appendChild(apply); bar.appendChild(resetAll); bar.appendChild(out);
    host.appendChild(bar);

    // Everything that is not tweakable at run time (changing it needs a re-ingest or a restart).
    const fixed = document.createElement('details');
    fixed.className = 'card fixed-settings';
    fixed.appendChild(el('summary', null, 'Fixed settings (need a re-ingest or restart to change)'));
    const flat = App.flatten(settings, '', []).filter(([p]) => !editable[p]);
    const t = el('table', 'kt');
    const tb = el('tbody');
    flat.forEach(([path, val]) => {
      const tr = el('tr');
      tr.appendChild(el('td', null, path));
      tr.appendChild(el('td', null, typeof val === 'object' ? JSON.stringify(val) : String(val)));
      tb.appendChild(tr);
    });
    t.appendChild(tb);
    fixed.appendChild(t);
    host.appendChild(fixed);
  };

  App.resetConfig = async function (out, btn) {
    btn.disabled = true;
    try {
      const r = await App.getJson('/api/config/reset', { method: 'POST' });
      if (r.ok) { await App.loadSettings(); const bar = document.querySelector('#settings-body .apply-row > div'); if (bar) App.showResult(bar, true, 'Reset to the starting values.'); }
      else App.showResult(out, false, 'Could not reset (' + r.status + ').');
    } catch (e) {
      App.showResult(out, false, 'Could not reach the server.');
    } finally { btn.disabled = false; }
  };

  App.applyConfig = async function (inputs, out, btn) {
    const patch = {};
    for (const { path, inp, orig, spec } of inputs) {
      let v;
      if (inp.value.trim() === '') {
        if (!spec.nullable) { App.showResult(out, false, 'Enter a number for ' + path + '.'); return; }
        v = null;
      } else {
        v = Number(inp.value);
        if (Number.isNaN(v) || (spec.type === 'int' && !Number.isInteger(v))) {
          App.showResult(out, false, 'Enter a ' + (spec.type === 'int' ? 'whole ' : '') + 'number for ' + path + '.'); return;
        }
        if (v < spec.min || v > spec.max) { App.showResult(out, false, path + ' must be between ' + spec.min + ' and ' + spec.max + '.'); return; }
      }
      if (v === orig) continue;
      const parts = path.split('.');
      let cur = patch;
      parts.slice(0, -1).forEach((p) => { cur = cur[p] = cur[p] || {}; });
      cur[parts[parts.length - 1]] = v;
    }
    if (!Object.keys(patch).length) { App.showResult(out, true, 'No changes to apply.'); return; }
    btn.disabled = true;
    try {
      const r = await App.getJson('/api/config', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(patch)
      });
      if (r.ok) {
        const h = r.body && (r.body.config_hash || (r.body.settings && r.body.settings.config_hash));
        App.showResult(out, true, 'Settings applied' + (h ? ' (config ' + h + ')' : '') + '.');
        App.loadSettingsKeepResult(out);
      } else {
        const d = r.body && r.body.detail;
        App.showResult(out, false, 'Not applied (' + r.status + '): ' + (typeof d === 'string' ? d : JSON.stringify(d || 'request rejected')));
      }
    } catch (e) {
      App.showResult(out, false, 'Could not reach the server.');
    } finally { btn.disabled = false; }
  };

  // Refresh values after a successful apply without losing the result message.
  App.loadSettingsKeepResult = async function (out) {
    const msg = out.textContent.replace(/^(OK|Error): /, '');
    await App.loadSettings();
    const bar = document.querySelector('#settings-body .apply-row > div');
    if (bar) App.showResult(bar, true, msg);
  };

  App.showResult = function (out, ok, msg) {
    out.textContent = '';
    out.appendChild(el('div', 'result ' + (ok ? 'ok' : 'bad'), (ok ? 'OK: ' : 'Error: ') + msg));
  };

  /* ---------- Init ---------- */
  // Sample questions shown on the home page. Clicking fills the box (does not submit).
  App.SAMPLES = [
    'What are the contraindications of warfarin?',
    'Can warfarin and ibuprofen be taken together?',
    'What are the documented side effects of warfarin?',
    'What does the document say about warfarin and pregnancy?',
    'What is the INR and why does it need to be monitored?',
    'Is a boxed warning documented for bleeding risk?',
    'What are the side effects of metformin?  (not in the documents: shows how it declines)'
  ];

  App.renderSamples = function () {
    const box = $('samples');
    box.textContent = '';
    App.SAMPLES.forEach((text) => {
      const b = el('button', 'btn btn-small sample', text);
      b.type = 'button';
      b.addEventListener('click', () => {
        const q = $('question');
        q.value = text.replace(/\s+\(not in the documents.*$/, '');
        q.focus();
        q.setSelectionRange(q.value.length, q.value.length);
      });
      box.appendChild(b);
    });
  };

  App.init = function () {
    App.initTabs();
    App.renderSamples();
    $('ask-form').addEventListener('submit', (e) => { e.preventDefault(); App.ask(); });
    $('question').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); App.ask(); }
    });
    $('stop-btn').addEventListener('click', App.stop);
    $('drawer-toggle').addEventListener('click', App.toggleDrawer);
    $('fb-up').addEventListener('click', () => App.sendFeedback('up'));
    $('fb-down').addEventListener('click', () => App.sendFeedback('down'));
    $('kpi-refresh').addEventListener('click', App.loadKpis);
    $('settings-refresh').addEventListener('click', App.loadSettings);
  };

  window.CareApp = App;
  App.init();
})();
