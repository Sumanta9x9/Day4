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
    s.textContent = 'Total ' + ms(t.total) + ' | first token ' + ms(t.llm_ttft) + ' | trace ';
    s.appendChild(el('code', null, d.trace_id || '-'));
    $('answer-meta').hidden = false;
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
      ['Time to first token p50 / p95', ms(tt.p50) + ' / ' + ms(tt.p95)],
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

  App.renderSettings = function (host, cfg) {
    const debug = !!cfg.debug_ui;
    const settings = cfg.settings || {};
    const note = el('div', 'card');
    note.style.marginBottom = '24px';
    note.appendChild(el('p', null, debug
      ? 'Query-time settings can be edited below. Index-time settings (chunking, dense, bm25, hnsw) are read-only because changing them requires re-ingesting the documents.'
      : 'All settings are read-only. Index-time parameters need a re-ingest to change, and query-time editing is disabled on this server.'));
    host.appendChild(note);

    const inputs = [];
    const flat = App.flatten(settings, '', []);
    const stages = App.STAGES.concat(Object.keys(settings).filter((s) => App.STAGES.indexOf(s) < 0));
    stages.forEach((stage) => {
      const rows = flat.filter(([p]) => p.split('.')[0] === stage);
      if (!rows.length) return;
      const g = el('div', 'card set-group');
      g.appendChild(el('h3', null, stage));
      rows.forEach(([path, val]) => {
        const spec = debug && cfg.editable ? cfg.editable[path] : null;  // the server decides what is editable
        const editable = !!spec;
        const row = el('div', 'set-row');
        if (editable) {
          const id = 'set-' + path.replace(/\./g, '-');
          const lab = el('label', null, path.slice(stage.length + 1));
          lab.htmlFor = id;
          row.appendChild(lab);
          const inp = document.createElement('input');
          inp.id = id;
          inp.type = 'number';
          inp.min = spec.min; inp.max = spec.max;
          inp.step = spec.type === 'int' ? '1' : 'any';
          inp.value = val === null || val === undefined ? '' : val;
          if (spec.nullable) inp.placeholder = 'off (none)';
          row.appendChild(inp);
          row.appendChild(el('span', 'tag edit', 'editable'));
          inputs.push({ path, inp, orig: val === undefined ? null : val, spec });
        } else {
          row.appendChild(el('span', 'k', path.slice(stage.length + 1)));
          row.appendChild(el('span', 'v', typeof val === 'object' ? JSON.stringify(val) : String(val)));
          row.appendChild(el('span', 'tag', 'read-only'));
        }
        g.appendChild(row);
      });
      host.appendChild(g);
    });

    if (debug) {
      const bar = el('div', 'apply-row');
      const btn = el('button', 'btn btn-primary', 'Apply');
      btn.type = 'button';
      const out = el('div');
      out.setAttribute('role', 'status');
      btn.addEventListener('click', () => App.applyConfig(inputs, out, btn));
      bar.appendChild(btn);
      bar.appendChild(out);
      host.appendChild(bar);
    }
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
