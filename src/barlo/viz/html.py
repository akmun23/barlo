"""Write a self-contained HTML replay of a simulated Barlo game."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def write_replay_html(replay: dict[str, Any], out_path: str | Path) -> Path:
    """Render a replay dict from ``barlo.play.runner.run_game`` to one HTML file."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(replay, ensure_ascii=False).replace("</", "<\\/")
    title = html.escape(
        f"Barlo — {replay.get('model', 'model')} — {replay.get('deck')} / stake {replay.get('stake')} / seed {replay.get('seed')}"
    )
    page = _TEMPLATE.replace("__TITLE__", title).replace("__PAYLOAD__", payload)
    out.write_text(page, encoding="utf-8")
    return out


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#12131a; --panel:#1b1d29; --panel2:#242739; --text:#eceef7; --muted:#9499b3;
          --accent:#5b8cff; --good:#35c78a; --bad:#ff5d6c; --gold:#f5c451; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); }
  header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:12px 18px;
           background: var(--panel); border-bottom:1px solid #2c3048; position:sticky; top:0; z-index:5; }
  header h1 { font-size:16px; margin:0 12px 0 0; font-weight:650; }
  .pill { background:var(--panel2); border-radius:999px; padding:4px 11px; font-size:12px; color:var(--muted); }
  .pill b { color:var(--text); font-weight:600; }
  .controls { margin-left:auto; display:flex; gap:8px; align-items:center; }
  button, select { background:var(--panel2); color:var(--text); border:1px solid #3a3f5e; border-radius:8px;
                   padding:6px 11px; font-size:13px; cursor:pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); color:#fff; font-weight:600; }
  main { display:grid; grid-template-columns: minmax(0, 1fr) 320px; gap:14px; padding:14px 18px 40px; max-width:1400px; margin:0 auto; }
  @media (max-width: 950px) { main { grid-template-columns: 1fr; } }
  .panel { background: var(--panel); border:1px solid #272b42; border-radius:12px; padding:12px 14px; margin-bottom:12px; }
  .stats { display:grid; grid-template-columns: repeat(auto-fit, minmax(105px, 1fr)); gap:10px; }
  .stat { background: var(--panel2); border-radius:9px; padding:8px 10px; }
  .stat .k { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
  .stat .v { font-size:17px; font-weight:650; margin-top:2px; }
  .section-title { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin:2px 0 8px; }
  .cards { display:flex; flex-wrap:wrap; gap:8px; }
  .card { min-width:58px; padding:7px 9px; border-radius:8px; background:var(--panel2); border:1px solid #363b58;
          text-align:center; font-weight:650; font-size:15px; position:relative; }
  .card.playing { background:#f4f1e8; color:#1a1a1a; border-color:#d8d3c4; }
  .card.playing .suit.red { color:#c22f3c; }
  .card.joker { background:#3a2f5e; border-color:#6a55ad; font-size:13px; font-weight:600; }
  .card.picked { outline:3px solid var(--gold); box-shadow:0 0 0 4px rgba(245,196,81,.25); transform:translateY(-3px); }
  .card .sub { font-size:10px; font-weight:500; color:var(--muted); margin-top:3px; }
  .card.playing .sub { color:#5a5548; }
  .card.hidden { opacity:.5; }
  .card .cost { position:absolute; top:-7px; right:-7px; background:#1b1d29; color:var(--gold);
                border-radius:999px; font-size:10px; padding:1px 5px; border:1px solid #4c5175; }
  .card.face-down { background:#2b2f47; color:var(--muted); }
  .empty { color:var(--muted); font-size:13px; font-style:italic; }
  aside .action { background: linear-gradient(160deg, #24335f, #1c2444); border:1px solid #3f5497;
                  border-radius:12px; padding:14px; margin-bottom:12px; }
  aside .action .lbl { font-size:11px; color:#a9b8e8; text-transform:uppercase; letter-spacing:.08em; }
  aside .action .verb { font-size:20px; font-weight:700; margin-top:4px; line-height:1.25; }
  aside .action .meta { font-size:12px; color:var(--muted); margin-top:6px; }
  .log { max-height: 520px; overflow:auto; font-size:12px; }
  .log .row { display:flex; gap:8px; padding:4px 6px; border-radius:6px; }
  .log .row.current { background:#2c355a; }
  .log .n { color:var(--muted); min-width:34px; }
  .banner { padding:10px 14px; border-radius:10px; font-weight:650; margin-bottom:12px; }
  .banner.won { background:rgba(53,199,138,.15); border:1px solid var(--good); color:var(--good); }
  .banner.lost { background:rgba(255,93,108,.12); border:1px solid var(--bad); color:var(--bad); }
  .banner.playing { background:rgba(91,140,255,.12); border:1px solid var(--accent); color:#b9ccff; }
  .progress { height:4px; background:#272b42; border-radius:2px; overflow:hidden; margin-top:10px; }
  .progress > div { height:100%; background:var(--accent); width:0; }
  .muted { color:var(--muted); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>Barlo replay</h1>
  <span class="pill">model <b id="h-model"></b></span>
  <span class="pill">deck <b id="h-deck"></b></span>
  <span class="pill">stake <b id="h-stake"></b></span>
  <span class="pill">seed <b id="h-seed"></b></span>
  <div class="controls">
    <button id="btn-prev" title="Previous (←)">◀ Prev</button>
    <button id="btn-play" class="primary" title="Play/Pause (space)">▶ Play</button>
    <button id="btn-next" title="Next (→)">Next ▶</button>
    <select id="speed" title="Playback speed">
      <option value="2000">0.5×</option>
      <option value="1000">1×</option>
      <option value="500" selected>2×</option>
      <option value="250">4×</option>
      <option value="80">12×</option>
    </select>
  </div>
</header>
<main>
  <section>
    <div id="banner" class="banner playing"></div>
    <div class="panel">
      <div class="stats" id="stats"></div>
      <div class="progress"><div id="prog"></div></div>
    </div>
    <div class="panel">
      <div class="section-title">Hand</div>
      <div class="cards" id="hand"></div>
    </div>
    <div class="panel">
      <div class="section-title">Jokers</div>
      <div class="cards" id="jokers"></div>
      <div class="section-title" style="margin-top:12px">Consumables</div>
      <div class="cards" id="consumables"></div>
    </div>
    <div class="panel" id="shop-panel">
      <div class="section-title">Shop</div>
      <div class="cards" id="shop"></div>
      <div class="section-title" style="margin-top:12px">Vouchers &amp; boosters</div>
      <div class="cards" id="shop-extra"></div>
    </div>
    <div class="panel" id="pack-panel">
      <div class="section-title">Pack</div>
      <div class="cards" id="pack"></div>
    </div>
  </section>
  <aside>
    <div class="action">
      <div class="lbl" id="action-idx">Decision</div>
      <div class="verb" id="action-verb">—</div>
      <div class="meta" id="action-meta"></div>
    </div>
    <div class="panel">
      <div class="section-title">Action log</div>
      <div class="log" id="log"></div>
    </div>
  </aside>
</main>
<script id="replay-data" type="application/json">__PAYLOAD__</script>
<script>
(function(){
  const replay = JSON.parse(document.getElementById('replay-data').textContent);
  const steps = replay.steps || [];
  const N = steps.length;
  let cur = 0, timer = null, playing = false;

  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  const fmt = n => {
    n = Number(n || 0);
    if (Math.abs(n) >= 1e9) return (n/1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return (n/1e6).toFixed(2) + 'M';
    if (Math.abs(n) >= 1e4) return (n/1e3).toFixed(1) + 'K';
    return Number.isInteger(n) ? String(n) : n.toFixed(1);
  };

  $('h-model').textContent = replay.model || '—';
  $('h-deck').textContent = (replay.deck || '').replace(/^b_/, '');
  $('h-stake').textContent = replay.stake ?? '—';
  $('h-seed').textContent = replay.seed ?? '—';

  function cardEl(c, picked, idx){
    const cls = ['card', c.kind === 'playing' ? 'playing' : '', c.kind === 'card' ? 'joker' : '', c.face_down ? 'face-down' : ''];
    if (picked && picked.includes(idx)) cls.push('picked');
    let main = esc(c.label || '?');
    if (c.kind === 'playing') {
      const suit = (c.suit === '♥' || c.suit === '♦') ? 'red' : '';
      main = esc(c.rank || '') + '<span class="suit ' + suit + '">' + esc(c.suit || '') + '</span>';
    }
    const bits = [];
    if (c.enhancement) bits.push(esc(c.enhancement));
    if (c.edition) bits.push(esc(c.edition));
    if (c.seal) bits.push('seal:' + esc(c.seal));
    if (c.eternal) bits.push('eternal');
    if (c.rental) bits.push('rental');
    if (c.perishable) bits.push('perish ' + c.perishable);
    if (c.debuff) bits.push('debuffed');
    const sub = bits.length ? '<div class="sub">' + bits.join(' · ') + '</div>' : '';
    const cost = (c.cost > 0 && c.kind === 'card') ? '<span class="cost">$' + esc(c.cost) + '</span>' : '';
    return '<div class="' + cls.join(' ') + '" title="' + esc(c.center || c.label || '') + '">' + main + sub + cost + '</div>';
  }

  function renderCards(el, cards, picks){
    el.innerHTML = (cards && cards.length)
      ? cards.map((c, i) => cardEl(c, picks, i)).join('')
      : '<span class="empty">none</span>';
  }

  function render(){
    const last = N > 0 && cur >= N;
    const step = N > 0 ? steps[Math.min(cur, N - 1)] : null;
    const st = last ? replay.final_state : (step ? step.state : replay.final_state);
    const act = step ? step.action : null;
    const picks = (last || !act) ? [] : (act.picks || []);
    const result = replay.result || {};

    if (last) {
      $('banner').className = 'banner ' + (result.won ? 'won' : 'lost');
      $('banner').textContent = result.won
        ? `Run won at ante ${result.ante} (${result.decisions} decisions, ${result.seconds}s in the simulator).`
        : `Run ended at ante ${result.ante} (${result.decisions} decisions, ${result.seconds}s in the simulator).`;
    } else {
      $('banner').className = 'banner playing';
      const round = st.round ? `ante ${st.ante} · round ${st.round}` : `ante ${st.ante}`;
      $('banner').textContent = `Decision ${cur + 1} / ${N} — ${round}${st.is_boss ? ' · boss blind' : ''}`;
    }
    $('prog').style.width = (N ? Math.round(100 * (cur / N)) : 100) + '%';

    const stats = [
      ['Ante', st.ante], ['Dollars', '$' + fmt(st.dollars)],
      ['Score', fmt(st.chips)], ['Blind target', fmt(st.blind_chips)],
      ['Blind', st.blind || '—'], ['Hands left', st.hands_left],
      ['Discards left', st.discards_left], ['Hand size', st.hand_size],
      ['Deck', st.deck_size],
    ];
    $('stats').innerHTML = stats.map(([k, v]) =>
      '<div class="stat"><div class="k">' + esc(k) + '</div><div class="v">' + esc(v) + '</div></div>').join('');

    renderCards($('hand'), st.hand, picks);
    renderCards($('jokers'), st.jokers, []);
    renderCards($('consumables'), st.consumables, []);
    renderCards($('shop'), st.shop, []);
    const extra = [].concat(
      (st.vouchers || []).map(c => Object.assign({}, c, { label: 'Voucher: ' + c.label })),
      (st.boosters || []).map(c => Object.assign({}, c, { label: 'Booster: ' + c.label }))
    );
    renderCards($('shop-extra'), extra, []);
    $('shop-panel').style.display = (st.shop && st.shop.length) || extra.length ? '' : 'none';
    renderCards($('pack'), st.pack, []);
    $('pack-panel').style.display = (st.pack && st.pack.length) ? '' : 'none';

    if (last) {
      $('action-idx').textContent = 'End of game';
      $('action-verb').textContent = result.won ? 'Run won' : 'Run over';
      $('action-meta').textContent = `ante ${result.ante} · ${result.decisions} decisions · ${result.seconds}s`;
    } else if (act) {
      $('action-idx').textContent = 'Decision ' + (cur + 1) + (act.picks && act.picks.length ? ' · picked hand #' + act.picks.map(i => i + 1).join(',') : '');
      $('action-verb').textContent = act.label || act.action;
      const value = (typeof step.value === 'number') ? ` · critic value ${step.value.toFixed(2)}` : '';
      $('action-meta').textContent = (act.action || '') + value;
    }

    $('log').innerHTML = steps.map((s, i) =>
      '<div class="row ' + (i === cur && !last ? 'current' : '') + '" data-i="' + i + '">' +
      '<span class="n">' + (i + 1) + '</span><span>' + esc((s.action || {}).label || '') + '</span></div>'
    ).reverse().join('');
    const curRow = $('log').querySelector('.row.current');
    if (curRow) curRow.scrollIntoView({block: 'nearest'});
  }

  function go(i){ cur = Math.max(0, Math.min(N, i)); render(); }
  function step(d){ if (playing) stop(); go(cur + d); }
  function play(){
    if (cur >= N) go(0);
    playing = true; $('btn-play').textContent = '⏸ Pause';
    const tick = () => {
      if (!playing) return;
      if (cur >= N) { stop(); return; }
      cur += 1; render();
      timer = setTimeout(tick, Number($('speed').value));
    };
    tick();
  }
  function stop(){ playing = false; clearTimeout(timer); $('btn-play').textContent = '▶ Play'; }

  $('btn-prev').onclick = () => step(-1);
  $('btn-next').onclick = () => step(1);
  $('btn-play').onclick = () => playing ? stop() : play();
  $('speed').onchange = () => { if (playing) { stop(); play(); } };
  $('log').onclick = e => { const r = e.target.closest('.row'); if (r) { stop(); go(Number(r.dataset.i)); } };
  document.addEventListener('keydown', e => {
    if (e.key === 'ArrowLeft') { stop(); go(cur - 1); }
    else if (e.key === 'ArrowRight') { stop(); go(cur + 1); }
    else if (e.key === ' ') { e.preventDefault(); playing ? stop() : play(); }
  });
  render();
})();
</script>
</body>
</html>
"""
