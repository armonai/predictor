"""Zero-dependency predictor UI with specialist agent panel.

Run:  python app.py
Open: http://localhost:8000

Authentication: create config.json alongside app.py with:
  {"auth_user": "admin", "auth_pass": "your-password"}
If config.json is missing or has no auth fields, the app runs without auth.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import secrets
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import daily
import grader
import nba_daily
import nba_grader
import wnba_daily
import wnba_grader

HERE = Path(__file__).parent
CACHE = HERE / "latest.json"
NBA_CACHE = HERE / "nba_latest.json"
NBA_HISTORY_DIR = HERE / "nba_history"
WNBA_CACHE = HERE / "wnba_latest.json"
WNBA_HISTORY_DIR = HERE / "wnba_history"
CONFIG = HERE / "config.json"
PORT = 8000


def _load_config() -> dict:
    """Load config.json if it exists."""
    if not CONFIG.exists():
        return {}
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_auth(cfg: dict) -> tuple[str, str] | None:
    """Return (username, password) from config, or None if unset."""
    user = cfg.get("auth_user", "").strip()
    pw = cfg.get("auth_pass", "").strip()
    if user and pw:
        return user, pw
    return None


def _load_allowed_ips(cfg: dict) -> set[str] | None:
    """Return set of allowed IPs, or None if unrestricted."""
    ips = cfg.get("allowed_ips", [])
    if not ips:
        return None
    return set(ips)


_CFG = _load_config()
AUTH_CREDS = _load_auth(_CFG)
ALLOWED_IPS = _load_allowed_ips(_CFG)

MARKET_META = {
    "u45": {"title": "Under 4.5 accumulator", "tag": "U4.5", "emoji": "🛡"},
}


def get_payload(force: bool = False) -> dict:
    if force or not CACHE.exists():
        return daily.run()
    payload = json.loads(CACHE.read_text(encoding="utf-8"))
    if "markets" not in payload:  # legacy single-market cache
        return daily.run()
    generated = datetime.fromisoformat(payload["generated_at"])
    if generated.date() != datetime.now().date():
        return daily.run()
    return payload


def get_nba_payload(force: bool = False) -> dict:
    if force or not NBA_CACHE.exists():
        return nba_daily.run()
    payload = json.loads(NBA_CACHE.read_text(encoding="utf-8"))
    try:
        generated = datetime.fromisoformat(payload["generated_at"])
    except (KeyError, ValueError):
        return nba_daily.run()
    if generated.date() != datetime.now().date():
        return nba_daily.run()
    return payload


def get_wnba_payload(force: bool = False) -> dict:
    if force or not WNBA_CACHE.exists():
        return wnba_daily.run()
    payload = json.loads(WNBA_CACHE.read_text(encoding="utf-8"))
    try:
        generated = datetime.fromisoformat(payload["generated_at"])
    except (KeyError, ValueError):
        return wnba_daily.run()
    if generated.date() != datetime.now().date():
        return wnba_daily.run()
    return payload


def _agent_card(agent: dict) -> str:
    emoji = html.escape(agent.get("emoji") or "*")
    return f"""
    <div class="agent">
      <div class="agent-icon">{emoji}</div>
      <div>
        <div class="agent-name">{html.escape(agent['name'])}</div>
        <div class="agent-spec">{html.escape(agent['specialty'])}</div>
      </div>
    </div>"""


def _verdict_row(v: dict) -> str:
    return f"""
    <tr>
      <td class="v-agent">{html.escape(v['agent'])}</td>
      <td class="v-conf">
        <div class="mini-bar"><div class="mini-fill" style="width:{v['confidence']}%"></div></div>
        <span>{v['confidence']:.1f}%</span>
      </td>
      <td class="v-reason">{html.escape(v['reasoning'])}</td>
    </tr>"""


def _leg_card(idx: int, leg: dict) -> str:
    rows = "".join(_verdict_row(v) for v in leg["verdicts"])
    return f"""
    <div class="leg">
      <div class="leg-head">
        <span class="leg-num">Leg {idx}</span>
        <span class="league">{html.escape(leg['league'])} · {html.escape(leg.get('kickoff',''))}</span>
        <span class="odds">@ {leg['odds']:.2f}</span>
      </div>
      <div class="fixture">{html.escape(leg['fixture'])}</div>
      <div class="market">📉 {html.escape(leg['market'])}</div>
      <div class="confidence">
        <div class="bar"><div class="fill" style="width:{leg['consensus']}%"></div></div>
        <span>Panel consensus {leg['consensus']:.1f}% (weakest {leg['weakest']:.1f}%)</span>
      </div>
      <details>
        <summary>Agent verdicts ({len(leg['verdicts'])})</summary>
        <table>{rows}</table>
      </details>
    </div>"""


def _match_card(m: dict, market_tag: str) -> str:
    rows = "".join(_verdict_row(v) for v in m["verdicts"])
    odds = m.get("market_odds")
    odds_txt = f"@ {odds:.2f}" if odds else "—"
    return f"""
    <div class="match">
      <div class="match-head">
        <strong>{html.escape(m['fixture'])}</strong>
        <span>{html.escape(m['league'])} · {html.escape(m.get('kickoff',''))}</span>
      </div>
      <div class="match-meta">
        <span>{market_tag} {odds_txt}</span>
        <span>Consensus <strong>{m['consensus']:.1f}%</strong></span>
        <span>Weakest {m['weakest']:.1f}%</span>
      </div>
      <details><summary>Agent verdicts</summary><table>{rows}</table></details>
    </div>"""


def _market_section(key: str, market: dict) -> str:
    meta = MARKET_META[key]
    legs_html = "".join(_leg_card(i, leg) for i, leg in enumerate(market["legs"], 1))
    legs_count = len(market["legs"])
    return f"""
  <h2>{html.escape(meta['emoji'])} {html.escape(meta['title'])}</h2>
  <div class="summary">
    <div class="card"><div class="k">Total odds</div><div class="v">{market['total_odds']:.2f}</div></div>
    <div class="card"><div class="k">Legs</div><div class="v">{legs_count}</div></div>
    <div class="card"><div class="k">Avg consensus</div><div class="v">{market['avg_confidence']:.1f}%</div></div>
    <div class="card"><div class="k">$10 returns</div><div class="v">${10 * market['total_odds']:.2f}</div></div>
  </div>
  {legs_html or '<div class="card">No qualifying picks today.</div>'}"""


def _tab_panel(key: str, panel_title: str, payload: dict) -> str:
    meta = MARKET_META[key]
    tab_label = meta["tag"]
    agents_html = "".join(_agent_card(a) for a in payload["panels"].get(key, []))
    market = payload["markets"][key]
    market_html = _market_section(key, market)
    matches_html = "".join(_match_card(m, tab_label) for m in market["all_matches"])
    return f"""
  <section class="tab-panel" data-tab="{key}">
    <h2>{html.escape(meta['emoji'])} {html.escape(panel_title)}</h2>
    <div class="agents">{agents_html}</div>
    {market_html}
    <h2>Analysed fixtures ({tab_label})</h2>
    {matches_html}
  </section>"""


def _nba_verdict_row(v: dict) -> str:
    return f"""
    <tr>
      <td class="v-agent">{html.escape(v['agent'])}</td>
      <td class="v-conf">
        <div class="mini-bar"><div class="mini-fill" style="width:{v['confidence']}%"></div></div>
        <span>{v['confidence']:.1f}%</span>
      </td>
      <td class="v-reason">
        <strong>{v['expected_total']:.1f}pts</strong> &middot; {html.escape(v['reasoning'])}
      </td>
    </tr>"""


def _nba_pick_card(idx: int, pick: dict, slate_lookup: dict) -> str:
    slate = slate_lookup.get(pick.get("event_id", ""), {})
    verdicts = slate.get("verdicts", [])
    rows = "".join(_nba_verdict_row(v) for v in verdicts)
    side_color = "#7cf2c6" if pick["side"] == "Under" else "#ffd479"
    edge_str = f"{pick['edge']:+}" if pick.get("edge") is not None else "—"
    return f"""
    <div class="leg">
      <div class="leg-head">
        <span class="leg-num">Pick {idx}</span>
        <span class="league">NBA &middot; {html.escape(pick.get('kickoff', ''))}</span>
        <span class="odds" style="color:{side_color}">{html.escape(pick['side'])} {pick['line']}</span>
      </div>
      <div class="fixture">{html.escape(pick['fixture'])}</div>
      <div class="market">Model {pick['model_total']:.1f} pts &middot; line {pick['line']} &middot; edge {edge_str}pts</div>
      <div class="confidence">
        <div class="bar"><div class="fill" style="width:{pick['confidence']}%"></div></div>
        <span>Panel consensus {pick['confidence']:.1f}%</span>
      </div>
      <details>
        <summary>Agent verdicts ({len(verdicts)})</summary>
        <table>{rows}</table>
      </details>
    </div>"""


def _nba_slate_row(g: dict) -> str:
    rows = "".join(_nba_verdict_row(v) for v in g.get("verdicts", []))
    line_str = f"{g['book_line']}" if g.get("book_line") is not None else "—"
    edge = g.get("edge_pts")
    edge_str = f"{edge:+.1f}" if edge is not None else "—"
    return f"""
    <div class="match">
      <div class="match-head">
        <strong>{html.escape(g['fixture'])}</strong>
        <span>NBA &middot; {html.escape(g.get('kickoff', ''))}</span>
      </div>
      <div class="match-meta">
        <span>Line {line_str}</span>
        <span>Model <strong>{g['model_total']:.1f}</strong></span>
        <span>Edge {edge_str}pts</span>
        <span>Side {html.escape(g.get('side', '—'))}</span>
        <span>Conf <strong>{g['confidence']:.1f}%</strong></span>
      </div>
      <details><summary>Agent verdicts</summary><table>{rows}</table></details>
    </div>"""


def _nba_tab_panel(nba_payload: dict) -> str:
    picks = nba_payload.get("picks", [])
    slate = nba_payload.get("slate", [])
    slate_lookup = {s.get("event_id", ""): s for s in slate}
    threshold = nba_payload.get("consensus_threshold", 0.65) * 100
    pick_cards = "".join(_nba_pick_card(i, p, slate_lookup) for i, p in enumerate(picks, 1))
    slate_cards = "".join(_nba_slate_row(g) for g in slate)
    agents_html = "".join(_agent_card(a) for a in nba_payload.get("panel", []))
    agents_block = f'<div class="agents">{agents_html}</div>' if agents_html else ''
    summary = f"""
    <div class="summary">
      <div class="card"><div class="k">Slate</div><div class="v">{len(slate)}</div></div>
      <div class="card"><div class="k">Picks ≥ {threshold:.0f}%</div><div class="v">{len(picks)}</div></div>
    </div>"""
    if not picks:
        pick_cards = '<div class="card">No NBA picks above threshold today. Slate analysed below.</div>'
    return f"""
  <section class="tab-panel" data-tab="nba">
    <h2>🏀 NBA Totals (Over/Under)
      <span class="badge pending" style="margin-left:8px">BETA</span></h2>
    {agents_block}
    <div class="card" style="margin-bottom:14px;font-size:13px;color:#cfd9ec;line-height:1.5">
      Brand-new market with zero calibration history. Stats sourced from
      basketball-reference 2025-26 regular-season tables. Picks fire only when
      the agent panel disagrees with the bookmaker line by enough to clear
      the {threshold:.0f}% Guardian-capped confidence threshold. Treat as
      experimental until 2 weeks of graded picks confirm the edge is real.
    </div>
    {summary}
    {pick_cards}
    <h2>Today's full slate</h2>
    {slate_cards or '<div class="card">No NBA games today.</div>'}
  </section>"""


def _wnba_verdict_row(v: dict) -> str:
    return f"""
    <tr>
      <td class="v-agent">{html.escape(v['agent'])}</td>
      <td class="v-conf">
        <div class="mini-bar"><div class="mini-fill" style="width:{v['confidence']}%"></div></div>
        <span>{v['confidence']:.1f}%</span>
      </td>
      <td class="v-reason">
        <strong>{v['expected_total']:.1f}pts</strong> &middot; {html.escape(v['reasoning'])}
      </td>
    </tr>"""


def _wnba_pick_card(idx: int, pick: dict, slate_lookup: dict) -> str:
    slate = slate_lookup.get(pick.get("event_id", ""), {})
    verdicts = slate.get("verdicts", [])
    rows = "".join(_wnba_verdict_row(v) for v in verdicts)
    side_color = "#7cf2c6" if pick["side"] == "Under" else "#ffd479"
    edge_str = f"{pick['edge']:+}" if pick.get("edge") is not None else "—"
    return f"""
    <div class="leg">
      <div class="leg-head">
        <span class="leg-num">Pick {idx}</span>
        <span class="league">WNBA &middot; {html.escape(pick.get('kickoff', ''))}</span>
        <span class="odds" style="color:{side_color}">{html.escape(pick['side'])} {pick['line']}</span>
      </div>
      <div class="fixture">{html.escape(pick['fixture'])}</div>
      <div class="market">Model {pick['model_total']:.1f} pts &middot; line {pick['line']} &middot; edge {edge_str}pts</div>
      <div class="confidence">
        <div class="bar"><div class="fill" style="width:{pick['confidence']}%"></div></div>
        <span>Panel consensus {pick['confidence']:.1f}%</span>
      </div>
      <details>
        <summary>Agent verdicts ({len(verdicts)})</summary>
        <table>{rows}</table>
      </details>
    </div>"""


def _wnba_slate_row(g: dict) -> str:
    rows = "".join(_wnba_verdict_row(v) for v in g.get("verdicts", []))
    line_str = f"{g['book_line']}" if g.get("book_line") is not None else "—"
    edge = g.get("edge_pts")
    edge_str = f"{edge:+.1f}" if edge is not None else "—"
    return f"""
    <div class="match">
      <div class="match-head">
        <strong>{html.escape(g['fixture'])}</strong>
        <span>WNBA &middot; {html.escape(g.get('kickoff', ''))}</span>
      </div>
      <div class="match-meta">
        <span>Line {line_str}</span>
        <span>Model <strong>{g['model_total']:.1f}</strong></span>
        <span>Edge {edge_str}pts</span>
        <span>Side {html.escape(g.get('side', '—'))}</span>
        <span>Conf <strong>{g['confidence']:.1f}%</strong></span>
      </div>
      <details><summary>Agent verdicts</summary><table>{rows}</table></details>
    </div>"""


def _wnba_tab_panel(wnba_payload: dict) -> str:
    picks = wnba_payload.get("picks", [])
    slate = wnba_payload.get("slate", [])
    slate_lookup = {s.get("event_id", ""): s for s in slate}
    threshold = wnba_payload.get("consensus_threshold", 0.65) * 100
    pick_cards = "".join(_wnba_pick_card(i, p, slate_lookup) for i, p in enumerate(picks, 1))
    slate_cards = "".join(_wnba_slate_row(g) for g in slate)
    agents_html = "".join(_agent_card(a) for a in wnba_payload.get("panel", []))
    agents_block = f'<div class="agents">{agents_html}</div>' if agents_html else ''
    summary = f"""
    <div class="summary">
      <div class="card"><div class="k">Slate</div><div class="v">{len(slate)}</div></div>
      <div class="card"><div class="k">Picks ≥ {threshold:.0f}%</div><div class="v">{len(picks)}</div></div>
    </div>"""
    if not picks:
        pick_cards = '<div class="card">No WNBA picks above threshold today. Slate analysed below.</div>'
    return f"""
  <section class="tab-panel" data-tab="wnba">
    <h2>🏀 WNBA Totals (Over/Under)
      <span class="badge pending" style="margin-left:8px">BETA</span></h2>
    {agents_block}
    <div class="card" style="margin-bottom:14px;font-size:13px;color:#cfd9ec;line-height:1.5">
      Brand-new market with zero calibration history. Team stats seeded from
      basketball-reference 2025 regular-season tables (the 2026 season was
      days old at seed time); expansion sides Toronto Tempo and Portland Fire
      use league-average stats until they build a record. Picks fire only
      when the agent panel disagrees with the bookmaker line by enough to
      clear the {threshold:.0f}% Guardian-capped confidence threshold. Treat
      as experimental until 2 weeks of graded picks confirm the edge is real.
    </div>
    {summary}
    {pick_cards}
    <h2>Today's full slate</h2>
    {slate_cards or '<div class="card">No WNBA games today.</div>'}
  </section>"""


def render(payload: dict, nba_payload: dict | None = None,
           wnba_payload: dict | None = None) -> str:
    markets_in_payload = [k for k in ("u45",) if k in payload["markets"]]
    nav_items = "".join(
        f'<a href="#{k}" class="tab-link" data-tab="{k}">{html.escape(MARKET_META[k]["tag"])}</a>'
        for k in markets_in_payload
    )
    nba_nav = '<a href="#nba" class="tab-link" data-tab="nba">NBA</a>' if nba_payload else ""
    wnba_nav = '<a href="#wnba" class="tab-link" data-tab="wnba">WNBA</a>' if wnba_payload else ""
    nav = f"""
    <nav class="tabs">
      {nav_items}
      {nba_nav}
      {wnba_nav}
      <a href="/history" class="tab-link">Performance</a>
    </nav>"""
    tab_panels = "".join([
        _tab_panel("u45", "Under 4.5 panel", payload) if "u45" in markets_in_payload else "",
        _nba_tab_panel(nba_payload) if nba_payload else "",
        _wnba_tab_panel(wnba_payload) if wnba_payload else "",
    ])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>⚽ Agent Panel — Predictor</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif;
          background: radial-gradient(ellipse at top, #14233f, #070c18 60%);
          color:#e6edf7; margin:0; padding:28px; min-height:100vh; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end;
            border-bottom:1px solid #1f2a40; padding-bottom:18px; margin-bottom:28px; gap:20px; }}
  h1 {{ margin:0; font-size:28px; letter-spacing:.3px; }}
  h1 small {{ font-size:13px; color:#8aa0c2; font-weight:400; display:block; margin-top:4px; }}
  .meta {{ color:#8aa0c2; font-size:13px; }}
  button {{ background:#5fb7ff; color:#06122a; border:0; border-radius:8px;
            padding:11px 20px; font-weight:700; cursor:pointer; font-size:14px; }}
  button:hover {{ background:#7cc4ff; }}
  .summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
              gap:14px; margin-bottom:22px; }}
  .card {{ background:#121a2e; border:1px solid #1f2a40; border-radius:14px;
           padding:18px 22px; }}
  .card .k {{ font-size:11px; text-transform:uppercase; color:#8aa0c2; letter-spacing:1.2px; }}
  .card .v {{ font-size:26px; font-weight:800; color:#7cf2c6; margin-top:4px; }}
  h2 {{ margin:36px 0 14px; font-size:19px; color:#cfd9ec;
        display:flex; align-items:center; gap:8px; }}
  h2::before {{ content:""; width:4px; height:18px; background:#5fb7ff; border-radius:2px; }}
  .agents {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; }}
  .agent {{ background:#121a2e; border:1px solid #1f2a40; border-radius:12px;
            padding:14px; display:flex; gap:12px; align-items:center; }}
  .agent-icon {{ font-size:22px; width:40px; height:40px; border-radius:10px;
                 background:#1b2540; display:flex; align-items:center; justify-content:center; }}
  .agent-name {{ font-weight:700; }}
  .agent-spec {{ font-size:12px; color:#8aa0c2; }}
  .leg, .match {{ background:#121a2e; border:1px solid #1f2a40; border-radius:14px;
                  padding:18px 22px; margin-bottom:14px; }}
  .leg-head, .match-head {{ display:flex; justify-content:space-between; gap:10px;
                             font-size:12px; text-transform:uppercase; color:#8aa0c2;
                             letter-spacing:1px; }}
  .leg-num {{ color:#7cf2c6; font-weight:800; }}
  .odds {{ color:#ffd479; font-weight:800; }}
  .fixture {{ font-size:19px; font-weight:700; margin:8px 0 4px; }}
  .market {{ color:#cfd9ec; margin-bottom:12px; font-size:14px; }}
  .confidence {{ display:flex; align-items:center; gap:10px; margin-bottom:10px; }}
  .bar {{ flex:1; height:9px; background:#1f2a40; border-radius:5px; overflow:hidden; }}
  .fill {{ height:100%; background:linear-gradient(90deg,#7cf2c6,#5fb7ff); }}
  .confidence span {{ font-size:12px; color:#8aa0c2; min-width:210px; text-align:right; }}
  details {{ margin-top:6px; }}
  summary {{ cursor:pointer; color:#8aa0c2; font-size:12px; text-transform:uppercase;
             letter-spacing:1px; padding:6px 0; }}
  table {{ width:100%; border-collapse:collapse; margin-top:6px; font-size:13px; }}
  td {{ padding:7px 6px; border-top:1px solid #1f2a40; vertical-align:top; }}
  .v-agent {{ color:#7cf2c6; font-weight:700; width:90px; white-space:nowrap; }}
  .v-conf {{ width:160px; }}
  .v-conf span {{ font-size:11px; color:#8aa0c2; margin-left:6px; }}
  .v-reason {{ color:#cfd9ec; font-size:12px; }}
  .mini-bar {{ display:inline-block; width:90px; height:6px; background:#1f2a40;
               border-radius:3px; overflow:hidden; vertical-align:middle; }}
  .mini-fill {{ height:100%; background:linear-gradient(90deg,#7cf2c6,#5fb7ff); }}
  .match-meta {{ display:flex; gap:18px; font-size:12px; color:#8aa0c2; margin:8px 0; }}
  .match-meta strong {{ color:#7cf2c6; }}
  .tabs {{ display:flex; gap:16px; margin-bottom:22px; border-bottom:1px solid #1f2a40; padding-bottom:10px; }}
  .tabs a {{ color:#8aa0c2; text-decoration:none; font-size:14px; padding:6px 12px;
             border-radius:6px; font-weight:600; }}
  .tabs a:hover {{ background:#1b2540; color:#e6edf7; }}
  .tabs a.active {{ background:#5fb7ff; color:#06122a; }}
  .tab-panel {{ display:none; }}
  .tab-panel.active {{ display:block; }}
  .badge {{ display:inline-block; padding:3px 10px; border-radius:999px;
            font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:.5px; }}
  .badge.won {{ background:#133d2b; color:#7cf2c6; }}
  .badge.lost {{ background:#3d1313; color:#ff8a8a; }}
  .badge.pending {{ background:#1f2a40; color:#8aa0c2; }}
  .row {{ display:grid; grid-template-columns:110px 80px 1fr 90px 90px; gap:12px;
          align-items:center; padding:12px 0; border-top:1px solid #1f2a40; font-size:13px; }}
  .row:first-child {{ border-top:0; }}
  .row .date {{ font-weight:700; color:#cfd9ec; }}
  .row .profit.win {{ color:#7cf2c6; font-weight:700; }}
  .row .profit.loss {{ color:#ff8a8a; font-weight:700; }}
  .legs-mini {{ font-size:12px; color:#8aa0c2; }}
  .legs-mini span.w {{ color:#7cf2c6; }}
  .legs-mini span.l {{ color:#ff8a8a; }}
  .table {{ background:#121a2e; border:1px solid #1f2a40; border-radius:14px; padding:8px 22px; }}
  .empty {{ color:#8aa0c2; padding:30px; text-align:center; }}
  .card .v.neg {{ color:#ff8a8a; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>⚽ Agent Panel
        <small>Under 4.5 accumulator + NBA + WNBA totals · generated {html.escape(payload['generated_at'])}</small>
      </h1>
    </div>
    <form method="post" action="/refresh"><button type="submit">↻ Refresh today's games</button></form>
  </header>
  {nav}

  {tab_panels}
</div>
<script>
(function() {{
  const links = document.querySelectorAll('.tab-link[data-tab]');
  const panels = document.querySelectorAll('.tab-panel');
  function activate(key) {{
    let matched = false;
    panels.forEach(p => {{
      const on = p.dataset.tab === key;
      p.classList.toggle('active', on);
      if (on) matched = true;
    }});
    links.forEach(l => l.classList.toggle('active', l.dataset.tab === key));
    if (!matched && panels.length) {{
      panels[0].classList.add('active');
      const firstKey = panels[0].dataset.tab;
      links.forEach(l => l.classList.toggle('active', l.dataset.tab === firstKey));
    }}
  }}
  function fromHash() {{ return (location.hash || '').replace('#', ''); }}
  links.forEach(l => l.addEventListener('click', (e) => {{
    const key = l.dataset.tab;
    history.replaceState(null, '', '#' + key);
    activate(key);
    e.preventDefault();
  }}));
  window.addEventListener('hashchange', () => activate(fromHash()));
  activate(fromHash() || (panels[0] && panels[0].dataset.tab));
}})();
</script>
</body>
</html>"""


def _history_rows(snapshots: list[dict]) -> str:
    rows_html = ""
    for row in snapshots:
        result = row["result"]
        badge = f'<span class="badge {result}">{result}</span>'
        profit = row.get("profit", 0.0)
        profit_cls = "win" if profit > 0 else ("loss" if profit < 0 else "")
        legs_mini = " · ".join(
            f'<span class="{"w" if leg["result"]=="won" else "l" if leg["result"]=="lost" else ""}">'
            f'{html.escape(leg["fixture"] or "")}'
            f'{" " + leg["score"] if leg.get("score") else ""}</span>'
            for leg in row["legs_detail"]
        )
        rows_html += f"""
        <div class="row">
          <div class="date">{html.escape(row['date'])}</div>
          <div>{badge}</div>
          <div class="legs-mini">{legs_mini}</div>
          <div>@ {row['total_odds']:.2f}</div>
          <div class="profit {profit_cls}">{profit:+.2f}</div>
        </div>"""
    return rows_html


def _history_section(key: str, summary: dict) -> str:
    meta = MARKET_META[key]
    rows_html = _history_rows(summary["snapshots"])
    neg_profit = "neg" if summary["total_profit"] < 0 else ""
    neg_roi = "neg" if summary["roi"] < 0 else ""
    empty = f'<div class="empty">No {meta["tag"]} history yet.</div>'
    return f"""
  <h2>{html.escape(meta['emoji'])} {html.escape(meta['title'])}</h2>
  <div class="summary">
    <div class="card"><div class="k">Days</div><div class="v">{summary['days']}</div></div>
    <div class="card"><div class="k">Hit rate</div><div class="v">{summary['hit_rate']:.1f}%</div></div>
    <div class="card"><div class="k">W-L</div><div class="v">{summary['won']}-{summary['lost']}</div></div>
    <div class="card"><div class="k">Pending</div><div class="v">{summary['pending']}</div></div>
    <div class="card"><div class="k">Profit ($10)</div>
      <div class="v {neg_profit}">${summary['total_profit']:+.2f}</div></div>
    <div class="card"><div class="k">ROI</div>
      <div class="v {neg_roi}">{summary['roi']:+.1f}%</div></div>
  </div>
  <div class="table">{rows_html or empty}</div>"""


def _nba_performance() -> dict:
    """Aggregate nba_history/*.json into a perf summary in the same shape
    the soccer perf cards expect, so the same renderer works."""
    summary = {
        "days": 0, "won": 0, "lost": 0, "push": 0, "pending": 0,
        "hit_rate": 0.0, "total_profit": 0.0, "roi": 0.0, "snapshots": [],
    }
    if not NBA_HISTORY_DIR.exists():
        return summary
    files = sorted(NBA_HISTORY_DIR.glob("*.json"))
    total_picks = 0
    settled_picks = 0
    profit = 0.0
    stake_total = 0.0
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        picks = data.get("picks", [])
        if not picks:
            continue
        summary["days"] += 1
        picks_detail = []
        day_profit = 0.0
        for p in picks:
            r = p.get("result", "pending")
            total_picks += 1
            pick_profit = 0.0
            if r == "won":
                summary["won"] += 1
                settled_picks += 1
                pick_profit = 10 * (1.91 - 1)  # standard -110 totals price
                stake_total += 10
            elif r == "lost":
                summary["lost"] += 1
                settled_picks += 1
                pick_profit = -10
                stake_total += 10
            elif r == "push":
                summary["push"] += 1
                settled_picks += 1
            else:
                summary["pending"] += 1
            day_profit += pick_profit
            picks_detail.append({
                "fixture": p.get("fixture", ""),
                "side": p.get("side", ""),
                "line": p.get("line"),
                "actual_total": p.get("actual_total"),
                "model_total": p.get("model_total"),
                "result": r,
                "profit": pick_profit,
            })
        summary["snapshots"].append({
            "date": data.get("date", path.stem),
            "profit": day_profit,
            "picks_detail": picks_detail,
        })
        profit += day_profit
    summary["total_profit"] = profit
    if settled_picks:
        wins = summary["won"]
        decided = summary["won"] + summary["lost"]
        summary["hit_rate"] = (wins / decided * 100) if decided else 0.0
    if stake_total:
        summary["roi"] = profit / stake_total * 100
    summary["snapshots"].sort(key=lambda r: r["date"], reverse=True)
    return summary


def _nba_history_rows(snapshots: list[dict]) -> str:
    """One row per pick, showing prediction vs actual final total."""
    rows_html = ""
    for snap in snapshots:
        for pick in snap.get("picks_detail", []):
            r = pick["result"]
            badge = f'<span class="badge {r}">{r}</span>'
            line = pick.get("line")
            side = pick.get("side") or "—"
            pick_str = f"{html.escape(side)} {line}" if line is not None else "—"
            actual = pick.get("actual_total")
            model = pick.get("model_total")
            if actual is not None and line is not None:
                delta = actual - line
                delta_cls = "win" if (
                    (side == "Over" and delta > 0) or (side == "Under" and delta < 0)
                ) else "loss" if delta != 0 else ""
                actual_str = (f'<span class="profit {delta_cls}">'
                              f'{actual:.0f} ({delta:+.1f})</span>')
            else:
                actual_str = '<span class="legs-mini">pending</span>'
            model_str = f"{model:.1f}" if model is not None else "—"
            profit = pick.get("profit", 0.0)
            profit_cls = "win" if profit > 0 else ("loss" if profit < 0 else "")
            rows_html += f"""
        <div class="row nba-row">
          <div class="date">{html.escape(snap['date'])}</div>
          <div>{badge}</div>
          <div class="legs-mini">{html.escape(pick.get('fixture', ''))}</div>
          <div>{pick_str}</div>
          <div class="legs-mini">1.91</div>
          <div class="legs-mini">model {model_str}</div>
          <div>{actual_str}</div>
          <div class="profit {profit_cls}">{profit:+.2f}</div>
        </div>"""
    return rows_html


def _nba_history_section(summary: dict) -> str:
    rows_html = _nba_history_rows(summary["snapshots"])
    neg_profit = "neg" if summary["total_profit"] < 0 else ""
    neg_roi = "neg" if summary["roi"] < 0 else ""
    empty = '<div class="empty">No NBA history yet.</div>'
    header_row = """
        <div class="row nba-row nba-head">
          <div>Date</div>
          <div>Result</div>
          <div>Fixture</div>
          <div>Pick</div>
          <div>Odds</div>
          <div>Model</div>
          <div>Final (vs line)</div>
          <div>P/L</div>
        </div>"""
    return f"""
  <h2>🏀 NBA totals
    <span class="badge pending" style="margin-left:8px">BETA</span></h2>
  <div class="summary">
    <div class="card"><div class="k">Days</div><div class="v">{summary['days']}</div></div>
    <div class="card"><div class="k">Hit rate</div><div class="v">{summary['hit_rate']:.1f}%</div></div>
    <div class="card"><div class="k">W-L-P</div>
      <div class="v">{summary['won']}-{summary['lost']}-{summary['push']}</div></div>
    <div class="card"><div class="k">Pending</div><div class="v">{summary['pending']}</div></div>
    <div class="card"><div class="k">Profit ($10/pick @-110)</div>
      <div class="v {neg_profit}">${summary['total_profit']:+.2f}</div></div>
    <div class="card"><div class="k">ROI</div>
      <div class="v {neg_roi}">{summary['roi']:+.1f}%</div></div>
  </div>
  <div class="table">{(header_row + rows_html) if rows_html else empty}</div>"""


def _wnba_performance() -> dict:
    """Aggregate wnba_history/*.json into a perf summary in the same shape
    the soccer perf cards expect, so the same renderer works."""
    summary = {
        "days": 0, "won": 0, "lost": 0, "push": 0, "pending": 0,
        "hit_rate": 0.0, "total_profit": 0.0, "roi": 0.0, "snapshots": [],
    }
    if not WNBA_HISTORY_DIR.exists():
        return summary
    files = sorted(WNBA_HISTORY_DIR.glob("*.json"))
    total_picks = 0
    settled_picks = 0
    profit = 0.0
    stake_total = 0.0
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        picks = data.get("picks", [])
        if not picks:
            continue
        summary["days"] += 1
        picks_detail = []
        day_profit = 0.0
        for p in picks:
            r = p.get("result", "pending")
            total_picks += 1
            pick_profit = 0.0
            if r == "won":
                summary["won"] += 1
                settled_picks += 1
                pick_profit = 10 * (1.91 - 1)  # standard -110 totals price
                stake_total += 10
            elif r == "lost":
                summary["lost"] += 1
                settled_picks += 1
                pick_profit = -10
                stake_total += 10
            elif r == "push":
                summary["push"] += 1
                settled_picks += 1
            else:
                summary["pending"] += 1
            day_profit += pick_profit
            picks_detail.append({
                "fixture": p.get("fixture", ""),
                "side": p.get("side", ""),
                "line": p.get("line"),
                "actual_total": p.get("actual_total"),
                "model_total": p.get("model_total"),
                "result": r,
                "profit": pick_profit,
            })
        summary["snapshots"].append({
            "date": data.get("date", path.stem),
            "profit": day_profit,
            "picks_detail": picks_detail,
        })
        profit += day_profit
    summary["total_profit"] = profit
    if settled_picks:
        decided = summary["won"] + summary["lost"]
        summary["hit_rate"] = (summary["won"] / decided * 100) if decided else 0.0
    if stake_total:
        summary["roi"] = profit / stake_total * 100
    summary["snapshots"].sort(key=lambda r: r["date"], reverse=True)
    return summary


def _wnba_history_rows(snapshots: list[dict]) -> str:
    """One row per pick, showing prediction vs actual final total."""
    rows_html = ""
    for snap in snapshots:
        for pick in snap.get("picks_detail", []):
            r = pick["result"]
            badge = f'<span class="badge {r}">{r}</span>'
            line = pick.get("line")
            side = pick.get("side") or "—"
            pick_str = f"{html.escape(side)} {line}" if line is not None else "—"
            actual = pick.get("actual_total")
            model = pick.get("model_total")
            if actual is not None and line is not None:
                delta = actual - line
                delta_cls = "win" if (
                    (side == "Over" and delta > 0) or (side == "Under" and delta < 0)
                ) else "loss" if delta != 0 else ""
                actual_str = (f'<span class="profit {delta_cls}">'
                              f'{actual:.0f} ({delta:+.1f})</span>')
            else:
                actual_str = '<span class="legs-mini">pending</span>'
            model_str = f"{model:.1f}" if model is not None else "—"
            profit = pick.get("profit", 0.0)
            profit_cls = "win" if profit > 0 else ("loss" if profit < 0 else "")
            rows_html += f"""
        <div class="row nba-row">
          <div class="date">{html.escape(snap['date'])}</div>
          <div>{badge}</div>
          <div class="legs-mini">{html.escape(pick.get('fixture', ''))}</div>
          <div>{pick_str}</div>
          <div class="legs-mini">1.91</div>
          <div class="legs-mini">model {model_str}</div>
          <div>{actual_str}</div>
          <div class="profit {profit_cls}">{profit:+.2f}</div>
        </div>"""
    return rows_html


def _wnba_history_section(summary: dict) -> str:
    rows_html = _wnba_history_rows(summary["snapshots"])
    neg_profit = "neg" if summary["total_profit"] < 0 else ""
    neg_roi = "neg" if summary["roi"] < 0 else ""
    empty = '<div class="empty">No WNBA history yet.</div>'
    header_row = """
        <div class="row nba-row nba-head">
          <div>Date</div>
          <div>Result</div>
          <div>Fixture</div>
          <div>Pick</div>
          <div>Odds</div>
          <div>Model</div>
          <div>Final (vs line)</div>
          <div>P/L</div>
        </div>"""
    return f"""
  <h2>🏀 WNBA totals
    <span class="badge pending" style="margin-left:8px">BETA</span></h2>
  <div class="summary">
    <div class="card"><div class="k">Days</div><div class="v">{summary['days']}</div></div>
    <div class="card"><div class="k">Hit rate</div><div class="v">{summary['hit_rate']:.1f}%</div></div>
    <div class="card"><div class="k">W-L-P</div>
      <div class="v">{summary['won']}-{summary['lost']}-{summary['push']}</div></div>
    <div class="card"><div class="k">Pending</div><div class="v">{summary['pending']}</div></div>
    <div class="card"><div class="k">Profit ($10/pick @-110)</div>
      <div class="v {neg_profit}">${summary['total_profit']:+.2f}</div></div>
    <div class="card"><div class="k">ROI</div>
      <div class="v {neg_roi}">{summary['roi']:+.1f}%</div></div>
  </div>
  <div class="table">{(header_row + rows_html) if rows_html else empty}</div>"""


def render_history() -> str:
    grader.grade_all()
    nba_grader.grade_all()
    wnba_grader.grade_all()
    perf = grader.performance_summary()
    nba_perf = _nba_performance()
    wnba_perf = _wnba_performance()

    nav = """
    <nav class="tabs">
      <a href="/">Today</a>
      <a href="/history">Performance</a>
    </nav>"""

    u45_section = _history_section("u45", perf["u45"])
    nba_section = _nba_history_section(nba_perf)
    wnba_section = _wnba_history_section(wnba_perf)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Performance — Predictor</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family:-apple-system,Segoe UI,Roboto,sans-serif;
          background:radial-gradient(ellipse at top,#14233f,#070c18 60%);
          color:#e6edf7; margin:0; padding:28px; min-height:100vh; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:26px; }}
  h2 {{ font-size:19px; color:#cfd9ec; margin:32px 0 14px;
        display:flex; align-items:center; gap:8px; }}
  h2::before {{ content:""; width:4px; height:18px; background:#5fb7ff; border-radius:2px; }}
  .meta {{ color:#8aa0c2; font-size:13px; margin-bottom:22px; }}
  .tabs {{ display:flex; gap:16px; margin-bottom:22px; border-bottom:1px solid #1f2a40; padding-bottom:10px; }}
  .tabs a {{ color:#8aa0c2; text-decoration:none; font-size:14px; padding:6px 12px;
             border-radius:6px; font-weight:600; }}
  .tabs a:hover {{ background:#1b2540; color:#e6edf7; }}
  .summary {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
              gap:14px; margin-bottom:18px; }}
  .card {{ background:#121a2e; border:1px solid #1f2a40; border-radius:14px;
           padding:16px 20px; }}
  .card .k {{ font-size:11px; text-transform:uppercase; color:#8aa0c2; letter-spacing:1.2px; }}
  .card .v {{ font-size:24px; font-weight:800; color:#7cf2c6; margin-top:4px; }}
  .card .v.neg {{ color:#ff8a8a; }}
  .table {{ background:#121a2e; border:1px solid #1f2a40; border-radius:14px; padding:8px 22px; }}
  .row {{ display:grid; grid-template-columns:110px 80px 1fr 90px 90px; gap:12px;
          align-items:center; padding:12px 0; border-top:1px solid #1f2a40; font-size:13px; }}
  .row:first-child {{ border-top:0; }}
  .row .date {{ font-weight:700; color:#cfd9ec; }}
  .row .profit.win {{ color:#7cf2c6; font-weight:700; }}
  .row .profit.loss {{ color:#ff8a8a; font-weight:700; }}
  .row.nba-row {{ grid-template-columns:100px 80px 1fr 110px 60px 90px 130px 80px; }}
  .row.nba-head {{ font-size:11px; text-transform:uppercase; color:#8aa0c2;
                    letter-spacing:1px; font-weight:700; padding:8px 0; }}
  .row.nba-head .date {{ color:#8aa0c2; font-weight:700; }}
  .badge {{ display:inline-block; padding:3px 10px; border-radius:999px;
            font-size:11px; font-weight:800; text-transform:uppercase; letter-spacing:.5px; }}
  .badge.won {{ background:#133d2b; color:#7cf2c6; }}
  .badge.lost {{ background:#3d1313; color:#ff8a8a; }}
  .badge.pending {{ background:#1f2a40; color:#8aa0c2; }}
  .legs-mini {{ font-size:12px; color:#8aa0c2; }}
  .legs-mini span.w {{ color:#7cf2c6; }}
  .legs-mini span.l {{ color:#ff8a8a; }}
  .empty {{ color:#8aa0c2; padding:30px; text-align:center; }}
</style></head>
<body><div class="wrap">
  <h1>📊 Prediction Performance</h1>
  <div class="meta">Tracking every slip generated by the agent panel. Graded automatically from ESPN final scores.</div>
  {nav}

  {u45_section}
  {nba_section}
  {wnba_section}
</div></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _check_ip(self) -> bool:
        """Return True if client IP is allowed (or IP filtering is disabled)."""
        if ALLOWED_IPS is None:
            return True
        client_ip = self.client_address[0]
        return client_ip in ALLOWED_IPS or client_ip in ("127.0.0.1", "::1")

    def _send_403(self) -> None:
        self.send_response(403)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        body = b"<h1>403 Forbidden</h1>"
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_auth(self) -> bool:
        """Return True if authenticated (or auth is disabled)."""
        if AUTH_CREDS is None:
            return True
        auth_header = self.headers.get("Authorization", "")
        if not auth_header.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(auth_header[6:]).decode("utf-8")
            user, pw = decoded.split(":", 1)
            expected_user, expected_pw = AUTH_CREDS
            user_ok = secrets.compare_digest(user, expected_user)
            pw_ok = secrets.compare_digest(pw, expected_pw)
            return user_ok and pw_ok
        except Exception:
            return False

    def _send_401(self) -> None:
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Predictor"')
        self.send_header("Content-Type", "text/html; charset=utf-8")
        body = b"<h1>401 Unauthorized</h1>"
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body: str, status: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if not self._check_ip():
            return self._send_403()
        if not self._check_auth():
            return self._send_401()
        if self.path in ("/", "/index.html"):
            try:
                nba = get_nba_payload()
            except Exception as e:
                print(f"[nba] payload load failed: {e}")
                nba = None
            try:
                wnba = get_wnba_payload()
            except Exception as e:
                print(f"[wnba] payload load failed: {e}")
                wnba = None
            self._send_html(render(get_payload(), nba_payload=nba, wnba_payload=wnba))
        elif self.path == "/history":
            self._send_html(render_history())
        elif self.path == "/api/history":
            grader.grade_all()
            data = json.dumps(grader.performance_summary()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/api/latest":
            data = json.dumps(get_payload()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send_html("<h1>404</h1>", 404)

    def do_POST(self) -> None:
        if not self._check_ip():
            return self._send_403()
        if not self._check_auth():
            return self._send_401()
        if self.path == "/refresh":
            get_payload(force=True)
            try:
                get_nba_payload(force=True)
            except Exception as e:
                print(f"[nba] refresh failed: {e}")
            try:
                get_wnba_payload(force=True)
            except Exception as e:
                print(f"[wnba] refresh failed: {e}")
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()
        else:
            self._send_html("<h1>404</h1>", 404)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {fmt % args}")


def main() -> None:
    if not CACHE.exists():
        daily.run()
    if not NBA_CACHE.exists():
        try:
            nba_daily.run()
        except Exception as e:
            print(f"[nba] initial run failed: {e}")
    if not WNBA_CACHE.exists():
        try:
            wnba_daily.run()
        except Exception as e:
            print(f"[wnba] initial run failed: {e}")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Predictor UI running at http://localhost:{PORT}")
    print("Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
