"""
Interactive Web Studio UI & Local HTTP Server for Malayalam Movie Review Analytics.

Serves a modern, cinema-inspired web interface backed by
``MovieReviewSentimentClassifier`` (live Naive Bayes + morphology profiling)
and ``MalayalamReviewRAG`` (BM25 + character n-gram hybrid retrieval).
"""

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from src.analyzer import MovieReviewSentimentClassifier
from src.rag import MalayalamReviewRAG

STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Malayalam Cinema Review Studio · Live NLP &amp; RAG</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Malayalam:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg: #050810;
      --panel: rgba(15, 23, 42, 0.82);
      --panel-soft: rgba(30, 41, 59, 0.56);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f8fafc;
      --muted: #94a3b8;
      --amber: #f59e0b;
      --emerald: #10b981;
      --rose: #f43f5e;
      --cyan: #38bdf8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', 'Noto Sans Malayalam', system-ui, sans-serif;
      background:
        radial-gradient(ellipse 80% 50% at 15% -10%, rgba(245, 158, 11, 0.15), transparent),
        radial-gradient(ellipse 70% 50% at 90% 0%, rgba(16, 185, 129, 0.14), transparent),
        var(--bg);
      color: var(--text);
      min-height: 100vh;
      line-height: 1.6;
    }
    .shell {
      display: grid;
      grid-template-columns: 260px 1fr;
      min-height: 100vh;
    }
    aside.sidebar {
      border-right: 1px solid var(--border);
      background: rgba(9, 13, 24, 0.92);
      padding: 24px 18px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      position: sticky;
      top: 0;
      height: 100vh;
    }
    .brand {
      padding: 12px;
      border-radius: 14px;
      background: linear-gradient(135deg, rgba(245, 158, 11, 0.14), rgba(16, 185, 129, 0.08));
      border: 1px solid rgba(245, 158, 11, 0.25);
    }
    .brand-tag { font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--amber); font-weight: 700; }
    .brand-title { font-size: 1.05rem; font-weight: 800; margin-top: 4px; }
    .nav-list { display: flex; flex-direction: column; gap: 6px; }
    .nav-item {
      display: flex;
      align-items: center;
      gap: 10px;
      width: 100%;
      background: transparent;
      border: 1px solid transparent;
      color: var(--muted);
      padding: 11px 14px;
      border-radius: 12px;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
      text-align: left;
      transition: all 0.18s ease;
    }
    .nav-item:hover { background: rgba(255,255,255,0.04); color: var(--text); }
    .nav-item.active {
      background: rgba(245, 158, 11, 0.14);
      border-color: rgba(245, 158, 11, 0.45);
      color: var(--text);
    }
    .sidebar-foot {
      margin-top: auto;
      font-size: 0.78rem;
      color: var(--muted);
      border-top: 1px solid var(--border);
      padding-top: 14px;
    }
    main.content { padding: 28px 34px 60px; max-width: 1220px; width: 100%; }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      flex-wrap: wrap;
      gap: 16px;
      margin-bottom: 24px;
    }
    .topbar h1 { font-size: 1.75rem; font-weight: 800; letter-spacing: -0.02em; }
    .topbar p { color: var(--muted); font-size: 0.92rem; }
    .kpi-strip {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px 18px;
      backdrop-filter: blur(12px);
    }
    .kpi-lbl { font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
    .kpi-val { font-size: 1.55rem; font-weight: 800; margin-top: 4px; }
    .kpi-note { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
    .view { display: none; }
    .view.active { display: block; }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 22px;
      margin-bottom: 20px;
      backdrop-filter: blur(12px);
    }
    .card h2 { font-size: 1.12rem; font-weight: 700; margin-bottom: 12px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }
    textarea, input, select {
      width: 100%;
      background: rgba(2, 6, 23, 0.78);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 12px;
      padding: 12px 14px;
      font-family: 'Noto Sans Malayalam', 'Inter', sans-serif;
      font-size: 0.96rem;
      outline: none;
    }
    textarea:focus, input:focus, select:focus { border-color: var(--amber); }
    .btn-primary {
      background: linear-gradient(135deg, #f59e0b, #d97706);
      color: #090d16;
      border: none;
      border-radius: 11px;
      padding: 11px 20px;
      font-weight: 700;
      cursor: pointer;
      font-size: 0.92rem;
    }
    .btn-chip {
      background: var(--panel-soft);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 999px;
      padding: 6px 13px;
      font-size: 0.8rem;
      cursor: pointer;
      font-family: 'Noto Sans Malayalam', 'Inter', sans-serif;
    }
    .btn-chip:hover { border-color: var(--amber); }
    .chips { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px; }
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
    }
    .badge.pos { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }
    .badge.neg { background: rgba(244,63,94,0.18); color: #fb7185; border: 1px solid rgba(244,63,94,0.35); }
    .badge.info { background: rgba(56,189,248,0.16); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.3); }
    .meter {
      height: 11px;
      background: rgba(244, 63, 94, 0.35);
      border-radius: 999px;
      overflow: hidden;
      margin: 12px 0;
    }
    .meter-fill { height: 100%; background: linear-gradient(90deg, #10b981, #34d399); transition: width 0.25s ease; }
    .morph-tiles {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(112px, 1fr));
      gap: 10px;
      margin-top: 14px;
    }
    .tile {
      background: var(--panel-soft);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
      text-align: center;
    }
    .tile strong { display: block; font-size: 1.3rem; color: var(--cyan); }
    .tile span { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; }
    .rag-card {
      background: var(--panel-soft);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 15px 18px;
      margin-top: 12px;
    }
    .rag-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 8px;
      font-size: 0.8rem;
      color: var(--muted);
    }
    .consensus-box {
      background: linear-gradient(135deg, rgba(245, 158, 11, 0.12), rgba(16, 185, 129, 0.08));
      border: 1px solid rgba(245, 158, 11, 0.4);
      border-radius: 14px;
      padding: 16px 18px;
      margin-top: 14px;
    }
    .fig-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 18px;
    }
    .fig-card {
      background: var(--panel-soft);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 14px;
    }
    .fig-card img { width: 100%; border-radius: 10px; background: #fff; }
    .fig-card h3 { font-size: 0.94rem; margin: 10px 0 4px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; }
    .ml { font-family: 'Noto Sans Malayalam', sans-serif; }
    @media (max-width: 900px) {
      .shell { grid-template-columns: 1fr; }
      aside.sidebar { height: auto; position: static; flex-direction: row; flex-wrap: wrap; align-items: center; }
      .nav-list { flex-direction: row; flex-wrap: wrap; }
      .sidebar-foot { display: none; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-tag">Project 08 · DUK</div>
        <div class="brand-title">Malayalam Review Studio</div>
      </div>
      <div class="nav-list">
        <button class="nav-item active" onclick="openView('view-profiler', this)">Live Sentiment Profiler</button>
        <button class="nav-item" onclick="openView('view-rag', this)">RAG Semantic Explorer</button>
        <button class="nav-item" onclick="openView('view-analytics', this)">Q1–Q12 Analytics &amp; Pivot</button>
        <button class="nav-item" onclick="openView('view-gallery', this)">Visual Figures Gallery</button>
        <a class="nav-item" href="/dashboard" target="_blank" style="text-decoration:none;">Plotly 2D Dashboard ↗</a>
      </div>
      <div class="sidebar-foot">
        <div>Pure-NumPy Multinomial Naive Bayes + Hybrid BM25/Trigram RAG</div>
        <div style="margin-top:6px;color:#34d399;">● Local Python Engine Live</div>
      </div>
    </aside>

    <main class="content">
      <div class="topbar">
        <div>
          <h1>Malayalam Movie Review Polarity &amp; Morphological Studio</h1>
          <p>Real-time Unicode morphological profiler, log-odds classifier, and hybrid Retrieval-Augmented audience explorer.</p>
        </div>
      </div>

      <section class="kpi-strip" id="kpi-strip">
        <div class="kpi"><div class="kpi-lbl">Loading metrics...</div><div class="kpi-val">—</div></div>
      </section>

      <!-- VIEW 1: LIVE PROFILER -->
      <section id="view-profiler" class="view active">
        <div class="grid-2">
          <div class="card">
            <h2>Analyze Any Malayalam Review</h2>
            <textarea id="review-input" rows="5" placeholder="മലയാളത്തിൽ ഒരു സിനിമാ നിരൂപണം ഇവിടെ ടൈപ്പ് ചെയ്യുക..."></textarea>
            <div class="chips">
              <button class="btn-chip" onclick="useSample('അതിമനോഹരമായ തിരക്കഥയും ജോജുവിന്റെ തകർപ്പൻ അഭിനയവും. പശ്ചാത്തല സംഗീതം ഗംഭീരം.')">Positive Example</button>
              <button class="btn-chip" onclick="useSample('വളരെ മോശം സംവിധാനം. തിരക്കഥ ദുർബലമാണ്, സമയം വെറുതെ കളഞ്ഞു.')">Negative Example</button>
              <button class="btn-chip" onclick="useSample('ഛായാഗ്രഹണം കൊള്ളാം, പക്ഷേ രണ്ടാം പകുതി വിരസമായിരുന്നു.')">Mixed Critique</button>
            </div>
            <button class="btn-primary" onclick="predictReview()">Run Classifier &amp; Profiler</button>
          </div>
          <div class="card" id="predict-result">
            <h2>Sentiment &amp; Morphological Breakdown</h2>
            <p style="color:var(--muted);font-size:0.9rem;">Submit a review to inspect posterior probability, log-odds token drivers, OOV words, and Malayalam character-class counts.</p>
          </div>
        </div>
      </section>

      <!-- VIEW 2: RAG EXPLORER -->
      <section id="view-rag" class="view">
        <div class="card">
          <h2>Malayalam Review RAG (BM25 + Character Trigram Hybrid Retrieval)</h2>
          <div class="grid-2" style="margin-bottom:12px;">
            <input id="rag-q" type="text" placeholder="Query Malayalam cinema themes (e.g., മമ്മൂട്ടി, തിരക്കഥ, സംഗീതം, കോമഡി)..." />
            <div style="display:flex;gap:10px;">
              <select id="rag-sent">
                <option value="all">All Sentiments</option>
                <option value="positive">Positive Only</option>
                <option value="negative">Negative Only</option>
              </select>
              <select id="rag-len">
                <option value="all">All Lengths</option>
                <option value="short">Short (&lt;10w)</option>
                <option value="medium">Medium (10-30w)</option>
                <option value="long">Long (&gt;30w)</option>
              </select>
              <button class="btn-primary" onclick="queryRag()" style="white-space:nowrap;">Retrieve</button>
            </div>
          </div>
          <div class="chips">
            <button class="btn-chip" onclick="quickRag('മമ്മൂട്ടി അഭിനയം')">മമ്മൂട്ടി അഭിനയം</button>
            <button class="btn-chip" onclick="quickRag('ജോജു ജോസഫ്')">ജോജു ജോസഫ്</button>
            <button class="btn-chip" onclick="quickRag('സംഗീതം പാട്ടുകൾ')">സംഗീതം &amp; പാട്ടുകൾ</button>
            <button class="btn-chip" onclick="quickRag('തിരക്കഥ സംവിധാനം')">തിരക്കഥ &amp; സംവിധാനം</button>
            <button class="btn-chip" onclick="quickRag('മോശം ബോറടി')">മോശം / ബോറടി</button>
          </div>
          <div id="rag-consensus-area"></div>
          <div id="rag-cards-area"></div>
        </div>
      </section>

      <!-- VIEW 3: ANALYTICS -->
      <section id="view-analytics" class="view">
        <div class="grid-2">
          <div class="card">
            <h2>Q8: Length Tier 3×2 Pivot Table (Positive Rate)</h2>
            <div id="pivot-container"></div>
          </div>
          <div class="card">
            <h2>Q6 &amp; Q7: OLS Intensity Regression &amp; OOV Coverage</h2>
            <div id="ols-oov-container"></div>
          </div>
        </div>
        <div class="card">
          <h2>Q9: Top 5 Morphological Complexity Reviews</h2>
          <div id="morph-rank-container"></div>
        </div>
      </section>

      <!-- VIEW 4: FIGURES GALLERY -->
      <section id="view-gallery" class="view">
        <div class="card">
          <h2>Publication-Grade Matplotlib &amp; Seaborn Figures (300 DPI)</h2>
          <div class="fig-grid">
            <div class="fig-card">
              <img src="/figures/primary_envelope.png" alt="Primary Envelope & OLS" />
              <h3>Primary Rolling Confidence Envelope &amp; OLS Fit (Q6/Q7)</h3>
            </div>
            <div class="fig-card">
              <img src="/figures/distribution_regimes.png" alt="Distribution Regimes" />
              <h3>Confusion Matrix &amp; Morphological Violin Panel (Q11)</h3>
            </div>
            <div class="fig-card">
              <img src="/figures/top12_positive_opinion_words.png" alt="Top 12 Positive" />
              <h3>Top 12 Positive Malayalam Opinion Words (Q10)</h3>
            </div>
            <div class="fig-card">
              <img src="/figures/top12_negative_opinion_words.png" alt="Top 12 Negative" />
              <h3>Top 12 Negative Malayalam Opinion Words (Q10)</h3>
            </div>
            <div class="fig-card">
              <img src="/figures/correlation_heatmap.png" alt="Correlation Heatmap" />
              <h3>Morphological &amp; Polarity Correlation Heatmap (Q11)</h3>
            </div>
            <div class="fig-card">
              <img src="/figures/q11_morphological_feature_distribution.png" alt="Violin Plot" />
              <h3>Chillaksharam vs. Vowel Sign Violin Distribution (Q11)</h3>
            </div>
          </div>
        </div>
      </section>
    </main>
  </div>

  <script>
    function openView(id, btn) {
      document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
      document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("active"));
      document.getElementById(id).classList.add("active");
      btn.classList.add("active");
    }

    function escapeHtml(s) {
      return String(s).replace(/[&<>"']/g, m => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[m]));
    }

    async function loadSummary() {
      const res = await fetch("/api/summary");
      const data = await res.json();
      const ds = data.dataset || {};
      const nb = data.naive_bayes || {};
      const hc = data.high_confidence_masking || {};
      const ols = data.ols_regression || {};
      const oov = data.class_balance_and_oov || {};

      document.getElementById("kpi-strip").innerHTML = `
        <div class="kpi">
          <div class="kpi-lbl">Curated Reviews</div>
          <div class="kpi-val">${ds.total_records || 0}</div>
          <div class="kpi-note">${ds.positive_records || 0} Pos · ${ds.negative_records || 0} Neg</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">NB Test Accuracy</div>
          <div class="kpi-val" style="color:var(--emerald)">${((nb.test_accuracy || 0)*100).toFixed(1)}%</div>
          <div class="kpi-note">F1: ${(nb.test_f1 || 0).toFixed(3)} · Vocab ${(nb.vocab_size || 0).toLocaleString()}</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">High Confidence (&gt;0.9)</div>
          <div class="kpi-val" style="color:var(--cyan)">${(hc.high_conf_pct || 0).toFixed(1)}%</div>
          <div class="kpi-note">${hc.high_conf_total_count || 0} flagged · ${hc.morph_outlier_count || 0} Z-outliers</div>
        </div>
        <div class="kpi">
          <div class="kpi-lbl">OLS Intensity R²</div>
          <div class="kpi-val" style="color:var(--amber)">${(ols.r2_score || 0).toFixed(3)}</div>
          <div class="kpi-note">RMSE ${(ols.rmse || 0).toFixed(2)} · β_wc ${(ols.coef_word_count || 0).toFixed(3)}</div>
        </div>
      `;

      // Pivot table
      const disc = data.length_discretization || {};
      const prop = disc.pivot_positive_proportion || {};
      const cnt = disc.pivot_counts || {};
      let pRows = "";
      for (const [tier, cols] of Object.entries(prop)) {
        const cRow = cnt[tier] || {};
        const fmt = (p, c) => `${c || 0} (${p == null ? '-' : (p*100).toFixed(1)+'%'})`;
        pRows += `<tr><td><strong>${escapeHtml(tier)}</strong></td><td>${fmt(cols.Negative, cRow.Negative)}</td><td>${fmt(cols.Positive, cRow.Positive)}</td><td>${fmt(cols.All, cRow.All)}</td></tr>`;
      }
      document.getElementById("pivot-container").innerHTML = `
        <table>
          <thead><tr><th>Length Tier</th><th>Pred Neg</th><th>Pred Pos</th><th>All</th></tr></thead>
          <tbody>${pRows}</tbody>
        </table>
      `;

      const oovCls = oov.oov_by_class || {};
      document.getElementById("ols-oov-container").innerHTML = `
        <table>
          <tbody>
            <tr><th>OLS Intercept</th><td>${(ols.intercept || 0).toFixed(4)}</td></tr>
            <tr><th>Slope (Word Count)</th><td>${(ols.coef_word_count || 0).toFixed(4)}</td></tr>
            <tr><th>Slope (Chillaksharam Freq)</th><td>${(ols.coef_chillaksharam_freq || 0).toFixed(4)}</td></tr>
            <tr><th>OLS RSS / R²</th><td>${(ols.rss || 0).toFixed(1)} / ${(ols.r2_score || 0).toFixed(4)}</td></tr>
            <tr><th>Positive OOV Rate</th><td>${(oovCls.Positive?.oov_rate_pct || 0).toFixed(2)}% (Cov: ${(oovCls.Positive?.vocab_coverage_pct || 0).toFixed(2)}%)</td></tr>
            <tr><th>Negative OOV Rate</th><td>${(oovCls.Negative?.oov_rate_pct || 0).toFixed(2)}% (Cov: ${(oovCls.Negative?.vocab_coverage_pct || 0).toFixed(2)}%)</td></tr>
          </tbody>
        </table>
      `;

      const topMorph = (data.morphological_ranking || {}).top_overall_complexity || [];
      document.getElementById("morph-rank-container").innerHTML = `
        <table>
          <thead><tr><th>ID</th><th>Class</th><th>Complexity</th><th>Vowels / Consonants / Chillu</th><th>Snippet</th></tr></thead>
          <tbody>
            ${topMorph.map(item => `
              <tr>
                <td>#${escapeHtml(item.Id)}</td>
                <td><span class="badge ${item.Sentiment === 1 ? 'pos' : 'neg'}">${item.Sentiment === 1 ? 'Positive' : 'Negative'}</span></td>
                <td><strong>${item.Complexity}</strong></td>
                <td>${item.Vowels} / ${item.Consonants} / ${item.Chillaksharams}</td>
                <td class="ml">${escapeHtml(item.Snippet)}…</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    }

    function useSample(text) {
      document.getElementById("review-input").value = text;
      predictReview();
    }

    async function predictReview() {
      const text = document.getElementById("review-input").value.trim();
      if (!text) return;
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const r = await res.json();
      const isPos = r.predicted_class === 1;
      const m = r.morphology || {};
      const drivers = (r.top_token_drivers || []).map(d =>
        `<span class="badge ${d.total_contribution >= 0 ? 'pos' : 'neg'} ml">${escapeHtml(d.token)} (${d.total_contribution >= 0 ? '+' : ''}${d.total_contribution})</span>`
      ).join(" ");

      document.getElementById("predict-result").innerHTML = `
        <h2>Sentiment &amp; Morphological Breakdown</h2>
        <div style="display:flex;align-items:center;gap:12px;margin:8px 0;">
          <span class="badge ${isPos ? 'pos' : 'neg'}" style="font-size:0.95rem;padding:6px 14px;">
            ${r.predicted_label} (${(r.confidence * 100).toFixed(1)}% confidence)
          </span>
          <span style="color:var(--muted);font-size:0.86rem;">Log-Odds: <strong>${r.log_odds_score.toFixed(3)}</strong></span>
        </div>
        <div class="meter"><div class="meter-fill" style="width:${(r.pos_probability * 100).toFixed(1)}%"></div></div>
        <div style="font-size:0.84rem;color:var(--muted);margin-bottom:8px;">Token Log-Odds Drivers: ${drivers || 'None'}</div>
        <div class="morph-tiles">
          <div class="tile"><strong>${m.word_count || 0}</strong><span>Words</span></div>
          <div class="tile"><strong>${m.Vowels || 0}</strong><span>Vowels</span></div>
          <div class="tile"><strong>${m.Vowel_Signs || 0}</strong><span>Vowel Signs</span></div>
          <div class="tile"><strong>${m.Consonants || 0}</strong><span>Consonants</span></div>
          <div class="tile"><strong>${m.Chillaksharams || 0}</strong><span>Chillaksharams</span></div>
          <div class="tile"><strong>${m.conjunct_count || 0}</strong><span>Conjuncts</span></div>
          <div class="tile"><strong>${(m.vowel_sign_ratio || 0).toFixed(2)}</strong><span>VS Ratio</span></div>
        </div>
      `;
    }

    function quickRag(q) {
      document.getElementById("rag-q").value = q;
      queryRag();
    }

    async function queryRag() {
      const query = document.getElementById("rag-q").value.trim();
      const sentiment = document.getElementById("rag-sent").value;
      const length = document.getElementById("rag-len").value;
      const res = await fetch("/api/rag", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, sentiment, length, top_k: 6 })
      });
      const data = await res.json();
      const c = data.consensus || {};
      const themes = (c.top_themes || []).map(t => `<span class="badge info ml">${escapeHtml(t)}</span>`).join(" ");
      document.getElementById("rag-consensus-area").innerHTML = `
        <div class="consensus-box">
          <div style="font-weight:700;margin-bottom:4px;">Grounded Audience Consensus</div>
          <div style="font-size:0.92rem;">${escapeHtml(c.summary || '')}</div>
          <div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
            <span style="font-size:0.78rem;color:var(--muted);">Recurring Themes:</span> ${themes}
          </div>
        </div>
      `;
      document.getElementById("rag-cards-area").innerHTML = (data.results || []).map(item => `
        <div class="rag-card">
          <div class="rag-head">
            <span>Review #${escapeHtml(item.id)} · ${item.word_count} words · Chillaksharams: ${item.chillaksharams} · Log-Odds: ${item.log_odds_score}</span>
            <span class="badge ${item.sentiment === 1 ? 'pos' : 'neg'}">${item.sentiment_label} (sim ${item.relevance.toFixed(2)})</span>
          </div>
          <div class="ml">${escapeHtml(item.review)}</div>
        </div>
      `).join("");
    }

    loadSummary();
    useSample('അതിമനോഹരമായ തിരക്കഥയും ജോജുവിന്റെ തകർപ്പൻ അഭിനയവും. പശ്ചാത്തല സംഗീതം ഗംഭീരം.');
    quickRag('അഭിനയം തിരക്കഥ');
  </script>
</body>
</html>
"""


def create_studio_handler(classifier, rag_engine, report_dir):
    """Build an HTTP request handler bound to live classifier and RAG instances."""
    report_path = Path(report_dir).resolve()
    figures_path = report_path / "figures"
    dashboard_path = report_path / "interactive_dashboard.html"

    class StudioRequestHandler(BaseHTTPRequestHandler):
        """Serve Studio HTML, static figures, and JSON NLP/RAG endpoints."""

        def _send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path):
            if not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            data = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlparse(self.path).path
            if parsed == "/" or parsed == "/index.html":
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed == "/dashboard":
                self._send_file(dashboard_path)
            elif parsed == "/api/summary":
                self._send_json(classifier.summary_report())
            elif parsed.startswith("/figures/"):
                fname = Path(parsed).name
                self._send_file(figures_path / fname)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def do_POST(self):
            parsed = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return

            if parsed == "/api/predict":
                text = str(payload.get("text", "")).strip()
                if not text:
                    self._send_json({"error": "Review text is required"}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(classifier.predict_review(text))
            elif parsed == "/api/rag":
                result = rag_engine.retrieve(
                    query=payload.get("query", ""),
                    top_k=int(payload.get("top_k", 6)),
                    sentiment_filter=str(payload.get("sentiment", "all")),
                    length_filter=str(payload.get("length", "all")),
                )
                self._send_json(result)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def log_message(self, format, *args):
            return

    return StudioRequestHandler


def serve_studio(clean_csv_path, report_dir, host="127.0.0.1", port=8765):
    """Load classifier + RAG index and start the local Studio web server.

    Args:
        clean_csv_path (str | Path): Path to clean_malayalam_movies.csv.
        report_dir (str | Path): Path containing figures/ and interactive_dashboard.html.
        host (str): Bind host address.
        port (int): TCP port to listen on.
    """
    classifier = MovieReviewSentimentClassifier(clean_csv_path)
    classifier.load_from_csv()
    classifier.run_full_analysis(smoothing=1.0)
    rag_engine = MalayalamReviewRAG(classifier.get_dataframe())

    handler = create_studio_handler(classifier, rag_engine, report_dir)
    server = ThreadingHTTPServer((host, port), handler)
    print(f"\nMalayalam Review Studio running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down studio server.")
    finally:
        server.server_close()
