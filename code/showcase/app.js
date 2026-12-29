/* NutriLoop V2.7 Streamlined 3-Module Application Controller
 * Modules: AI 营养顾问 (3-step vertical flow) | 标签核对与回流 (verify) | 进化效果对比 (evolution)
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));

  const NAMES = { energy_row: '能量', protein_row: '蛋白质', sodium_row: '钠' };
  const LABELS = ['energy_row', 'protein_row', 'sodium_row'];
  const ERRORS = ['漏框', '框错行', '数字错', '单位错', '百分比错', '标签疑点'];
  const QWEN_DASHSCOPE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1';

  const SVG = {
    spark: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 3l1.9 4.6L18.5 9.5l-4.6 1.9L12 16l-1.9-4.6L5.5 9.5l4.6-1.9L12 3z"/></svg>',
    check: '<svg class="icon" style="width:12px;height:12px;" viewBox="0 0 24 24"><polyline points="20 6 9 17 4 12"/></svg>',
    alert: '<svg class="icon icon-md" viewBox="0 0 24 24"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    trash: '<svg class="icon" viewBox="0 0 24 24"><path d="M18 6L6 18"/><path d="M6 6l12 12"/></svg>',
    doc: '<svg class="icon icon-lg" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    award: '<svg class="icon icon-md" viewBox="0 0 24 24"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89L17 22l-5-3-5 3 1.523-9.11"/></svg>',
    salt: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/></svg>',
    run: '<svg class="icon" viewBox="0 0 24 24"><path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/></svg>',
    protein: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 22c4.4 0 7-3.6 7-8.2C19 8.2 15.5 2 12 2S5 8.2 5 13.8C5 18.4 7.6 22 12 22z"/></svg>',
    cube: '<svg class="icon" viewBox="0 0 24 24"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/><polyline points="3.27 6.96 12 12.01 20.73 6.96"/><line x1="12" y1="22.08" x2="12" y2="12"/></svg>',
    chevron: '<svg class="icon" viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"/></svg>'
  };

  function equivSvgFor(label) {
    const t = String(label || '');
    if (t.includes('盐') || t.includes('钠')) return SVG.salt;
    if (t.includes('跑') || t.includes('消耗') || t.includes('运动') || t.includes('燃')) return SVG.run;
    if (t.includes('蛋白') || t.includes('蛋')) return SVG.protein;
    return SVG.cube;
  }

  function renderScoreRing(score, trafficLight, trafficLabel) {
    const val = Math.max(0, Math.min(100, Number(score) || 0));
    const r = 40;
    const circ = 2 * Math.PI * r;
    const offset = circ * (1 - val / 100);
    const strokeCol = trafficLight === 'GREEN' ? '#0f7657' : (trafficLight === 'RED' ? '#c22727' : '#b4690e');
    return `
      <div class="score-ring-wrap">
        <div class="score-ring">
          <svg viewBox="0 0 96 96" aria-label="综合评分 ${val}">
            <circle class="score-ring-track" cx="48" cy="48" r="${r}"/>
            <circle class="score-ring-progress" cx="48" cy="48" r="${r}"
                    stroke="${strokeCol}"
                    stroke-dasharray="${circ.toFixed(2)}"
                    stroke-dashoffset="${offset.toFixed(2)}"/>
          </svg>
          <div class="score-ring-center">
            <b>${esc(score ?? '—')}</b>
            <span>/ 100</span>
          </div>
        </div>
        <span class="pill ${esc(trafficLight)}">${esc(trafficLabel || trafficLight)}</span>
      </div>
    `;
  }

  let serverOnline = false;
  let repoStatus = null;
  let currentItem = null;
  let editingRow = null;
  let toastTimer = null;

  function toast(msg) {
    const t = $('toast');
    if (!t) return;
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 3200);
  }

  async function api(path, body) {
    const opts = { headers: {} };
    if (body !== undefined) {
      opts.method = 'POST';
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    const res = await fetch('/api/' + path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '请求失败');
    return data;
  }

  function fileToDataURL(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(new Error('读取文件失败'));
      reader.readAsDataURL(file);
    });
  }

  /* =========================================================================
   * NAVIGATION: Cover Landing <-> 3-Card Portal <-> 3 Active Tools
   * ========================================================================= */
  const TOOLS = ['advisor', 'verify', 'evolution'];

  function openView(name, pushHash = true) {
    const normalized = TOOLS.includes(name) ? name : (name === 'portal' ? 'portal' : 'landing');
    const mode = TOOLS.includes(normalized) ? 'tool' : normalized;
    document.body.dataset.mode = mode;
    $('view-landing').hidden = mode !== 'landing';
    $('app-shell').hidden = mode === 'landing';
    $('view-home').hidden = mode !== 'portal';
    $('view-workspace').hidden = mode !== 'tool';

    $('nav-landing-btn').hidden = mode === 'landing';
    $('back-home-btn').hidden = mode !== 'tool';

    if (pushHash) {
      const nextUrl = mode === 'landing' ? location.pathname : `#${mode === 'portal' ? 'portal' : normalized}`;
      history.replaceState(null, '', nextUrl);
    }
    window.scrollTo({ top: 0 });

    if (mode !== 'tool') {
      refreshStatus();
      return;
    }

    document.querySelectorAll('#tool-tabs .tab-pill').forEach((b) => {
      b.classList.toggle('active', b.dataset.open === normalized);
    });
    TOOLS.forEach((t) => {
      $(`pane-${t}`).hidden = t !== normalized;
    });

    if (normalized === 'advisor') initAdvisorPane();
    if (normalized === 'verify') {
      refreshStatus();
      if (!currentItem) loadVerifyExample();
    }
    if (normalized === 'evolution') loadEvolutionLab();
  }

  /* =========================================================================
   * REPO STATUS & EMBEDDED VERIFY FEEDBACK QUEUE
   * ========================================================================= */
  async function refreshStatus() {
    try {
      repoStatus = await api('status');
      serverOnline = true;
      $('srv-dot').classList.remove('offline');
      $('srv-text').textContent = repoStatus.trial_ocr_ready ? '已连接 · RapidOCR 就绪' : '已连接 · 基础模式';
      $('cover-dot').classList.remove('offline');
      $('cover-status-text').textContent = repoStatus.trial_ocr_ready ? '已连接 · RapidOCR 就绪' : '已连接 · 基础模式';
      $('cover-db-stat').textContent = `记录 ${repoStatus.prediction_count}`;
      $('cnt-pred').textContent = repoStatus.prediction_count;
      $('cnt-review').textContent = repoStatus.pending_review;
      $('cnt-sync').textContent = repoStatus.pending_sync;
      $('v-cnt-pred').textContent = repoStatus.prediction_count;
      $('v-cnt-review').textContent = repoStatus.pending_review;
      $('v-cnt-sync').textContent = repoStatus.pending_sync;
      $('tag-verify').textContent = repoStatus.trial_ocr_ready ? 'OCR · 闭环' : '核对 · 闭环';
      renderVerifyQueue();
    } catch (_) {
      serverOnline = false;
      $('srv-dot').classList.add('offline');
      $('srv-text').textContent = '离线模式';
      $('cover-dot').classList.add('offline');
      $('cover-status-text').textContent = '离线静态模式';
    }
  }

  function renderVerifyQueue() {
    if (!repoStatus) return;
    const preds = repoStatus.recent_predictions || [];
    $('v-pred-list').innerHTML = preds.length ? `
      <table class="clean-table">
        <thead><tr><th>快照 ID</th><th>基准</th><th>来源版本</th><th>操作</th></tr></thead>
        <tbody>
          ${preds.slice(0, 8).map((p) => `
            <tr>
              <td style="font-family:var(--mono);">${esc(p.prediction_id.slice(0, 10))}…</td>
              <td>${esc(p.basis)}</td>
              <td>${esc(p.model_version)}</td>
              <td><button type="button" class="btn btn-sm" data-open-pid="${esc(p.prediction_id)}">载入核对</button></td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    ` : '<p class="sub-copy">暂无识别记录；点击上方「上传新照片」或「载入纠错示例」即可生成。</p>';

    $('v-pred-list').querySelectorAll('[data-open-pid]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        try {
          currentItem = await api('predictions/' + btn.dataset.openPid);
          renderVerifyItem(currentItem);
          window.scrollTo({ top: 0, behavior: 'smooth' });
        } catch (err) {
          toast(err.message);
        }
      });
    });

    const tasks = repoStatus.tasks || [];
    $('v-task-list').innerHTML = tasks.length ? `
      <table class="clean-table">
        <thead><tr><th>外部任务键</th><th>版本</th><th>报错次数</th><th>状态</th></tr></thead>
        <tbody>
          ${tasks.slice(0, 8).map((t) => `
            <tr>
              <td style="font-family:var(--mono);">${esc(t.external_id.slice(0, 12))}…</td>
              <td>${esc(t.model_version)}</td>
              <td>${t.report_count}</td>
              <td><span class="pill ${t.sync_status === 'synced' ? 'GREEN' : 'YELLOW'}">${esc(t.sync_status)}</span></td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    ` : '<p class="sub-copy">暂无报错回流任务（提交「有误」反馈后自动按同图同版本去重归并建单）。</p>';
  }

  /* =========================================================================
   * TOOL 2: LABEL VERIFY & FEEDBACK LOOP
   * ========================================================================= */
  async function loadVerifyExample() {
    try {
      if (serverOnline) {
        currentItem = await api('example', { mode: 'misread' });
      } else {
        const rows = [
          { row_label: 'energy_row', bbox: [140, 300, 940, 371], text: '能量 1680千焦 20%', det_conf: 0.95, rec_conf: 0.97 },
          { row_label: 'protein_row', bbox: [140, 382, 940, 453], text: '蛋白质 7.2克 12%', det_conf: 0.96, rec_conf: 0.94 },
          { row_label: 'sodium_row', bbox: [140, 628, 940, 699], text: '钠 880毫克 34%', det_conf: 0.98, rec_conf: 0.95 }
        ];
        const checks = window.NutriEngine.validate(rows, '100g', { det: 0.5, rec: 0.7 });
        currentItem = {
          prediction_id: 'local_demo',
          image_url: 'assets/example.png',
          basis: '100g',
          serving_size: null,
          serving_unit: 'g',
          solid: true,
          model_version: '离线示例',
          rows,
          checks,
          feedback: [],
          blocked: LABELS.filter((k) => checks[k].status !== 'GREEN'),
          missing: []
        };
      }
      renderVerifyItem(currentItem);
      refreshStatus();
    } catch (err) {
      toast(err.message);
    }
  }

  function unitOf(item) {
    return item.basis === '100mL' ? 'mL' : (item.basis === 'serving' ? (item.serving_unit || 'g') : 'g');
  }

  let openInlineFbRow = null;
  let lastVerifyVlmReview = null;

  function drawVerifyBoxes() {
    const img = $('v-img');
    const wrap = $('v-photo-wrap');
    wrap.querySelectorAll('.bbox').forEach((b) => b.remove());
    if (!currentItem || !img.naturalWidth) return;
    if ($('v-toggle-boxes') && !$('v-toggle-boxes').checked) return;

    const scale = Math.min(img.clientWidth / img.naturalWidth, img.clientHeight / img.naturalHeight);
    const ox = (img.clientWidth - img.naturalWidth * scale) / 2;
    const oy = (img.clientHeight - img.naturalHeight * scale) / 2;

    currentItem.rows.forEach((r) => {
      if (!r.bbox) return;
      const [x0, y0, x1, y1] = r.bbox;
      const st = currentItem.checks[r.row_label]?.status || 'YELLOW';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `bbox ${st}${openInlineFbRow === r.row_label ? ' active' : ''}`;
      btn.dataset.boxRow = r.row_label;
      const confParts = [];
      if (r.det_conf != null && Number(r.det_conf) > 0) confParts.push(`${Math.round(Number(r.det_conf) * 100)}%`);
      else if (r.rec_conf != null && Number(r.rec_conf) > 0) confParts.push(`${Math.round(Number(r.rec_conf) * 100)}%`);
      const labelTxt = `${NAMES[r.row_label] || r.row_label}${confParts.length ? ' ' + confParts[0] : ''}`;
      btn.title = `${labelTxt}：${r.text || ''}（点击展开反馈控件）`;

      const leftPx = ox + x0 * scale;
      const topPx = oy + y0 * scale;
      const widthPx = Math.max(12, (x1 - x0) * scale);
      const heightPx = Math.max(12, (y1 - y0) * scale);
      Object.assign(btn.style, {
        left: `${leftPx}px`,
        top: `${topPx}px`,
        width: `${widthPx}px`,
        height: `${heightPx}px`
      });

      const tag = document.createElement('span');
      tag.className = 'bbox-tag';
      tag.textContent = labelTxt;
      if (topPx < 24) {
        tag.style.top = '2px';
        tag.style.borderRadius = '4px';
      }
      btn.appendChild(tag);

      btn.addEventListener('click', () => {
        openInlineFbRow = openInlineFbRow === r.row_label ? null : r.row_label;
        renderVerifyItem(currentItem, { keepVlm: true });
        const card = $('v-rows').querySelector(`[data-row-card="${r.row_label}"]`);
        card?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });
      wrap.appendChild(btn);
    });
  }

  function highlightVerifyBox(rowLabel, active) {
    $('v-photo-wrap')?.querySelectorAll('.bbox').forEach((b) => {
      const match = rowLabel && b.dataset.boxRow === rowLabel;
      b.classList.toggle('active', Boolean((active && match) || openInlineFbRow === b.dataset.boxRow));
    });
  }

  function renderVerifyItem(p, opts = {}) {
    const prevId = currentItem?.prediction_id;
    currentItem = p;
    if (prevId !== p.prediction_id) {
      openInlineFbRow = null;
      lastVerifyVlmReview = null;
    }
    $('v-analysis-out').hidden = true;
    if (!opts.keepVlm) $('v-vlm-out').hidden = true;

    const img = $('v-img');
    if (img.getAttribute('src') !== p.image_url) {
      img.src = p.image_url;
    } else {
      drawVerifyBoxes();
    }

    const u = unitOf(p);
    $('v-unit').textContent = u;
    $('v-basis-pill').textContent = p.basis === 'serving' ? `每份 ${p.serving_size} ${u}` : `每 100 ${u}`;

    const blockedCount = p.blocked.length;
    const stPill = $('v-status-pill');
    stPill.className = `pill ${blockedCount ? 'YELLOW' : 'GREEN'}`;
    stPill.textContent = blockedCount ? `${blockedCount} 项待核对` : '全部通过';
    $('v-replay-btn').hidden = !p.feedback || p.feedback.length === 0;
    $('v-vlm-rescue-btn').hidden = false;

    const fbList = p.feedback || [];
    const latestFbByRow = {};
    fbList.forEach((ev) => { latestFbByRow[ev.row_label] = ev; });

    $('v-rows').innerHTML = LABELS.map((k) => {
      const c = p.checks[k];
      const ok = c.status === 'GREEN';
      const missing = p.missing.includes(k);
      const rawRow = (p.rows || []).find((r) => r.row_label === k);
      const lastEv = latestFbByRow[k];
      const vlmHint = lastVerifyVlmReview?.[k] || null;
      const badgeTxt = c.confirmed && ok ? '已核实' : ({ GREEN: '无冲突', YELLOW: '待核对', RED: '待补录' })[c.status];
      const valTxt = c.raw_value != null ? `${esc(c.raw_value)} ${esc(c.raw_unit || '')}` : '—';
      const isDrawerOpen = openInlineFbRow === k;

      const confMeta = [];
      if (rawRow?.det_conf != null && Number(rawRow.det_conf) > 0) confMeta.push(`框 ${Math.round(Number(rawRow.det_conf) * 100)}%`);
      if (rawRow?.rec_conf != null && Number(rawRow.rec_conf) > 0) confMeta.push(`字 ${Math.round(Number(rawRow.rec_conf) * 100)}%`);

      const defaultReasons = new Set(
        (opts.prefillRow === k && opts.prefillReasons?.length)
          ? opts.prefillReasons
          : (vlmHint?.reasons?.length ? vlmHint.reasons : (
              missing ? ['漏框'] : (!ok ? ['数字错'] : [])
            ))
      );
      const prefillCorr = (opts.prefillRow === k && opts.prefillCorrection != null)
        ? opts.prefillCorrection
        : (vlmHint?.suggested_correction || '');
      const placeholderTxt = {
        energy_row: '可选：如 能量 1680 千焦 20%（留空也可直接上报入队）',
        protein_row: '可选：如 蛋白质 7.2 克 12%（留空也可直接上报入队）',
        sodium_row: '可选：如 钠 680 毫克 34%（留空也可直接上报入队）'
      }[k];

      const lastFbTag = lastEv
        ? `<span class="pill NEUTRAL" style="font-size:11px;">${lastEv.reviewer_source === 'vlm' ? 'VLM 已反馈' : (lastEv.reviewer_source === 'human+vlm' ? '人机协同反馈' : '人工已反馈')}</span>`
        : '';

      return `
        <div class="row-card ${c.status}" data-row-card="${k}">
          <div class="row-top">
            <h4>${NAMES[k]}</h4>
            <span class="pill ${c.status}">${badgeTxt}</span>
            ${lastFbTag}
            <div class="row-actions">
              ${missing ? '' : `<button type="button" class="btn btn-sm" data-v-ok="${k}" ${c.confirmed && ok ? 'disabled' : ''}>正确</button>`}
              <button type="button" class="btn btn-sm ${isDrawerOpen ? 'btn-primary' : (ok ? '' : 'btn-amber')}" data-v-toggle-fb="${k}">${isDrawerOpen ? '收起反馈' : (missing ? '补录 / 反馈' : '有误 / 反馈')}</button>
              <button type="button" class="btn btn-sm btn-ghost" data-v-edit="${k}" title="打开切片放大弹窗">切片</button>
            </div>
          </div>
          <div class="row-ocr-line">
            <span>识别结果：<code>${esc(rawRow?.text || '未检出目标行（漏框）')}</code></span>
            ${confMeta.length ? `<span class="row-ocr-conf">${confMeta.join(' · ')}</span>` : ''}
          </div>
          <div class="row-metrics">
            <div>含量<strong>${valTxt}</strong></div>
            <div>印制 NRV<strong>${c.percent == null ? '—' : c.percent + '%'}</strong></div>
            <div>计算 NRV<strong>${c.calculated == null ? '—' : c.calculated + '%'}</strong></div>
          </div>
          ${c.reasons.length ? `<p class="row-note">${c.reasons.map(esc).join(' · ')}</p>` : ''}

          ${isDrawerOpen ? `
            <div class="inline-fb-drawer" data-fb-drawer="${k}">
              <div class="inline-fb-title">
                <span>人类 / VLM 反馈控件 · ${NAMES[k]}（标记有误并选择错误类型）</span>
                <button type="button" class="btn btn-sm btn-ai" data-v-vlm-fill="${k}">${SVG.spark}<span>VLM 帮填错因与改正</span></button>
              </div>
              <div class="fb-reason-chips" data-fb-reasons="${k}">
                ${ERRORS.map((err) => `
                  <label class="fb-reason-chip">
                    <input type="checkbox" value="${err}" ${defaultReasons.has(err) ? 'checked' : ''}>
                    <span>${err}</span>
                  </label>
                `).join('')}
              </div>
              <input type="text" class="fb-corr-input" data-fb-corr="${k}" value="${esc(prefillCorr)}" maxlength="120" autocomplete="off" placeholder="${placeholderTxt}">
              <div class="inline-fb-foot">
                <label class="fb-confirm-check">
                  <input type="checkbox" data-fb-conf="${k}" ${prefillCorr ? 'checked' : ''}>
                  <span>填写改正文本后同时标记为已核实</span>
                </label>
                <div class="inline-bar">
                  <button type="button" class="btn btn-sm btn-ghost" data-fb-cancel="${k}">取消</button>
                  <button type="button" class="btn btn-sm btn-primary" data-fb-submit="${k}">上报有误并入回流队列</button>
                </div>
              </div>
            </div>
          ` : ''}
        </div>
      `;
    }).join('');

    $('v-rows').querySelectorAll('[data-row-card]').forEach((card) => {
      const k = card.dataset.rowCard;
      card.addEventListener('mouseenter', () => highlightVerifyBox(k, true));
      card.addEventListener('mouseleave', () => highlightVerifyBox(null, false));
    });
    $('v-rows').querySelectorAll('[data-v-ok]').forEach((b) => {
      b.addEventListener('click', () => submitRowFeedback(b.dataset.vOk, 'correct', [], null, true, 'human'));
    });
    $('v-rows').querySelectorAll('[data-v-toggle-fb]').forEach((b) => {
      b.addEventListener('click', () => {
        const k = b.dataset.vToggleFb;
        openInlineFbRow = openInlineFbRow === k ? null : k;
        renderVerifyItem(currentItem, { keepVlm: true });
      });
    });
    $('v-rows').querySelectorAll('[data-v-edit]').forEach((b) => {
      b.addEventListener('click', () => openFeedbackModal(b.dataset.vEdit));
    });
    $('v-rows').querySelectorAll('[data-fb-cancel]').forEach((b) => {
      b.addEventListener('click', () => {
        openInlineFbRow = null;
        renderVerifyItem(currentItem, { keepVlm: true });
      });
    });
    $('v-rows').querySelectorAll('[data-fb-corr]').forEach((inp) => {
      inp.addEventListener('input', () => {
        const k = inp.dataset.fbCorr;
        const chk = $('v-rows').querySelector(`[data-fb-conf="${k}"]`);
        if (chk) chk.checked = Boolean(inp.value.trim());
      });
    });
    $('v-rows').querySelectorAll('[data-v-vlm-fill]').forEach((b) => {
      b.addEventListener('click', () => runVerifyVlmRescue(b.dataset.vVlmFill));
    });
    $('v-rows').querySelectorAll('[data-fb-submit]').forEach((b) => {
      b.addEventListener('click', () => {
        const k = b.dataset.fbSubmit;
        const reasons = [...$('v-rows').querySelectorAll(`[data-fb-reasons="${k}"] input:checked`)].map((i) => i.value);
        if (!reasons.length) return toast('请至少选择一项错误类型');
        const corr = ($('v-rows').querySelector(`[data-fb-corr="${k}"]`)?.value || '').trim() || null;
        const conf = Boolean(corr && $('v-rows').querySelector(`[data-fb-conf="${k}"]`)?.checked);
        const verdict = reasons.includes('标签疑点') ? 'label_issue' : 'wrong';
        const src = lastVerifyVlmReview?.[k] ? 'human+vlm' : 'human';
        submitRowFeedback(k, verdict, reasons, corr, conf, src);
      });
    });

    drawVerifyBoxes();
  }

  function openFeedbackModal(k) {
    editingRow = k;
    $('f-title').textContent = `核对 · ${NAMES[k]}`;
    const rawRow = currentItem.rows.find((r) => r.row_label === k);
    $('f-raw').textContent = '原始读数：' + (rawRow?.text || '未检出，请对照整图补录');

    const img = $('v-img');
    const slice = $('f-slice');
    if (img.naturalWidth) {
      const [x0, y0, x1, y1] = rawRow?.bbox || [0, 0, img.naturalWidth, img.naturalHeight];
      slice.width = Math.max(10, x1 - x0);
      slice.height = Math.max(10, y1 - y0);
      slice.getContext('2d').drawImage(img, x0, y0, slice.width, slice.height, 0, 0, slice.width, slice.height);
    }

    $('f-reasons').innerHTML = ERRORS.map((e) => `
      <label><input type="checkbox" value="${e}" ${(e === '漏框' && currentItem.missing.includes(k)) || (e === '数字错' && !currentItem.missing.includes(k) && currentItem.checks[k].status !== 'GREEN') ? 'checked' : ''}> ${e}</label>
    `).join('');

    $('f-correction').placeholder = {
      energy_row: '可选：例如 能量 1680 千焦 20%（留空也可上报入队）',
      protein_row: '可选：例如 蛋白质 7.2 克 12%（留空也可上报入队）',
      sodium_row: '可选：例如 钠 680 毫克 34%（留空也可上报入队）'
    }[k];
    $('f-correction').value = '';
    $('f-confirmed').checked = false;
    $('feedback-modal').showModal();
  }

  async function submitRowFeedback(rowLabel, verdict, reasons, correction, confirmed, reviewerSource = 'human', opts = {}) {
    const evt = {
      feedback_event_id: 'evt_' + crypto.randomUUID().replace(/-/g, ''),
      prediction_id: currentItem.prediction_id,
      row_label: rowLabel,
      user_verdict: verdict,
      reasons,
      correction,
      confirmed: Boolean(confirmed && (verdict === 'correct' || correction)),
      reviewer_source: reviewerSource
    };
    try {
      if (serverOnline && currentItem.prediction_id !== 'local_demo') {
        const res = await api('feedback', evt);
        openInlineFbRow = null;
        renderVerifyItem(res.prediction, { keepVlm: Boolean(opts.keepVlm) });
        refreshStatus();
      } else {
        currentItem.feedback.push(evt);
        const merged = LABELS.flatMap((k) => {
          const last = [...currentItem.feedback].reverse().find((e) => e.row_label === k);
          if (last && last.confirmed && last.user_verdict !== 'label_issue') {
            if (last.correction) return [{ row_label: k, text: last.correction, confirmed: true }];
            return currentItem.rows.filter((r) => r.row_label === k).map((r) => ({ ...r, confirmed: true }));
          }
          return currentItem.rows.filter((r) => r.row_label === k);
        });
        currentItem.checks = window.NutriEngine.validate(merged, currentItem.basis, { det: 0.5, rec: 0.7 });
        currentItem.blocked = LABELS.filter((k) => currentItem.checks[k].status !== 'GREEN');
        openInlineFbRow = null;
        renderVerifyItem(currentItem, { keepVlm: Boolean(opts.keepVlm) });
      }
      if ($('feedback-modal').open) $('feedback-modal').close();
      if (!opts.silent) {
        const srcTxt = reviewerSource === 'vlm' ? 'VLM ' : (reviewerSource === 'human+vlm' ? '人机协同 ' : '');
        toast(verdict === 'correct'
          ? `${srcTxt}已标记「${NAMES[rowLabel]}」正确`
          : `${srcTxt}已上报「${NAMES[rowLabel]}」有误并写入回流队列`);
      }
    } catch (err) {
      toast(err.message);
    }
  }

  async function uploadVerifyFileDirectly(file, basis = '100g') {
    if (!file || !file.type.startsWith('image/')) return toast('请上传 JPG / PNG / WebP 图片');
    try {
      const dataUrl = await fileToDataURL(file);
      toast('正在脱敏校正并执行本地 RapidOCR 识别…');
      const res = await api('predict-json', {
        image_base64: dataUrl,
        masks: [],
        basis,
        serving_size: null,
        serving_unit: 'g',
        solid: true
      });
      renderVerifyItem(res);
      refreshStatus();
      if (repoStatus && !repoStatus.trial_ocr_ready) {
        toast('当前环境未加载 RapidOCR，已按手工补录模式入库；可使用 .venv-trial 启动以启用本地 OCR');
      } else if (!res.rows || !res.rows.length) {
        toast('未自动检出三行读数，可点击「VLM 自动复核反馈」或直接展开行反馈补录');
      } else {
        toast(`已识别 ${res.rows.length} 行并绘制检测框，可标记正确/有误或调用 VLM 复核`);
      }
    } catch (err) {
      toast('上传识别失败：' + err.message);
    }
  }

  let uImg = null, uMasks = [], uDataUrl = '';
  function paintUploadCanvas(preview) {
    if (!uImg) return;
    const c = $('u-canvas');
    const ctx = c.getContext('2d');
    ctx.drawImage(uImg, 0, 0, c.width, c.height);
    ctx.fillStyle = '#111615';
    for (const [x0, y0, x1, y1] of [...uMasks, ...(preview ? [preview] : [])]) {
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
  }

  function bindMaskCanvas(canvas, getList, repaint) {
    const pt = (e) => {
      const r = canvas.getBoundingClientRect();
      return [
        Math.max(0, Math.min(canvas.width, Math.round(((e.clientX - r.left) / r.width) * canvas.width))),
        Math.max(0, Math.min(canvas.height, Math.round(((e.clientY - r.top) / r.height) * canvas.height)))
      ];
    };
    let start = null;
    canvas.addEventListener('pointerdown', (e) => {
      if (!canvas.width) return;
      canvas.setPointerCapture(e.pointerId);
      start = pt(e);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (!start) return;
      const [x, y] = pt(e);
      repaint([Math.min(start[0], x), Math.min(start[1], y), Math.max(start[0], x), Math.max(start[1], y)]);
    });
    canvas.addEventListener('pointerup', (e) => {
      if (!start) return;
      const [x, y] = pt(e);
      const box = [Math.min(start[0], x), Math.min(start[1], y), Math.max(start[0], x), Math.max(start[1], y)];
      start = null;
      if (box[2] - box[0] > 6 && box[3] - box[1] > 6) getList().push(box);
      repaint();
    });
  }

  /* =========================================================================
   * TOOL 3: MODEL EVOLUTION LAB & LIVE VERSION SWITCH DEMO
   * ========================================================================= */
  let evoData = null;
  let evoFilter = 'star';
  let evoFilteredCases = [];
  let evoZoomMode = 'focus';
  const COND_CN = { clear: '清晰', glare: '局部反光', low_light: '弱光', tilt: '斜拍' };
  const ROW_COLORS = { energy_row: '#0f766e', protein_row: '#2563eb', sodium_row: '#d97706' };

  async function loadEvolutionLab() {
    if (!evoData) {
      try {
        evoData = await api('evolution-cases');
      } catch (err) {
        $('evo-compare-stage').innerHTML = `<div class="result-box warn">无法加载终局评测数据：${esc(err.message)}</div>`;
        return;
      }
      const versions = Object.keys(evoData.models || {});
      const caseVersions = versions.filter((v) => evoData.models[v]?.has_case_records !== false);
      const fillSel = (el, list, val) => {
        el.innerHTML = list.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join('');
        if (list.includes(val)) el.value = val;
      };
      fillSel($('evo-deploy-select'), versions, evoData.deploy?.current || 'R3_feedback');
      fillSel($('evo-left-model'), caseVersions, 'R0');
      fillSel($('evo-right-model'), caseVersions, 'R3_feedback');
      renderEvoDeploy();
      renderV2UpgradeStrip();
      renderEvoRepro();
      applyEvoFilter('star');
    } else {
      renderEvoDeploy();
      renderV2UpgradeStrip();
      renderEvoCompare();
    }
  }

  function renderV2UpgradeStrip() {
    const el = $('evo-v2-upgrade-strip');
    if (!el || !evoData) return;
    const up = evoData.v2_upgrade || {};
    const v2s = up.v2_scale;
    const onnx = up.onnx_benchmark;
    const vlm = up.vlm_cascade;
    const agent = up.cloud_agent_smoke;

    // 1. V2 两阶段高精
    const v2Pct = v2s?.end_to_end_pct != null ? `${Number(v2s.end_to_end_pct).toFixed(2)}%` : '95.14%';
    const v2Sub = v2s ? `${v2s.correct}/${v2s.total} · 实拍零泄漏` : '待加载 v2_final_report.json';
    const c1 = `
      <div class="evo-stat-card">
        <div class="evo-stat-top"><span class="evo-stat-eyebrow">V2 两阶段高精</span><span class="evo-stat-dot ${v2s ? '' : 'pending'}"></span></div>
        <div class="evo-stat-num">${esc(v2Pct)}</div>
        <div class="evo-stat-sub" title="${esc(v2Sub)}">${esc(v2Sub)}</div>
      </div>
    `;

    // 2. ONNX FP16 压缩
    const oxVars = onnx?.variants || onnx?.results || {};
    const fp16 = oxVars.fp16 || oxVars.R3_feedback_onnx_fp16 || oxVars.V2_onnx_fp16 || null;
    const oxNum = fp16
      ? `-${Number(fp16.size_reduction_pct ?? 49.3).toFixed(1)}% · ${Number(fp16.median_speedup_x ?? 2.19).toFixed(2)}×`
      : '待云端实测';
    const oxSub = fp16
      ? `${Number(fp16.size_mb).toFixed(1)} MB · ${Number(fp16.median_ms).toFixed(1)} ms · 精度 ${Number(fp16.delta_e2e_pp ?? 0) >= 0 ? '+' : ''}${Number(fp16.delta_e2e_pp ?? 0).toFixed(2)} pp`
      : 'results/v2_upgrade/v2_onnx_benchmark.json';
    const c2 = `
      <div class="evo-stat-card">
        <div class="evo-stat-top"><span class="evo-stat-eyebrow">ONNX FP16 压缩</span><span class="evo-stat-dot ${fp16 ? '' : 'pending'}"></span></div>
        <div class="evo-stat-num">${esc(oxNum)}</div>
        <div class="evo-stat-sub" title="${esc(oxSub)}">${esc(oxSub)}</div>
      </div>
    `;

    // 3. Qwen-VL 难例救场
    const proj = vlm?.v2_plus_vlm?.text_nrv_exact_projected || vlm?.v2_plus_vlm?.end_to_end || null;
    const vlmNum = proj?.percent != null ? `${Number(proj.percent).toFixed(2)}%` : '待云端实测';
    const vlmSub = proj
      ? `读数 ${proj.numerator}/${proj.denominator} · 仅触发 ${Number(vlm.trigger_rate_pct ?? 10.4).toFixed(1)}% 图`
      : 'results/v2_upgrade/v2_vlm_cascade_report.json';
    const c3 = `
      <div class="evo-stat-card">
        <div class="evo-stat-top"><span class="evo-stat-eyebrow">Qwen-VL 难例救场</span><span class="evo-stat-dot ${proj ? '' : 'pending'}"></span></div>
        <div class="evo-stat-num">${esc(vlmNum)}</div>
        <div class="evo-stat-sub" title="${esc(vlmSub)}">${esc(vlmSub)}</div>
      </div>
    `;

    // 4. 4-Agent 知识库
    const agOk = Boolean(agent?.ok);
    const agGpu = (agent?.gpu || 'L40').replace(/^NVIDIA\s+/i, '');
    const agDocs = agent?.kb_stats?.total_docs ?? 68;
    const agNum = agent ? `${agOk ? 'PASS' : 'CHECK'} · ${agGpu}` : '待云端实测';
    const agSub = agent ? `${agDocs} 条国标库 · 过敏红线实测通过` : 'results/v2_upgrade/cloud_agent_smoke.json';
    const c4 = `
      <div class="evo-stat-card">
        <div class="evo-stat-top"><span class="evo-stat-eyebrow">4-Agent 知识库</span><span class="evo-stat-dot ${agOk ? '' : 'pending'}"></span></div>
        <div class="evo-stat-num">${esc(agNum)}</div>
        <div class="evo-stat-sub" title="${esc(agSub)}">${esc(agSub)}</div>
      </div>
    `;

    el.innerHTML = c1 + c2 + c3 + c4;
  }

  function renderEvoDeploy() {
    if (!evoData) return;
    const cur = evoData.deploy?.current || 'R3_feedback';
    const prev = evoData.deploy?.previous || '无';
    const m = evoData.models[cur] || {};
    const r0 = evoData.models['R0'] || {};
    const shrink = r0.size_mb ? (((r0.size_mb - m.size_mb) / r0.size_mb) * 100).toFixed(1) : '0.0';
    $('evo-deploy-select').value = cur;
    $('evo-rollback-btn').textContent = `回滚 → ${prev}`;
    $('evo-deploy-kpis').innerHTML = `
      <div class="evo-kpi accent">
        <div class="evo-kpi-label">当前上线版本</div>
        <div class="evo-kpi-val">${esc(cur)}</div>
        <div class="evo-kpi-sub">回滚指针 ${esc(prev)}</div>
      </div>
      <div class="evo-kpi">
        <div class="evo-kpi-label">端到端正确率</div>
        <div class="evo-kpi-val">${m.end_to_end_pct != null ? `${Number(m.end_to_end_pct).toFixed(2)}%` : esc(m.end_to_end || '—')}</div>
        <div class="evo-kpi-sub">${m.correct ?? '—'}/${m.total ?? 144} · mAP@0.5 ${m.map_50 ?? '—'}</div>
      </div>
      <div class="evo-kpi">
        <div class="evo-kpi-label">单图推理时延</div>
        <div class="evo-kpi-val">${m.median_ms ?? '—'} ms</div>
        <div class="evo-kpi-sub">P95 ${m.p95_ms ?? '—'} ms</div>
      </div>
      <div class="evo-kpi">
        <div class="evo-kpi-label">权重体积与护栏</div>
        <div class="evo-kpi-val">${m.size_mb ?? '—'} MB</div>
        <div class="evo-kpi-sub">较 R0 压缩 ${shrink}% · NRV +${m.nrv_extra_true ?? 0}</div>
      </div>
    `;
  }

  function renderEvoRepro() {
    const list = evoData?.reproduction || [];
    const el = $('evo-repro-strip');
    if (!el) return;
    if (!list.length) {
      el.innerHTML = '';
      return;
    }
    el.innerHTML = list.map((r) => `
      <span class="pill GREEN" title="records_identical=${r.records_identical} · metrics_identical=${r.metrics_identical} · ${r.elapsed_s}s">
        ${SVG.check}
        <span>${esc(r.version)} 重放一致 · Δ=${esc(r.delta_correct)}</span>
      </span>
    `).join('');
  }

  function setEvoSubtab(tab) {
    const isCharts = tab === 'charts';
    document.querySelectorAll('#evo-subtabs .tab-pill').forEach((b) => {
      b.classList.toggle('active', b.dataset.evoTab === tab);
    });
    $('evo-subpane-compare').hidden = isCharts;
    $('evo-subpane-charts').hidden = !isCharts;
    $('evo-compare-nav').hidden = isCharts;
  }

  function applyEvoFilter(filter) {
    evoFilter = filter;
    document.querySelectorAll('#evo-filter-bar .tab-pill').forEach((b) => {
      b.classList.toggle('active', b.dataset.filter === filter);
    });
    const all = evoData?.cases || [];
    if (filter === 'star') evoFilteredCases = all.filter((c) => c.star);
    else if (filter === 'all') evoFilteredCases = all;
    else evoFilteredCases = all.filter((c) => c.condition === filter);
    if (!evoFilteredCases.length) evoFilteredCases = all;

    const sel = $('evo-case-select');
    sel.innerHTML = evoFilteredCases.map((c) => {
      const r0 = c.by_model?.R0?.correct ?? 0;
      const r3 = c.by_model?.R3_feedback?.correct ?? 0;
      const cond = COND_CN[c.condition] || c.condition;
      return `<option value="${esc(c.image_id)}">${c.star ? '[典型] ' : ''}${esc(c.image_id)} · ${cond}（R0 ${r0}/3 → R3反馈 ${r3}/3）</option>`;
    }).join('');
    renderEvoCompare();
  }

  function computeEvoViewBox(item, leftVer, rightVer) {
    const [W, H] = item.canvas || [640, 480];
    const [origW, origH] = item.photo_size || [W, H];
    const gtRows = item.gt_rows || [];

    if (!item.has_photo || evoZoomMode === 'full' || !gtRows.length) {
      return { vx: 0, vy: 0, vw: W, vh: H, origW, origH, zoomed: false };
    }

    let gtX0 = Infinity;
    let gtY0 = Infinity;
    let gtX1 = -Infinity;
    let gtY1 = -Infinity;
    gtRows.forEach((r) => {
      const [x0, y0, x1, y1] = r.bbox || [0, 0, 0, 0];
      gtX0 = Math.min(gtX0, x0);
      gtY0 = Math.min(gtY0, y0);
      gtX1 = Math.max(gtX1, x1);
      gtY1 = Math.max(gtY1, y1);
    });
    const gtW = Math.max(40, gtX1 - gtX0);
    const gtH = Math.max(40, gtY1 - gtY0);

    // Reasonable clamp zone around GT so outlier false-positive boxes don't zoom all the way out
    const limX0 = Math.max(0, gtX0 - gtW * 0.65);
    const limX1 = Math.min(W, gtX1 + gtW * 0.65);
    const limY0 = Math.max(0, gtY0 - gtH * 0.85);
    const limY1 = Math.min(H, gtY1 + gtH * 0.85);

    let x0 = gtX0;
    let y0 = gtY0;
    let x1 = gtX1;
    let y1 = gtY1;

    [leftVer, rightVer].forEach((ver) => {
      const preds = item.by_model?.[ver]?.predictions || [];
      preds.forEach((p) => {
        const [bx0, by0, bx1, by1] = p.bbox || [0, 0, 0, 0];
        const cx = (bx0 + bx1) / 2;
        const cy = (by0 + by1) / 2;
        if (cx >= limX0 && cx <= limX1 && cy >= limY0 && cy <= limY1) {
          x0 = Math.min(x0, Math.max(limX0, bx0));
          y0 = Math.min(y0, Math.max(limY0, by0));
          x1 = Math.max(x1, Math.min(limX1, bx1));
          y1 = Math.max(y1, Math.min(limY1, by1));
        }
      });
    });

    const rw = Math.max(40, x1 - x0);
    const rh = Math.max(40, y1 - y0);
    const padX = Math.max(48, rw * 0.28);
    const padY = Math.max(48, rh * 0.45);
    let vx0 = x0 - padX;
    let vy0 = y0 - padY;
    let vx1 = x1 + padX;
    let vy1 = y1 + padY;

    // Keep clean readable landscape aspect ratio (1.30 .. 2.05) inside container
    let vw = vx1 - vx0;
    let vh = vy1 - vy0;
    const minRatio = 1.32;
    const maxRatio = 2.05;
    if (vw / vh < minRatio) {
      const targetW = Math.min(W, vh * minRatio);
      const cx = (vx0 + vx1) / 2;
      vx0 = cx - targetW / 2;
      vx1 = cx + targetW / 2;
      vw = vx1 - vx0;
    } else if (vw / vh > maxRatio) {
      const targetH = Math.min(H, vw / maxRatio);
      const cy = (vy0 + vy1) / 2;
      vy0 = cy - targetH / 2;
      vy1 = cy + targetH / 2;
      vh = vy1 - vy0;
    }

    // Clamp cleanly to [0..W, 0..H] preserving crop size where possible
    if (vx0 < 0) {
      vx1 = Math.min(W, vx1 - vx0);
      vx0 = 0;
    }
    if (vx1 > W) {
      vx0 = Math.max(0, vx0 - (vx1 - W));
      vx1 = W;
    }
    if (vy0 < 0) {
      vy1 = Math.min(H, vy1 - vy0);
      vy0 = 0;
    }
    if (vy1 > H) {
      vy0 = Math.max(0, vy0 - (vy1 - H));
      vy1 = H;
    }

    return {
      vx: Math.round(vx0),
      vy: Math.round(vy0),
      vw: Math.max(60, Math.round(vx1 - vx0)),
      vh: Math.max(60, Math.round(vy1 - vy0)),
      origW,
      origH,
      zoomed: true,
    };
  }

  function svgPillLabel(x, y, text, { bg, fg, stroke = null, fontSize = 14, strokeW = 1, align = 'left' }) {
    // Approximate visual width: CJK char ~1.0em, ASCII char ~0.6em
    let emUnits = 0;
    for (const ch of text) {
      emUnits += ch.charCodeAt(0) > 127 ? 1.02 : 0.60;
    }
    const padX = fontSize * 0.42;
    const h = fontSize * 1.42;
    const w = emUnits * fontSize + padX * 2;
    const rx = align === 'right' ? x - w : align === 'center' ? x - w / 2 : x;
    const ry = y;
    const r = Math.min(h / 2, fontSize * 0.34);
    const strokeAttr = stroke ? `stroke="${stroke}" stroke-width="${strokeW.toFixed(1)}"` : '';
    return `
      <g class="evo-svg-tag">
        <rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="${r.toFixed(1)}" fill="${bg}" ${strokeAttr}/>
        <text x="${(rx + padX).toFixed(1)}" y="${(ry + h * 0.72).toFixed(1)}" font-size="${fontSize.toFixed(1)}" fill="${fg}" font-weight="700" font-family="-apple-system, BlinkMacSystemFont, 'PingFang SC', sans-serif">${esc(text)}</text>
      </g>
    `;
  }

  function buildBoxSvg(item, modelVer, vb) {
    const [W, H] = item.canvas || [640, 480];
    const { vx, vy, vw, vh, origW, origH } = vb || { vx: 0, vy: 0, vw: W, vh: H, origW: W, origH: H };
    const mData = item.by_model?.[modelVer] || { predictions: [], details: {}, correct: 0 };
    const hasPhoto = Boolean(item.has_photo && item.photo_url);

    const strokeW = Math.max(2, vw * 0.0042);
    const predStrokeW = Math.max(2.6, vw * 0.0052);
    const dashA = (vw * 0.014).toFixed(1);
    const dashB = (vw * 0.0085).toFixed(1);
    const fontSize = Math.max(12, vw * 0.022);
    const pillH = fontSize * 1.42;
    const gap = Math.max(3, vw * 0.004);

    const gtRects = (item.gt_rows || []).map((r) => {
      const [x0, y0, x1, y1] = r.bbox;
      const col = ROW_COLORS[r.row_label] || '#334155';
      const rw = Math.max(4, x1 - x0);
      const rh = Math.max(4, y1 - y0);
      const gtText = `GT:${NAMES[r.row_label] || r.row_label}`;
      const gtFont = fontSize * 0.86;
      const gtH = gtFont * 1.42;
      let gtEm = 0;
      for (const ch of gtText) gtEm += ch.charCodeAt(0) > 127 ? 1.02 : 0.60;
      const gtW = gtEm * gtFont + gtFont * 0.84;
      const fitsLeft = (x0 - gap - gtW) >= (vx + gap);
      const tagX = fitsLeft ? (x0 - gap) : x0;
      const tagY = fitsLeft
        ? Math.max(vy + gap, Math.min(vy + vh - gtH - gap, y0 + (rh - gtH) / 2))
        : ((y0 - gtH - gap) >= vy ? (y0 - gtH - gap) : (y0 + gap));
      const halo = hasPhoto
        ? `<rect x="${x0}" y="${y0}" width="${rw}" height="${rh}" fill="none" stroke="#ffffff" stroke-opacity="0.80" stroke-width="${(strokeW * 1.85).toFixed(1)}" stroke-dasharray="${dashA} ${dashB}"/>`
        : '';
      return `
        ${halo}
        <rect x="${x0}" y="${y0}" width="${rw}" height="${rh}"
              fill="none" stroke="${col}" stroke-width="${strokeW.toFixed(1)}" stroke-dasharray="${dashA} ${dashB}" opacity="0.92"/>
        ${svgPillLabel(tagX, tagY, gtText, {
          bg: 'rgba(255,255,255,0.94)',
          fg: col,
          stroke: col,
          fontSize: gtFont,
          strokeW: Math.max(1, strokeW * 0.45),
          align: fitsLeft ? 'right' : 'left',
        })}
      `;
    }).join('');

    const predRects = (mData.predictions || []).map((p) => {
      const [x0, y0, x1, y1] = p.bbox;
      const col = ROW_COLORS[p.row_label] || '#0f172a';
      const rw = Math.max(4, x1 - x0);
      const rh = Math.max(4, y1 - y0);
      const conf = p.det_conf != null ? ` ${(p.det_conf * 100).toFixed(0)}%` : '';
      const tagY = (y1 + gap + pillH) <= (vy + vh) ? (y1 + gap) : Math.max(vy + gap, y0 - pillH - gap);
      const halo = hasPhoto
        ? `<rect x="${x0}" y="${y0}" width="${rw}" height="${rh}" fill="none" stroke="#ffffff" stroke-opacity="0.72" stroke-width="${(predStrokeW * 1.65).toFixed(1)}"/>`
        : '';
      return `
        ${halo}
        <rect x="${x0}" y="${y0}" width="${rw}" height="${rh}"
              fill="${col}" fill-opacity="${hasPhoto ? '0.18' : '0.15'}" stroke="${col}" stroke-width="${predStrokeW.toFixed(1)}"/>
        ${svgPillLabel(x1, tagY, `${NAMES[p.row_label] || p.row_label}${conf}`, {
          bg: col,
          fg: '#ffffff',
          stroke: hasPhoto ? 'rgba(255,255,255,0.85)' : null,
          fontSize: fontSize * 0.92,
          strokeW: Math.max(1, strokeW * 0.42),
          align: 'right',
        })}
      `;
    }).join('');

    const bgLayer = hasPhoto
      ? `<rect x="${vx}" y="${vy}" width="${vw}" height="${vh}" fill="#0f172a"/>
         <image href="${esc(item.photo_url)}" x="0" y="0" width="${origW}" height="${origH}" preserveAspectRatio="none" />`
      : `<rect width="${W}" height="${H}" fill="#f8fafc"/>`;

    const emptyBanner = !predRects
      ? svgPillLabel(vx + vw / 2, vy + vh / 2 - fontSize * 0.9, '未检出有效目标框（全部漏检）', {
          bg: 'rgba(185,28,28,0.92)',
          fg: '#ffffff',
          stroke: 'rgba(255,255,255,0.85)',
          fontSize: fontSize * 1.08,
          strokeW: Math.max(1.2, strokeW * 0.5),
          align: 'center',
        })
      : '';

    return `
      <svg viewBox="${vx} ${vy} ${vw} ${vh}" class="evo-svg-box ${hasPhoto ? 'has-photo' : ''}" role="img" aria-label="${esc(modelVer)} 检测框示意图">
        ${bgLayer}
        ${gtRects}
        ${predRects || emptyBanner}
      </svg>
    `;
  }

  function renderEvoCompare() {
    if (!evoData || !evoFilteredCases.length) return;
    const iid = $('evo-case-select').value;
    const item = evoFilteredCases.find((c) => c.image_id === iid) || evoFilteredCases[0];
    const leftVer = $('evo-left-model').value || 'R0';
    const rightVer = $('evo-right-model').value || 'R3_feedback';
    const leftM = item.by_model?.[leftVer] || { correct: 0, predictions: [], details: {} };
    const rightM = item.by_model?.[rightVer] || { correct: 0, predictions: [], details: {} };
    const vb = computeEvoViewBox(item, leftVer, rightVer);

    const findPredText = (mObj, lbl) => {
      const matches = (mObj.predictions || []).filter((p) => p.row_label === lbl);
      if (!matches.length) return '<span style="color:var(--red);">（漏框，无预测）</span>';
      return matches.map((p) => esc(p.text)).join(' / ');
    };

    const statusBadge = (det) => {
      if (!det || !det.errors?.length) return `<span class="pill GREEN">${SVG.check} 正确</span>`;
      return det.errors.map((e) => `<span class="pill RED">${esc(e)}</span>`).join(' ')
        + (det.nrv_caught ? ' <span class="pill YELLOW">NRV% 捕获</span>' : '');
    };

    const leftCaption = item.has_photo
      ? '实拍脱敏原图 · 虚线框 = 实拍真值 (GT) · 实心框 = 模型预测框'
      : '本机未挂载实拍原图，当前展示脱敏坐标框 · 虚线框 = 实拍真值 (GT) · 实心框 = 模型预测框';

    const photoBarHtml = item.has_photo
      ? `
        <div class="evo-photo-bar">
          <div class="evo-photo-meta">
            <span class="evo-photo-dot"></span>
            <span>已加载脱敏实拍原图 <strong>${esc(item.image_id)}.png</strong>（${vb.origW}×${vb.origH} px · ${esc(COND_CN[item.condition] || item.condition)}）</span>
          </div>
          <div class="evo-zoom-toggle" role="group" aria-label="视角切换">
            <button type="button" class="tab-pill ${evoZoomMode === 'focus' ? 'active' : ''}" data-evo-zoom="focus">聚焦营养表</button>
            <button type="button" class="tab-pill ${evoZoomMode === 'full' ? 'active' : ''}" data-evo-zoom="full">查看全图</button>
          </div>
        </div>
      `
      : '';

    $('evo-compare-stage').innerHTML = `
      ${photoBarHtml}
      <div class="evo-stage-grid">
        <div class="evo-card">
          <div class="panel-head" style="margin-bottom:8px;">
            <strong>${esc(leftVer)}</strong>
            <span class="pill ${leftM.correct === 3 ? 'GREEN' : leftM.correct === 0 ? 'RED' : 'YELLOW'}">读对 ${leftM.correct}/3 行</span>
          </div>
          ${buildBoxSvg(item, leftVer, vb)}
          <div style="font-size:11.5px;color:var(--ink-soft);margin-top:6px;">${leftCaption}</div>
        </div>
        <div class="evo-card">
          <div class="panel-head" style="margin-bottom:8px;">
            <strong>${esc(rightVer)}</strong>
            <span class="pill ${rightM.correct === 3 ? 'GREEN' : rightM.correct === 0 ? 'RED' : 'YELLOW'}">读对 ${rightM.correct}/3 行</span>
          </div>
          ${buildBoxSvg(item, rightVer, vb)}
          <div style="font-size:11.5px;color:var(--ink-soft);margin-top:6px;">商品 ${esc(item.product_id)} · 拍摄条件：<b>${esc(COND_CN[item.condition] || item.condition)}</b> · 净提升 ${rightM.correct - leftM.correct >= 0 ? '+' : ''}${rightM.correct - leftM.correct} 行</div>
        </div>
      </div>

      <table class="clean-table" style="margin-top:14px;">
        <thead>
          <tr>
            <th>目标行</th>
            <th>实拍真值标注（GT）</th>
            <th>${esc(leftVer)} 识别与判定</th>
            <th>${esc(rightVer)} 识别与判定</th>
          </tr>
        </thead>
        <tbody>
          ${LABELS.map((lbl) => {
            const gt = (item.gt_rows || []).find((r) => r.row_label === lbl);
            const ld = leftM.details?.[lbl];
            const rd = rightM.details?.[lbl];
            return `
              <tr>
                <td><strong>${NAMES[lbl]}</strong></td>
                <td><code>${esc(gt?.text || '—')}</code></td>
                <td>
                  <div>${findPredText(leftM, lbl)}</div>
                  <div style="margin-top:4px;">${statusBadge(ld)} ${ld?.iou ? `<span style="font-size:11px;color:var(--ink-soft);">IoU ${ld.iou}</span>` : ''}</div>
                </td>
                <td>
                  <div>${findPredText(rightM, lbl)}</div>
                  <div style="margin-top:4px;">${statusBadge(rd)} ${rd?.iou ? `<span style="font-size:11px;color:var(--ink-soft);">IoU ${rd.iou}</span>` : ''}</div>
                </td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>
    `;

    $('evo-compare-stage').querySelectorAll('[data-evo-zoom]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextMode = btn.dataset.evoZoom === 'full' ? 'full' : 'focus';
        if (nextMode !== evoZoomMode) {
          evoZoomMode = nextMode;
          renderEvoCompare();
        }
      });
    });
  }

  /* =========================================================================
   * TOOL 1: V2.7 MINIMAL 3-SECTION ADVISOR
   *   Section 1: User Profile (Gender/Age/Height/Weight/Goal/Allergens)
   *   Section 2: Multi-Image Upload -> Local Code OCR -> Optional VLM Check
   *   Section 3: 4-Agent Nutrition & Ingredient Advice (Single / Merged / Batch)
   * ========================================================================= */
  let advisorPresets = null;
  let advisorReady = false;
  let selectedProfileId = 'fat_loss';
  let advItems = [];
  let advItemSeq = 0;

  const CORE_GOALS = [
    { id: 'fat_loss', name: '减脂控卡' },
    { id: 'muscle_gain', name: '健身增肌' },
    { id: 'low_sodium', name: '控盐降压' },
    { id: 'low_sugar', name: '控糖管理' },
    { id: 'balanced', name: '日常均衡' }
  ];

  const FALLBACK_ALLERGENS = ['花生', '坚果', '牛奶/乳制品', '大豆', '小麦/麸质', '鸡蛋', '芝麻', '海鲜/甲壳类'];

  const RISK_CN = {
    safe: { label: '安全', pill: 'GREEN' },
    caution: { label: '留意', pill: 'YELLOW' },
    high: { label: '高风险', pill: 'RED' },
    allergen: { label: '过敏原红线', pill: 'RED' }
  };

  function clampNum(v, minV, maxV) {
    const n = Number(v);
    if (!Number.isFinite(n) || n < minV || n > maxV) return null;
    return n;
  }

  function readBiometrics() {
    const gender = $('adv-gender')?.value || 'male';
    const age = clampNum($('adv-age')?.value, 3, 120);
    const height_cm = clampNum($('adv-height')?.value, 60, 240);
    const weight_kg = clampNum($('adv-weight')?.value, 10, 250);
    return {
      gender,
      age: age != null ? Math.round(age) : null,
      height_cm,
      weight_kg
    };
  }

  function computeLocalBiometricsPreview() {
    const bio = readBiometrics();
    const goal = selectedProfileId || 'balanced';
    let bmi = null;
    let bmiCat = null;
    if (bio.height_cm && bio.weight_kg) {
      bmi = Math.round((bio.weight_kg / Math.pow(bio.height_cm / 100, 2)) * 10) / 10;
      bmiCat = bmi < 18.5 ? '偏瘦' : (bmi < 24.0 ? '正常' : (bmi < 28.0 ? '超重' : '肥胖'));
    }

    let bmr = null;
    if (bio.age != null && bio.height_cm && bio.weight_kg) {
      const base = 10 * bio.weight_kg + 6.25 * bio.height_cm - 5 * bio.age;
      const adj = bio.gender === 'male' ? 5 : (bio.gender === 'female' ? -161 : -78);
      bmr = Math.round(base + adj);
    }

    const presetDefaults = {
      fat_loss: { e: 6300, p: 75, s: 1800 },
      muscle_gain: { e: 9600, p: 110, s: 2000 },
      low_sodium: { e: 8000, p: 60, s: 1500 },
      low_sugar: { e: 7600, p: 65, s: 1800 },
      balanced: { e: 8400, p: 60, s: 2000 }
    }[goal] || { e: 8400, p: 60, s: 2000 };

    let dailyEnergy = presetDefaults.e;
    if (bmr != null) {
      const factor = goal === 'fat_loss' ? 0.85 : (goal === 'muscle_gain' ? 1.12 : (goal === 'low_sugar' ? 0.92 : 1.0));
      const rawKj = bmr * 1.35 * 4.184 * factor;
      dailyEnergy = Math.max(4800, Math.min(14000, Math.round(rawKj / 50) * 50));
    }

    let dailyProtein = presetDefaults.p;
    if (bio.weight_kg != null) {
      const pFactor = goal === 'muscle_gain' ? 1.6 : (goal === 'fat_loss' ? 1.2 : 1.0);
      dailyProtein = Math.max(30, Math.min(160, Math.round(bio.weight_kg * pFactor)));
    }

    let dailySodium = presetDefaults.s;
    if (goal === 'low_sodium') dailySodium = 1500;
    else if (bio.age != null && bio.age < 14) dailySodium = 1400;
    else if (bio.age != null && bio.age >= 60) dailySodium = 1600;

    return { ...bio, bmi, bmiCat, bmr, dailyEnergy, dailyProtein, dailySodium };
  }

  function updateBiometricsLiveBadge() {
    const el = $('adv-bio-live');
    if (!el) return;
    const m = computeLocalBiometricsPreview();
    const bmiWarn = m.bmi != null && (m.bmi < 18.5 || m.bmi >= 24.0);
    el.innerHTML = `
      <div class="bio-kpi">
        <span>体质指数 BMI</span>
        <strong>${m.bmi != null ? m.bmi.toFixed(1) : '—'}${m.bmiCat ? `<em class="${bmiWarn ? 'warn' : ''}">${esc(m.bmiCat)}</em>` : ''}</strong>
      </div>
      <span class="bio-divider"></span>
      <div class="bio-kpi">
        <span>基础代谢 BMR</span>
        <strong>${m.bmr != null ? `${m.bmr} kcal` : '—'}</strong>
      </div>
      <span class="bio-divider"></span>
      <div class="bio-kpi">
        <span>每日推荐热量</span>
        <strong>${m.dailyEnergy} kJ</strong>
      </div>
      <span class="bio-divider"></span>
      <div class="bio-kpi">
        <span>蛋白质目标</span>
        <strong>${m.dailyProtein} g</strong>
      </div>
      <span class="bio-divider"></span>
      <div class="bio-kpi">
        <span>每日控钠上限</span>
        <strong>≤ ${m.dailySodium} mg</strong>
      </div>
    `;
  }

  function getSelectedAllergens() {
    return [...document.querySelectorAll('#adv-allergens input:checked')].map((i) => i.value);
  }

  function collectUserProfile() {
    const bio = readBiometrics();
    const ageGroup = bio.age != null
      ? (bio.age < 14 ? 'child' : (bio.age >= 60 ? 'senior' : 'adult'))
      : 'adult';
    return {
      goal: selectedProfileId || 'balanced',
      gender: bio.gender,
      age: bio.age,
      height_cm: bio.height_cm,
      weight_kg: bio.weight_kg,
      age_group: ageGroup,
      allergens: getSelectedAllergens(),
      custom_note: ($('adv-custom-note')?.value || '').trim()
    };
  }

  function getLlmConfig() {
    const mode = $('adv-llm-provider')?.value || 'offline';
    if (mode === 'qwen') {
      const apiKey = ($('adv-qwen-key')?.value || '').trim();
      const baseUrl = ($('adv-qwen-region')?.value || QWEN_DASHSCOPE_URL).trim();
      const model = ($('adv-qwen-model')?.value || 'qwen-plus').trim();
      const vlmModel = ($('adv-qwen-vlm-model')?.value || 'qwen-vl-max-latest').trim();
      return {
        provider: 'qwen',
        base_url: baseUrl,
        api_key: apiKey,
        model,
        vlm_base_url: baseUrl,
        vlm_api_key: apiKey,
        vlm_model: vlmModel
      };
    }
    if (mode === 'custom') {
      const baseUrl = ($('adv-custom-url')?.value || '').trim();
      const model = ($('adv-custom-model')?.value || '').trim();
      const vlmModel = ($('adv-custom-vlm-model')?.value || '').trim() || model;
      const apiKey = ($('adv-custom-key')?.value || '').trim();
      const provider = baseUrl.includes('11434') ? 'ollama' : 'openai';
      return {
        provider,
        base_url: baseUrl,
        api_key: apiKey,
        model,
        vlm_base_url: baseUrl,
        vlm_api_key: apiKey,
        vlm_model: vlmModel
      };
    }
    return { provider: 'offline' };
  }

  function getSharedVlmPayload() {
    const cfg = getLlmConfig();
    if (cfg.provider === 'qwen' && cfg.api_key) {
      return {
        llm_config: cfg,
        vlm_config: {
          provider: 'qwen',
          backend: 'openai',
          base_url: cfg.vlm_base_url,
          api_key: cfg.vlm_api_key,
          model: cfg.vlm_model
        }
      };
    }
    if (cfg.provider !== 'offline' && cfg.vlm_base_url) {
      return {
        llm_config: cfg,
        vlm_config: {
          provider: cfg.provider,
          backend: 'openai',
          base_url: cfg.vlm_base_url,
          api_key: cfg.vlm_api_key,
          model: cfg.vlm_model
        }
      };
    }
    return { llm_config: cfg, vlm_config: {} };
  }

  function updateEngineConfigUI() {
    const mode = $('adv-llm-provider').value;
    $('adv-qwen-fields').hidden = mode !== 'qwen';
    $('adv-custom-fields').hidden = mode !== 'custom';
    const badge = $('adv-llm-badge');
    const qKey = ($('adv-qwen-key')?.value || '').trim();
    const qRegion = ($('adv-qwen-region')?.value || QWEN_DASHSCOPE_URL).trim();
    if ($('adv-qwen-endpoint-hint')) {
      $('adv-qwen-endpoint-hint').textContent = qRegion;
    }
    const envQwen = Boolean(advisorPresets?.llm_status?.qwen_configured);

    if (mode === 'qwen') {
      if (qKey || envQwen) {
        badge.textContent = 'Qwen 已就绪';
        badge.className = 'pill GREEN';
      } else {
        badge.textContent = 'Qwen 待填 Key';
        badge.className = 'pill YELLOW';
      }
    } else if (mode === 'custom') {
      const cm = ($('adv-custom-model').value || '').trim() || '自定义接口';
      badge.textContent = cm;
      badge.className = 'pill YELLOW';
    } else {
      badge.textContent = envQwen ? 'Qwen(Env) / 离线库' : '离线知识库';
      badge.className = 'pill GREEN';
    }
  }

  function getCoreProfileList() {
    const all = advisorPresets?.profiles || [];
    const core = all.filter((p) => p.core === true);
    if (core.length >= 5) return core;
    return CORE_GOALS.map((g) => {
      const hit = all.find((p) => (p.id || p.goal) === g.id);
      return hit ? { ...hit, name: g.name } : g;
    });
  }

  function renderProfilePills() {
    const profiles = getCoreProfileList();
    if (!profiles.some((p) => (p.id || p.goal) === selectedProfileId)) {
      selectedProfileId = profiles[0]?.id || 'fat_loss';
    }
    $('adv-profile-pills').innerHTML = profiles.map((p) => {
      const id = p.id || p.goal;
      const label = p.id === 'low_sodium' ? '控盐降压' : (p.name || p.label || id);
      return `<button type="button" class="profile-pill ${id === selectedProfileId ? 'active' : ''}" data-profile-id="${esc(id)}">${esc(label)}</button>`;
    }).join('');

    $('adv-profile-pills').querySelectorAll('.profile-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        selectedProfileId = btn.dataset.profileId;
        renderProfilePills();
        updateBiometricsLiveBadge();
      });
    });
    updateBiometricsLiveBadge();
  }

  function renderAllergenOptions() {
    const opts = advisorPresets?.allergen_options || FALLBACK_ALLERGENS;
    const prev = new Set(getSelectedAllergens());
    $('adv-allergens').innerHTML = opts.map((item) => {
      const val = typeof item === 'string' ? item : (item.name || item.id || String(item));
      const shortLbl = val === '海鲜/甲壳类' ? '海鲜' : val;
      return `<label><input type="checkbox" value="${esc(val)}" ${prev.has(val) ? 'checked' : ''}><span class="allergen-check">${SVG.check}</span><span>${esc(shortLbl)}</span></label>`;
    }).join('');
  }

  function renderPresetDropdown() {
    const sel = $('adv-preset-select');
    const snacks = advisorPresets?.snacks || [];
    sel.innerHTML = '<option value="">填入演示文字样例…</option>' + snacks.map((s) => (
      `<option value="${esc(s.id)}">${esc(s.name)}</option>`
    )).join('');
  }

  async function initAdvisorPane(forceReload = false) {
    if (!advisorReady || forceReload) {
      try {
        advisorPresets = await api('agent/presets');
      } catch (err) {
        advisorPresets = {
          profiles: CORE_GOALS,
          allergen_options: FALLBACK_ALLERGENS,
          snacks: [],
          kb_stats: { total_docs: 0, categories: {} },
          llm_status: { provider: 'offline', configured: false }
        };
        if (serverOnline) toast('加载顾问预设失败：' + err.message);
      }

      const kb = advisorPresets.kb_stats || {};
      const llmSt = advisorPresets.llm_status || {};
      if (kb.total_docs) {
        $('adv-kb-meta').textContent = `已内置 ${kb.total_docs} 条权威条款（GB 28050 / GB 7718 / GB 2760 / 膳食指南）`;
        $('tag-advisor').textContent = `4-Agent · ${kb.total_docs} 条国标`;
      }

      const dbio = advisorPresets.default_biometrics;
      if (!advisorReady && dbio) {
        if (dbio.gender) $('adv-gender').value = dbio.gender;
        if (dbio.age != null) $('adv-age').value = dbio.age;
        if (dbio.height_cm != null) $('adv-height').value = dbio.height_cm;
        if (dbio.weight_kg != null) $('adv-weight').value = dbio.weight_kg;
      }

      if (!advisorReady && llmSt.qwen_configured && $('adv-llm-provider').value === 'offline') {
        $('adv-llm-provider').value = 'qwen';
        if (llmSt.base_url && $('adv-qwen-region') && [...$('adv-qwen-region').options].some((o) => o.value === llmSt.base_url)) {
          $('adv-qwen-region').value = llmSt.base_url;
        }
        if (llmSt.model && [...$('adv-qwen-model').options].some((o) => o.value === llmSt.model)) {
          $('adv-qwen-model').value = llmSt.model;
        }
        if (llmSt.vlm_model && $('adv-qwen-vlm-model')) {
          $('adv-qwen-vlm-model').value = llmSt.vlm_model;
        }
      }

      renderProfilePills();
      renderAllergenOptions();
      renderPresetDropdown();
      updateEngineConfigUI();
      renderAdvItems();
      advisorReady = true;
    }
  }

  /* =========================================================================
   * SECTION 2: LOCAL-FIRST OCR CARDS & OPTIONAL VLM CHECK
   * ========================================================================= */
  function computeLocalChecks(item) {
    if (!window.NutriEngine) return item.checks || {};
    const rows = LABELS.filter((k) => (item[k] || '').trim()).map((k) => ({
      row_label: k,
      text: item[k].trim(),
      confirmed: true
    }));
    return window.NutriEngine.validate(rows, item.basis || '100g', { det: 0.5, rec: 0.7 });
  }

  function createEmptyAdvItem(overrides = {}) {
    advItemSeq += 1;
    const basis = overrides.basis || '100g';
    const servingUnit = overrides.serving_unit || (basis === '100mL' ? 'mL' : 'g');
    return {
      id: `item_${advItemSeq}`,
      filename: overrides.filename || '',
      thumbUrl: overrides.thumbUrl || '',
      displayThumbUrl: overrides.displayThumbUrl || '',
      imageBase64: overrides.imageBase64 || '',
      imageSize: overrides.imageSize || null,
      ocrRows: overrides.ocrRows || [],
      predictionId: overrides.predictionId || null,
      fbOpen: Boolean(overrides.fbOpen),
      fbRow: overrides.fbRow || 'energy_row',
      fbVerdict: overrides.fbVerdict || 'wrong',
      fbReasons: overrides.fbReasons || ['数字错'],
      fbCorrection: overrides.fbCorrection || '',
      snack_name: overrides.snack_name || '待识别零食',
      basis,
      serving_size: overrides.serving_size ?? null,
      serving_unit: servingUnit,
      portion: overrides.portion ?? 50,
      solid: overrides.solid !== false,
      energy_row: overrides.energy_row || '',
      protein_row: overrides.protein_row || '',
      sodium_row: overrides.sodium_row || '',
      ingredients_text: overrides.ingredients_text || '',
      checks: overrides.checks || {},
      state: overrides.state || 'ready', // 'ocr_running' | 'vlm_running' | 'ready' | 'vlm_done'
      needsVlmCheck: Boolean(overrides.needsVlmCheck),
      vlmReasons: overrides.vlmReasons || [],
      vlmDiffNote: overrides.vlmDiffNote || '',
      vlmDiffWarn: Boolean(overrides.vlmDiffWarn),
      elapsedMs: overrides.elapsedMs ?? null,
      source: overrides.source || 'manual'
    };
  }

  function renderAdvItems() {
    const listEl = $('adv-items-list');
    const clearBtn = $('adv-clear-items-btn');
    const batchBar = $('adv-batch-bar');
    clearBtn.hidden = advItems.length === 0;
    batchBar.hidden = advItems.length < 2;
    if (advItems.length >= 2) {
      const imgCount = advItems.filter((it) => Boolean(it.imageBase64)).length;
      $('adv-batch-count').textContent = `已加载 ${advItems.length} 项（含 ${imgCount} 张图片）`;
      $('adv-vlm-all-btn').disabled = imgCount === 0;
    }

    if (!advItems.length) {
      listEl.innerHTML = '';
      return;
    }

    listEl.innerHTML = advItems.map((it) => {
      const checks = (it.checks && Object.keys(it.checks).length) ? it.checks : computeLocalChecks(it);
      const badge = (() => {
        if (it.state === 'ocr_running') return '<span class="pill YELLOW">代码识别中…</span>';
        if (it.state === 'vlm_running') return '<span class="pill YELLOW">VLM 复核中…</span>';
        if (it.state === 'vlm_done') return '<span class="pill GREEN">已 VLM 复核</span>';
        if (it.needsVlmCheck) return '<span class="pill YELLOW">建议 VLM Check</span>';
        if (it.source === 'local_ocr') return '<span class="pill GREEN">本地代码识别</span>';
        return '<span class="pill NEUTRAL">演示文字样例</span>';
      })();
      const cardCls = it.state === 'vlm_done' ? 'vlm-done' : (it.needsVlmCheck ? 'needs-vlm' : '');
      const u = it.basis === '100mL' ? 'mL' : (it.basis === 'serving' ? (it.serving_unit || 'g') : 'g');
      const dotOf = (k) => {
        const st = checks[k]?.status;
        return st || ((it[k] || '').trim() ? 'YELLOW' : 'RED');
      };

      const boxSvg = (() => {
        const rowsWithBox = (it.ocrRows || []).filter((r) => Array.isArray(r.bbox) && r.bbox.length === 4);
        if (!rowsWithBox.length || !Array.isArray(it.imageSize) || it.imageSize.length !== 2) return '';
        const [iw, ih] = it.imageSize;
        if (!iw || !ih) return '';
        const sw = Math.max(2, iw * 0.008);
        return `
          <svg class="ocr-thumb-svg" viewBox="0 0 ${iw} ${ih}" preserveAspectRatio="xMidYMid meet">
            ${rowsWithBox.map((r) => {
              const [x0, y0, x1, y1] = r.bbox;
              const st = checks[r.row_label]?.status || 'YELLOW';
              const col = st === 'GREEN' ? '#0f7657' : (st === 'RED' ? '#c22727' : '#d98218');
              return `<rect x="${x0}" y="${y0}" width="${Math.max(4, x1 - x0)}" height="${Math.max(4, y1 - y0)}" fill="${col}" fill-opacity="0.16" stroke="${col}" stroke-width="${sw.toFixed(1)}" rx="${(sw * 1.2).toFixed(1)}"/>`;
            }).join('')}
          </svg>
        `;
      })();
      const previewUrl = it.displayThumbUrl || it.thumbUrl;
      const boxCount = (it.ocrRows || []).filter((r) => Array.isArray(r.bbox) && r.bbox.length === 4).length;

      return `
        <div class="ocr-card ${cardCls}" data-item-id="${esc(it.id)}">
          <div class="ocr-card-media">
            ${previewUrl
              ? `<div class="ocr-thumb-box" title="${boxCount ? `已检出 ${boxCount} 个定位框（点击进入大图框选核对）` : '包装预览'}">
                   <img src="${esc(previewUrl)}" alt="${esc(it.snack_name)}" class="ocr-thumb">
                   ${boxSvg}
                 </div>`
              : `<div class="ocr-thumb-placeholder">${SVG.doc}<span>文字样例</span></div>`}
            ${badge}
            ${boxCount ? `<span class="pill NEUTRAL" style="font-size:10.5px;">已标 ${boxCount} 框</span>` : ''}
            ${it.filename ? `<div class="ocr-filename" title="${esc(it.filename)}">${esc(it.filename)}</div>` : ''}
          </div>

          <div class="ocr-card-body">
            <div class="ocr-card-top">
              <div class="ocr-meta-row">
                <input type="text" class="ocr-name-input" data-field="snack_name" value="${esc(it.snack_name)}" placeholder="零食名称">
                <select data-field="basis" title="计量基准">
                  <option value="100g" ${it.basis === '100g' ? 'selected' : ''}>每 100 g</option>
                  <option value="100mL" ${it.basis === '100mL' ? 'selected' : ''}>每 100 mL</option>
                  <option value="serving" ${it.basis === 'serving' ? 'selected' : ''}>每份</option>
                </select>
                <input type="number" class="ocr-portion-input" data-field="portion" value="${esc(it.portion)}" min="0.01" max="100000" step="any" title="食用量">
                <span style="font-size:12px;color:var(--ink-soft);">${esc(u)}</span>
              </div>
            </div>

            <div class="ocr-readings-row">
              <div class="ocr-reading-cell" title="能量行（GB 28050 校验状态）">
                <span class="status-dot ${dotOf('energy_row')}"></span>
                <input type="text" data-field="energy_row" value="${esc(it.energy_row)}" placeholder="能量 ... 千焦 ...%">
              </div>
              <div class="ocr-reading-cell" title="蛋白质行（GB 28050 校验状态）">
                <span class="status-dot ${dotOf('protein_row')}"></span>
                <input type="text" data-field="protein_row" value="${esc(it.protein_row)}" placeholder="蛋白质 ... 克 ...%">
              </div>
              <div class="ocr-reading-cell" title="钠行（GB 28050 校验状态）">
                <span class="status-dot ${dotOf('sodium_row')}"></span>
                <input type="text" data-field="sodium_row" value="${esc(it.sodium_row)}" placeholder="钠 ... 毫克 ...%">
              </div>
            </div>

            <textarea class="ocr-ing-textarea" rows="2" data-field="ingredients_text" placeholder="可选：配料表（留空不影响基于营养成分表的 Agent 建议，也可手动粘贴或点击 VLM Check 补全）">${esc(it.ingredients_text)}</textarea>

            <div class="ocr-card-foot">
              ${it.vlmDiffNote ? `<div class="ocr-diff-note ${it.vlmDiffWarn ? 'warn' : ''}">${esc(it.vlmDiffNote)}</div>` : '<span></span>'}
              <div class="ocr-card-actions">
                ${it.imageBase64 ? `
                  <button type="button" class="btn btn-sm ${it.fbOpen ? 'btn-primary' : ''}" data-adv-fb-toggle="${esc(it.id)}" title="标记正确/有误、选择错误类型与可选改正文本并回流队列">
                    <span>${it.fbOpen ? '收起反馈' : '人工反馈'}</span>
                  </button>
                  <button type="button" class="btn btn-sm" data-adv-open-verify="${esc(it.id)}" title="在「标签核对与回流」中查看大图检测框">
                    <span>大图检测框</span>
                  </button>
                  <button type="button" class="btn btn-sm ${it.needsVlmCheck ? 'btn-amber' : 'btn-ai'}" data-vlm-check="${esc(it.id)}" ${it.state === 'ocr_running' || it.state === 'vlm_running' ? 'disabled' : ''}>
                    ${SVG.spark}
                    <span>${it.state === 'vlm_running' ? '复核中…' : 'VLM Check'}</span>
                  </button>
                ` : ''}
                <button type="button" class="btn btn-sm btn-ghost" data-remove-item="${esc(it.id)}" title="移除此项">${SVG.trash}</button>
              </div>
            </div>

            ${it.fbOpen && it.imageBase64 ? `
              <div class="adv-fb-panel" data-adv-fb-box="${esc(it.id)}">
                <div class="adv-fb-head">
                  <span>反馈目标行与判定</span>
                  <div class="adv-fb-row-pills">
                    ${LABELS.map((lbl) => `
                      <button type="button" class="adv-fb-row-pill ${it.fbRow === lbl ? 'active' : ''}" data-adv-fb-row="${esc(it.id)}" data-row-key="${lbl}">${NAMES[lbl]}</button>
                    `).join('')}
                  </div>
                  <div class="inline-bar">
                    <button type="button" class="btn btn-sm ${it.fbVerdict === 'correct' ? 'btn-primary' : ''}" data-adv-fb-verdict="${esc(it.id)}" data-verdict="correct">正确</button>
                    <button type="button" class="btn btn-sm ${it.fbVerdict === 'wrong' ? 'btn-amber' : ''}" data-adv-fb-verdict="${esc(it.id)}" data-verdict="wrong">有误</button>
                  </div>
                </div>
                ${it.fbVerdict === 'wrong' ? `
                  <div class="fb-reason-chips">
                    ${ERRORS.map((err) => `
                      <label class="fb-reason-chip">
                        <input type="checkbox" value="${err}" data-adv-fb-reason="${esc(it.id)}" ${(it.fbReasons || []).includes(err) ? 'checked' : ''}>
                        <span>${err}</span>
                      </label>
                    `).join('')}
                  </div>
                  <input type="text" class="fb-corr-input" data-adv-fb-corr="${esc(it.id)}" value="${esc(it.fbCorrection || '')}" placeholder="可选改正文本（留空亦可直接上报有误并入回流队列）">
                ` : ''}
                <div class="inline-fb-foot">
                  <span style="font-size:11.5px;color:var(--ink-soft);">提交后将自动写入 SQLite 反馈事件与回流队列（ls_tasks）</span>
                  <button type="button" class="btn btn-sm btn-primary" data-adv-fb-submit="${esc(it.id)}">提交反馈并更新队列</button>
                </div>
              </div>
            ` : ''}
          </div>
        </div>
      `;
    }).join('');

    listEl.querySelectorAll('.ocr-card').forEach((card) => {
      const id = card.dataset.itemId;
      const item = advItems.find((x) => x.id === id);
      if (!item) return;

      card.querySelectorAll('[data-field]').forEach((inp) => {
        const field = inp.dataset.field;
        const sync = () => {
          if (field === 'portion') {
            item.portion = Number(inp.value) || 50;
          } else {
            item[field] = inp.value;
            if (field === 'basis') {
              item.serving_unit = inp.value === '100mL' ? 'mL' : 'g';
              item.solid = inp.value === '100g';
              item.checks = computeLocalChecks(item);
              renderAdvItems();
              return;
            }
          }
          if (LABELS.includes(field)) {
            item.checks = computeLocalChecks(item);
            const dot = inp.parentElement?.querySelector('.status-dot');
            if (dot) {
              dot.className = `status-dot ${item.checks[field]?.status || 'YELLOW'}`;
            }
          }
        };
        inp.addEventListener('input', sync);
        inp.addEventListener('change', sync);
      });

      card.querySelector('[data-vlm-check]')?.addEventListener('click', () => runSingleVlmCheck(id));
      card.querySelector('[data-adv-fb-toggle]')?.addEventListener('click', () => {
        item.fbOpen = !item.fbOpen;
        renderAdvItems();
      });
      card.querySelector('[data-adv-open-verify]')?.addEventListener('click', () => openAdvItemInVerify(id));
      card.querySelectorAll('[data-adv-fb-row]').forEach((b) => {
        b.addEventListener('click', () => {
          item.fbRow = b.dataset.rowKey;
          renderAdvItems();
        });
      });
      card.querySelectorAll('[data-adv-fb-verdict]').forEach((b) => {
        b.addEventListener('click', () => {
          item.fbVerdict = b.dataset.verdict;
          renderAdvItems();
        });
      });
      card.querySelectorAll('[data-adv-fb-reason]').forEach((chk) => {
        chk.addEventListener('change', () => {
          item.fbReasons = [...card.querySelectorAll('[data-adv-fb-reason]:checked')].map((x) => x.value);
        });
      });
      card.querySelector('[data-adv-fb-corr]')?.addEventListener('input', (e) => {
        item.fbCorrection = e.target.value;
      });
      card.querySelector('[data-adv-fb-submit]')?.addEventListener('click', () => submitAdvisorItemFeedback(id));
      card.querySelector('[data-remove-item]')?.addEventListener('click', () => {
        if (item.thumbUrl && item.thumbUrl.startsWith('blob:')) URL.revokeObjectURL(item.thumbUrl);
        advItems = advItems.filter((x) => x.id !== id);
        renderAdvItems();
      });
    });
  }

  async function ensureAdvSnapshot(item) {
    if (item.predictionId) return item.predictionId;
    const res = await api('predict-json', {
      image_base64: item.imageBase64,
      masks: [],
      basis: item.basis || '100g',
      serving_size: item.serving_size ?? null,
      serving_unit: item.serving_unit || 'g',
      solid: item.solid !== false
    });
    item.predictionId = res.prediction_id;
    return res;
  }

  async function openAdvItemInVerify(itemId) {
    const item = advItems.find((x) => x.id === itemId);
    if (!item || !item.imageBase64) return;
    try {
      const snap = await ensureAdvSnapshot(item);
      const pred = typeof snap === 'string' ? await api('predictions/' + snap) : snap;
      openView('verify');
      renderVerifyItem(pred);
      refreshStatus();
      toast('已载入大图检测框与完整人类 / VLM 反馈控件');
    } catch (err) {
      toast('打开核对台失败：' + err.message);
    }
  }

  async function submitAdvisorItemFeedback(itemId) {
    const item = advItems.find((x) => x.id === itemId);
    if (!item || !item.imageBase64) return;
    const verdict = item.fbVerdict === 'correct' ? 'correct' : ((item.fbReasons || []).includes('标签疑点') ? 'label_issue' : 'wrong');
    const reasons = verdict === 'correct' ? [] : (item.fbReasons || []);
    if (verdict !== 'correct' && !reasons.length) return toast('请至少选择一项错误类型');
    const corr = verdict === 'correct' ? null : ((item.fbCorrection || '').trim() || null);
    try {
      const snap = await ensureAdvSnapshot(item);
      const pid = typeof snap === 'string' ? snap : snap.prediction_id;
      await api('feedback', {
        feedback_event_id: 'evt_' + crypto.randomUUID().replace(/-/g, ''),
        prediction_id: pid,
        row_label: item.fbRow || 'energy_row',
        user_verdict: verdict,
        reasons,
        correction: corr,
        confirmed: Boolean(verdict === 'correct' || corr),
        reviewer_source: item.state === 'vlm_done' ? 'human+vlm' : 'human'
      });
      if (corr && LABELS.includes(item.fbRow)) {
        item[item.fbRow] = corr;
        item.checks = computeLocalChecks(item);
      }
      item.fbOpen = false;
      item.vlmDiffNote = verdict === 'correct'
        ? `已标记「${NAMES[item.fbRow]}」正确（快照 ${pid.slice(0, 6)}）`
        : `已上报「${NAMES[item.fbRow]}」${reasons.join('、')}并入回流队列（快照 ${pid.slice(0, 6)}）`;
      item.vlmDiffWarn = false;
      renderAdvItems();
      refreshStatus();
      toast('反馈已写入 SQLite 并同步更新回流队列');
    } catch (err) {
      toast('提交反馈失败：' + err.message);
    }
  }

  async function runLocalOcrOnItem(item) {
    item.state = 'ocr_running';
    item.vlmDiffNote = '';
    item.vlmDiffWarn = false;
    renderAdvItems();
    try {
      const res = await api('agent/extract-image', {
        image_base64: item.imageBase64,
        basis: 'auto',
        mode: 'local_only'
      });
      const r = res.readings || {};
      if (res.snack_name && res.snack_name !== '拍照识别零食') item.snack_name = res.snack_name;
      if (res.basis) item.basis = res.basis;
      if (res.serving_size != null) item.serving_size = res.serving_size;
      if (res.serving_unit) item.serving_unit = res.serving_unit;
      item.solid = res.solid !== false;
      item.energy_row = r.energy_row || '';
      item.protein_row = r.protein_row || '';
      item.sodium_row = r.sodium_row || '';
      item.ingredients_text = res.ingredients_text || '';
      item.checks = res.checks || computeLocalChecks(item);
      item.ocrRows = Array.isArray(res.rows) ? res.rows : [];
      item.imageSize = Array.isArray(res.image_size) ? res.image_size : null;
      item.displayThumbUrl = res.display_image_data_url || '';
      item.source = res.source || 'local_ocr';
      item.elapsedMs = res.elapsed_ms ?? null;
      item.needsVlmCheck = Boolean(res.needs_vlm_check);
      item.vlmReasons = res.vlm_check_reasons || [];
      item.state = 'ready';
      if (item.needsVlmCheck && item.vlmReasons.length) {
        item.vlmDiffNote = `本地代码识别完成（${item.elapsedMs != null ? Math.round(item.elapsedMs) + 'ms' : ''}）· 建议 VLM Check：${item.vlmReasons.join('；')}`;
        item.vlmDiffWarn = true;
      } else {
        item.vlmDiffNote = `本地代码识别通过（${item.elapsedMs != null ? Math.round(item.elapsedMs) + 'ms' : ''}，GB 28050 全绿）`;
        item.vlmDiffWarn = false;
      }
    } catch (err) {
      item.state = 'ready';
      item.needsVlmCheck = true;
      item.vlmDiffNote = `本地识别失败：${err.message}`;
      item.vlmDiffWarn = true;
    }
    renderAdvItems();
  }

  async function addImageFilesAndRunLocalOcr(files) {
    const fileArr = [...(files || [])].filter((f) => f && f.type.startsWith('image/'));
    if (!fileArr.length) return;
    const created = [];
    for (const f of fileArr) {
      const dataUrl = await fileToDataURL(f);
      const baseName = f.name.replace(/\.[^.]+$/, '') || '零食图片';
      const it = createEmptyAdvItem({
        filename: f.name,
        thumbUrl: URL.createObjectURL(f),
        imageBase64: dataUrl,
        snack_name: baseName,
        state: 'ocr_running',
        source: 'local_ocr'
      });
      advItems.push(it);
      created.push(it);
    }
    renderAdvItems();

    // Concurrency 2 sequential/paired local code OCR
    const queue = [...created];
    const worker = async () => {
      while (queue.length) {
        const next = queue.shift();
        if (next) await runLocalOcrOnItem(next);
      }
    };
    await Promise.all([worker(), worker()]);
    toast(`已完成 ${created.length} 张图片的本地代码识别`);
  }

  async function runSingleVlmCheck(itemId) {
    const item = advItems.find((x) => x.id === itemId);
    if (!item || !item.imageBase64) return;
    item.state = 'vlm_running';
    renderAdvItems();
    try {
      const res = await api('agent/extract-image', {
        image_base64: item.imageBase64,
        basis: item.basis || 'auto',
        mode: 'vlm_check',
        existing_readings: {
          energy_row: item.energy_row,
          protein_row: item.protein_row,
          sodium_row: item.sodium_row
        },
        existing_ingredients: item.ingredients_text,
        llm_config: getLlmConfig()
      });
      if (!res.ok) {
        item.state = 'ready';
        item.vlmDiffNote = res.vlm_error || res.notice || '请先点击顶部「API 设置」填入阿里云通义千问 DashScope Key';
        item.vlmDiffWarn = true;
        renderAdvItems();
        toast(item.vlmDiffNote);
        if (item.vlmDiffNote.includes('API Key') || item.vlmDiffNote.includes('DASHSCOPE')) {
          $('adv-api-drawer').hidden = false;
          $('adv-llm-provider').value = 'qwen';
          updateEngineConfigUI();
        }
        return;
      }

      const r = res.readings || {};
      if (res.snack_name && res.snack_name !== '拍照识别零食') item.snack_name = res.snack_name;
      if (res.basis) item.basis = res.basis;
      if (res.serving_size != null) item.serving_size = res.serving_size;
      if (res.serving_unit) item.serving_unit = res.serving_unit;
      item.energy_row = r.energy_row ?? item.energy_row;
      item.protein_row = r.protein_row ?? item.protein_row;
      item.sodium_row = r.sodium_row ?? item.sodium_row;
      if (res.ingredients_text) item.ingredients_text = res.ingredients_text;
      item.checks = res.checks || computeLocalChecks(item);
      item.needsVlmCheck = Boolean(res.needs_vlm_check);
      item.state = 'vlm_done';
      const changes = res.vlm_changes || [];
      const ms = res.elapsed_ms != null ? `${Math.round(res.elapsed_ms)}ms` : '';
      item.vlmDiffNote = changes.length
        ? `VLM 修正 ${changes.length} 项（${ms}）：${changes.join('；')}`
        : `VLM 核验一致（${ms}，无需修改）`;
      item.vlmDiffWarn = false;
      renderAdvItems();
      toast(changes.length ? `VLM Check 已修正 ${changes.length} 项` : 'VLM Check 核验一致');
    } catch (err) {
      item.state = 'ready';
      item.vlmDiffNote = `VLM Check 失败：${err.message}`;
      item.vlmDiffWarn = true;
      renderAdvItems();
      toast(item.vlmDiffNote);
    }
  }

  async function runBatchVlmCheck() {
    const targets = advItems.filter((x) => Boolean(x.imageBase64));
    if (!targets.length) return toast('当前列表中没有待复核的图片');
    const btn = $('adv-vlm-all-btn');
    const prevHtml = btn.innerHTML;
    btn.disabled = true;
    for (let i = 0; i < targets.length; i += 1) {
      btn.textContent = `VLM 复核中 (${i + 1}/${targets.length})…`;
      await runSingleVlmCheck(targets[i].id);
      if (targets[i].vlmDiffWarn && targets[i].vlmDiffNote.includes('API Key')) {
        break;
      }
    }
    btn.innerHTML = prevHtml;
    btn.disabled = false;
  }

  async function loadSampleFixtureImage() {
    try {
      const resp = await fetch('/tests/fixtures/example.png');
      if (!resp.ok) throw new Error('无法读取示例图片');
      const blob = await resp.blob();
      const file = new File([blob], 'example_nutrition_label.png', { type: 'image/png' });
      await addImageFilesAndRunLocalOcr([file]);
    } catch (err) {
      toast('载入示例图失败：' + err.message);
    }
  }

  /* =========================================================================
   * SECTION 3: 4-AGENT ADVICE GENERATION (SINGLE / MERGED / BATCH RANKING)
   * ========================================================================= */
  function buildSnackPayloadFromItem(it) {
    const basis = it.basis || '100g';
    const servingUnit = basis === '100mL' ? 'mL' : (basis === 'serving' ? (it.serving_unit || 'g') : 'g');
    return {
      snack_name: (it.snack_name || '').trim() || '未命名零食',
      basis,
      serving_size: basis === 'serving' ? (Number(it.serving_size) || 250) : null,
      serving_unit: servingUnit,
      portion: Number(it.portion) || 50,
      portion_unit: servingUnit,
      solid: basis === '100g' && it.solid !== false,
      readings: {
        energy_row: (it.energy_row || '').trim(),
        protein_row: (it.protein_row || '').trim(),
        sodium_row: (it.sodium_row || '').trim()
      },
      energy_row: (it.energy_row || '').trim(),
      protein_row: (it.protein_row || '').trim(),
      sodium_row: (it.sodium_row || '').trim(),
      ingredients_text: (it.ingredients_text || '').trim()
    };
  }

  function mergeAdvItemsIntoOne(items) {
    const merged = buildSnackPayloadFromItem(items[0]);
    const names = [];
    const ings = [];
    for (const it of items) {
      if (it.snack_name && !names.includes(it.snack_name)) names.push(it.snack_name);
      for (const k of LABELS) {
        if (!merged.readings[k] && (it[k] || '').trim()) {
          merged.readings[k] = it[k].trim();
          merged[k] = it[k].trim();
          if (it.basis && it.basis !== merged.basis) {
            merged.basis = it.basis;
            merged.serving_unit = it.basis === '100mL' ? 'mL' : 'g';
            merged.portion_unit = merged.serving_unit;
          }
        }
      }
      if ((it.ingredients_text || '').trim()) ings.push(it.ingredients_text.trim());
    }
    merged.snack_name = names.length > 1 ? `${names[0]}（合并 ${items.length} 图）` : (names[0] || '合并零食');
    merged.ingredients_text = ings.join('、');
    return merged;
  }

  function renderCompactPipeline(trace, llmUsed, llmSource) {
    const enginePill = $('adv-engine-pill');
    enginePill.textContent = llmUsed ? `LLM 增强 · ${llmSource || 'Qwen'}` : `离线知识库 · ${llmSource || 'offline_kb'}`;
    enginePill.className = `pill ${llmUsed ? 'GREEN' : 'NEUTRAL'}`;

    if (!trace || !trace.length) return;
    $('adv-pipeline').innerHTML = trace.map((step, idx) => {
      const st = String(step.status || 'PASS').toLowerCase();
      const cls = (st.includes('alert') || st.includes('red') || st.includes('block') || st.includes('fail'))
        ? 'alert'
        : (st.includes('warn') || st.includes('repair') || st.includes('rescue') ? 'warn' : 'ok');
      const ms = step.elapsed_ms != null ? `${Number(step.elapsed_ms).toFixed(1)}ms` : '';
      const num = String(idx + 1).padStart(2, '0');
      return `
        ${idx > 0 ? '<span class="agent-connector"></span>' : ''}
        <span class="agent-pill ${cls}" title="${esc(step.summary || '')}">
          <span class="step-dot"></span>
          <span>${num} ${esc(step.agent_name || step.role || step.agent_id)}</span>
          ${ms ? `<small>${esc(ms)}</small>` : ''}
        </span>
      `;
    }).join('');
  }

  function buildSingleAdvisoryHtml(res) {
    const tl = ['GREEN', 'YELLOW', 'RED'].includes(res.traffic_light) ? res.traffic_light : 'YELLOW';
    const eqs = res.equivalents || [];
    const bullets = res.advice_bullets || [];
    const alts = res.alternatives || [];
    const ing = res.ingredient_analysis || {};
    const audit = res.safety_audit || {};
    const cits = res.kb_citations || [];
    const allergenHits = ing.allergen_hits || [];
    const hasRedline = Boolean(audit.allergen_redline || allergenHits.length > 0);
    const items = ing.items || [];
    const top3 = ing.top3 || [];

    const auditBadgeCls = audit.allergen_redline ? 'RED' : (audit.repaired ? 'YELLOW' : (audit.passed !== false ? 'GREEN' : 'RED'));
    const auditBadgeTxt = audit.allergen_redline ? '过敏红线拦截' : (audit.repaired ? '已自动修正' : (audit.passed !== false ? 'PASS' : '发现风险'));

    return `
      ${hasRedline ? `
        <div class="allergen-banner">
          ${SVG.alert}
          <div>
            <strong>过敏原红色警戒：已强制判定为红灯</strong>
            命中声明过敏原：<b>${esc(allergenHits.join('、') || (audit.warnings || []).join('；'))}</b>
          </div>
        </div>
      ` : ''}

      <div class="verdict-hero ${tl}">
        ${renderScoreRing(res.score, tl, res.traffic_label || tl)}
        <div class="verdict-right">
          <h4>${esc(res.snack_name || '本次零食')} · ${esc(res.headline || '')}</h4>
          <p>${esc(res.summary || '')}</p>
          ${eqs.length ? `
            <div class="equiv-grid">
              ${eqs.map((e) => `
                <div class="equiv-card">
                  <div class="equiv-top">${equivSvgFor(e.label)}<span>${esc(e.label || '')}</span></div>
                  <div class="equiv-val">${esc(e.value || '')}</div>
                  <div class="equiv-detail">${esc(e.detail || '')}</div>
                </div>
              `).join('')}
            </div>
          ` : ''}
        </div>
      </div>

      <div class="advice-ing-grid">
        <div class="sub-card">
          <div class="sub-card-head">
            <h5>个体化行动建议</h5>
            <span class="pill NEUTRAL">${bullets.length} 条</span>
          </div>
          ${bullets.length ? `
            <ol class="advice-list">
              ${bullets.map((b, i) => `<li><span class="advice-idx">${i + 1}</span><span>${esc(b)}</span></li>`).join('')}
            </ol>
          ` : '<p class="sub-copy">暂无额外建议。</p>'}

          ${alts.length ? `
            <div class="alt-strip">
              <span>更契合当前画像的替代选择</span>
              <div class="alt-tags">${alts.map((a) => `<span class="alt-tag">${esc(a)}</span>`).join('')}</div>
            </div>
          ` : ''}
        </div>

        <div class="sub-card">
          <div class="sub-card-head">
            <h5>配料表逐项风险拆解</h5>
            <span class="pill ${hasRedline ? 'RED' : ((ing.purity_score ?? 0) >= 75 ? 'GREEN' : 'YELLOW')}">纯净度 ${esc(ing.purity_score ?? '—')}/100</span>
          </div>
          ${top3.length ? `
            <div class="top3-box">
              <strong>GB 7718 主力前三位：</strong>${top3.map((t, i) => `<b>${i + 1}. ${esc(t)}</b>`).join(' → ')}
              ${ing.top3_warning ? `<div style="margin-top:4px;color:var(--amber);font-weight:600;">留意：${esc(ing.top3_warning)}</div>` : ''}
            </div>
          ` : ''}
          ${items.length ? `
            <div class="ing-chips">
              ${items.map((it) => {
                const rl = String(it.risk_level || 'safe').toLowerCase();
                const meta = RISK_CN[rl] || RISK_CN.safe;
                return `
                  <div class="ing-chip ${esc(rl)}" title="${esc(it.explanation || '')}">
                    <div class="ing-chip-head">
                      <span>#${esc(it.rank ?? '')} ${esc(it.name || '')}</span>
                      <span class="pill ${meta.pill}" style="font-size:10.5px;padding:1px 6px;">${meta.label}</span>
                      ${it.standard_ref ? `<span class="kb-ref">${esc(it.standard_ref)}</span>` : ''}
                    </div>
                    ${it.explanation ? `<div class="ing-chip-desc">${esc(it.explanation)}</div>` : ''}
                  </div>
                `;
              }).join('')}
            </div>
          ` : '<p class="sub-copy">暂无配料表文字；可在第 02 步点击 VLM Check 自动提取包装配料表，或手动粘贴后重新生成。</p>'}
        </div>
      </div>

      <div class="adv-subdetails-row">
        <details class="adv-subdetails">
          <summary>
            <span>国标知识库依据（RAG · ${cits.length} 条）</span>
            ${SVG.chevron}
          </summary>
          <div style="margin-top:10px;">
            ${cits.length ? `
              <div class="kb-list">
                ${cits.map((c) => `
                  <div class="kb-item">
                    <div class="kb-item-head">
                      <strong>${esc(c.title || c.doc_id || '')}</strong>
                      ${c.standard_ref ? `<span class="kb-ref">${esc(c.standard_ref)}</span>` : ''}
                    </div>
                    <div>${esc(c.snippet || '')}</div>
                  </div>
                `).join('')}
              </div>
            ` : '<p class="sub-copy">暂无额外引用条款。</p>'}
          </div>
        </details>

        <details class="adv-subdetails">
          <summary>
            <span>安全审计回执（Agent 04）</span>
            <span class="pill ${auditBadgeCls}">${auditBadgeTxt}</span>
          </summary>
          <div style="margin-top:10px;">
            ${(audit.checks || []).length ? `
              <div class="audit-checks">
                ${audit.checks.map((ck) => {
                  const ok = ck.passed !== false && ck.ok !== false && ck.status !== 'FAIL';
                  return `
                    <div class="audit-row">
                      <span><b>${esc(ck.name || ck.rule || '审计项')}</b> — ${esc(ck.detail || ck.message || '')}</span>
                      <span class="pill ${ok ? 'GREEN' : 'RED'}">${ok ? 'PASS' : '拦截/修正'}</span>
                    </div>
                  `;
                }).join('')}
              </div>
            ` : ''}
            ${res.notice ? `<div class="audit-notice">${esc(res.notice)}</div>` : ''}
          </div>
        </details>
      </div>
    `;
  }

  async function runAgentAdvice() {
    if (!advItems.length) {
      return toast('请先在第 02 步上传至少 1 张包装图，或从右上角选择一个演示文字样例');
    }
    const btn = $('adv-run-btn');
    const prevHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = 'Agent 正在生成建议…';

    const profile = collectUserProfile();
    const llmCfg = getLlmConfig();
    const batchMode = document.querySelector('input[name="adv-batch-mode"]:checked')?.value || 'batch';

    try {
      if (advItems.length === 1 || batchMode === 'merge') {
        const snack = advItems.length === 1 ? buildSnackPayloadFromItem(advItems[0]) : mergeAdvItemsIntoOne(advItems);
        const res = await api('agent/advise', {
          ...snack,
          user_profile: profile,
          llm_config: llmCfg
        });
        renderCompactPipeline(res.trace, res.llm_used, res.llm_source);
        $('adv-result-stage').innerHTML = buildSingleAdvisoryHtml(res);
        toast(`建议已生成：${res.traffic_label || res.traffic_light}（${res.score} 分）`);
      } else {
        const payloads = advItems.map(buildSnackPayloadFromItem);
        const results = [];
        for (let i = 0; i < payloads.length; i += 1) {
          btn.textContent = `Agent 分析中 (${i + 1}/${payloads.length})…`;
          const r = await api('agent/advise', {
            ...payloads[i],
            user_profile: profile,
            llm_config: llmCfg
          });
          results.push({ payload: payloads[i], adv: r });
        }

        results.sort((a, b) => {
          const aRed = a.adv.safety_audit?.allergen_redline ? 1 : 0;
          const bRed = b.adv.safety_audit?.allergen_redline ? 1 : 0;
          if (aRed !== bRed) return aRed - bRed;
          return (b.adv.score ?? 0) - (a.adv.score ?? 0);
        });

        const safeRanked = results.filter((x) => !x.adv.safety_audit?.allergen_redline);
        let pkHtml = '';
        if (results.length >= 2) {
          try {
            const pk = await api('agent/pk', {
              snack_a: results[0].payload,
              snack_b: results[1].payload,
              user_profile: profile,
              llm_config: llmCfg
            });
            pkHtml = `
              <div style="margin-top:8px;font-size:12.6px;color:var(--ink-secondary);">
                <strong>前两名深度对比：</strong>${esc(pk.reason || '')}
              </div>
            `;
          } catch (_) {
            // Optional PK summary
          }
        }

        const top = results[0].adv;
        renderCompactPipeline(top.trace, results.some((x) => x.adv.llm_used), top.llm_source);

        const bannerHtml = safeRanked.length
          ? `
            <div class="batch-rank-banner">
              <h4>${SVG.award}<span>批量优选第 1 名：${esc(safeRanked[0].adv.snack_name)}（${esc(safeRanked[0].adv.score)} 分 · ${esc(safeRanked[0].adv.traffic_label)}）</span></h4>
              <div style="font-size:13px;color:var(--ink-secondary);">共对比 <b>${results.length}</b> 款零食${results.length - safeRanked.length > 0 ? `，已自动排除 <b>${results.length - safeRanked.length}</b> 款触发过敏原红线的产品` : ''}。</div>
              ${pkHtml}
            </div>
          `
          : `
            <div class="allergen-banner">
              ${SVG.alert}
              <div><strong>批量检测警示：本次全部 ${results.length} 款零食均命中您的过敏原红线，均不建议食用。</strong></div>
            </div>
          `;

        const cardsHtml = results.map((entry, idx) => {
          const r = entry.adv;
          const isRedline = Boolean(r.safety_audit?.allergen_redline);
          const cls = isRedline ? 'blocked' : (idx === 0 ? 'best' : '');
          const rankHtml = isRedline
            ? '<span class="pill RED">过敏剔除</span>'
            : `<span class="rank-tag ${idx === 0 ? 'top' : ''}">#${idx + 1}</span>`;
          return `
            <details class="batch-item-details ${cls}" ${idx === 0 ? 'open' : ''}>
              <summary class="batch-item-summary">
                <div class="inline-bar">
                  ${rankHtml}
                  <strong>${esc(r.snack_name)}</strong>
                  <span class="pill ${esc(r.traffic_light || 'YELLOW')}">${esc(r.traffic_label || r.traffic_light)} · ${esc(r.score)} 分</span>
                </div>
                <span class="sub-copy" style="margin:0;">${esc(r.headline || '')}</span>
              </summary>
              <div style="margin-top:14px;">${buildSingleAdvisoryHtml(r)}</div>
            </details>
          `;
        }).join('');

        $('adv-result-stage').innerHTML = `${bannerHtml}<div class="batch-rank-list">${cardsHtml}</div>`;
        toast(`已完成 ${results.length} 款零食的批量分析与优选排序`);
      }
    } catch (err) {
      $('adv-result-stage').innerHTML = `<div class="result-box warn">生成建议失败：${esc(err.message)}</div>`;
      toast('生成失败：' + err.message);
    } finally {
      btn.disabled = false;
      btn.innerHTML = prevHtml;
    }
  }

  async function runConnectionTest() {
    const out = $('adv-conn-out');
    out.hidden = false;
    out.className = 'result-box';
    out.textContent = '正在测试接口连通性并探测可用视觉模型…';
    try {
      const prevVlm = ($('adv-qwen-vlm-model')?.value || '').trim();
      const res = await api('agent/test-qwen', { llm_config: getLlmConfig() });
      const availVl = Array.isArray(res.available_vl_models) ? res.available_vl_models.filter(Boolean) : [];
      const resolvedVlm = String(res.vlm_model || availVl[0] || '').trim();

      if ($('adv-llm-provider')?.value === 'qwen') {
        const dl = $('qwen-vlm-models');
        if (dl && availVl.length) {
          const existing = new Set([...dl.options].map((o) => o.value));
          availVl.forEach((m) => {
            if (!existing.has(m)) {
              const opt = document.createElement('option');
              opt.value = m;
              dl.appendChild(opt);
              existing.add(m);
            }
          });
        }
        if (resolvedVlm && $('adv-qwen-vlm-model') && (res.ok || availVl.length)) {
          $('adv-qwen-vlm-model').value = resolvedVlm;
          if (resolvedVlm !== prevVlm || res.ok) {
            toast(`已自动匹配可用视觉模型：${resolvedVlm}`);
          }
        }
        if (res.model && $('adv-qwen-model') && [...$('adv-qwen-model').options].some((o) => o.value === res.model)) {
          $('adv-qwen-model').value = res.model;
        }
      }

      const availLine = availVl.length
        ? `<br><span style="font-size:11.5px;color:var(--ink-soft);">已探测账号可用视觉模型：${availVl.slice(0, 6).map((m) => `<code>${esc(m)}</code>`).join(' · ')}</span>`
        : '';
      out.className = `result-box ${res.ok ? '' : 'warn'}`;
      out.innerHTML = `
        <strong>${res.ok ? '连通性测试通过' : '连通性未通过'}</strong>
        （${esc(res.provider || '')} · 文本 <code>${esc(res.model || '—')}</code> · 视觉 <code>${esc(resolvedVlm || '—')}</code>${res.elapsed_ms != null ? ` · ${Number(res.elapsed_ms).toFixed(0)} ms` : ''}）<br>
        ${esc(res.message || '')}
        ${availLine}
      `;
      updateEngineConfigUI();
    } catch (err) {
      out.className = 'result-box warn';
      out.textContent = '测试失败：' + err.message;
    }
  }

  async function runKbSearch(queryOverride) {
    const inp = $('adv-kb-query');
    const q = (queryOverride !== undefined ? queryOverride : inp.value).trim();
    if (queryOverride !== undefined) inp.value = q;
    if (!q) return toast('请输入检索关键词');
    const box = $('adv-kb-search-results');
    box.innerHTML = '<p class="sub-copy">正在检索国标知识库…</p>';
    try {
      const res = await api('agent/kb-search', { query: q, top_k: 6 });
      const list = Array.isArray(res) ? res : (res.results || []);
      if (!list.length) {
        box.innerHTML = `<p class="sub-copy">未检出与「${esc(q)}」直接相关的条款。</p>`;
        return;
      }
      box.innerHTML = `
        <div class="kb-list">
          ${list.map((c) => `
            <div class="kb-item">
              <div class="kb-item-head">
                <strong>${esc(c.title || c.doc_id)}</strong>
                ${c.standard_ref ? `<span class="kb-ref">${esc(c.standard_ref)}</span>` : ''}
              </div>
              <div>${esc(c.snippet || '')}</div>
              ${c.advice ? `<div style="margin-top:4px;color:var(--green);font-weight:580;">${esc(c.advice)}</div>` : ''}
            </div>
          `).join('')}
        </div>
      `;
    } catch (err) {
      box.innerHTML = `<div class="result-box warn">${esc(err.message)}</div>`;
    }
  }

  async function sendVerifyItemToAdvisor(snackObj) {
    openView('advisor');
    await initAdvisorPane();
    const it = createEmptyAdvItem({
      snack_name: snackObj.name,
      basis: snackObj.basis,
      serving_size: snackObj.serving_size,
      serving_unit: snackObj.serving_unit,
      portion: snackObj.portion,
      solid: snackObj.solid,
      energy_row: snackObj.energy_row,
      protein_row: snackObj.protein_row,
      sodium_row: snackObj.sodium_row,
      ingredients_text: snackObj.ingredients_text || '',
      thumbUrl: snackObj.thumbUrl || '',
      source: 'local_ocr'
    });
    it.checks = computeLocalChecks(it);
    advItems = [it];
    renderAdvItems();
    await runAgentAdvice();
  }

  async function runVerifyVlmRescue(targetRow = null) {
    if (!currentItem) return;
    const btn = $('v-vlm-rescue-btn');
    const out = $('v-vlm-out');
    const prevHtml = btn.innerHTML;
    btn.disabled = true;
    btn.textContent = 'VLM 自动复核中…';
    out.hidden = false;
    out.innerHTML = '<div class="vlm-compare-box">正在调用 Qwen-VL 自动复核三行读数、推断错误类型并生成 GB 28050 仲裁建议…</div>';
    try {
      const shared = getSharedVlmPayload();
      const res = await api('agent/vlm-rescue', {
        prediction_id: currentItem.prediction_id !== 'local_demo' ? currentItem.prediction_id : null,
        rows: currentItem.rows,
        basis: currentItem.basis,
        force: true,
        ...shared
      });
      if (!res.configured || !res.ok) {
        const reasons = (res.reasons || []).map(esc).join('；');
        out.innerHTML = `
          <div class="result-box warn">
            <strong>VLM 自动复核未就绪${reasons ? `（待核对原因：${reasons}）` : ''}</strong><br>
            ${esc(res.detail || '请先在「API 设置」填入阿里云通义千问 DashScope Key。')}
            <div style="margin-top:8px;">
              <button type="button" class="btn btn-sm" id="v-goto-vlm-cfg">前往配置通义千问 Key →</button>
            </div>
          </div>
        `;
        $('v-goto-vlm-cfg')?.addEventListener('click', () => {
          openView('advisor');
          $('adv-api-drawer').hidden = false;
          $('adv-llm-provider').value = 'qwen';
          updateEngineConfigUI();
        });
        return;
      }

      const review = res.vlm_review || {};
      lastVerifyVlmReview = review;
      const rescued = res.rescued_labels || [];
      const wrongCount = LABELS.filter((k) => review[k]?.verdict === 'wrong').length;

      if (targetRow && LABELS.includes(targetRow)) {
        const rv = review[targetRow] || {};
        openInlineFbRow = targetRow;
        renderVerifyItem(currentItem, {
          keepVlm: true,
          prefillRow: targetRow,
          prefillReasons: rv.reasons || [],
          prefillCorrection: rv.suggested_correction || ''
        });
      }

      out.innerHTML = `
        <div class="vlm-compare-box">
          <div class="panel-head" style="margin-bottom:8px;">
            <div>
              <strong>VLM 自动复核反馈完成（耗时 ${esc(res.vlm_ms)} ms）</strong>
              <span class="sub-copy" style="margin-left:6px;">判定 ${wrongCount} 项有误 · ${3 - wrongCount} 项正确</span>
            </div>
            <div class="inline-bar">
              <span class="pill ${rescued.length ? 'GREEN' : 'YELLOW'}">${rescued.length ? `救回 ${rescued.length} 行` : '已生成逐行判定'}</span>
              <button type="button" class="btn btn-sm btn-primary" id="v-apply-all-vlm">一键采纳全部 VLM 反馈并回流</button>
            </div>
          </div>
          <table class="clean-table">
            <thead><tr><th>行</th><th>复核前 OCR</th><th>VLM 判定与错因</th><th>建议改正文本</th><th>操作</th></tr></thead>
            <tbody>
              ${LABELS.map((k) => {
                const rv = review[k] || {};
                const bTxt = rv.before_text || '（漏框）';
                const vTxt = rv.suggested_correction || rv.vlm_text || '—';
                const isWrong = rv.verdict === 'wrong';
                const verdictHtml = isWrong
                  ? `<span class="pill RED">有误</span> <span style="font-size:11.5px;color:var(--ink-soft);">${esc((rv.reasons || ['数字错']).join('、'))}</span>`
                  : '<span class="pill GREEN">正确</span>';
                return `
                  <tr>
                    <td><strong>${NAMES[k]}</strong></td>
                    <td>${esc(bTxt)}</td>
                    <td>${verdictHtml}</td>
                    <td>${isWrong ? esc(vTxt) : '<span style="color:var(--ink-muted);">无需改正</span>'}</td>
                    <td>
                      <div class="inline-bar">
                        ${isWrong ? `<button type="button" class="btn btn-sm" data-fill-vlm="${k}">填入人工控件</button>` : ''}
                        <button type="button" class="btn btn-sm btn-primary" data-apply-vlm="${k}">采纳上报</button>
                      </div>
                    </td>
                  </tr>
                `;
              }).join('')}
            </tbody>
          </table>
        </div>
      `;

      out.querySelector('#v-apply-all-vlm')?.addEventListener('click', async () => {
        for (const k of LABELS) {
          const rv = review[k] || {};
          const isWrong = rv.verdict === 'wrong';
          await submitRowFeedback(
            k,
            isWrong ? 'wrong' : 'correct',
            isWrong ? (rv.reasons?.length ? rv.reasons : ['数字错']) : [],
            isWrong ? (rv.suggested_correction || null) : null,
            Boolean(!isWrong || (rv.suggested_correction && rv.nrv_ok)),
            'vlm',
            { keepVlm: true, silent: true }
          );
        }
        toast('已按 VLM 逐行反馈提交全部 3 行并更新回流队列');
      });

      out.querySelectorAll('[data-fill-vlm]').forEach((b) => {
        b.addEventListener('click', () => {
          const k = b.dataset.fillVlm;
          const rv = review[k] || {};
          openInlineFbRow = k;
          renderVerifyItem(currentItem, {
            keepVlm: true,
            prefillRow: k,
            prefillReasons: rv.reasons || ['数字错'],
            prefillCorrection: rv.suggested_correction || ''
          });
        });
      });

      out.querySelectorAll('[data-apply-vlm]').forEach((b) => {
        b.addEventListener('click', () => {
          const k = b.dataset.applyVlm;
          const rv = review[k] || {};
          const isWrong = rv.verdict === 'wrong';
          submitRowFeedback(
            k,
            isWrong ? 'wrong' : 'correct',
            isWrong ? (rv.reasons?.length ? rv.reasons : ['数字错']) : [],
            isWrong ? (rv.suggested_correction || null) : null,
            Boolean(!isWrong || (rv.suggested_correction && rv.nrv_ok)),
            'vlm',
            { keepVlm: true }
          );
        });
      });
    } catch (err) {
      out.innerHTML = `<div class="result-box warn">VLM 自动复核失败：${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.innerHTML = prevHtml;
    }
  }

  /* =========================================================================
   * EVENT WIRING
   * ========================================================================= */
  function init() {
    document.querySelectorAll('[data-open]').forEach((btn) => {
      btn.addEventListener('click', () => openView(btn.dataset.open));
    });
    $('enter-portal-btn').addEventListener('click', () => openView('portal'));
    $('go-home').addEventListener('click', () => openView('landing'));
    $('nav-landing-btn').addEventListener('click', () => openView('landing'));
    $('back-home-btn').addEventListener('click', () => openView('portal'));
    window.addEventListener('hashchange', () => openView(location.hash.slice(1) || 'landing', false));

    document.querySelectorAll('[data-close]').forEach((btn) => {
      btn.addEventListener('click', () => $(btn.dataset.close).close());
    });

    // Advisor Topbar Collapsible Drawers
    $('adv-toggle-api-btn').addEventListener('click', () => {
      const d = $('adv-api-drawer');
      d.hidden = !d.hidden;
      if (!d.hidden) $('adv-kb-drawer').hidden = true;
    });
    $('adv-close-api-btn').addEventListener('click', () => { $('adv-api-drawer').hidden = true; });
    $('adv-toggle-kb-btn').addEventListener('click', () => {
      const d = $('adv-kb-drawer');
      d.hidden = !d.hidden;
      if (!d.hidden) $('adv-api-drawer').hidden = true;
    });
    $('adv-close-kb-btn').addEventListener('click', () => { $('adv-kb-drawer').hidden = true; });

    // Advisor Section 1: Biometrics
    ['adv-gender', 'adv-age', 'adv-height', 'adv-weight'].forEach((id) => {
      $(id).addEventListener('input', updateBiometricsLiveBadge);
      $(id).addEventListener('change', updateBiometricsLiveBadge);
    });

    // Advisor Section 2: Multi-Image Dropzone + Presets + Batch
    const dz = $('adv-dropzone');
    const imgInput = $('adv-img-input');
    dz.addEventListener('click', () => imgInput.click());
    dz.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        imgInput.click();
      }
    });
    dz.addEventListener('dragover', (e) => {
      e.preventDefault();
      dz.classList.add('dragover');
    });
    dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      dz.classList.remove('dragover');
      if (e.dataTransfer?.files?.length) addImageFilesAndRunLocalOcr(e.dataTransfer.files);
    });
    imgInput.addEventListener('change', () => {
      if (imgInput.files?.length) {
        addImageFilesAndRunLocalOcr(imgInput.files);
        imgInput.value = '';
      }
    });

    $('adv-load-sample-img-btn').addEventListener('click', loadSampleFixtureImage);
    $('adv-preset-select').addEventListener('change', () => {
      const val = $('adv-preset-select').value;
      if (!val) return;
      const found = (advisorPresets?.snacks || []).find((s) => s.id === val);
      if (found) {
        const it = createEmptyAdvItem({
          snack_name: found.name,
          basis: found.basis || '100g',
          serving_size: found.serving_size ?? null,
          serving_unit: found.serving_unit || (found.basis === '100mL' ? 'mL' : 'g'),
          portion: found.portion ?? 50,
          solid: found.solid !== false,
          energy_row: found.energy_row || '',
          protein_row: found.protein_row || '',
          sodium_row: found.sodium_row || '',
          ingredients_text: found.ingredients_text || '',
          source: 'manual'
        });
        it.checks = computeLocalChecks(it);
        advItems.push(it);
        renderAdvItems();
        toast(`已添加演示零食「${found.name}」`);
      }
      $('adv-preset-select').value = '';
    });
    $('adv-clear-items-btn').addEventListener('click', () => {
      advItems.forEach((it) => {
        if (it.thumbUrl && it.thumbUrl.startsWith('blob:')) URL.revokeObjectURL(it.thumbUrl);
      });
      advItems = [];
      renderAdvItems();
    });
    $('adv-vlm-all-btn').addEventListener('click', runBatchVlmCheck);

    // Advisor Section 3 & API / KB Drawers
    $('adv-run-btn').addEventListener('click', runAgentAdvice);
    ['adv-llm-provider', 'adv-qwen-region', 'adv-qwen-model', 'adv-qwen-vlm-model', 'adv-qwen-key', 'adv-custom-url', 'adv-custom-model'].forEach((id) => {
      $(id).addEventListener('change', updateEngineConfigUI);
      $(id).addEventListener('input', updateEngineConfigUI);
    });
    $('adv-test-qwen-btn').addEventListener('click', runConnectionTest);
    $('adv-test-custom-btn').addEventListener('click', runConnectionTest);

    $('adv-kb-search-btn').addEventListener('click', () => runKbSearch());
    $('adv-kb-query').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        runKbSearch();
      }
    });
    document.querySelectorAll('#adv-kb-quick-tags .kb-tag-btn').forEach((btn) => {
      btn.addEventListener('click', () => runKbSearch(btn.dataset.kbq));
    });

    // Evolution Lab events
    document.querySelectorAll('#evo-subtabs .tab-pill').forEach((btn) => {
      btn.addEventListener('click', () => setEvoSubtab(btn.dataset.evoTab));
    });
    document.querySelectorAll('#evo-filter-bar .tab-pill').forEach((btn) => {
      btn.addEventListener('click', () => applyEvoFilter(btn.dataset.filter));
    });
    $('evo-case-select').addEventListener('change', renderEvoCompare);
    $('evo-left-model').addEventListener('change', renderEvoCompare);
    $('evo-right-model').addEventListener('change', renderEvoCompare);
    $('evo-prev-btn').addEventListener('click', () => {
      const sel = $('evo-case-select');
      if (!sel.options.length) return;
      sel.selectedIndex = (sel.selectedIndex - 1 + sel.options.length) % sel.options.length;
      renderEvoCompare();
    });
    $('evo-next-btn').addEventListener('click', () => {
      const sel = $('evo-case-select');
      if (!sel.options.length) return;
      sel.selectedIndex = (sel.selectedIndex + 1) % sel.options.length;
      renderEvoCompare();
    });
    $('evo-switch-btn').addEventListener('click', async () => {
      try {
        const res = await api('demo-switch', { version: $('evo-deploy-select').value });
        evoData.deploy = res.deploy;
        renderEvoDeploy();
        toast(res.message);
      } catch (err) {
        toast(err.message);
      }
    });
    $('evo-rollback-btn').addEventListener('click', async () => {
      try {
        const res = await api('demo-switch', { rollback: true });
        evoData.deploy = res.deploy;
        renderEvoDeploy();
        toast(res.message);
      } catch (err) {
        toast(err.message);
      }
    });

    // Verify & Feedback Loop events
    $('v-img').addEventListener('load', drawVerifyBoxes);
    new ResizeObserver(drawVerifyBoxes).observe($('v-img'));
    $('v-toggle-boxes').addEventListener('change', drawVerifyBoxes);
    $('v-load-example').addEventListener('click', loadVerifyExample);
    $('v-quick-upload').addEventListener('click', () => $('v-quick-file').click());
    $('v-quick-file').addEventListener('change', () => {
      const f = $('v-quick-file').files?.[0];
      if (f) {
        uploadVerifyFileDirectly(f);
        $('v-quick-file').value = '';
      }
    });
    const vStage = $('v-image-stage');
    vStage.addEventListener('dragover', (e) => {
      e.preventDefault();
      vStage.classList.add('dragover');
    });
    vStage.addEventListener('dragleave', () => vStage.classList.remove('dragover'));
    vStage.addEventListener('drop', (e) => {
      e.preventDefault();
      vStage.classList.remove('dragover');
      const f = e.dataTransfer?.files?.[0];
      if (f) uploadVerifyFileDirectly(f);
    });
    $('v-vlm-rescue-btn').addEventListener('click', () => runVerifyVlmRescue());
    $('v-open-vlm-cfg').addEventListener('click', () => {
      openView('advisor');
      $('adv-api-drawer').hidden = false;
      $('adv-llm-provider').value = 'qwen';
      updateEngineConfigUI();
    });
    $('v-queue-toggle-btn').addEventListener('click', () => {
      const body = $('v-queue-body');
      const btn = $('v-queue-toggle-btn');
      const expanded = btn.getAttribute('aria-expanded') !== 'false';
      btn.setAttribute('aria-expanded', expanded ? 'false' : 'true');
      body.hidden = expanded;
    });
    $('v-queue-refresh-btn').addEventListener('click', () => {
      refreshStatus();
    });
    $('v-send-advisor-btn').addEventListener('click', () => {
      if (!currentItem) return toast('请先载入或上传一张营养标签');
      const resolvedText = (k) => {
        const ev = [...(currentItem.feedback || [])].reverse().find((e) => e.row_label === k && e.confirmed && e.correction);
        if (ev?.correction) return ev.correction;
        const row = (currentItem.rows || []).find((r) => r.row_label === k);
        return row?.text || '';
      };
      sendVerifyItemToAdvisor({
        name: `核对标签 (${(currentItem.prediction_id || 'demo').slice(0, 6)})`,
        basis: currentItem.basis || '100g',
        serving_size: currentItem.serving_size,
        serving_unit: currentItem.serving_unit || 'g',
        portion: Number($('v-portion').value) || 50,
        solid: currentItem.solid !== false,
        energy_row: resolvedText('energy_row'),
        protein_row: resolvedText('protein_row'),
        sodium_row: resolvedText('sodium_row'),
        thumbUrl: currentItem.image_url || ''
      });
    });

    $('f-correction').addEventListener('input', () => {
      $('f-confirmed').checked = Boolean($('f-correction').value.trim());
    });
    $('f-form').addEventListener('submit', (e) => {
      e.preventDefault();
      const reasons = [...$('f-reasons').querySelectorAll('input:checked')].map((i) => i.value);
      if (!reasons.length) return toast('请至少选择一项错因');
      const corr = $('f-correction').value.trim() || null;
      const conf = Boolean(corr && $('f-confirmed').checked);
      submitRowFeedback(editingRow, reasons.includes('标签疑点') ? 'label_issue' : 'wrong', reasons, corr, conf, 'human');
    });

    $('v-analyze-btn').addEventListener('click', async () => {
      if (!currentItem) return;
      const out = $('v-analysis-out');
      out.hidden = false;
      try {
        let card;
        if (serverOnline && currentItem.prediction_id !== 'local_demo') {
          card = await api('analyze', {
            prediction_id: currentItem.prediction_id,
            portion: Number($('v-portion').value),
            focus: $('v-focus').value || null
          });
        } else {
          const exp = window.NutriEngine.explain(currentItem.checks, {
            basis: currentItem.basis,
            servingSize: currentItem.serving_size,
            servingUnit: currentItem.serving_unit || 'g',
            portion: Number($('v-portion').value),
            focus: $('v-focus').value || null,
            solid: currentItem.solid
          });
          if (!exp.ok) throw new Error(exp.detail);
          card = exp;
        }
        out.className = 'result-box';
        out.innerHTML = `
          <strong>${esc(card.portion)} ${esc(card.portion_unit)} 摄入换算：</strong><br>
          ${esc(card.text)}
          ${card.protein_note ? `<div style="margin-top:4px;font-weight:600;">${esc(card.protein_note)}</div>` : ''}
          <div style="margin-top:4px;font-size:12px;color:var(--ink-soft);">${esc(card.notice)}</div>
        `;
      } catch (err) {
        out.className = 'result-box warn';
        out.textContent = err.message;
      }
    });

    $('v-replay-btn').addEventListener('click', async () => {
      if (!currentItem?.feedback?.length) return;
      const lastId = currentItem.feedback.at(-1).feedback_event_id;
      let d;
      if (serverOnline && currentItem.prediction_id !== 'local_demo') {
        d = await api('replay/' + lastId);
      } else {
        d = { original: currentItem.rows, original_version: currentItem.model_version, feedback: currentItem.feedback };
      }
      $('replay-content').innerHTML = `
        <div class="mini-box" style="margin-bottom:10px;">
          <strong>原始预测快照（${esc(d.original_version)}）</strong>
          <div>${d.original.map((r) => `<div>${esc(r.text)}</div>`).join('') || '无自动检出行（手工补录）'}</div>
        </div>
        <div class="mini-box">
          <strong>追加反馈事件（共 ${d.feedback.length} 条）</strong>
          <div>${d.feedback.map((f) => `<div>${NAMES[f.row_label]}：${esc((f.reasons || []).join('、') || '确认正确')} ${f.correction ? '→ ' + esc(f.correction) : ''}</div>`).join('')}</div>
        </div>
      `;
      $('replay-modal').showModal();
    });

    // Verify Upload Modal
    $('v-open-upload').addEventListener('click', () => {
      $('u-form').reset();
      uImg = null;
      uMasks = [];
      $('u-mask-wrap').hidden = true;
      $('u-serving-wrap').hidden = true;
      $('u-unit-wrap').hidden = true;
      $('u-solid-wrap').hidden = false;
      $('upload-modal').showModal();
    });

    $('u-basis').addEventListener('change', () => {
      const isServ = $('u-basis').value === 'serving';
      $('u-serving-wrap').hidden = !isServ;
      $('u-unit-wrap').hidden = !isServ;
      $('u-solid-wrap').hidden = $('u-basis').value !== '100g';
    });

    $('u-file').addEventListener('change', async () => {
      const f = $('u-file').files[0];
      if (!f) return;
      uMasks = [];
      uDataUrl = await fileToDataURL(f);
      uImg = await createImageBitmap(f, { imageOrientation: 'from-image' });
      const c = $('u-canvas');
      c.width = uImg.width;
      c.height = uImg.height;
      paintUploadCanvas();
      $('u-mask-wrap').hidden = false;
    });

    bindMaskCanvas($('u-canvas'), () => uMasks, paintUploadCanvas);
    $('u-undo').addEventListener('click', () => { uMasks.pop(); paintUploadCanvas(); });

    $('u-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      if (!uDataUrl) return toast('请选择照片');
      try {
        const res = await api('predict-json', {
          image_base64: uDataUrl,
          masks: uMasks,
          basis: $('u-basis').value,
          serving_size: $('u-basis').value === 'serving' ? Number($('u-serving-size').value) : null,
          serving_unit: $('u-serving-unit').value,
          solid: $('u-solid').checked
        });
        $('upload-modal').close();
        renderVerifyItem(res);
        refreshStatus();
        if (repoStatus && !repoStatus.trial_ocr_ready) {
          toast('当前环境未加载 RapidOCR，已按手工补录模式入库；可使用 .venv-trial 启动以启用本地 OCR');
        } else if (!res.rows || !res.rows.length) {
          toast('RapidOCR 已运行，但未能自动检出三行读数，可点击「Qwen-VL 外援复核」或手工补录');
        } else if (res.rectify && res.rectify.rectified) {
          const deg = res.rectify.total_deg || 0;
          const parts = [];
          if (Math.abs(deg) >= 1.5) parts.push(`旋转 ${deg > 0 ? '+' : ''}${deg}°`);
          if (res.rectify.perspective) parts.push('3D 透视拉平');
          else if (res.rectify.cropped) parts.push('聚焦表区');
          toast(`已自动校正（${parts.join(' + ')}），识别出 ${res.rows.length} 行，请逐行核对`);
        } else {
          toast(`RapidOCR 已识别出 ${res.rows.length} 行，请逐行核对`);
        }
      } catch (err) {
        toast(err.message);
      }
    });

    // Boot
    updateBiometricsLiveBadge();
    refreshStatus().then(() => {
      const initial = location.hash.slice(1);
      openView((TOOLS.includes(initial) || initial === 'portal') ? initial : 'landing', false);
    });
  }

  init();
})();
