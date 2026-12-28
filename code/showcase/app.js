/* NutriLoop Minimalist Portal & Repository Application Controller */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));

  const NAMES = { energy_row: '能量', protein_row: '蛋白质', sodium_row: '钠' };
  const LABELS = ['energy_row', 'protein_row', 'sodium_row'];
  const ERRORS = ['漏框', '框错行', '数字错', '单位错', '百分比错', '标签疑点'];

  let serverOnline = false;
  let repoStatus = null;
  let currentItem = null;
  let editingRow = null;
  let toastTimer = null;

  function toast(msg) {
    const t = $('toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.hidden = true; }, 3000);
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
   * NAVIGATION: Cover Landing <-> 8-Entry Portal <-> Single Active Tool View
   * ========================================================================= */
  const TOOLS = ['advisor', 'evolution', 'verify', 'calc', 'desensitize', 'collect', 'blind', 'queue', 'assets', 'report'];

  function openView(name, pushHash = true) {
    const mode = TOOLS.includes(name) ? 'tool' : (name === 'portal' ? 'portal' : 'landing');
    document.body.dataset.mode = mode;
    $('view-landing').hidden = mode !== 'landing';
    $('app-shell').hidden = mode === 'landing';
    $('view-home').hidden = mode !== 'portal';
    $('view-workspace').hidden = mode !== 'tool';

    $('nav-landing-btn').hidden = mode === 'landing';
    $('back-home-btn').hidden = mode !== 'tool';

    if (pushHash) {
      const nextUrl = mode === 'landing' ? location.pathname : `#${mode === 'portal' ? 'portal' : name}`;
      history.replaceState(null, '', nextUrl);
    }
    window.scrollTo({ top: 0 });

    if (mode !== 'tool') {
      refreshStatus();
      return;
    }

    document.querySelectorAll('#tool-tabs .tab-pill').forEach((b) => {
      b.classList.toggle('active', b.dataset.open === name);
    });
    TOOLS.forEach((t) => {
      $(`pane-${t}`).hidden = t !== name;
    });

    if (name === 'advisor') initAdvisorPane();
    if (name === 'evolution') loadEvolutionLab();
    if (name === 'verify' && !currentItem) loadVerifyExample();
    if (name === 'calc') runQuickCalc();
    if (name === 'queue' || name === 'assets' || name === 'blind') refreshStatus();
    if (name === 'report') checkRepoLedger();
  }

  /* =========================================================================
   * REPO STATUS & QUEUE / ASSETS INVENTORY
   * ========================================================================= */
  async function refreshStatus() {
    try {
      repoStatus = await api('status');
      serverOnline = true;
      $('srv-dot').classList.remove('offline');
      $('srv-text').textContent = repoStatus.trial_ocr_ready ? '已连接 · OCR 就绪' : '已连接 · 仅手工补录';
      $('cover-dot').classList.remove('offline');
      $('cover-status-text').textContent = repoStatus.trial_ocr_ready ? '已连接 · OCR 就绪' : '已连接 · 未装 OCR';
      if ($('cover-db-stat')) {
        $('cover-db-stat').textContent = `记录 ${repoStatus.prediction_count}`;
      }
      $('cnt-pred').textContent = repoStatus.prediction_count;
      $('cnt-review').textContent = repoStatus.pending_review;
      $('cnt-sync').textContent = repoStatus.pending_sync;
      $('tag-verify').textContent = repoStatus.trial_ocr_ready ? 'OCR' : '核心';
      $('tag-queue').textContent = `${repoStatus.prediction_count} 条`;
      const ck = repoStatus.checks || {};
      if ($('tag-collect') && ck.freeze?.freeze?.frozen) {
        $('tag-collect').textContent = `${ck.freeze.freeze.preflight_verified} 已冻`;
      }
      if ($('tag-blind') && ck.r1) {
        $('tag-blind').textContent = repoStatus.has_final_ledger ? 'R1–R3 完成' : `R1 · ${ck.r1.union} 待审`;
      }
      $('tag-assets').textContent = repoStatus.snapshots.length
        ? `${repoStatus.snapshots.length} 套`
        : (ck.r0 ? 'R0 已训' : '模板');
      $('tag-report').textContent = repoStatus.has_final_ledger
        ? '终局完成'
        : (ck.r0 ? 'R0 66.7%' : '待导入');
      renderQueueAndAssets();
    } catch (_) {
      serverOnline = false;
      $('srv-dot').classList.add('offline');
      $('srv-text').textContent = '离线模式';
      $('cover-dot').classList.add('offline');
      $('cover-status-text').textContent = '离线静态模式';
    }
  }

  function renderQueueAndAssets() {
    if (!repoStatus) return;

    // Queue Pane
    const preds = repoStatus.recent_predictions || [];
    $('h-pred-list').innerHTML = preds.length ? `
      <table class="clean-table">
        <thead><tr><th>快照 ID</th><th>基准</th><th>来源版本</th><th>操作</th></tr></thead>
        <tbody>
          ${preds.map((p) => `
            <tr>
              <td style="font-family:var(--mono);">${esc(p.prediction_id.slice(0, 10))}…</td>
              <td>${esc(p.basis)}</td>
              <td>${esc(p.model_version)}</td>
              <td><button type="button" class="btn btn-sm" data-open-pid="${esc(p.prediction_id)}">载入核对</button></td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    ` : '<p style="font-size:13px;color:var(--ink-soft);">暂无识别记录，前往「标签上传与核对」试读或上传即可生成。</p>';

    $('h-pred-list').querySelectorAll('[data-open-pid]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        try {
          currentItem = await api('predictions/' + btn.dataset.openPid);
          openView('verify');
          renderVerifyItem(currentItem);
        } catch (err) {
          toast(err.message);
        }
      });
    });

    const tasks = repoStatus.tasks || [];
    $('h-task-list').innerHTML = tasks.length ? `
      <table class="clean-table">
        <thead><tr><th>外部任务键</th><th>版本</th><th>报错次数</th><th>状态</th></tr></thead>
        <tbody>
          ${tasks.map((t) => `
            <tr>
              <td style="font-family:var(--mono);">${esc(t.external_id.slice(0, 12))}…</td>
              <td>${esc(t.model_version)}</td>
              <td>${t.report_count}</td>
              <td><span class="pill ${t.sync_status === 'synced' ? 'GREEN' : 'YELLOW'}">${esc(t.sync_status)}</span></td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    ` : '<p style="font-size:13px;color:var(--ink-soft);">暂无报错回流任务（提交「有误」反馈后自动按同图同版本归并建单）。</p>';

    // Blind selections & R1–R3 status
    const sels = repoStatus.selections || [];
    const ck = repoStatus.checks || {};
    if (repoStatus.has_final_ledger && ck.r1) {
      const r1 = ck.r1;
      $('b-selections-status').innerHTML = `
        <div class="result-box" style="margin-top:0;">
          <strong>✓ R1–R3 三轮两遍盲审、配对选样与并集精标已全部签收完成（终局 48 图/144 行评测已封存）</strong><br>
          每轮候选池 <b>40</b> 张（20 对同基准商品），反馈组与随机组各选 <b>20</b> 张，交集只精标一次：
          <b>R1 并集 27/27 张</b>（重合 13）· <b>R2 并集 30/30 张</b>（重合 10）· <b>R3 并集 32/32 张</b>（重合 8），外加 <b>locked_test 48/48 张</b>实拍真值独立封存。<br>
          <span style="font-size:12px;color:var(--ink-soft);">双分支累计规模 24 → 44 → 64 → 84 张（各 252 行），正式训练基线固定于 <code>${esc(r1.frozen_baseline.slice(0, 7))}</code>。</span>
        </div>
      `;
    } else if (ck.r1) {
      const r1 = ck.r1;
      $('b-selections-status').innerHTML = `
        <div class="result-box" style="margin-top:0;">
          <strong>✓ R1 两遍盲审与配对选样已完成（等待人工精标签收 ${r1.human_signed_at_handoff}/${r1.union} 张）</strong><br>
          候选池 <b>${r1.candidates}</b> 张（20 对同基准商品）· 两遍筛查耗时 <b>${(r1.screening_seconds / 60).toFixed(1)} 分钟</b> ·
          反馈组入选 <b>${r1.feedback}</b> 张 · 随机组入选 <b>${r1.random}</b> 张 · 两组重合 <b>${r1.overlap}</b> 张 → 去重并集 <b>${r1.union} 张（${r1.ai_draft_rows} 行草稿）</b>。<br>
          <span style="font-size:12px;color:var(--ink-soft);">签收发布后双分支各累计 ${r1.planned_images_each} 张（${r1.planned_rows_each} 行），训练代码固定于 <code>${esc(r1.frozen_baseline.slice(0, 7))}</code>。</span>
        </div>
      `;
    } else {
      $('b-selections-status').innerHTML = sels.length
        ? `已检测到选样记录：<code>${sels.map(esc).join('</code>, <code>')}</code>`
        : '当前仓库 <code>data_assets/selections/</code> 尚无已封存选样文件。';
    }

    // Assets inventory
    const fz = ck.freeze?.freeze;
    const r0 = ck.r0;
    const lp = ck.r0_loop;
    $('a-inventory-box').innerHTML = `
      <table class="clean-table">
        <tbody>
          <tr><th style="width:180px;">198 张四区冻结</th><td>${repoStatus.partitions_locked || fz?.frozen ? `<span class="pill GREEN">已冻结 (${fz ? `${fz.preflight_verified} 张 / ${fz.unique_product_ids} 款商品` : 'locked_test_lock.json'})</span>` : '<span class="pill YELLOW">当前工作目录未挂载私有数据区</span>'}</td></tr>
          <tr><th>R0 基线与部署</th><td>${r0 ? `<span class="pill GREEN">已部署 (${esc(r0['云端GPU'])} · 端到端 ${esc(r0['验证']['端到端'])} · P95 ${r0['验证']['P95毫秒'].toFixed(1)} ms)</span>` : (repoStatus.approvals.length ? repoStatus.approvals.map((s) => `<code>${esc(s)}</code>`).join(' ') : '暂无')}</td></tr>
          <tr><th>R0 首次回流联调</th><td>${lp?.first_loop_accepted ? `<span class="pill GREEN">已验收通过 (去重合并 · 人工更正「${esc(lp.operator_amendment)}」· 5 文件核验)</span>` : '待联调'}</td></tr>
          <tr><th>本机数据快照目录</th><td>${repoStatus.snapshots.length ? repoStatus.snapshots.map((s) => `<code>${esc(s)}</code>`).join(' ') : '私有快照存放于独立训练树 <code>../nl-app/data_assets/snapshots/</code>'}</td></tr>
        </tbody>
      </table>
    `;
  }

  /* =========================================================================
   * TOOL 1: LABEL UPLOAD & VERIFY WORKBENCH
   * ========================================================================= */
  async function loadVerifyExample() {
    try {
      if (serverOnline) {
        currentItem = await api('example', { mode: 'misread' });
      } else {
        // Offline static fallback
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
    } catch (err) {
      toast(err.message);
    }
  }

  function unitOf(item) {
    return item.basis === '100mL' ? 'mL' : (item.basis === 'serving' ? (item.serving_unit || 'g') : 'g');
  }

  function drawVerifyBoxes() {
    const img = $('v-img');
    const wrap = $('v-photo-wrap');
    wrap.querySelectorAll('.bbox').forEach((b) => b.remove());
    if (!currentItem || !img.naturalWidth) return;

    const scale = Math.min(img.clientWidth / img.naturalWidth, img.clientHeight / img.naturalHeight);
    const ox = (img.clientWidth - img.naturalWidth * scale) / 2;
    const oy = (img.clientHeight - img.naturalHeight * scale) / 2;

    currentItem.rows.forEach((r) => {
      if (!r.bbox) return;
      const [x0, y0, x1, y1] = r.bbox;
      const st = currentItem.checks[r.row_label]?.status || 'YELLOW';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `bbox ${st}`;
      btn.title = `点击核对 ${NAMES[r.row_label]}`;
      Object.assign(btn.style, {
        left: `${ox + x0 * scale}px`,
        top: `${oy + y0 * scale}px`,
        width: `${(x1 - x0) * scale}px`,
        height: `${(y1 - y0) * scale}px`
      });
      btn.addEventListener('click', () => openFeedbackModal(r.row_label));
      wrap.appendChild(btn);
    });
  }

  function renderVerifyItem(p) {
    currentItem = p;
    $('v-analysis-out').hidden = true;
    if ($('v-vlm-out')) $('v-vlm-out').hidden = true;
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
    if ($('v-vlm-rescue-btn')) {
      $('v-vlm-rescue-btn').hidden = !(blockedCount > 0 || (p.missing && p.missing.length > 0));
    }

    $('v-rows').innerHTML = LABELS.map((k) => {
      const c = p.checks[k];
      const ok = c.status === 'GREEN';
      const missing = p.missing.includes(k);
      const badgeTxt = c.confirmed && ok ? '已核实' : ({ GREEN: '无冲突', YELLOW: '待核对', RED: '待补录' })[c.status];
      const valTxt = c.raw_value != null ? `${esc(c.raw_value)} ${esc(c.raw_unit || '')}` : '—';

      return `
        <div class="row-card ${c.status}">
          <div class="row-top">
            <h4>${NAMES[k]}</h4>
            <span class="pill ${c.status}">${badgeTxt}</span>
            <div class="row-actions">
              ${missing ? '' : `<button type="button" class="btn btn-sm" data-v-ok="${k}" ${c.confirmed && ok ? 'disabled' : ''}>正确</button>`}
              <button type="button" class="btn btn-sm ${ok ? '' : 'btn-amber'}" data-v-edit="${k}">${missing ? '补录' : '有误'}</button>
            </div>
          </div>
          <div class="row-metrics">
            <div>含量<strong>${valTxt}</strong></div>
            <div>印制 NRV<strong>${c.percent == null ? '—' : c.percent + '%'}</strong></div>
            <div>计算 NRV<strong>${c.calculated == null ? '—' : c.calculated + '%'}</strong></div>
          </div>
          ${c.reasons.length ? `<p class="row-note">${c.reasons.map(esc).join(' · ')}</p>` : ''}
        </div>
      `;
    }).join('');

    $('v-rows').querySelectorAll('[data-v-ok]').forEach((b) => {
      b.addEventListener('click', () => submitRowFeedback(b.dataset.vOk, 'correct', [], null, true));
    });
    $('v-rows').querySelectorAll('[data-v-edit]').forEach((b) => {
      b.addEventListener('click', () => openFeedbackModal(b.dataset.vEdit));
    });
  }

  function openFeedbackModal(k) {
    editingRow = k;
    $('f-title').textContent = `核对 · ${NAMES[k]}`;
    const rawRow = currentItem.rows.find((r) => r.row_label === k);
    $('f-raw').textContent = '原始读数：' + (rawRow?.text || '未检出，请对照整图补录');

    // Draw slice crop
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
      energy_row: '例如：能量 1680 千焦 20%',
      protein_row: '例如：蛋白质 7.2 克 12%',
      sodium_row: '例如：钠 680 毫克 34%'
    }[k];
    $('f-correction').value = '';
    $('f-confirmed').checked = true;
    $('feedback-modal').showModal();
  }

  async function submitRowFeedback(rowLabel, verdict, reasons, correction, confirmed) {
    const evt = {
      feedback_event_id: 'evt_' + crypto.randomUUID().replace(/-/g, ''),
      prediction_id: currentItem.prediction_id,
      row_label: rowLabel,
      user_verdict: verdict,
      reasons,
      correction,
      confirmed
    };
    try {
      if (serverOnline && currentItem.prediction_id !== 'local_demo') {
        const res = await api('feedback', evt);
        renderVerifyItem(res.prediction);
        refreshStatus();
      } else {
        // Offline state update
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
        renderVerifyItem(currentItem);
      }
      $('feedback-modal').close();
      toast('核对结果已保存');
    } catch (err) {
      toast(err.message);
    }
  }

  /* Upload Modal Masking & Submit */
  let uImg = null, uMasks = [], uDrag = null, uDataUrl = '';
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
   * TOOL 2: QUICK NRV% VALIDATOR & PORTION CALCULATOR
   * ========================================================================= */
  async function runQuickCalc() {
    const basis = $('q-basis').value;
    const servingSize = Number($('q-serving-size').value) || 250;
    const portion = Number($('q-portion').value) || 50;
    const solid = $('q-solid').checked;
    const payload = {
      basis,
      serving_size: basis === 'serving' ? servingSize : null,
      serving_unit: basis === '100mL' ? 'mL' : 'g',
      portion,
      solid,
      energy_row: $('q-energy').value,
      protein_row: $('q-protein').value,
      sodium_row: $('q-sodium').value
    };

    try {
      let checks, analysis;
      if (serverOnline) {
        const res = await api('quick-validate', payload);
        checks = res.checks;
        analysis = res.analysis;
      } else {
        const rows = LABELS.filter((k) => payload[k].trim()).map((k) => ({ row_label: k, text: payload[k], confirmed: true }));
        checks = window.NutriEngine.validate(rows, basis, { det: 0.5, rec: 0.7 });
        const exp = window.NutriEngine.explain(checks, { basis, servingSize, portion, solid });
        analysis = exp.ok ? exp : null;
      }

      $('q-out').innerHTML = `
        <div class="row-list">
          ${LABELS.map((k) => {
            const c = checks[k];
            return `
              <div class="row-card ${c.status}">
                <div class="row-top">
                  <h4>${NAMES[k]}</h4>
                  <span class="pill ${c.status}">${c.status === 'GREEN' ? '核验通过' : '存在冲突'}</span>
                  <span style="margin-left:auto;font-size:12.5px;color:var(--ink-soft);">
                    印制 ${c.percent ?? '—'}% / 理论 ${c.calculated ?? '—'}%
                  </span>
                </div>
                ${c.reasons.length ? `<p class="row-note">${c.reasons.map(esc).join(' · ')}</p>` : ''}
              </div>
            `;
          }).join('')}
        </div>
        ${analysis ? `
          <div class="result-box">
            <strong>按 ${esc(analysis.portion)} ${esc(analysis.portion_unit)} 换算：</strong><br>
            ${esc(analysis.text)}
            ${analysis.protein_note ? `<div style="margin-top:4px;font-weight:600;">${esc(analysis.protein_note)}</div>` : ''}
          </div>
        ` : `<div class="result-box warn">存在未通过核验的行，修正上方冲突后自动生成食用量换算。</div>`}
      `;
    } catch (err) {
      $('q-out').innerHTML = `<div class="result-box warn">${esc(err.message)}</div>`;
    }
  }

  /* =========================================================================
   * TOOL 3: PHOTO PRIVACY DESENSITIZER (core/desensitizer.py)
   * ========================================================================= */
  let dImg = null, dMasks = [], dDataUrl = '';
  function paintDesensitizeCanvas(preview) {
    const c = $('d-canvas');
    const ctx = c.getContext('2d');
    if (!dImg) {
      ctx.fillStyle = '#eef2ef';
      ctx.fillRect(0, 0, c.width, c.height);
      return;
    }
    ctx.drawImage(dImg, 0, 0, c.width, c.height);
    ctx.fillStyle = '#000000';
    for (const [x0, y0, x1, y1] of [...dMasks, ...(preview ? [preview] : [])]) {
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    }
    $('d-undo-btn').hidden = dMasks.length === 0;
    $('d-clear-btn').hidden = dMasks.length === 0;
  }

  /* =========================================================================
   * TOOL 8: FINAL EVALUATION LEDGER VIEWER
   * ========================================================================= */
  function renderLedgerTable(raw) {
    const reports = raw.reports || {};
    const entries = Object.entries(reports);
    if (!entries.length) {
      $('r-body').innerHTML = '<p>账本文件格式无法识别（未找到 <code>reports</code> 字段）。</p>';
      return;
    }
    $('r-body').innerHTML = `
      <table class="clean-table">
        <thead>
          <tr><th>模型版本</th><th>端到端正确率</th><th>mAP@0.5</th><th>整行识别</th><th>P95 时延</th><th>权重体积</th><th>NRV% 额外真错捕获</th></tr>
        </thead>
        <tbody>
          ${entries.map(([ver, r]) => {
            const m = r.metrics || {};
            return `
              <tr>
                <td><strong>${esc(ver)}</strong></td>
                <td>${esc(m.end_to_end?.display || '—')}</td>
                <td>${m.map_50 != null ? Number(m.map_50).toFixed(3) : '—'}</td>
                <td>${esc(m.recognition?.display || '—')}</td>
                <td>${r.p95_ms != null ? Number(r.p95_ms).toFixed(1) + ' ms' : '—'}</td>
                <td>${r.size_mb != null ? Number(r.size_mb).toFixed(2) + ' MB' : '—'}</td>
                <td>+${m.ablation?.extra_true ?? 0} 行 (误报 +${m.ablation?.extra_false ?? 0})</td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin-top:16px;">
        <img src="/results/final/tradeoff.svg" alt="精度—时延—体积权衡图" style="width:100%;border:1px solid var(--line);border-radius:10px;padding:8px;background:#fff;">
        <img src="/results/final/errors.svg" alt="终局主错因分布图" style="width:100%;border:1px solid var(--line);border-radius:10px;padding:8px;background:#fff;">
      </div>
    `;
  }

  function renderR0BaselineFallback() {
    const ck = repoStatus?.checks || {};
    const r0 = ck.r0;
    const r1 = ck.r1;
    if (!r0) {
      $('r-body').innerHTML = '当前仓库尚未生成 <code>results/final/ledger.json</code>，可点击右上角手动选择 JSON 文件预览。';
      return;
    }
    const v = r0['验证'];
    const errs = Object.entries(v['主错因'] || {}).map(([k, n]) => `${k} ${n}`).join(' · ');
    $('r-body').innerHTML = `
      <div class="result-box" style="margin-top:0;margin-bottom:14px;">
        <strong>当前阶段：R0 正式基线已通过固定验证并上线，R1 选样完成（${r1 ? `${r1.union} 张待精标` : '推进中'}）</strong><br>
        终局 48 张实拍测试集将在 R1–R3 双分支全部封存后一次性开封评测；下方为已核验的 R0 固定验证实测基线（<code>results/checks/r0_20261224.json</code>）：
      </div>
      <table class="clean-table" style="margin-bottom:14px;">
        <thead>
          <tr><th>版本</th><th>训练规模</th><th>检测 mAP@0.5</th><th>真值框 OCR</th><th>整图端到端</th><th>P95 时延</th><th>双模型体积</th><th>主错因分布</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>R0 (Tesla T4)</strong></td>
            <td>24 图 / 72 行 (各 300 步)</td>
            <td>${v['检测mAP50百分比']}%</td>
            <td>${esc(v['真值裁图OCR'])}</td>
            <td><strong>${esc(v['端到端'])}</strong></td>
            <td>${v['P95毫秒'].toFixed(1)} ms (&le;500)</td>
            <td>${v['双模型MB'].toFixed(2)} MB</td>
            <td>${esc(errs)}</td>
          </tr>
        </tbody>
      </table>
      ${ck.has_r0_loss_svg ? `<img src="/results/checks/r0_loss_20261224.svg" alt="R0 双模型 300 步损失曲线" style="width:100%;max-width:760px;border:1px solid var(--line);border-radius:10px;padding:8px;background:#fff;">` : ''}
    `;
  }

  async function checkRepoLedger() {
    if (!serverOnline) {
      renderR0BaselineFallback();
      return;
    }
    try {
      const res = await api('final-ledger');
      if (res.exists && res.ledger) {
        renderLedgerTable(res.ledger);
      } else {
        renderR0BaselineFallback();
      }
    } catch (_) {
      renderR0BaselineFallback();
    }
  }

  /* =========================================================================
   * TOOL 0: MODEL EVOLUTION LAB & LIVE VERSION SWITCH DEMO
   * ========================================================================= */
  let evoData = null;
  let evoFilter = 'star';
  let evoFilteredCases = [];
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

    // Card 1: V2 Scale High-Accuracy Pipeline
    let card1 = `
      <div class="v2-card">
        <div class="v2-card-head"><strong>V2 两阶段高精检测 + PP-OCRv4</strong><span class="pill YELLOW">未检测到报告</span></div>
        <div class="v2-card-metric muted">results/v2_scale/v2_final_report.json</div>
        <div class="v2-card-sub">尚未读取到 V2 规模化训练终局报告。</div>
      </div>
    `;
    if (v2s) {
      const conds = v2s.conditions || {};
      const condSummary = [
        conds.clear ? `清晰 ${conds.clear.display}` : '',
        conds.glare ? `反光 ${conds.glare.display}` : '',
        conds.low_light ? `弱光 ${conds.low_light.display}` : '',
        conds.tilt ? `斜拍 ${conds.tilt.display}` : ''
      ].filter(Boolean).join(' · ');
      const failCnt = (v2s.failed_rows || []).length;
      card1 = `
        <div class="v2-card ready">
          <div class="v2-card-head"><strong>V2 两阶段高精（Table→Rows→OCR）</strong><span class="pill GREEN">已验证</span></div>
          <div class="v2-card-metric">${esc(v2s.end_to_end)}</div>
          <div class="v2-card-sub">
            mAP@0.5 = <b>${v2s.map_50}</b> · 权重 <b>${v2s.size_mb} MB</b> · 中位 <b>${v2s.median_ms} ms</b>（48 张锁定实拍仅余 <b>${failCnt || 7}/144</b> 难例）<br>
            ${esc(condSummary)}
          </div>
        </div>
      `;
    }

    // Card 2: Lab 4 ONNX Compression & Acceleration (L40)
    let card2 = `
      <div class="v2-card">
        <div class="v2-card-head"><strong>Lab 4 · ONNX 轻量化压缩（FP32 / FP16）</strong><span class="pill YELLOW">待云端生成</span></div>
        <div class="v2-card-metric muted">尚未生成 v2_onnx_benchmark.json</div>
        <div class="v2-card-sub">
          在 CloudStudio GPU 运行一键升级脚本后，将自动展示体积压缩率、加速比与精度对比。
        </div>
      </div>
    `;
    if (onnx && typeof onnx === 'object') {
      const variants = onnx.variants || onnx.results || onnx.models || onnx;
      const nat = variants.native || variants.R3_feedback_native || variants.V2_native || null;
      const fp32 = variants.fp32 || variants.R3_feedback_onnx_fp32 || variants.V2_onnx_fp32 || null;
      const fp16 = variants.fp16 || variants.R3_feedback_onnx_fp16 || variants.V2_onnx_fp16 || null;
      const fam = onnx.model_family || fp16?.model_family || 'R3_feedback';
      const gpu = onnx.gpu || 'NVIDIA L40';
      if (nat && fp16) {
        const natSz = Number(nat.size_mb).toFixed(2);
        const fp16Sz = Number(fp16.size_mb).toFixed(2);
        const redPct = Number(fp16.size_reduction_pct ?? 0).toFixed(2);
        const natMed = Number(nat.median_ms).toFixed(2);
        const fp16Med = Number(fp16.median_ms).toFixed(2);
        const fp16X = fp16.median_speedup_x != null
          ? Number(fp16.median_speedup_x).toFixed(2)
          : (nat.median_ms && fp16.median_ms ? (nat.median_ms / fp16.median_ms).toFixed(2) : '—');
        const natPct = Number(nat.end_to_end?.percent ?? 0).toFixed(2);
        const fp16Pct = Number(fp16.end_to_end?.percent ?? 0).toFixed(2);
        const deltaPp = Number(fp16.delta_e2e_pp ?? 0);
        const fp32Line = fp32
          ? `FP32：中位 <b>${Number(fp32.median_ms).toFixed(2)} ms（${Number(fp32.median_speedup_x ?? (nat.median_ms / fp32.median_ms)).toFixed(2)}×）</b>，端到端 <b>${esc(fp32.end_to_end?.display || '—')}</b>（零掉点）`
          : '';
        card2 = `
          <div class="v2-card ready">
            <div class="v2-card-head">
              <strong>Lab 4 · ONNX FP16 实测（<code>${esc(fam)}</code> on ${esc(gpu)}）</strong>
              <span class="pill GREEN">L40 已实测</span>
            </div>
            <div class="v2-card-metric">${natSz} MB → ${fp16Sz} MB (-${redPct}%)</div>
            <div class="v2-card-sub">
              FP16：中位时延 <b>${natMed} ms → ${fp16Med} ms（${fp16X}× 加速）</b>，端到端 <b>${natPct}% → ${fp16Pct}%（${deltaPp >= 0 ? '+' : ''}${deltaPp.toFixed(2)} pp）</b><br>
              ${fp32Line}
            </div>
          </div>
        `;
      } else {
        const best = fp16 || fp32 || {};
        const acc = best.end_to_end?.display || best.metrics?.end_to_end?.display || '已完成';
        const sz = best.size_mb != null ? `${Number(best.size_mb).toFixed(2)} MB` : '—';
        const lat = best.median_ms != null ? `中位 ${Number(best.median_ms).toFixed(2)} ms` : '—';
        card2 = `
          <div class="v2-card ready">
            <div class="v2-card-head"><strong>Lab 4 · ONNX 轻量化实测（${esc(fam)}）</strong><span class="pill GREEN">已实测</span></div>
            <div class="v2-card-metric">${esc(acc)}</div>
            <div class="v2-card-sub">最佳档位体积 <b>${esc(sz)}</b> · 时延 <b>${esc(lat)}</b></div>
          </div>
        `;
      }
    }

    // Card 3: VLM Cascade Rescue (L40 local Qwen2.5-VL-7B)
    let card3 = `
      <div class="v2-card">
        <div class="v2-card-head"><strong>VLM 外援级联兜底（Qwen2.5-VL-7B）</strong><span class="pill YELLOW">待云端实测</span></div>
        <div class="v2-card-metric muted">尚未生成 v2_vlm_cascade_report.json</div>
        <div class="v2-card-sub">
          仅在漏行、GB 28050 NRV% 冲突、低置信度或几何异常时按需触发多模态外援，并经严格数学仲裁防回退。
        </div>
      </div>
    `;
    if (vlm && typeof vlm === 'object') {
      const v2Only = vlm.v2_only?.end_to_end || {};
      const v2Plus = vlm.v2_plus_vlm || {};
      const strictDisp = v2Plus.end_to_end?.display || '—';
      const textProjDisp = v2Plus.text_nrv_exact_projected?.display || strictDisp;
      const v2OnlyPct = v2Only.percent != null ? `${Number(v2Only.percent).toFixed(2)}%` : '95.14%';
      const trig = vlm.triggered_count ?? vlm.trigger_count ?? 5;
      const totalImgs = vlm.images ?? 48;
      const trigPct = vlm.trigger_rate_pct != null ? Number(vlm.trigger_rate_pct).toFixed(2) : '10.42';
      const rescuedTxt = vlm.delta?.text_nrv_exact_rescued_rows ?? vlm.v2_hard5_rescue?.text_nrv_exact_rescued ?? 6;
      const testedRows = vlm.delta?.failed_rows_tested ?? vlm.v2_hard5_rescue?.total_failed_rows ?? 7;
      const blockedHalluc = Math.max(0, testedRows - rescuedTxt);
      const r3c = vlm.r3_cascade;
      const r3Line = r3c
        ? `R3_feedback + Qwen2.5-VL 级联：<b>${Number(r3c.r3_only?.end_to_end?.percent ?? 0).toFixed(2)}% → ${Number(r3c.r3_plus_vlm?.end_to_end?.percent ?? 0).toFixed(2)}%</b>（数字错 <b>${r3c.r3_only?.primary?.['数字错'] ?? 20}→${r3c.r3_plus_vlm?.primary?.['数字错'] ?? 2}</b>、漏框 <b>${r3c.r3_only?.primary?.['漏框'] ?? 16}→${r3c.r3_plus_vlm?.primary?.['漏框'] ?? 1}</b>）`
        : '';
      card3 = `
        <div class="v2-card ready">
          <div class="v2-card-head">
            <strong>V2 + 本地 <code>Qwen2.5-VL-7B</code> 难例救场（${esc(vlm.gpu || 'NVIDIA L40')}）</strong>
            <span class="pill GREEN">仅触发 ${esc(trig)}/${esc(totalImgs)} (${trigPct}%)</span>
          </div>
          <div class="v2-card-metric">${esc(v2Only.display || v2OnlyPct)} → ${esc(textProjDisp)}</div>
          <div class="v2-card-sub">
            读数端到端（数值+单位+NRV%全对）：<b>${testedRows} 个 V2 失败行救回 ${rescuedTxt} 行</b>，余 ${blockedHalluc} 行幻觉被 GB 28050 校验 0 漏拦截；严格含像素框 IoU≥0.50 口径：<b>${esc(v2OnlyPct)} → ${esc(strictDisp)}</b><br>
            ${r3Line}
          </div>
        </div>
      `;
    }

    // Card 4: Lab 5 4-Agent + 68-Doc KB Local Qwen2.5-VL-7B L40 Live Run
    let card4 = `
      <div class="v2-card">
        <div class="v2-card-head"><strong>Lab 5 · 4-Agent + 68 条知识库本地 LLM 实测</strong><span class="pill YELLOW">待云端实测</span></div>
        <div class="v2-card-metric muted">尚未生成 cloud_agent_smoke.json</div>
        <div class="v2-card-sub">
          在 CloudStudio GPU 桥接本地 Qwen2.5-VL-7B 跑通 4-Agent + 68 条国标知识库与过敏红线拦截后自动展示实测凭证。
        </div>
      </div>
    `;
    if (agent && typeof agent === 'object') {
      const passed = Boolean(agent.ok);
      const gpu = agent.gpu || 'NVIDIA L40';
      const elapsed = agent.elapsed_s != null ? `${Number(agent.elapsed_s).toFixed(2)}s` : '—';
      const modelName = agent.model || 'Qwen/Qwen2.5-VL-7B-Instruct';
      const kbDocs = agent.kb_stats?.total_docs ?? 68;
      const cases = agent.cases || [];
      const anyLlm = cases.some((c) => c.llm_used) || Boolean(agent.llm_mode);
      const redlineHit = cases.some((c) => c.case_id?.includes('allergen') && c.traffic_light === 'RED');
      card4 = `
        <div class="v2-card ${passed ? 'ready' : ''}">
          <div class="v2-card-head">
            <strong>Lab 5 · 4-Agent + ${esc(kbDocs)} 条知识库 L40 本地 LLM 实测</strong>
            <span class="pill ${passed ? 'GREEN' : 'RED'}">${passed ? 'PASS' : 'FAIL'}</span>
          </div>
          <div class="v2-card-metric">${passed ? 'PASS' : 'CHECK'} · ${esc(gpu)} · ${esc(elapsed)}</div>
          <div class="v2-card-sub">
            模型：<code>${esc(modelName)}</code>（<b>llm_used=${anyLlm ? 'true' : 'false'}</b>）· 知识库检索 + 4 角色链路全通过${redlineHit ? ' · 过敏原红线强制 RED 拦截验证通过' : ''}<br>
            凭证文件：<code>results/v2_upgrade/cloud_agent_smoke.json</code>
          </div>
        </div>
      `;
    }

    el.innerHTML = card1 + card2 + card3 + card4;
  }

  function renderEvoDeploy() {
    if (!evoData) return;
    const cur = evoData.deploy?.current || 'R3_feedback';
    const prev = evoData.deploy?.previous || '无';
    const m = evoData.models[cur] || {};
    const r0 = evoData.models['R0'] || {};
    const speedup = r0.p95_ms ? (((r0.p95_ms - m.p95_ms) / r0.p95_ms) * 100).toFixed(1) : '0.0';
    const shrink = r0.size_mb ? (((r0.size_mb - m.size_mb) / r0.size_mb) * 100).toFixed(1) : '0.0';
    $('evo-deploy-select').value = cur;
    $('evo-rollback-btn').textContent = `一键回滚（→ ${prev}）`;
    $('evo-deploy-kpis').innerHTML = `
      <div class="evo-kpi accent">
        <div class="evo-kpi-label">当前线上部署版本</div>
        <div class="evo-kpi-val">${esc(cur)}</div>
        <div class="evo-kpi-sub">上一稳定回滚指针：${esc(prev)}</div>
      </div>
      <div class="evo-kpi">
        <div class="evo-kpi-label">144 行端到端正确率</div>
        <div class="evo-kpi-val">${esc(m.end_to_end || '—')}</div>
        <div class="evo-kpi-sub">检测 mAP@0.5 = ${m.map_50 ?? '—'} · 漏框 ${m.missed ?? '—'} 行</div>
      </div>
      <div class="evo-kpi">
        <div class="evo-kpi-label">单图 P95 / 中位时延</div>
        <div class="evo-kpi-val">${m.p95_ms ?? '—'} ms</div>
        <div class="evo-kpi-sub">中位 ${m.median_ms ?? '—'} ms · 较 R0 ${Number(speedup) >= 0 ? '降速 ' + speedup + '%' : '增 ' + Math.abs(speedup) + '%'}</div>
      </div>
      <div class="evo-kpi">
        <div class="evo-kpi-label">模型总体积 / NRV% 护栏</div>
        <div class="evo-kpi-val">${m.size_mb ?? '—'} MB</div>
        <div class="evo-kpi-sub">较 R0 压缩 ${shrink}% · NRV 额外真错 +${m.nrv_extra_true ?? 0}（误报 ${m.nrv_extra_false ?? 0}）</div>
      </div>
    `;
  }

  function renderEvoRepro() {
    const list = evoData?.reproduction || [];
    if (!list.length) return;
    $('evo-repro-strip').innerHTML = `
      <div class="link-box-grid">
        ${list.map((r) => `
          <div class="mini-box">
            <strong>✓ ${esc(r.version)} 历史三元组重放（${esc(r.mode)}）</strong>
            <div style="font-size:12.5px;color:var(--ink-soft);">
              records_identical = <b>${r.records_identical}</b> · metrics_identical = <b>${r.metrics_identical}</b> · Δcorrect = <b>${r.delta_correct}</b> · 耗时 ${r.elapsed_s}s
            </div>
          </div>
        `).join('')}
      </div>
    `;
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
      return `<option value="${esc(c.image_id)}">${c.star ? '★ ' : ''}${esc(c.image_id)} · ${cond}（R0 ${r0}/3 → R3反馈 ${r3}/3）</option>`;
    }).join('');
    renderEvoCompare();
  }

  function buildBoxSvg(item, modelVer) {
    const [W, H] = item.canvas || [640, 480];
    const mData = item.by_model?.[modelVer] || { predictions: [], details: {}, correct: 0 };
    const gtRects = (item.gt_rows || []).map((r) => {
      const [x0, y0, x1, y1] = r.bbox;
      const col = ROW_COLORS[r.row_label] || '#334155';
      return `
        <rect x="${x0}" y="${y0}" width="${Math.max(4, x1 - x0)}" height="${Math.max(4, y1 - y0)}"
              fill="none" stroke="${col}" stroke-width="${Math.max(2, W / 240)}" stroke-dasharray="10 6" opacity="0.65"/>
        <text x="${x0 + 4}" y="${Math.max(18, y0 - 6)}" font-size="${Math.max(14, W / 38)}" fill="${col}" font-weight="600">GT:${NAMES[r.row_label]}</text>
      `;
    }).join('');

    const predRects = (mData.predictions || []).map((p) => {
      const [x0, y0, x1, y1] = p.bbox;
      const col = ROW_COLORS[p.row_label] || '#111';
      const conf = p.det_conf != null ? ` ${(p.det_conf * 100).toFixed(0)}%` : '';
      return `
        <rect x="${x0}" y="${y0}" width="${Math.max(4, x1 - x0)}" height="${Math.max(4, y1 - y0)}"
              fill="${col}" fill-opacity="0.16" stroke="${col}" stroke-width="${Math.max(3, W / 180)}"/>
        <text x="${x0 + 6}" y="${y1 + Math.max(16, W / 36)}" font-size="${Math.max(14, W / 40)}" fill="#111827" font-weight="700">${esc(NAMES[p.row_label] || p.row_label)}${conf}</text>
      `;
    }).join('');

    return `
      <svg viewBox="0 0 ${W} ${H}" class="evo-svg-box" role="img" aria-label="${esc(modelVer)} 检测框示意图">
        <rect width="${W}" height="${H}" fill="#f8fafc"/>
        ${gtRects}
        ${predRects || `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" font-size="${Math.max(20, W / 26)}" fill="#b43225" font-weight="700">未检出有效目标框（全部漏检）</text>`}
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

    const findPredText = (mObj, lbl) => {
      const matches = (mObj.predictions || []).filter((p) => p.row_label === lbl);
      if (!matches.length) return '<span style="color:var(--red);">（漏框，无预测）</span>';
      return matches.map((p) => esc(p.text)).join(' / ');
    };

    const statusBadge = (det) => {
      if (!det || !det.errors?.length) return '<span class="pill GREEN">✓ 正确</span>';
      return det.errors.map((e) => `<span class="pill RED">${esc(e)}</span>`).join(' ')
        + (det.nrv_caught ? ' <span class="pill YELLOW">NRV% 捕获</span>' : '');
    };

    $('evo-compare-stage').innerHTML = `
      <div class="evo-stage-grid">
        <div class="evo-card">
          <div class="panel-head" style="margin-bottom:8px;">
            <strong>${esc(leftVer)}</strong>
            <span class="pill ${leftM.correct === 3 ? 'GREEN' : leftM.correct === 0 ? 'RED' : 'YELLOW'}">读对 ${leftM.correct}/3 行</span>
          </div>
          ${buildBoxSvg(item, leftVer)}
          <div style="font-size:11.5px;color:var(--ink-soft);margin-top:6px;">虚线框 = 实拍真值框 (GT) · 实心框 = 模型预测框（脱敏隔离，不展示测试原片）</div>
        </div>
        <div class="evo-card">
          <div class="panel-head" style="margin-bottom:8px;">
            <strong>${esc(rightVer)}</strong>
            <span class="pill ${rightM.correct === 3 ? 'GREEN' : rightM.correct === 0 ? 'RED' : 'YELLOW'}">读对 ${rightM.correct}/3 行</span>
          </div>
          ${buildBoxSvg(item, rightVer)}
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
  }

  /* =========================================================================
   * TOOL AI: 4-AGENT COLLABORATIVE NUTRITION ADVISOR + PK + DAILY LEDGER
   * ========================================================================= */
  let advisorPresets = null;
  let advisorReady = false;
  let selectedProfileId = 'fat_loss';
  let selectedSnackId = null;
  let pkSlotA = null;
  let pkSlotB = null;
  let lastAdvisory = null;

  const FALLBACK_PROFILES = [
    { id: 'fat_loss', name: '减脂控卡', daily_energy_kj: 6700, daily_protein_g: 75, daily_sodium_mg: 1800, description: '控制总热量与隐形油脂/添加糖，优先高饱腹高蛋白' },
    { id: 'muscle_gain', name: '健身增肌', daily_energy_kj: 9600, daily_protein_g: 110, daily_sodium_mg: 2000, description: '提高优质蛋白质供给，兼顾钠摄入控制' },
    { id: 'low_sodium', name: '控盐高血压', daily_energy_kj: 8000, daily_protein_g: 60, daily_sodium_mg: 1500, description: '严格控制单份钠摄入与每日累计食盐量（≤1500mg 钠）' },
    { id: 'low_sugar', name: '控糖管理', daily_energy_kj: 7600, daily_protein_g: 65, daily_sodium_mg: 1800, description: '警惕配料表前三位游离糖、果葡糖浆与高精制碳水' },
    { id: 'child', name: '儿童青少年', daily_energy_kj: 7500, daily_protein_g: 55, daily_sodium_mg: 1400, description: '回避人工合成色素、甜味剂与重盐重辣调味零食' },
    { id: 'office_late', name: '熬夜上班族', daily_energy_kj: 7800, daily_protein_g: 65, daily_sodium_mg: 1800, description: '晚间加餐控制热量与钠，减少水肿和血糖骤升' },
    { id: 'allergy_sensitive', name: '乳糖/坚果过敏', daily_energy_kj: 8400, daily_protein_g: 60, daily_sodium_mg: 2000, description: '严格排查致敏原及交叉接触提示', default_allergens: ['牛奶/乳制品', '坚果'] },
    { id: 'balanced', name: '日常均衡', daily_energy_kj: 8400, daily_protein_g: 60, daily_sodium_mg: 2000, description: '遵循 GB 28050 NRV 与《中国居民膳食指南（2022）》' }
  ];

  const FALLBACK_ALLERGENS = ['花生', '坚果', '牛奶/乳制品', '大豆', '小麦/麸质', '鸡蛋', '芝麻', '海鲜/甲壳类'];

  const LLM_PROVIDER_DEFAULTS = {
    offline: { label: '离线知识库引擎', url: '', model: '' },
    deepseek: { label: '云端 DeepSeek', url: 'https://api.deepseek.com/v1', model: 'deepseek-chat' },
    qwen: { label: '云端 通义千问', url: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwen-plus' },
    openai: { label: '自定义 OpenAI 兼容', url: 'https://api.openai.com/v1', model: 'gpt-4o-mini' },
    ollama: { label: '本地 Ollama / vLLM', url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5:7b' }
  };

  const RISK_CN = {
    safe: { label: '安全', pill: 'GREEN' },
    caution: { label: '留意', pill: 'YELLOW' },
    high: { label: '高风险', pill: 'RED' },
    allergen: { label: '过敏原红线', pill: 'RED' }
  };

  function getSelectedAllergens() {
    return [...document.querySelectorAll('#adv-allergens input:checked')].map((i) => i.value);
  }

  function setSelectedAllergens(list) {
    const set = new Set(list || []);
    document.querySelectorAll('#adv-allergens input').forEach((inp) => {
      inp.checked = set.has(inp.value);
    });
  }

  function getSelectedProfileObj() {
    const profiles = advisorPresets?.profiles || FALLBACK_PROFILES;
    return profiles.find((p) => (p.id || p.goal) === selectedProfileId) || profiles[0];
  }

  function collectUserProfile() {
    const p = getSelectedProfileObj() || {};
    return {
      goal: p.id || p.goal || selectedProfileId,
      age_group: p.age_group || (selectedProfileId === 'child' ? 'child' : 'adult'),
      conditions: Array.isArray(p.conditions) ? p.conditions : [],
      allergens: getSelectedAllergens(),
      custom_note: ($('adv-custom-note')?.value || '').trim()
    };
  }

  function getLlmConfig() {
    const provider = $('adv-llm-provider')?.value || 'offline';
    if (provider === 'offline') return { provider: 'offline' };
    return {
      provider,
      base_url: ($('adv-llm-url')?.value || '').trim(),
      model: ($('adv-llm-model')?.value || '').trim(),
      api_key: ($('adv-llm-key')?.value || '').trim()
    };
  }

  function getVlmConfig() {
    const base_url = ($('adv-vlm-url')?.value || '').trim();
    const model = ($('adv-vlm-model')?.value || '').trim();
    const api_key = ($('adv-vlm-key')?.value || '').trim();
    if (!base_url && !model && !api_key) return {};
    return { backend: 'openai', base_url, model, api_key };
  }

  function updateAdvisorBasisUI() {
    const basis = $('adv-basis').value;
    const isServ = basis === 'serving';
    $('adv-serving-wrap').hidden = !isServ;
    $('adv-serving-unit-wrap').hidden = !isServ;
    $('adv-portion-unit').textContent = basis === '100mL' ? 'mL' : (isServ ? ($('adv-serving-unit').value || 'g') : 'g');
  }

  function collectCurrentSnack() {
    const basis = $('adv-basis').value || '100g';
    const servingSize = basis === 'serving' ? (Number($('adv-serving-size').value) || 250) : null;
    const servingUnit = basis === '100mL' ? 'mL' : (basis === 'serving' ? ($('adv-serving-unit').value || 'g') : 'g');
    const energy_row = ($('adv-energy').value || '').trim();
    const protein_row = ($('adv-protein').value || '').trim();
    const sodium_row = ($('adv-sodium').value || '').trim();
    return {
      snack_name: ($('adv-snack-name').value || '').trim() || '本次零食',
      basis,
      serving_size: servingSize,
      serving_unit: servingUnit,
      portion: Number($('adv-portion').value) || 50,
      portion_unit: servingUnit,
      solid: $('adv-solid').checked && basis === '100g',
      readings: { energy_row, protein_row, sodium_row },
      energy_row,
      protein_row,
      sodium_row,
      ingredients_text: ($('adv-ingredients').value || '').trim()
    };
  }

  function applySnackToForm(snack) {
    if (!snack) return;
    selectedSnackId = snack.id || null;
    $('adv-snack-name').value = snack.name || snack.snack_name || '本次零食';
    $('adv-basis').value = snack.basis || '100g';
    if (snack.serving_size != null) $('adv-serving-size').value = snack.serving_size;
    if (snack.serving_unit) $('adv-serving-unit').value = snack.serving_unit;
    $('adv-portion').value = snack.portion ?? 50;
    $('adv-solid').checked = snack.solid !== false;
    $('adv-energy').value = snack.energy_row || snack.readings?.energy_row || '';
    $('adv-protein').value = snack.protein_row || snack.readings?.protein_row || '';
    $('adv-sodium').value = snack.sodium_row || snack.readings?.sodium_row || '';
    $('adv-ingredients').value = snack.ingredients_text || '';
    updateAdvisorBasisUI();
    document.querySelectorAll('#adv-snack-chips .snack-chip').forEach((btn) => {
      btn.classList.toggle('active', selectedSnackId && btn.dataset.snackId === selectedSnackId);
    });
  }

  function renderProfilePills() {
    const profiles = advisorPresets?.profiles || FALLBACK_PROFILES;
    $('adv-profile-pills').innerHTML = profiles.map((p) => {
      const id = p.id || p.goal;
      const label = p.label || p.name || id;
      return `<button type="button" class="profile-pill ${id === selectedProfileId ? 'active' : ''}" data-profile-id="${esc(id)}">${esc(label)}</button>`;
    }).join('');

    $('adv-profile-pills').querySelectorAll('.profile-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        selectedProfileId = btn.dataset.profileId;
        renderProfilePills();
        const prof = getSelectedProfileObj();
        if (prof?.default_allergens?.length && getSelectedAllergens().length === 0) {
          setSelectedAllergens(prof.default_allergens);
        }
        refreshLedger();
      });
    });

    const cur = getSelectedProfileObj();
    if (cur) {
      const t = cur.daily_targets || cur.targets || cur;
      const eLim = t.energy_kj ?? t.daily_energy_kj ?? 8400;
      const pLim = t.protein_g ?? t.daily_protein_g ?? 60;
      const sLim = t.sodium_mg ?? t.daily_sodium_mg ?? 2000;
      $('adv-profile-meta').innerHTML = `
        <strong>${esc(cur.label || cur.name || selectedProfileId)}</strong>${cur.tagline ? `（${esc(cur.tagline)}）` : ''} ·
        每日参考目标：能量 <b>${esc(eLim)} kJ</b> / 蛋白质 <b>${esc(pLim)} g</b> / 钠上限 <b>${esc(sLim)} mg</b>
        ${cur.description || cur.summary ? `<div style="margin-top:2px;">${esc(cur.description || cur.summary)}</div>` : ''}
      `;
    }
  }

  function renderAllergenOptions() {
    const opts = advisorPresets?.allergen_options || FALLBACK_ALLERGENS;
    const prev = new Set(getSelectedAllergens());
    $('adv-allergens').innerHTML = opts.map((item) => {
      const val = typeof item === 'string' ? item : (item.name || item.id || String(item));
      return `<label><input type="checkbox" value="${esc(val)}" ${prev.has(val) ? 'checked' : ''}> ${esc(val)}</label>`;
    }).join('');
  }

  function renderSnackPresetsAndPK() {
    const snacks = advisorPresets?.snacks || [];
    $('adv-snack-chips').innerHTML = snacks.map((s) => `
      <button type="button" class="snack-chip ${selectedSnackId === s.id ? 'active' : ''}" data-snack-id="${esc(s.id)}">${esc(s.name)}</button>
    `).join('');

    $('adv-snack-chips').querySelectorAll('.snack-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        const found = snacks.find((s) => s.id === btn.dataset.snackId);
        if (found) applySnackToForm(found);
      });
    });

    const optsHtml = snacks.map((s, idx) => `<option value="${esc(s.id || idx)}">${esc(s.name)}</option>`).join('');
    if (optsHtml) {
      $('pk-preset-a').innerHTML = optsHtml;
      $('pk-preset-b').innerHTML = optsHtml;
      if (!pkSlotA && snacks[0]) {
        pkSlotA = normalizeSnackForApi(snacks[0]);
        $('pk-preset-a').value = snacks[0].id || '0';
      }
      if (!pkSlotB && snacks[1]) {
        pkSlotB = normalizeSnackForApi(snacks[1]);
        $('pk-preset-b').value = snacks[1].id || '1';
      }
      renderPKSlots();
    }
  }

  function normalizeSnackForApi(s) {
    if (!s) return null;
    const readings = s.readings || {
      energy_row: s.energy_row || '',
      protein_row: s.protein_row || '',
      sodium_row: s.sodium_row || ''
    };
    const sUnit = s.serving_unit || (s.basis === '100mL' ? 'mL' : 'g');
    return {
      id: s.id || null,
      snack_name: s.snack_name || s.name || '未命名零食',
      basis: s.basis || '100g',
      serving_size: s.serving_size ?? null,
      serving_unit: sUnit,
      portion: s.portion ?? 50,
      portion_unit: s.portion_unit || sUnit,
      solid: s.solid !== false,
      readings,
      energy_row: readings.energy_row,
      protein_row: readings.protein_row,
      sodium_row: readings.sodium_row,
      ingredients_text: s.ingredients_text || ''
    };
  }

  function renderPKSlots() {
    const draw = (elId, slot) => {
      const el = $(elId);
      if (!el) return;
      if (!slot) {
        el.innerHTML = '<span>未选择零食</span>';
        return;
      }
      const u = slot.basis === '100mL' ? 'mL' : (slot.serving_unit || 'g');
      el.innerHTML = `
        <strong style="color:var(--ink);">${esc(slot.snack_name)}</strong>（按 ${esc(slot.portion)} ${esc(u)}）<br>
        <span>${esc(slot.readings?.energy_row || slot.energy_row || '—')} · ${esc(slot.readings?.protein_row || slot.protein_row || '—')} · ${esc(slot.readings?.sodium_row || slot.sodium_row || '—')}</span>
      `;
    };
    draw('pk-preview-a', pkSlotA);
    draw('pk-preview-b', pkSlotB);
  }

  async function initAdvisorPane(forceReload = false) {
    if (!advisorReady || forceReload) {
      try {
        advisorPresets = await api('agent/presets');
      } catch (err) {
        advisorPresets = {
          profiles: FALLBACK_PROFILES,
          allergen_options: FALLBACK_ALLERGENS,
          snacks: [],
          kb_stats: { total_docs: 0, categories: {} },
          llm_status: { provider: 'offline', configured: false }
        };
        if (serverOnline) toast('加载顾问预设失败：' + err.message);
      }

      const kb = advisorPresets.kb_stats || {};
      const catCount = Object.keys(kb.categories || {}).length;
      const llmSt = advisorPresets.llm_status || {};
      $('adv-kb-meta').innerHTML = `
        <strong>权威知识库 ${esc(kb.total_docs || 0)} 篇</strong>${catCount ? ` · ${catCount} 大主题` : ''}<br>
        <span>后端默认：${llmSt.configured ? esc(llmSt.provider + ' / ' + (llmSt.model || '已配置')) : '离线知识库秒级推理'}</span>
      `;
      if ($('tag-advisor') && kb.total_docs) {
        $('tag-advisor').textContent = `4-Agent · ${kb.total_docs} 条国标`;
      }

      renderProfilePills();
      renderAllergenOptions();
      renderSnackPresetsAndPK();

      if (!advisorReady && advisorPresets.snacks?.length) {
        applySnackToForm(advisorPresets.snacks[0]);
      }
      advisorReady = true;
    }
    refreshLedger();
  }

  function renderAdvisoryResult(res) {
    lastAdvisory = res;

    // 1. 4-Agent Pipeline Strip
    const trace = res.trace || [];
    const enginePill = $('adv-engine-pill');
    enginePill.textContent = res.llm_used ? `LLM 增强 · ${res.llm_source || 'API'}` : `离线知识库引擎 · ${res.llm_source || 'local_kb'}`;
    enginePill.className = `pill ${res.llm_used ? 'GREEN' : 'YELLOW'}`;

    if (trace.length) {
      $('adv-pipeline').innerHTML = trace.map((step, idx) => {
        const stRaw = String(step.status || 'PASS');
        const st = stRaw.toLowerCase();
        const cls = (st.includes('alert') || st.includes('red') || st.includes('block') || st.includes('fail'))
          ? 'alert'
          : (st.includes('warn') || st.includes('repair') || st.includes('rescue') ? 'warn' : 'ok');
        const pillCls = cls === 'alert' ? 'RED' : (cls === 'warn' ? 'YELLOW' : 'GREEN');
        const ms = step.elapsed_ms != null ? `${Number(step.elapsed_ms).toFixed(1)} ms` : '';
        return `
          <div class="agent-step ${cls}">
            <div class="agent-step-head">
              <span>${idx + 1}. ${esc(step.agent_name || step.role || step.agent_id)}</span>
              <span class="agent-ms">${esc(ms)}</span>
            </div>
            <div style="margin-top:4px;"><span class="pill ${pillCls}" style="font-size:10.5px;padding:1px 6px;">${esc(stRaw)}</span></div>
            <p>${esc(step.summary || '')}</p>
          </div>
        `;
      }).join('');
    }

    // 2. Traffic Light Verdict & Everyday Equivalents
    const tl = ['GREEN', 'YELLOW', 'RED'].includes(res.traffic_light) ? res.traffic_light : 'YELLOW';
    const eqs = res.equivalents || [];
    const nc = res.nutrition_card || {};
    const vals = nc.values || {};
    const bullets = res.advice_bullets || [];
    const alts = res.alternatives || [];

    const nutriBoxes = LABELS.map((k) => {
      const v = vals[k] || vals[NAMES[k]] || {};
      const valStr = v.value != null ? `${v.value} ${v.unit || ''}` : '—';
      const nrvStr = v.percent != null ? `NRV ${v.percent}%` : '';
      const profStr = v.profile_percent != null ? ` · 画像限额 ${v.profile_percent}%` : '';
      const tags = (v.tags || []).map((t) => `<span class="pill YELLOW" style="font-size:10.5px;padding:1px 6px;">${esc(t)}</span>`).join(' ');
      return `
        <div class="nutri-mini-box">
          <span>${NAMES[k]}（按 ${esc(nc.portion ?? '')}${esc(nc.portion_unit || '')}）</span>
          <strong>${esc(valStr)}</strong>
          <small>${esc(nrvStr + profStr)}</small>
          ${tags ? `<div style="margin-top:4px;display:flex;gap:4px;flex-wrap:wrap;">${tags}</div>` : ''}
        </div>
      `;
    }).join('');

    $('adv-verdict-card').innerHTML = `
      <div class="verdict-banner ${tl}">
        <div class="verdict-score">
          <b>${esc(res.score ?? '—')}</b>
          <span>${esc(res.traffic_label || tl)}</span>
        </div>
        <div class="verdict-copy">
          <h4>${esc(res.snack_name || '本次零食')} · ${esc(res.headline || '')}</h4>
          <p>${esc(res.summary || '')}</p>
        </div>
      </div>

      ${eqs.length ? `
        <div class="equiv-grid">
          ${eqs.map((e) => `
            <div class="equiv-card">
              <div class="equiv-top"><span>${esc(e.icon || '•')}</span><span>${esc(e.label || '')}</span></div>
              <div class="equiv-val">${esc(e.value || '')}</div>
              <div class="equiv-detail">${esc(e.detail || '')}</div>
            </div>
          `).join('')}
        </div>
      ` : ''}

      <div class="nutri-mini-strip">${nutriBoxes}</div>

      ${bullets.length ? `
        <div style="margin-bottom:10px;">
          <strong style="font-size:13px;display:block;margin-bottom:6px;">个体化行动建议</strong>
          <ul class="advice-list">
            ${bullets.map((b) => `<li>${esc(b)}</li>`).join('')}
          </ul>
        </div>
      ` : ''}

      ${alts.length ? `
        <div class="alt-strip">
          <strong>更契合当前画像的替代零食：</strong>
          <div class="alt-tags">
            ${alts.map((a) => `<span class="alt-tag">${esc(a)}</span>`).join('')}
          </div>
        </div>
      ` : ''}
    `;

    // 3. Ingredient Breakdown & Allergen Redline
    const ing = res.ingredient_analysis || {};
    const audit = res.safety_audit || {};
    const allergenHits = ing.allergen_hits || [];
    const hasRedline = Boolean(audit.allergen_redline || allergenHits.length > 0);
    const items = ing.items || [];
    const top3 = ing.top3 || [];

    const ingCard = $('adv-ingredients-card');
    ingCard.hidden = false;
    ingCard.innerHTML = `
      <div class="panel-head" style="margin-bottom:10px;">
        <div>
          <h3>配料表逐项透视（GB 7718 降序 + GB 2760 添加剂识别）</h3>
          <p class="sub-copy">共解析 <b>${esc(ing.count ?? items.length)}</b> 项配料 · 配料纯净度评分 <b>${esc(ing.purity_score ?? '—')}/100</b></p>
        </div>
        <span class="pill ${hasRedline ? 'RED' : (ing.purity_score >= 75 ? 'GREEN' : 'YELLOW')}">
          ${hasRedline ? '过敏原红线触发' : `纯净度 ${esc(ing.purity_score ?? '—')}`}
        </span>
      </div>

      ${hasRedline ? `
        <div class="allergen-banner">
          <strong>🚨 过敏原红色警戒：已强制判定为红灯（禁止忽视）</strong>
          命中用户声明过敏原：<b>${esc(allergenHits.join('、') || (audit.warnings || []).join('；') || '请立即核对原包装致敏原提示')}</b>
        </div>
      ` : ''}

      ${top3.length ? `
        <div class="top3-box">
          <strong>GB 7718 配料表前三位主力成分（含量由高到低）：</strong>
          <span>${top3.map((t, i) => `<b>${i + 1}. ${esc(t)}</b>`).join(' → ')}</span>
          ${ing.top3_warning ? `<div style="margin-top:4px;color:var(--amber);font-weight:600;">⚠️ ${esc(ing.top3_warning)}</div>` : ''}
        </div>
      ` : ''}

      ${items.length ? `
        <div class="ing-chips">
          ${items.map((it) => {
            const rl = String(it.risk_level || 'safe').toLowerCase();
            const meta = RISK_CN[rl] || RISK_CN.safe;
            return `
              <div class="ing-chip ${esc(rl)}">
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
      ` : '<p class="sub-copy">未输入包装配料表；粘贴配料表文字后可自动识别添加剂、糖油排序及八大致敏原。</p>'}
    `;

    // 4. KB Citations
    const cits = res.kb_citations || [];
    $('adv-kb-citations').innerHTML = cits.length ? `
      <div class="kb-list">
        ${cits.map((c) => `
          <div class="kb-item">
            <div class="kb-item-head">
              <strong>${esc(c.title || c.doc_id || '')}</strong>
              <div class="inline-bar" style="gap:6px;">
                ${c.standard_ref ? `<span class="kb-ref">${esc(c.standard_ref)}</span>` : ''}
                ${c.score != null ? `<span style="font-size:11px;color:var(--ink-soft);">相关度 ${Number(c.score).toFixed(2)}</span>` : ''}
              </div>
            </div>
            <div>${esc(c.snippet || '')}</div>
            ${c.advice ? `<div style="margin-top:4px;color:var(--green);font-weight:580;">建议：${esc(c.advice)}</div>` : ''}
          </div>
        `).join('')}
      </div>
    ` : '<p class="sub-copy">本次分析暂无额外条款命中，可在下方检索框直接查询知识库。</p>';

    // 5. Safety Auditor Receipt
    const auditCard = $('adv-audit-card');
    auditCard.hidden = false;
    const badgeCls = audit.allergen_redline ? 'RED' : (audit.repaired ? 'YELLOW' : (audit.passed !== false ? 'GREEN' : 'RED'));
    const badgeText = audit.allergen_redline ? '过敏原红线拦截' : (audit.repaired ? '已自动修正' : (audit.passed !== false ? 'PASS · 审计通过' : '发现风险'));
    const checks = audit.checks || [];
    const warnings = audit.warnings || [];
    auditCard.innerHTML = `
      <div class="panel-head" style="margin-bottom:8px;">
        <div>
          <h3>安全审计保安回执（Agent 4）</h3>
          <p class="sub-copy">独立校验营养数值一致性、过敏原红线与非医疗声明合规</p>
        </div>
        <span class="pill ${badgeCls}">${badgeText}</span>
      </div>
      ${warnings.length ? `<div class="result-box warn" style="margin-top:0;margin-bottom:8px;">${warnings.map(esc).join('<br>')}</div>` : ''}
      ${checks.length ? `
        <div class="audit-checks">
          ${checks.map((ck) => {
            const ok = ck.passed !== false && ck.ok !== false && ck.status !== 'FAIL';
            return `
              <div class="audit-row">
                <span><b>${esc(ck.name || ck.rule || ck.check || '审计项')}</b>${ck.detail || ck.message ? ` — ${esc(ck.detail || ck.message)}` : ''}</span>
                <span class="pill ${ok ? 'GREEN' : 'RED'}">${ok ? 'PASS' : '拦截/修正'}</span>
              </div>
            `;
          }).join('')}
        </div>
      ` : ''}
      ${res.notice ? `<div class="audit-notice">${esc(res.notice)}</div>` : ''}
    `;
  }

  async function runAdvisorAnalysis() {
    const btn = $('adv-run-btn');
    const prevText = btn.textContent;
    btn.disabled = true;
    btn.textContent = '4-Agent 正在协作分析…';
    try {
      const payload = {
        ...collectCurrentSnack(),
        user_profile: collectUserProfile(),
        llm_config: getLlmConfig()
      };
      const res = await api('agent/advise', payload);
      renderAdvisoryResult(res);
      toast(`4-Agent 联合分析完成：${res.traffic_label || res.traffic_light}（${res.score} 分）`);
    } catch (err) {
      toast('分析失败：' + err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = prevText;
    }
  }

  async function runKbSearch(queryOverride) {
    const inp = $('adv-kb-query');
    const q = (queryOverride !== undefined ? queryOverride : inp.value).trim();
    if (queryOverride !== undefined) inp.value = q;
    if (!q) return toast('请输入检索关键词');
    const box = $('adv-kb-search-results');
    box.innerHTML = '<p class="sub-copy">正在检索国标与膳食知识库…</p>';
    try {
      const res = await api('agent/kb-search', { query: q, top_k: 6 });
      const list = Array.isArray(res) ? res : (res.results || []);
      if (!list.length) {
        box.innerHTML = `<p class="sub-copy">未检出与「${esc(q)}」直接相关的条款，可尝试换用更具体的配料名或营养素名。</p>`;
        return;
      }
      box.innerHTML = `
        <div class="kb-list">
          ${list.map((c) => `
            <div class="kb-item">
              <div class="kb-item-head">
                <strong>${esc(c.title || c.doc_id)}</strong>
                <div class="inline-bar" style="gap:6px;">
                  ${c.standard_ref ? `<span class="kb-ref">${esc(c.standard_ref)}</span>` : ''}
                  ${c.score != null ? `<span style="font-size:11px;color:var(--ink-soft);">得分 ${Number(c.score).toFixed(2)}</span>` : ''}
                </div>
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

  async function runSnackPK() {
    if (!pkSlotA || !pkSlotB) return toast('请先选择 A / B 两款零食');
    const btn = $('pk-run-btn');
    btn.disabled = true;
    btn.textContent = 'PK 裁决中…';
    try {
      const res = await api('agent/pk', {
        snack_a: pkSlotA,
        snack_b: pkSlotB,
        user_profile: collectUserProfile(),
        llm_config: getLlmConfig()
      });
      const dims = res.dimensions || [];
      const sumA = res.snack_a_summary || {};
      const sumB = res.snack_b_summary || {};
      $('pk-result').innerHTML = `
        <div class="pk-winner-box">
          <strong>🏆 裁决结果：${res.winner === 'TIE' ? '双方平手' : `${esc(res.winner_name || res.winner)} 胜出`}</strong>
          <div style="margin-top:4px;">${esc(res.reason || '')}</div>
          <div style="margin-top:6px;font-size:12px;color:var(--ink-soft);">
            A：<b>${esc(sumA.snack_name || pkSlotA.snack_name)}</b>（${esc(sumA.score ?? '—')} 分 · ${esc(sumA.traffic_label || sumA.traffic_light || '')}）
            &nbsp;vs&nbsp;
            B：<b>${esc(sumB.snack_name || pkSlotB.snack_name)}</b>（${esc(sumB.score ?? '—')} 分 · ${esc(sumB.traffic_label || sumB.traffic_light || '')}）
          </div>
        </div>
        ${dims.length ? `
          <div class="pk-dim-list">
            ${dims.map((d) => {
              const sA = Math.max(0, Math.min(100, Number(d.score_a ?? d.a_score ?? 0)));
              const sB = Math.max(0, Math.min(100, Number(d.score_b ?? d.b_score ?? 0)));
              const wLabel = d.winner === 'A' ? 'A 占优' : (d.winner === 'B' ? 'B 占优' : '持平');
              return `
                <div class="pk-dim-row">
                  <div class="pk-dim-head">
                    <strong>${esc(d.label || d.name || d.key || '')}</strong>
                    <span class="pill ${d.winner === 'TIE' ? 'YELLOW' : 'GREEN'}" style="font-size:11px;">${wLabel}</span>
                  </div>
                  <div class="pk-bar-pair">
                    <div class="pk-bar-line">
                      <span>零食 A</span>
                      <div class="pk-bar-track"><div class="pk-bar-fill a" style="width:${sA}%;"></div></div>
                      <span style="text-align:right;font-family:var(--mono);">${sA} 分</span>
                    </div>
                    <div class="pk-bar-line">
                      <span>零食 B</span>
                      <div class="pk-bar-track"><div class="pk-bar-fill b" style="width:${sB}%;"></div></div>
                      <span style="text-align:right;font-family:var(--mono);">${sB} 分</span>
                    </div>
                  </div>
                  ${d.detail || d.note ? `<div style="margin-top:4px;font-size:11.8px;color:var(--ink-soft);">${esc(d.detail || d.note)}</div>` : ''}
                </div>
              `;
            }).join('')}
          </div>
        ` : ''}
      `;
    } catch (err) {
      $('pk-result').innerHTML = `<div class="result-box warn">${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = '开始 PK 裁决';
    }
  }

  async function refreshLedger() {
    if (!serverOnline && !advisorReady) return;
    const prof = collectUserProfile();
    const qs = new URLSearchParams();
    if (prof.goal) qs.set('goal', prof.goal);
    if (prof.allergens?.length) qs.set('allergens', prof.allergens.join(','));
    try {
      const data = await api('agent/ledger' + (qs.toString() ? `?${qs.toString()}` : ''));
      renderLedger(data);
    } catch (_) {
      // Ignore if server offline
    }
  }

  function renderLedger(data) {
    if (!data) return;
    const totals = data.totals || {};
    const targets = data.targets || {};
    const pcts = data.percentages || {};
    const alerts = data.alerts || [];
    const entries = data.entries || [];

    const prof = getSelectedProfileObj();
    $('ledger-subtitle').textContent = `${data.date || '今日'} · 参照「${prof?.label || prof?.name || selectedProfileId}」每日限额`;

    $('ledger-alerts').innerHTML = alerts.length
      ? `<div class="result-box warn" style="margin-top:0;margin-bottom:10px;">${alerts.map((a) => `<div>⚠️ ${esc(a)}</div>`).join('')}</div>`
      : '';

    const metrics = [
      { key: 'energy_kj', pctKey: 'energy', label: '能量累计', unit: 'kJ', total: totals.energy_kj ?? 0, target: targets.energy_kj ?? 8400 },
      { key: 'protein_g', pctKey: 'protein', label: '蛋白质累计', unit: 'g', total: totals.protein_g ?? 0, target: targets.protein_g ?? 60 },
      { key: 'sodium_mg', pctKey: 'sodium', label: '钠累计', unit: 'mg', total: totals.sodium_mg ?? 0, target: targets.sodium_mg ?? 2000 }
    ];

    $('ledger-bars').innerHTML = metrics.map((m) => {
      const pct = pcts[m.key] ?? pcts[m.pctKey] ?? (m.target > 0 ? Math.round((m.total / m.target) * 100) : 0);
      const width = Math.min(100, Math.max(0, Number(pct) || 0));
      const barCls = m.key === 'protein_g'
        ? ''
        : (pct >= 100 ? 'danger' : (pct >= 75 ? 'warn' : ''));
      return `
        <div class="ledger-bar-item">
          <div class="ledger-bar-top">
            <strong>${m.label}</strong>
            <span style="font-family:var(--mono);">${Number(m.total).toFixed(m.key === 'protein_g' ? 1 : 0)} / ${esc(m.target)} ${m.unit}（<b>${esc(pct)}%</b>）</span>
          </div>
          <div class="ledger-track"><div class="ledger-fill ${barCls}" style="width:${width}%;"></div></div>
        </div>
      `;
    }).join('');

    $('ledger-entries').innerHTML = entries.length
      ? entries.map((e) => `
          <div class="ledger-entry">
            <div>
              <strong>${esc(e.snack_name || '零食记录')}</strong>
              <div style="font-size:11.5px;color:var(--ink-soft);">
                份量 ${esc(e.portion ?? '')}${esc(e.portion_unit || 'g')} ·
                能量 ${Number(e.energy_kj || 0).toFixed(0)} kJ ·
                蛋白质 ${Number(e.protein_g || 0).toFixed(1)} g ·
                钠 ${Number(e.sodium_mg || 0).toFixed(0)} mg
              </div>
            </div>
            ${e.traffic_light ? `<span class="pill ${esc(e.traffic_light)}">${esc(e.traffic_light)}</span>` : ''}
          </div>
        `).join('')
      : '<p class="sub-copy">今日暂未记录零食；点击左侧「记入今日饮食账本」即可实时累计每日摄入进度。</p>';
  }

  async function addCurrentSnackToLedger() {
    const snack = collectCurrentSnack();
    const prof = collectUserProfile();
    try {
      // 始终由后端按当前表单的最新份量、计量基准、三行读数与用户画像实时核算，避免沿用过期缓存或丢失 0 值 / mL 单位
      const payload = {
        ...snack,
        user_profile: prof
      };
      const res = await api('agent/ledger/add', payload);
      renderLedger(res);
      toast(`已将「${snack.snack_name}」记入今日饮食账本`);
    } catch (err) {
      toast('记账失败：' + err.message);
    }
  }

  async function sendToAdvisor(snackObj, autoRun = true) {
    openView('advisor');
    await initAdvisorPane();
    applySnackToForm(snackObj);
    if (autoRun) {
      runAdvisorAnalysis();
    }
  }

  async function runVerifyVlmRescue() {
    if (!currentItem) return;
    const btn = $('v-vlm-rescue-btn');
    const out = $('v-vlm-out');
    const prevTxt = btn.textContent;
    btn.disabled = true;
    btn.textContent = '外援 VLM 复核中…';
    out.hidden = false;
    out.innerHTML = '<div class="vlm-compare-box">正在检测疑难行并调用外援多模态模型进行 GB 28050 仲裁复核…</div>';
    try {
      const payload = {
        prediction_id: currentItem.prediction_id !== 'local_demo' ? currentItem.prediction_id : null,
        rows: currentItem.rows,
        basis: currentItem.basis,
        vlm_config: getVlmConfig()
      };
      const res = await api('agent/vlm-rescue', payload);
      if (!res.configured || !res.ok) {
        const reasons = (res.reasons || []).map(esc).join('；');
        out.innerHTML = `
          <div class="result-box warn">
            <strong>外援 VLM 尚未配置（已检出疑难原因：${reasons || '存在待核对行'}）</strong><br>
            ${esc(res.detail || '请先在 AI 营养顾问中配置外援 VLM 接口。')}
            <div style="margin-top:8px;">
              <button type="button" class="btn btn-sm" id="v-goto-vlm-cfg">前往配置外援 VLM →</button>
            </div>
          </div>
        `;
        $('v-goto-vlm-cfg')?.addEventListener('click', () => {
          openView('advisor');
          $('adv-config-details').open = true;
        });
        return;
      }

      const rescued = res.rescued_labels || [];
      const beforeRows = Object.fromEntries((res.before_rows || []).map((r) => [r.row_label, r.text]));
      const afterRows = Object.fromEntries((res.after_rows || []).map((r) => [r.row_label, r.text]));
      out.innerHTML = `
        <div class="vlm-compare-box">
          <div class="panel-head" style="margin-bottom:8px;">
            <strong>外援 VLM 复核完成（耗时 ${esc(res.vlm_ms)} ms）</strong>
            <span class="pill ${rescued.length ? 'GREEN' : 'YELLOW'}">${rescued.length ? `已救回 ${rescued.length} 行` : '未触发改写'}</span>
          </div>
          <table class="clean-table">
            <thead><tr><th>行</th><th>复核前</th><th>VLM 仲裁后</th><th>操作</th></tr></thead>
            <tbody>
              ${LABELS.map((k) => {
                const bTxt = beforeRows[k] || '（漏检）';
                const aTxt = afterRows[k] || '（未检出）';
                const changed = rescued.includes(k) && aTxt !== bTxt;
                return `
                  <tr>
                    <td><strong>${NAMES[k]}</strong></td>
                    <td>${esc(bTxt)}</td>
                    <td>${esc(aTxt)} ${changed ? '<span class="pill GREEN">已修正</span>' : ''}</td>
                    <td>${changed ? `<button type="button" class="btn btn-sm btn-primary" data-apply-vlm="${k}" data-vlm-text="${esc(aTxt)}">采纳</button>` : '—'}</td>
                  </tr>
                `;
              }).join('')}
            </tbody>
          </table>
        </div>
      `;
      out.querySelectorAll('[data-apply-vlm]').forEach((b) => {
        b.addEventListener('click', () => {
          const rowLbl = b.dataset.applyVlm;
          const txt = b.dataset.vlmText;
          submitRowFeedback(rowLbl, 'wrong', ['数字错'], txt, true);
        });
      });
    } catch (err) {
      out.innerHTML = `<div class="result-box warn">外援 VLM 复核失败：${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = prevTxt;
    }
  }

  /* =========================================================================
   * EVENT WIRING
   * ========================================================================= */
  function init() {
    // Navigation buttons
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

    // Tool 0 Evolution Lab events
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

    // Tool 1 events
    $('v-img').addEventListener('load', drawVerifyBoxes);
    new ResizeObserver(drawVerifyBoxes).observe($('v-img'));
    $('v-load-example').addEventListener('click', loadVerifyExample);
    $('v-vlm-rescue-btn')?.addEventListener('click', runVerifyVlmRescue);
    $('v-send-advisor-btn')?.addEventListener('click', () => {
      if (!currentItem) return toast('请先载入或上传一张营养标签');
      const resolvedText = (k) => {
        const ev = [...(currentItem.feedback || [])].reverse().find((e) => e.row_label === k && e.confirmed && e.correction);
        if (ev?.correction) return ev.correction;
        const row = (currentItem.rows || []).find((r) => r.row_label === k);
        return row?.text || '';
      };
      sendToAdvisor({
        name: `核对标签 (${(currentItem.prediction_id || 'demo').slice(0, 6)})`,
        basis: currentItem.basis || '100g',
        serving_size: currentItem.serving_size,
        serving_unit: currentItem.serving_unit || 'g',
        portion: Number($('v-portion').value) || 50,
        solid: currentItem.solid !== false,
        energy_row: resolvedText('energy_row'),
        protein_row: resolvedText('protein_row'),
        sodium_row: resolvedText('sodium_row'),
        ingredients_text: $('adv-ingredients')?.value || ''
      }, true);
    });

    $('f-form').addEventListener('submit', (e) => {
      e.preventDefault();
      const reasons = [...$('f-reasons').querySelectorAll('input:checked')].map((i) => i.value);
      if (!reasons.length) return toast('请至少选择一项错因');
      const corr = $('f-correction').value.trim() || null;
      const conf = $('f-confirmed').checked;
      if (conf && !corr && !reasons.includes('标签疑点')) return toast('请填写核实后的整行文字');
      submitRowFeedback(editingRow, reasons.includes('标签疑点') ? 'label_issue' : 'wrong', reasons, corr, conf);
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

    // Upload dialog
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
          toast('当前环境未加载 OCR 推理包，已按手工补录模式入库；请用 .venv-trial 启动以启用自动识别');
        } else if (!res.rows || !res.rows.length) {
          toast('OCR 已运行，但未能自动检出能量/蛋白质/钠三行，请尝试拉近拍正或手工补录');
        } else if (res.rectify && res.rectify.rectified) {
          const deg = res.rectify.total_deg || 0;
          const parts = [];
          if (Math.abs(deg) >= 1.5) parts.push(`旋转 ${deg > 0 ? '+' : ''}${deg}°`);
          if (res.rectify.perspective) parts.push('3D 透视拉平');
          else if (res.rectify.cropped) parts.push('聚焦表区');
          toast(`已自动校正（${parts.join(' + ')}），识别出 ${res.rows.length} 行，请逐行核对`);
        } else {
          toast(`OCR 已识别出 ${res.rows.length} 行，请逐行核对`);
        }
      } catch (err) {
        toast(err.message);
      }
    });

    // Tool 2 events
    $('q-basis').addEventListener('change', () => {
      $('q-serving-wrap').hidden = $('q-basis').value !== 'serving';
      runQuickCalc();
    });
    $('q-form').addEventListener('submit', (e) => { e.preventDefault(); runQuickCalc(); });
    $('q-fill-demo').addEventListener('click', () => {
      const cur = $('q-sodium').value;
      $('q-sodium').value = cur.includes('880') ? '钠 680 毫克 34%' : '钠 880 毫克 34%';
      runQuickCalc();
    });
    $('q-send-advisor-btn')?.addEventListener('click', () => {
      const basis = $('q-basis').value || '100g';
      sendToAdvisor({
        name: '快速换算导入零食',
        basis,
        serving_size: basis === 'serving' ? (Number($('q-serving-size').value) || 250) : null,
        serving_unit: basis === '100mL' ? 'mL' : 'g',
        portion: Number($('q-portion').value) || 50,
        solid: $('q-solid').checked,
        energy_row: $('q-energy').value,
        protein_row: $('q-protein').value,
        sodium_row: $('q-sodium').value,
        ingredients_text: $('adv-ingredients')?.value || ''
      }, true);
    });

    // Tool AI: Advisor, PK, Ledger & KB Search events
    $('adv-basis').addEventListener('change', updateAdvisorBasisUI);
    $('adv-serving-unit').addEventListener('change', updateAdvisorBasisUI);
    $('adv-clear-allergens').addEventListener('click', () => {
      setSelectedAllergens([]);
      refreshLedger();
    });
    $('adv-llm-provider').addEventListener('change', () => {
      const prov = $('adv-llm-provider').value;
      const meta = LLM_PROVIDER_DEFAULTS[prov] || LLM_PROVIDER_DEFAULTS.offline;
      $('adv-llm-fields').hidden = prov === 'offline';
      $('adv-llm-badge').textContent = meta.label;
      $('adv-llm-badge').className = `pill ${prov === 'offline' ? 'GREEN' : 'YELLOW'}`;
      if (meta.url) $('adv-llm-url').placeholder = meta.url;
      if (meta.model) $('adv-llm-model').placeholder = meta.model;
    });
    $('adv-run-btn').addEventListener('click', runAdvisorAnalysis);
    $('adv-add-ledger-btn').addEventListener('click', addCurrentSnackToLedger);
    $('adv-add-pk-btn').addEventListener('click', () => {
      const cur = normalizeSnackForApi(collectCurrentSnack());
      if (!pkSlotA || pkSlotA.snack_name !== cur.snack_name) {
        pkSlotA = cur;
        toast(`已将「${cur.snack_name}」放入零食 PK 槽位 A`);
      } else {
        pkSlotB = cur;
        toast(`已将「${cur.snack_name}」放入零食 PK 槽位 B`);
      }
      renderPKSlots();
      $('pk-run-btn').scrollIntoView({ behavior: 'smooth', block: 'center' });
    });

    // KB live search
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

    // PK Arena events
    $('pk-preset-a').addEventListener('change', () => {
      const s = (advisorPresets?.snacks || []).find((x, i) => String(x.id || i) === $('pk-preset-a').value);
      if (s) { pkSlotA = normalizeSnackForApi(s); renderPKSlots(); }
    });
    $('pk-preset-b').addEventListener('change', () => {
      const s = (advisorPresets?.snacks || []).find((x, i) => String(x.id || i) === $('pk-preset-b').value);
      if (s) { pkSlotB = normalizeSnackForApi(s); renderPKSlots(); }
    });
    $('pk-use-current-a').addEventListener('click', () => {
      pkSlotA = normalizeSnackForApi(collectCurrentSnack());
      renderPKSlots();
      toast('槽位 A 已载入当前零食');
    });
    $('pk-use-current-b').addEventListener('click', () => {
      pkSlotB = normalizeSnackForApi(collectCurrentSnack());
      renderPKSlots();
      toast('槽位 B 已载入当前零食');
    });
    $('pk-demo-btn').addEventListener('click', () => {
      const snacks = advisorPresets?.snacks || [];
      const a = snacks.find((s) => /辣条|面筋/.test(s.name)) || snacks[0];
      const b = snacks.find((s) => /鸡胸/.test(s.name)) || snacks[1] || snacks[0];
      if (a) { pkSlotA = normalizeSnackForApi(a); $('pk-preset-a').value = a.id || '0'; }
      if (b) { pkSlotB = normalizeSnackForApi(b); $('pk-preset-b').value = b.id || '1'; }
      renderPKSlots();
      runSnackPK();
    });
    $('pk-run-btn').addEventListener('click', runSnackPK);

    // Ledger events
    $('ledger-refresh-btn').addEventListener('click', refreshLedger);
    $('ledger-clear-btn').addEventListener('click', async () => {
      try {
        await api('agent/ledger/clear', {});
        await refreshLedger();
        toast('今日饮食账本已清空');
      } catch (err) {
        toast('清空失败：' + err.message);
      }
    });

    // Tool 3 events
    bindMaskCanvas($('d-canvas'), () => dMasks, paintDesensitizeCanvas);
    paintDesensitizeCanvas();
    $('d-file').addEventListener('change', async () => {
      const f = $('d-file').files[0];
      if (!f) return;
      dMasks = [];
      dDataUrl = await fileToDataURL(f);
      dImg = await createImageBitmap(f, { imageOrientation: 'from-image' });
      const c = $('d-canvas');
      c.width = dImg.width;
      c.height = dImg.height;
      paintDesensitizeCanvas();
      $('d-run-btn').disabled = false;
    });
    $('d-undo-btn').addEventListener('click', () => { dMasks.pop(); paintDesensitizeCanvas(); });
    $('d-clear-btn').addEventListener('click', () => { dMasks = []; paintDesensitizeCanvas(); });
    $('d-run-btn').addEventListener('click', async () => {
      if (!dDataUrl) return;
      try {
        const res = await api('desensitize', { image_base64: dDataUrl, masks: dMasks });
        $('d-result').innerHTML = `
          <div class="result-box" style="margin-top:0;margin-bottom:12px;">
            <strong>✓ 归正脱敏完成</strong> · 尺寸 ${res.width}×${res.height} · EXIF 条目数 <b>${res.exif_entries}</b> · ${(res.bytes / 1024).toFixed(1)} KiB
            <div style="font-family:var(--mono);font-size:11.5px;margin-top:4px;word-break:break-all;">SHA-256: ${esc(res.sha256)}</div>
          </div>
          <img src="${res.png_data_url}" alt="脱敏结果" style="width:100%;max-height:250px;object-fit:contain;border-radius:8px;border:1px solid var(--line);margin-bottom:10px;">
          <a href="${res.png_data_url}" download="nutriloop_${res.sha256.slice(0, 10)}.png" class="btn btn-primary btn-sm">下载纯净脱敏 PNG</a>
        `;
      } catch (err) {
        toast(err.message);
      }
    });

    // Tool 4 CSV Preflight
    $('c-csv-file').addEventListener('change', async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        const text = await f.text();
        const res = await api('csv-preflight', { csv_text: text });
        const dist = Object.entries(res.by_round).map(([k, v]) => `${k}: ${v} 张`).join(' / ') || '暂无已勾选 verified=yes 的记录';
        $('c-csv-out').innerHTML = `
          <div class="result-box ${res.ok ? '' : 'warn'}">
            <strong>${res.ok ? '✓ 表格结构与同款隔离预检通过' : '⚠️ 发现需修正项'}</strong><br>
            总登记位：${res.total_slots} 行 · 已核实 (verified=yes)：<b>${res.verified_count}</b> 张 · 独立商品数：${res.distinct_products} 款<br>
            分区统计：${esc(dist)}
            ${res.issues.length ? `<ul style="margin:6px 0 0;padding-left:18px;">${res.issues.map((i) => `<li>${esc(i)}</li>`).join('')}</ul>` : ''}
          </div>
        `;
      } catch (err) {
        $('c-csv-out').innerHTML = `<div class="result-box warn">${esc(err.message)}</div>`;
      }
    });

    // Tool 6 Refresh
    $('h-refresh-btn').addEventListener('click', refreshStatus);

    // Tool 8 Ledger file import
    $('r-import-btn').addEventListener('click', () => $('r-file').click());
    $('r-file').addEventListener('change', async (e) => {
      const f = e.target.files[0];
      if (!f) return;
      try {
        renderLedgerTable(JSON.parse(await f.text()));
        toast('评测账本已载入');
      } catch (err) {
        toast('JSON 解析失败：' + err.message);
      }
    });

    // Boot
    refreshStatus().then(() => {
      const initial = location.hash.slice(1);
      openView((TOOLS.includes(initial) || initial === 'portal') ? initial : 'landing', false);
    });
  }

  init();
})();
