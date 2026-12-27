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
  const TOOLS = ['evolution', 'verify', 'calc', 'desensitize', 'collect', 'blind', 'queue', 'assets', 'report'];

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
      const fillSel = (el, val) => {
        el.innerHTML = versions.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join('');
        if (versions.includes(val)) el.value = val;
      };
      fillSel($('evo-deploy-select'), evoData.deploy?.current || 'R3_feedback');
      fillSel($('evo-left-model'), 'R0');
      fillSel($('evo-right-model'), 'R3_feedback');
      renderEvoDeploy();
      renderEvoRepro();
      applyEvoFilter('star');
    } else {
      renderEvoDeploy();
      renderEvoCompare();
    }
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
