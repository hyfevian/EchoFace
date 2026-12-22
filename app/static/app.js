/* global fetch, XMLHttpRequest, localStorage, document, window, Blob, URL */
(() => {
  'use strict';

  /* ────────────────────────── 基础工具 ────────────────────────── */
  const $ = (id) => document.getElementById(id);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const LS_THEME = 'echoface.theme';
  const LS_FORM = 'echoface.form.v1';

  const state = {
    overview: null,
    env: null,
    job: null,
    jobId: '',
    jobSeq: 0,
    logs: [],
    logSeq: 0,
    activeTab: 'env',
    metrics: null,
    compare: null,
    gpu: null,
    lastInferOutput: '',
    lastStatus: '',
    chartData: {},
    form: {},
    busy: false,
  };

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[c]));
  }
  const basename = (p) => String(p || '').split(/[\\/]/).pop();
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function fmtNum(v, digits = 4) {
    if (v == null || Number.isNaN(Number(v))) return '—';
    const n = Number(v);
    if (n !== 0 && Math.abs(n) < 1e-3) return n.toExponential(2);
    return n.toFixed(digits);
  }
  function fmtInt(v) {
    if (v == null || v === '') return '—';
    return Number(v).toLocaleString('en-US');
  }
  function fmtDur(sec) {
    if (sec == null || !isFinite(sec) || sec <= 0) return '—';
    sec = Math.round(sec);
    if (sec < 60) return `${sec}s`;
    const m = Math.floor(sec / 60), s = sec % 60;
    if (m < 60) return `${m}m ${String(s).padStart(2, '0')}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${String(m % 60).padStart(2, '0')}m`;
  }
  function fmtMB(mb) {
    if (mb == null || !isFinite(mb)) return '—';
    return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;
  }
  function pct(v) { return `${clamp(Number(v) || 0, 0, 100).toFixed(1)}%`; }
  function debounce(fn, ms) {
    let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  }

  async function api(url, opts) {
    const r = await fetch(url, opts);
    let data = null;
    try { data = await r.json(); } catch (_) { /* ignore */ }
    if (!r.ok || (data && data.ok === false)) {
      const msg = (data && data.error) || `HTTP ${r.status}`;
      throw new Error(msg);
    }
    return data || {};
  }
  const postJSON = (url, body) => api(url, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });

  function toast(msg, type = 'info', ms = 4200) {
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = msg;
    $('toast-wrap').appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; el.style.transform = 'translateY(6px)'; }, ms - 260);
    setTimeout(() => el.remove(), ms);
  }

  /* ────────────────────────── 主题 ────────────────────────── */
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(LS_THEME, theme);
    const use = $('theme-btn')?.querySelector('use');
    if (use) use.setAttribute('href', theme === 'dark' ? '#i-sun' : '#i-moon');
    state.chartLegend = { loss: {}, aux: {}, temp: {}, lr: {} };
    document.querySelectorAll('.legend').forEach((el) => { el.dataset.built = ''; });
    if (state.chartData) requestAnimationFrame(drawAllCharts);
  }
  function toggleTheme() {
    applyTheme(document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
  }

  /* ────────────────────────── 标签页 / 步骤 ────────────────────────── */
  function switchTab(name, updateHash = true) {
    state.activeTab = name;
    $$('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === `tab-${name}`));
    $$('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    $$('.step').forEach((s) => s.classList.toggle('active', s.id === `step-${name}`));
    if (updateHash && location.hash !== `#${name}`) {
      history.replaceState(null, '', `#${name}`);
    }
    if (name === 'env' && !state.env) runEnvCheck(false);
    if (name === 'prep') renderDatasetInspector();
    if (name === 'train') {
      if (!state.metrics && $('hist-run')?.value && state.job?.status !== 'running') loadHistory(false);
      else if (state.metrics) drawAllCharts();
      renderTrainMonitor(state.job);
    }
    if (name === 'infer') { renderRecentResults(); renderInferMonitor(state.job); }
    requestAnimationFrame(() => { Object.values(state.chartData).forEach((g) => { if (g) drawChart(g.id); }); });
  }

  function renderSteps() {
    const hasDs = !!(state.overview?.assets?.datasets || []).length;
    const hasRun = !!(state.overview?.assets?.checkpoints || []).length;
    const hasOut = !!(state.overview?.assets?.results || []).length;
    const running = state.job?.status === 'running' ? state.job.kind : '';
    const set = (id, active, done, label) => {
      const el = $(`step-${id}`);
      if (!el) return;
      el.classList.toggle('running', running === id);
      el.classList.toggle('done', done && !running);
      const st = $(`step-state-${id}`);
      if (st && label) st.textContent = label;
    };
    if (state.env) {
      const s = state.env.summary || {};
      set('env', running === 'env', (s.fail || 0) === 0,
        (s.fail || 0) === 0 ? '依赖与模型就绪' : `${s.fail} 项失败 / ${s.warn} 项警告`);
      $('tile-env').textContent = (s.fail || 0) === 0 ? (s.warn ? `${s.warn} 项警告` : '全部通过') : `${s.fail} 项失败`;
      $('tile-env').className = `v ${(s.fail || 0) === 0 ? (s.warn ? 'warn' : 'ok') : 'bad'}`;
    }
    set('prep', running === 'preprocess', hasDs, hasDs ? `${state.overview.assets.datasets.length} 个数据集` : '视频 → 25fps 数据集');
    set('train', running === 'train', hasRun, hasRun ? `${state.overview.assets.checkpoints.length} 个运行` : '实时 loss / 显存');
    set('infer', running === 'infer', hasOut, hasOut ? `${state.overview.assets.results.length} 条成片` : '音频驱动成片');

    const kindName = { preprocess: '预处理', train: '训练', infer: '推理' };
    if (state.job && state.job.status === 'running') {
      $('tile-job').textContent = kindName[state.job.kind] || state.job.kind;
      $('tile-job').className = 'v ok';
    } else if (state.job) {
      $('tile-job').textContent = state.job.status === 'completed' ? '已完成' :
        (state.job.status === 'error' ? '出错' : '已停止');
      $('tile-job').className = `v ${state.job.status === 'completed' ? 'ok' : (state.job.status === 'error' ? 'bad' : '')}`;
    } else {
      $('tile-job').textContent = '空闲';
      $('tile-job').className = 'v';
    }
  }

  /* ────────────────────────── 表单持久化 ────────────────────────── */
  const PERSIST_IDS = [
    'prep-video-path', 'prep-name', 'prep-crop', 'prep-scale', 'prep-maxframes',
    'prep-skip-frames', 'prep-skip-audio', 'prep-skip-landmarks', 'prep-no-crops', 'prep-overwrite',
    'tr-name', 'tr-epochs', 'tr-bs', 'tr-lr', 'tr-workers', 'tr-ema', 'tr-save',
    'tr-mouth', 'tr-temp', 'tr-temp-mouth', 'tr-percep', 'tr-sample', 'tr-close',
    'inf-source-path', 'inf-audio-path', 'inf-ref', 'inf-blend', 'inf-encoder',
    'inf-color', 'inf-sharpen', 'inf-detail', 'inf-width', 'inf-maxframes', 'inf-crf',
    'log-level', 'log-q',
  ];
  function saveForm() {
    const data = {};
    PERSIST_IDS.forEach((id) => {
      const el = $(id); if (!el) return;
      data[id] = el.type === 'checkbox' ? el.checked : el.value;
    });
    data['prep-variant'] = getVariant('prep');
    data['tr-variant'] = getVariant('tr');
    data['inf-variant'] = getVariant('inf');
    localStorage.setItem(LS_FORM, JSON.stringify(data));
  }
  function loadForm() {
    let data = {};
    try { data = JSON.parse(localStorage.getItem(LS_FORM) || '{}'); } catch (_) { data = {}; }
    state.form = data;
    PERSIST_IDS.forEach((id) => {
      const el = $(id); if (!el || !(id in data)) return;
      if (el.type === 'checkbox') el.checked = !!data[id];
      else el.value = data[id];
    });
    ['prep', 'tr', 'inf'].forEach((p) => {
      if (data[`${p}-variant`]) setVariant(p, data[`${p}-variant`], false);
    });
  }
  function bindPersist() {
    PERSIST_IDS.forEach((id) => {
      const el = $(id); if (!el) return;
      el.addEventListener('change', saveForm);
      if (el.tagName === 'INPUT' && el.type === 'text') el.addEventListener('input', debounce(saveForm, 300));
    });
  }

  /* ────────────────────────── 分辨率分段控件 ────────────────────────── */
  function getVariant(prefix) {
    const el = document.querySelector(`input[name="${prefix}-variant"]:checked`);
    return el ? el.value : '328';
  }
  function setVariant(prefix, value, notify = true) {
    $$(`#${prefix}-variant-seg .seg-item`).forEach((item) => {
      const radio = item.querySelector('input');
      const on = radio.value === value;
      radio.checked = on;
      item.classList.toggle('checked', on);
    });
    if (notify) {
      if (prefix === 'prep') updatePrepVariantUI();
      if (prefix === 'tr') applyTrainDefaults(value);
      if (prefix === 'inf') { updateInferVariant(); onInferSelectionChange(); }
    }
  }
  function bindVariantSegs() {
    ['prep', 'tr', 'inf'].forEach((prefix) => {
      $$(`#${prefix}-variant-seg .seg-item`).forEach((item) => {
        item.addEventListener('click', (e) => {
          e.preventDefault();
          setVariant(prefix, item.dataset.variant);
          saveForm();
        });
      });
    });
  }
  function updatePrepVariantUI() {
    const v = getVariant('prep');
    $('prep-crop-wrap').style.display = v === '328' ? '' : 'none';
  }

  /* ────────────────────────── 总览刷新 ────────────────────────── */
  async function refreshOverview(force = false) {
    try {
      const d = await api('/api/overview');
      state.overview = d;
      if (d.gpu) { state.gpu = d.gpu; renderGpu(d.gpu); }
      fillAllSelects();
      renderSteps();
      renderRecentResults();
      if (state.activeTab === 'prep') renderDatasetInspector();
      if (state.activeTab === 'train') renderTrainMonitor(state.job);
      if (force) toast('资产列表已刷新', 'ok', 1800);
    } catch (e) {
      toast(`读取资产失败：${e.message}`, 'error');
    }
  }

  function syncSelectToPath(sel, path) {
    if (!sel) return;
    const p = (path || '').trim();
    if (p && Array.from(sel.options).some((o) => o.value === p)) sel.value = p;
    else sel.value = p ? '__custom__' : '';
  }

  function option(label, value, group) { return { label, value, group }; }

  function fillSelect(sel, items, { placeholder = null, preserve = true, autoFirst = false } = {}) {
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = '';
    if (placeholder != null) {
      const o = document.createElement('option');
      o.value = ''; o.textContent = placeholder;
      sel.appendChild(o);
    }
    const groups = new Map();
    items.forEach((it) => {
      const opt = document.createElement('option');
      opt.value = it.value;
      opt.textContent = it.label;
      if (it.group) {
        if (!groups.has(it.group)) {
          const g = document.createElement('optgroup');
          g.label = it.group;
          groups.set(it.group, g);
          sel.appendChild(g);
        }
        groups.get(it.group).appendChild(opt);
      } else {
        sel.appendChild(opt);
      }
    });
    if (preserve && prev && Array.from(sel.options).some((o) => o.value === prev)) {
      sel.value = prev;
    } else if (autoFirst) {
      const first = Array.from(sel.options).find((o) => o.value !== '');
      if (first) sel.value = first.value;
    } else if (!sel.value && sel.options.length) {
      sel.selectedIndex = 0;
    }
  }

  function fillAllSelects() {
    const a = state.overview?.assets || {};
    const ds = a.datasets || [];
    const dsItems = ds.map((d) => option(
      `${d.name} · ${fmtInt(d.frames)}帧 · ${d.crop?.crop_w || 328}×${d.crop?.crop_h || d.crop?.crop_w || 328}`,
      d.id));
    fillSelect($('prep-ds-select'), dsItems, { placeholder: '选择数据集…', autoFirst: true });
    fillSelect($('tr-ds'), dsItems, { placeholder: '选择数据集…', autoFirst: true });
    fillSelect($('inf-ds'), dsItems, { placeholder: '选择数据集…', autoFirst: true });

    const ckpts = a.checkpoints || [];
    const ckItems = [];
    ckpts.forEach((run) => {
      run.files.forEach((f) => {
        const tag = run.variant ? ` · ${run.variant}` : '';
        ckItems.push(option(`${run.name} / ${f.name} · ${f.size_mb}MB${tag}`,
          f.path, `${run.name}${tag}`));
      });
    });
    fillSelect($('inf-ckpt'), ckItems, { placeholder: '选择权重…' });
    fillSelect($('tr-resume'), ckItems, { placeholder: '不续训，从头开始' });

    const runs = ckpts.map((r) => option(
      `${r.name} · ${r.variant || '?'} · ${r.epochs_done != null ? r.epochs_done + 'ep' : ''} · loss ${fmtNum(r.final_loss, 4)}`,
      r.path));
    fillSelect($('hist-run'), runs, { placeholder: '选择运行…', autoFirst: true });
    fillSelect($('hist-compare'), runs, { placeholder: '无对比' });

    const videos = a.videos || [];
    const srcItems = videos.map((v) => option(
      `${v.name} · ${v.size_mb}MB · ${v.source}`, v.path));
    srcItems.push(option('自定义路径…', '__custom__'));
    fillSelect($('inf-source-select'), srcItems,
      { placeholder: '不贴回（用数据集帧循环）' });
    const audios = a.audios || [];
    const audItems = audios.map((v) => option(
      `${v.name} · ${v.source}`, v.path));
    audItems.push(option('自定义路径…', '__custom__'));
    fillSelect($('inf-audio-select'), audItems,
      { placeholder: '不用外部音频（数据集 / 源视频音轨）' });

    updateInferVariant();
    updateTrainDatasetNote();
    updateSourceInfo();
    updateAudioInfo();
    syncSelectToPath($('inf-source-select'), $('inf-source-path').value);
    syncSelectToPath($('inf-audio-select'), $('inf-audio-path').value);
  }

  /* ────────────────────────── GPU ────────────────────────── */
  function renderGpu(g) {
    if (!g) {
      $('nav-gpu-text').textContent = 'GPU 不可用';
      $('tile-gpu').textContent = '不可用';
      $('tile-gpu').className = 'v bad';
      return;
    }
    const util = g.util ?? 0;
    $('nav-gpu-text').textContent = `GPU ${util}% · ${fmtMB(g.mem_used_mb)}`;
    $('nav-gpu-bar').style.width = `${clamp(util, 0, 100)}%`;
    $('tile-gpu').textContent = `${util}%`;
    $('tile-gpu').className = `v ${util > 15 ? 'ok' : ''}`;
    $('sys-gpu-name').textContent = g.name || 'NVIDIA GPU';
    $('sys-gpu-sub').textContent = `显存 ${fmtMB(g.mem_used_mb)} / ${fmtMB(g.mem_total_mb)}` +
      (g.temp_c != null ? ` · ${g.temp_c}°C` : '') + (g.power_w ? ` · ${g.power_w}W` : '');
    $('sys-gpu-util').textContent = `${util}%`;
    const vramPct = g.mem_total_mb ? (g.mem_used_mb / g.mem_total_mb) * 100 : 0;
    $('sys-vram-bar').style.width = `${clamp(vramPct, 0, 100)}%`;
    $('sys-vram').textContent = `显存占用 ${vramPct.toFixed(1)}% · 空闲 ${fmtMB(g.mem_total_mb - g.mem_used_mb)}`;
    $('kpi-gpu').textContent = `${util}%`;
    $('kpi-gpu-sub').textContent = `${fmtMB(g.mem_used_mb)} / ${fmtMB(g.mem_total_mb)}` +
      (g.temp_c != null ? ` · ${g.temp_c}°C` : '');
  }

  /* ────────────────────────── 环境自检 ────────────────────────── */
  async function runEnvCheck(force = true) {
    const btn = $('env-run-btn');
    btn.disabled = true;
    btn.innerHTML = '<svg><use href="#i-activity"/></svg>检查中…';
    try {
      const q = force || $('env-fresh').checked ? '?fresh=1' : '';
      const d = await api(`/api/env${q}`);
      state.env = d;
      renderEnv(d);
      renderSteps();
      renderSystem(d);
      toast(d.ok ? '环境自检通过' : `自检发现 ${d.summary.fail} 项失败`, d.ok ? 'ok' : 'warn', 2600);
    } catch (e) {
      toast(`自检失败：${e.message}`, 'error');
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<svg><use href="#i-activity"/></svg>运行自检';
    }
  }

  const GROUP_ORDER = ['运行时', 'GPU', '媒体', '模型资产', '存储'];
  function renderEnv(d) {
    const s = d.summary || {};
    $('env-pass').textContent = s.pass || 0;
    $('env-warn').textContent = s.warn || 0;
    $('env-fail').textContent = s.fail || 0;
    $('env-time').textContent = `最近检查：${d.checked_at || '—'} · 耗时 ${d.elapsed_ms || 0}ms` +
      (d.cached ? ' · 缓存结果' : '');
    const groups = new Map();
    (d.items || []).forEach((it) => {
      if (!groups.has(it.group)) groups.set(it.group, []);
      groups.get(it.group).push(it);
    });
    let html = '';
    GROUP_ORDER.concat([...groups.keys()].filter((g) => !GROUP_ORDER.includes(g))).forEach((g) => {
      const items = groups.get(g);
      if (!items) return;
      html += `<div class="check-group"><h4>${esc(g)}</h4>`;
      items.forEach((it) => {
        const sym = it.status === 'pass' ? '✓' : (it.status === 'warn' ? '!' : '✕');
        html += `<div class="check-row ${it.status}">
          <span class="check-icon">${sym}</span>
          <span class="lbl">${esc(it.label)}</span>
          <span class="val">${esc(it.value || '')}</span>
          ${it.hint ? `<span class="tip">建议：${esc(it.hint)}</span>` : ''}
        </div>`;
      });
      html += '</div>';
    });
    $('env-list').innerHTML = html || '<div class="empty-state">没有检查项</div>';

    const issues = (d.items || []).filter((it) => it.status !== 'pass' && it.hint);
    $('env-suggest').innerHTML = issues.length
      ? issues.map((it) => `<div style="padding:5px 0; border-bottom:1px solid var(--border);">
          <span class="badge-soft ${it.status === 'fail' ? 'amber' : 'amber'}">${it.status === 'fail' ? 'FAIL' : 'WARN'}</span>
          <b style="color:var(--text-2);">${esc(it.label)}</b> — ${esc(it.hint)}</div>`).join('')
      : '<span style="color:var(--lime);">全部通过，可以直接开始预处理。</span>';
  }

  function renderSystem(d) {
    const sys = d.system || {};
    const gpu = sys.gpu || {};
    const media = sys.media || {};
    const mods = sys.modules || {};
    $('sys-python').textContent = `${sys.python_version || '—'} · ${basename(sys.python || '')}`;
    $('sys-torch').textContent = gpu.torch
      ? `${gpu.torch} · CUDA ${gpu.torch_cuda || '—'}`
      : (mods.torch || '—');
    $('sys-ffmpeg').textContent = media.ffmpeg_version
      ? media.ffmpeg_version.replace('ffmpeg version ', '').split(' ')[0]
      : '未检测到';
    $('sys-nvenc').textContent = media.nvenc ? '可用' : '不可用（回退 x264）';
    $('sys-disk').textContent = media.disk
      ? `${media.disk.free_gb} GB / ${media.disk.total_gb} GB`
      : '—';
    if (gpu.cuda) {
      $('sys-gpu-name').textContent = gpu.gpu || 'NVIDIA GPU';
      $('sys-gpu-sub').textContent = `${gpu.vram_total_mb || '?'}MB · driver ${gpu.driver || '—'}` +
        (gpu.capability ? ` · sm_${gpu.capability}` : '');
    }
  }

  /* ────────────────────────── 上传 ────────────────────────── */
  function uploadFile(kind, file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `/api/upload?kind=${encodeURIComponent(kind)}&filename=${encodeURIComponent(file.name)}`);
      xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
      xhr.onload = () => {
        try {
          const d = JSON.parse(xhr.responseText || '{}');
          if (d.ok) resolve(d.file); else reject(new Error(d.error || `HTTP ${xhr.status}`));
        } catch (e) { reject(e); }
      };
      xhr.onerror = () => reject(new Error('上传网络错误'));
      xhr.send(file);
    });
  }

  function bindDropzone(zone, input, kind, onDone) {
    if (!zone || !input) return;
    input.addEventListener('change', () => { if (input.files[0]) onDone(input.files[0]); input.value = ''; });
    ['dragenter', 'dragover'].forEach((ev) => zone.addEventListener(ev, (e) => {
      e.preventDefault(); zone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((ev) => zone.addEventListener(ev, (e) => {
      e.preventDefault(); zone.classList.remove('dragover');
    }));
    zone.addEventListener('drop', (e) => {
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) onDone(f);
    });
  }

  async function handleVideoUpload(file, target = 'prep') {
    toast(`上传 ${file.name}…`, 'info', 1600);
    try {
      const f = await uploadFile('video', file, (p) => {
        if (target === 'prep') $('prep-video-info').textContent = `上传中 ${(p * 100).toFixed(0)}%`;
      });
      if (target === 'prep') {
        $('prep-video-path').value = f.path;
        $('prep-video-info').textContent = `${f.name} · ${f.size_mb}MB` +
          (f.info ? ` · ${f.info.width}×${f.info.height} @ ${f.info.fps}fps` : '');
        saveForm();
      } else {
        $('inf-source-path').value = f.path;
        $('inf-source-select').value = '';
        updateSourceInfo();
        saveForm();
      }
      toast('视频已上传', 'ok', 1800);
      refreshOverview(false);
    } catch (e) {
      toast(`上传失败：${e.message}`, 'error');
    }
  }

  async function handleAudioUpload(file) {
    toast(`上传 ${file.name}…`, 'info', 1600);
    try {
      const f = await uploadFile('audio', file, (p) => {
        $('inf-audio-info').textContent = `上传中 ${(p * 100).toFixed(0)}%`;
      });
      $('inf-audio-path').value = f.path;
      $('inf-audio-select').value = '';
      updateAudioInfo();
      saveForm();
      toast('音频已上传', 'ok', 1800);
      refreshOverview(false);
    } catch (e) {
      toast(`上传失败：${e.message}`, 'error');
    }
  }

  /* ────────────────────────── 预处理 ────────────────────────── */
  async function probeVideo(path) {
    if (!path) return null;
    try {
      const d = await api(`/api/probe?path=${encodeURIComponent(path)}`);
      return d.info;
    } catch (_) { return null; }
  }

  async function updatePrepVideoInfo() {
    const path = $('prep-video-path').value.trim();
    if (!path) { $('prep-video-info').textContent = '尚未选择视频'; return; }
    $('prep-video-info').textContent = '读取视频信息…';
    const info = await probeVideo(path);
    $('prep-video-info').innerHTML = info
      ? `${esc(basename(path))} · ${info.width}×${info.height} @ ${info.fps}fps` +
        (info.duration ? ` · ${fmtDur(info.duration)}` : '') + (info.size_mb ? ` · ${info.size_mb}MB` : '')
      : `<span style="color:var(--amber)">无法读取视频信息（路径是否正确？）</span>`;
  }

  async function startPreprocess() {
    const video = $('prep-video-path').value.trim();
    if (!video) { toast('请先选择或填写源视频路径', 'warn'); return; }
    const name = $('prep-name').value.trim();
    if (!name) { toast('请填写数据集名称', 'warn'); return; }
    const btn = $('prep-start');
    btn.disabled = true;
    try {
      const d = await postJSON('/api/preprocess', {
        video_path: video,
        name,
        variant: getVariant('prep'),
        crop_preset: $('prep-crop').value,
        frame_scale: Number($('prep-scale').value),
        max_frames: Number($('prep-maxframes').value) || 0,
        overwrite: $('prep-overwrite').checked,
        skip_frames: $('prep-skip-frames').checked,
        skip_audio: $('prep-skip-audio').checked,
        skip_landmarks: $('prep-skip-landmarks').checked,
        no_face_crops: $('prep-no-crops').checked,
      });
      toast(`预处理已启动：${d.dataset}`, 'ok');
      state.jobSeq = 0;
      pollJob();
    } catch (e) {
      toast(`启动失败：${e.message}`, 'error');
    } finally {
      setTimeout(() => { btn.disabled = false; }, 1200);
    }
  }

  function renderDatasetInspector() {
    const sel = $('prep-ds-select');
    if (!sel || !state.overview) return;
    const ds = (state.overview.assets.datasets || []).find((x) => x.id === sel.value)
      || (state.overview.assets.datasets || [])[0];
    if (!ds) {
      $('prep-meta').innerHTML = '';
      $('prep-stats').innerHTML = '';
      $('prep-preview').style.display = 'none';
      $('prep-preview-empty').style.display = '';
      $('prep-preview-empty').textContent = '还没有数据集，先在左侧运行预处理';
      return;
    }
    if (sel.value !== ds.id) { sel.value = ds.id; }
    const crop = ds.crop || {};
    const pctLms = ds.frames ? ((ds.landmarks / ds.frames) * 100).toFixed(1) : '0';
    const chips = [
      `<span class="chip ${ds.ready_328 ? 'ok' : 'bad'}"><b>${fmtInt(ds.frames)}</b> 帧</span>`,
      `<span class="chip ${ds.landmarks === ds.frames ? 'ok' : ''}"><b>${fmtInt(ds.landmarks)}</b> 关键点 ${pctLms}%</span>`,
      `<span class="chip ${ds.has_feature ? 'ok' : 'bad'}">音频特征 ${ds.has_feature ? 'OK' : '缺失'}</span>`,
      `<span class="chip ${ds.face_crops ? 'ok' : ''}">人脸裁剪 <b>${fmtInt(ds.face_crops)}</b></span>`,
      `<span class="chip">${ds.size_mb ? ds.size_mb + ' MB' : '—'}</span>`,
    ];
    $('prep-stats').innerHTML = chips.join('');
    const rows = [
      ['数据集路径', ds.rel],
      ['源视频', crop.video ? basename(crop.video) : '—'],
      ['原始规格', crop.orig_w ? `${crop.orig_w}×${crop.orig_h} @ ${crop.orig_fps}fps` : '—'],
      ['抽帧缩放', crop.frame_scale != null ? crop.frame_scale : '—'],
      ['裁剪几何', `${crop.crop_w || 328}×${crop.crop_h || crop.crop_w || 328}`],
      ['参考嘴遮罩', crop.mask_ref_mouth ? '是（ref mask）' : '否'],
      ['关键点检测', crop.landmark_stats?.elapsed_s != null
        ? `${crop.landmark_stats.landmarks} 帧 / 失败 ${crop.landmark_stats.detect_failed || 0} / ${crop.landmark_stats.elapsed_s}s`
        : '—'],
      ['质检图', ds.qc_sheet ? '已生成' : '未生成'],
    ];
    $('prep-meta').innerHTML = rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join('');
    const previewPath = ds.qc_sheet || ds.preview;
    const img = $('prep-preview');
    if (previewPath) {
      img.src = `/api/file?path=${encodeURIComponent(previewPath)}&t=${Date.now()}`;
      img.style.display = '';
      $('prep-preview-empty').style.display = 'none';
      $('prep-preview-badge').textContent = ds.qc_sheet ? 'LANDMARK QC' : 'FRAME 0';
    } else {
      img.style.display = 'none';
      $('prep-preview-empty').style.display = '';
      $('prep-preview-empty').textContent = '该数据集没有可预览的帧';
    }
  }

  function openDatasetInTrain() {
    const sel = $('prep-ds-select');
    if (sel.value) $('tr-ds').value = sel.value;
    updateTrainDatasetNote();
    switchTab('train');
  }

  /* ────────────────────────── 训练 ────────────────────────── */
  const VARIANT_DEFAULTS = {
    '168': { epochs: 100, bs: 16, lr: 0.001, sample: 1, save: 10, ema: 0.999, mouth: 4.0, temp: 0.5, tempMouth: 4.0, percep: 0.01 },
    '256': { epochs: 120, bs: 12, lr: 0.0005, sample: 5, save: 5, ema: 0.999, mouth: 4.0, temp: 0.5, tempMouth: 4.0, percep: 0.01 },
    '328': { epochs: 120, bs: 8, lr: 0.0005, sample: 20, save: 5, ema: 0.999, mouth: 4.0, temp: 0.5, tempMouth: 4.0, percep: 0.01 },
  };
  function applyTrainDefaults(variant) {
    const d = VARIANT_DEFAULTS[variant] || VARIANT_DEFAULTS['328'];
    $('tr-epochs').value = d.epochs;
    $('tr-bs').value = d.bs;
    $('tr-lr').value = d.lr;
    $('tr-sample').value = d.sample;
    $('tr-save').value = d.save;
    $('tr-ema').value = d.ema;
    $('tr-mouth').value = d.mouth;
    $('tr-temp').value = d.temp;
    $('tr-temp-mouth').value = d.tempMouth;
    $('tr-percep').value = d.percep;
    $('tr-cfg-note').textContent = variant === '328'
      ? '328：batch 8 + lr 5e-4 + EMA 0.999 + 嘴部 ROI 4.0；单卡 4080 约 10~11GB 显存。'
      : (variant === '256'
        ? '256：batch 12 + lr 5e-4 + EMA 0.999；264 方形裁剪，显存约 8~10GB。'
        : '168：batch 16 + lr 1e-3 + EMA 0.999；时序帧对 + 328 同款损失，显存约 5GB。');
    saveForm();
  }
  function updateTrainDatasetNote() {
    const ds = (state.overview?.assets?.datasets || []).find((d) => d.id === $('tr-ds')?.value);
    if (!ds) { if ($('tr-ds-note')) $('tr-ds-note').textContent = '请选择已预处理的数据集'; return; }
    const variant = getVariant('tr');
    const cropW = ds.crop?.crop_w || 328;
    const ok = ds.ready_328 && ds.has_feature && !(variant === '328' && cropW < 300);
    $('tr-ds-note').innerHTML = `${esc(ds.path)} · ${fmtInt(ds.frames)} 帧 · ` +
      `${cropW}×${ds.crop?.crop_h || cropW} · ` +
      (ok ? '<span style="color:var(--lime)">数据完整</span>'
          : `<span style="color:var(--amber)">${variant === '328' && cropW < 300
              ? '该数据集是 168 几何，请切换 168 线或重新预处理' : '数据不完整，请重新预处理'}</span>`);
  }

  function syncVariantToDataset() {
    const ds = (state.overview?.assets?.datasets || []).find((d) => d.id === $('tr-ds')?.value);
    if (!ds) return;
    const cropW = ds.crop?.crop_w || 328;
    if (cropW <= 200 && getVariant('tr') !== '168') {
      setVariant('tr', '168', false);
      $('tr-cfg-note').textContent = '已根据 168 数据集自动切换到 168 线（batch/lr 等仍为当前表单值）。';
      toast('该数据集为 168 几何，已切换到 168 训练线', 'warn', 3200);
    } else if (cropW >= 250 && cropW <= 280 && getVariant('tr') !== '256') {
      setVariant('tr', '256', false);
      $('tr-cfg-note').textContent = '已根据 264 数据集自动切换到 256 线（batch/lr 等仍为当前表单值）。';
      toast('该数据集为 256 几何，已切换到 256 训练线', 'warn', 3200);
    }
  }

  async function startTrain() {
    const variant = getVariant('tr');
    const body = {
      variant,
      dataset: $('tr-ds').value,
      run_name: $('tr-name').value.trim(),
      epochs: Number($('tr-epochs').value),
      batchsize: Number($('tr-bs').value),
      lr: Number($('tr-lr').value),
      num_workers: Number($('tr-workers').value),
      ema_decay: Number($('tr-ema').value),
      save_every: Number($('tr-save').value),
      sample_every: Number($('tr-sample').value),
      mouth_weight: Number($('tr-mouth').value),
      temporal_weight: Number($('tr-temp').value),
      temporal_mouth_weight: Number($('tr-temp-mouth').value),
      perceptual_weight: Number($('tr-percep').value),
      close_boost: Number($('tr-close').value),
      resume: $('tr-resume').value,
    };
    if (!body.dataset) { toast('请选择训练数据集', 'warn'); return; }
    if (!body.run_name) { toast('请填写运行名称', 'warn'); return; }
    const btn = $('tr-start');
    btn.disabled = true;
    try {
      const d = await postJSON('/api/train', body);
      toast(`训练已启动：${d.run_name}`, 'ok');
      $('train-run-path').textContent = d.run_dir;
      state.metrics = null;
      state.compare = null;
      state.jobSeq = 0;
      pollJob();
    } catch (e) {
      toast(`启动失败：${e.message}`, 'error', 6000);
    } finally {
      setTimeout(() => { btn.disabled = false; }, 1200);
    }
  }

  function rowValue(row, key) {
    if (!row) return null;
    const v = row[key];
    return typeof v === 'number' && isFinite(v) ? v : null;
  }

  function renderTrainMonitor(job) {
    const live = !!(job && job.kind === 'train' && job.status === 'running');
    const m = live ? (job.metrics || state.metrics || {}) : (state.metrics || job?.metrics || {});
    const rows = m.rows || [];
    const last = rows.length ? rows[rows.length - 1] : null;
    const totalEpochs = Number(m.config?.epochs || m.summary?.config?.epochs || job?.progress?.epochs || 0);
    const epoch = last ? Math.round(Number(last.epoch) + 1) : (live ? (job.progress?.epoch || 0) : 0);
    const badge = $('train-mode-badge');
    badge.textContent = live ? 'LIVE · 实时' : (rows.length ? (m.summary?.epochs_done ? '历史曲线' : '历史曲线') : '等待任务');
    badge.className = `badge-soft ${live ? 'lime' : ''}`;

    const p = live ? (job.progress || {}) : {};
    $('kpi-epoch').textContent = epoch ? `${epoch}${totalEpochs ? ' / ' + totalEpochs : ''}` : '—';
    $('kpi-epoch-sub').textContent = live ? (p.stage || '等待中')
      : (rows.length ? `${rows.length} 个 epoch${m.summary?.total_train_min ? ' · ' + m.summary.total_train_min + ' min' : ''}` : '等待中');
    if (last) {
      $('kpi-loss').textContent = fmtNum(last.loss, 4);
      $('kpi-loss-sub').textContent = `pixel ${fmtNum(last.pixel, 4)} · mouth ${fmtNum(last.mouth, 4)}`;
      $('kpi-lr').textContent = last.lr != null ? Number(last.lr).toExponential(2) : '—';
      $('kpi-percep').textContent = last.percep != null ? `percep ${fmtNum(last.percep, 4)}` : 'percep —';
      if (last.epoch_time_s) {
        const dsName = job?.meta?.dataset || m.summary?.config?.dataset_dir || '';
        const ds = (state.overview?.assets?.datasets || []).find((d) => d.name === dsName || d.path === dsName);
        const frames = Number(ds?.frames || 0);
        const pairs = Math.max(1, frames - 1);
        const times = rows.map((r) => Number(r.epoch_time_s)).filter((x) => x > 0).sort((a, b) => a - b);
        const median = times.length ? times[Math.floor(times.length / 2)] : Number(last.epoch_time_s);
        const refTime = live ? Number(last.epoch_time_s) : median;
        const pairS = frames ? pairs / refTime : null;
        const imgS = pairS ? pairS * 2 : null;
        $('kpi-speed').textContent = `${refTime.toFixed(1)}s/ep${live ? '' : ' · 中位'}`;
        $('kpi-eta').textContent = pairS
          ? `${pairS.toFixed(1)} pair/s · ${imgS.toFixed(0)} img/s`
          : 'epoch 用时';
      }
      if (last.max_alloc_MB) {
        $('kpi-vram').textContent = fmtMB(last.max_alloc_MB);
        $('kpi-vram-sub').textContent = `reserved ${fmtMB(last.max_reserved_MB)}`;
      } else {
        $('kpi-vram').textContent = m.summary?.peak_alloc_MB ? fmtMB(m.summary.peak_alloc_MB) : '—';
        $('kpi-vram-sub').textContent = m.summary?.peak_reserved_MB ? `reserved ${fmtMB(m.summary.peak_reserved_MB)}` : '—';
      }
    } else {
      $('kpi-loss').textContent = '—';
      $('kpi-loss-sub').textContent = 'pixel — · mouth —';
      $('kpi-lr').textContent = '—';
      $('kpi-percep').textContent = 'percep —';
    }
    if (live && p.eta_s) $('kpi-eta').textContent = `ETA ${fmtDur(p.eta_s)}`;
    $('train-run-path').textContent = m.rel || job?.meta?.run || '—';

    const sample = (m.samples && m.samples[0]) || null;
    if (sample) {
      $('sample-img').src = `/api/file?path=${encodeURIComponent(sample.path)}&t=${Date.now()}`;
      $('sample-img').style.display = '';
      $('sample-empty').style.display = 'none';
      $('sample-meta').textContent = `${sample.name} · ${new Date(sample.mtime * 1000).toLocaleString()}`;
    }
    if (rows.length) {
      if (live) state.metrics = m;
      drawAllCharts();
    }
  }

  /* ────────────────────────── 推理 ────────────────────────── */
  function updateInferVariant() {
    const v = getVariant('inf');
    const sel = $('inf-ckpt');
    if (!sel) return;
    const ckpts = state.overview?.assets?.checkpoints || [];
    const cur = sel.value;
    const runPool = ckpts.filter((r) => !r.variant || r.variant === v);
    const losses = runPool.map((r) => r.final_loss).filter((x) => x != null && isFinite(x));
    const bestLoss = losses.length ? Math.min(...losses) : null;
    const items = [];
    const filtered = runPool.length ? runPool : ckpts;
    filtered.forEach((run) => {
      const star = bestLoss != null && run.final_loss === bestLoss ? '★ ' : '';
      run.files.forEach((f) => items.push(option(
        `${star}${run.name} / ${f.name} · ${f.size_mb}MB`, f.path, run.name)));
    });
    fillSelect(sel, items, { placeholder: '选择权重…' });
    if (cur && Array.from(sel.options).some((o) => o.value === cur)) sel.value = cur;
    else {
      // 默认选 final loss 最低 run 的 last_ema.pth，而不是最新 run
      const bestRun = filtered
        .filter((r) => r.final_loss != null && r.files.length)
        .sort((a, b) => a.final_loss - b.final_loss)[0];
      const ep = Number(bestRun?.config?.epochs || bestRun?.summary?.config?.epochs || 0);
      const preferEma = !ep || ep >= 60;
      const bestFile = bestRun?.files.find((f) => f.name === (preferEma ? 'last_ema.pth' : 'last.pth'))
        || bestRun?.files[0];
      if (bestFile) sel.value = bestFile.path;
      else {
        const ema = Array.from(sel.options).find((o) => o.textContent.includes('last_ema'));
        if (ema) sel.value = ema.value;
      }
    }
    $('inf-cfg-note').textContent = v === '328'
      ? '328：原分辨率贴回，覆盖下巴/脖子，参考帧默认随机（与训练一致）。'
      : (v === '256'
        ? '256：264 方形，inner 256；在 1080p 约 200px 源脸上更接近原生采样。'
        : '168：inner 160，速度快；同样支持原分辨率贴回。');
    if (sel.value && sel.value !== state.lastCkpt) {
      state.lastCkpt = sel.value;
      onInferSelectionChange();
    }
  }
  function onInferSelectionChange() {
    const ckpt = $('inf-ckpt')?.value || '';
    if (!ckpt) return;
    const run = (state.overview?.assets?.checkpoints || []).find(
      (r) => r.files.some((f) => f.path === ckpt));
    const runName = run?.name || basename(ckpt);
    const cfg = run?.config || {};
    const dsPath = cfg.dataset_dir || run?.summary?.dataset || '';
    const dsName = dsPath ? basename(dsPath) : '';
    if (dsName && Array.from($('inf-ds').options).some((o) => o.value === dsName)) {
      if ($('inf-ds').value !== dsName) $('inf-ds').value = dsName;
    }
    $('inf-output-path').textContent = `待推理 · 权重来自 ${runName}`;
    if (ckpt.toLowerCase().endsWith('last_ema.pth')) {
      const ep = Number(cfg.epochs || run?.summary?.config?.epochs || 0);
      if (ep && ep < 60) {
        $('inf-cfg-note').textContent =
          `短训练（${ep} epoch）的 EMA 权重可能偏软，建议改选 last.pth。`;
      }
    }
    const srcVideo = (state.overview?.assets?.datasets || [])
      .find((d) => d.id === dsName)?.crop?.video || '';
    if (srcVideo && !$('inf-source-path').value.trim()) {
      $('inf-source-path').value = srcVideo;
      syncSelectToPath($('inf-source-select'), srcVideo);
      updateSourceInfo();
    }
  }
  function updateSourceInfo() {
    const path = $('inf-source-path').value.trim();
    if (!path) {
      $('inf-source-info').textContent = '未选择源视频：将按数据集帧循环生成（25fps）。';
      return;
    }
    const ds = (state.overview?.assets?.datasets || []).find((d) => d.id === $('inf-ds').value);
    const trainVideo = ds?.crop?.video || '';
    const norm = (p) => String(p || '').replace(/\\/g, '/').toLowerCase();
    const same = trainVideo && norm(trainVideo) === norm(path);
    $('inf-source-info').innerHTML = `${esc(basename(path))} — ${esc(path)}` +
      (trainVideo && !same
        ? ' <span style="color:var(--amber)">（注意：与数据集训练素材不同，关键点按时间轴映射，可能出现错位）</span>'
        : '');
  }
  async function updateAudioInfo() {
    const path = $('inf-audio-path').value.trim();
    if (!path) {
      $('inf-audio-info').textContent = '未选择外部音频：使用数据集 aud_wav2lip512.npy 与源视频音轨。';
      return;
    }
    $('inf-audio-info').textContent = `${basename(path)} — 读取音频信息…`;
    const info = await probeVideo(path);
    if ($('inf-audio-path').value.trim() !== path) return;
    $('inf-audio-info').textContent = info?.duration
      ? `${basename(path)} · ${fmtDur(info.duration)} · 将转码为 16kHz mono 并提取 Wav2Lip512 特征`
      : `${basename(path)} — 将转码为 16kHz mono 并提取 Wav2Lip512 特征`;
  }

  async function startInfer() {
    const body = {
      variant: getVariant('inf'),
      dataset: $('inf-ds').value,
      checkpoint: $('inf-ckpt').value,
      source_video: $('inf-source-path').value.trim(),
      audio_input: $('inf-audio-path').value.trim(),
      ref_mode: $('inf-ref').value,
      blend: $('inf-blend').value,
      color_match: Number($('inf-color').value),
      sharpen: Number($('inf-sharpen').value),
      detail: Number($('inf-detail').value),
      out_width: Number($('inf-width').value),
      max_frames: Number($('inf-maxframes').value),
      encoder: $('inf-encoder').value,
      crf: Number($('inf-crf').value),
    };
    if (!body.dataset) { toast('请选择数据集', 'warn'); return; }
    if (!body.checkpoint) { toast('请选择推理权重', 'warn'); return; }
    const btn = $('inf-start');
    btn.disabled = true;
    try {
      const d = await postJSON('/api/infer', body);
      state.lastInferOutput = d.output;
      toast('推理已启动', 'ok');
      $('inf-state-badge').textContent = 'RUNNING';
      $('inf-state-badge').className = 'badge-soft lime';
      state.jobSeq = 0;
      pollJob();
    } catch (e) {
      toast(`启动失败：${e.message}`, 'error', 6500);
    } finally {
      setTimeout(() => { btn.disabled = false; }, 1200);
    }
  }

  function renderInferMonitor(job) {
    if (!job || job.kind !== 'infer') return;
    const p = job.progress || {};
    const badge = $('inf-state-badge');
    badge.textContent = job.status === 'running' ? 'GENERATING' : (job.status === 'completed' ? 'DONE' : job.status.toUpperCase());
    badge.className = `badge-soft ${job.status === 'running' ? 'lime' : (job.status === 'error' ? 'amber' : '')}`;
    const overlay = $('player-empty');
    const overlayText = $('player-empty-text');
    if (job.status === 'running') {
      overlay.classList.remove('hidden');
      overlayText.textContent = p.stage ? `推理中 · ${p.stage}（${p.current || 0}/${p.total || '?'}）` : '推理中…';
      const fps = p.current && job.elapsed_s ? p.current / job.elapsed_s : null;
      $('inf-fps').textContent = fps ? fps.toFixed(1) : '—';
      $('inf-fps-sub').textContent = fps ? 'frames / s' : '准备中';
    } else if (job.status === 'error') {
      overlay.classList.remove('hidden');
      overlayText.textContent = '推理失败，请查看下方日志';
    } else if (job.status === 'completed') {
      overlayText.textContent = '成片已生成';
      const frames = p.current || p.total;
      if (frames && job.elapsed_s) {
        $('inf-fps').textContent = (frames / job.elapsed_s).toFixed(1);
        $('inf-fps-sub').textContent = `${fmtInt(frames)} 帧`;
      }
    }
    $('inf-elapsed').textContent = fmtDur(job.elapsed_s);
  }

  function loadResult(path, name) {
    if (!path) return;
    const url = `/api/media?path=${encodeURIComponent(path)}&t=${Date.now()}`;
    const player = $('player');
    player.src = url;
    player.load();
    $('player-empty').classList.add('hidden');
    $('inf-output-path').textContent = path;
    const dl = $('inf-download');
    dl.href = `/api/media?path=${encodeURIComponent(path)}&download=1`;
    dl.classList.remove('hidden');
    $('inf-size').textContent = '—';
    probeVideo(path).then((info) => {
      if (info?.size_mb != null) {
        $('inf-size').textContent = info.size_mb > 0
          ? (info.size_mb < 1 ? '<1 MB' : `${info.size_mb} MB`) : '—';
      }
    });
    $$('.result-item').forEach((el) => el.classList.toggle('active', el.dataset.path === path));
    state.lastInferOutput = path;
  }

  function renderRecentResults() {
    const box = $('recent-results');
    if (!box) return;
    const results = state.overview?.assets?.results || [];
    if (!results.length) {
      box.innerHTML = '<div class="empty-state">还没有推理产物</div>';
      return;
    }
    box.innerHTML = results.slice(0, 12).map((r) => `
      <div class="result-item ${r.path === state.lastInferOutput ? 'active' : ''}"
           data-path="${esc(r.path)}" data-name="${esc(r.name)}" role="button" tabindex="0">
        <svg style="width:14px;height:14px;color:var(--lime);flex:none"><use href="#i-film"/></svg>
        <span class="rn">${esc(r.name)}</span>
        <span class="rs">${r.size_mb}MB</span>
      </div>`).join('');
    box.querySelectorAll('.result-item').forEach((el) => {
      el.addEventListener('click', () => loadResult(el.dataset.path, el.dataset.name));
      el.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          loadResult(el.dataset.path, el.dataset.name);
        }
      });
    });
  }

  /* ────────────────────────── 任务轮询 ────────────────────────── */
  async function pollJob() {
    try {
      const d = await api(`/api/job?since=${state.jobSeq}`);
      if (d.gpu) { state.gpu = d.gpu; renderGpu(d.gpu); }
      const job = d.job;
      if (!job) {
        if (state.job && state.job.status === 'running') {
          /* job 丢失（服务重启），保持现状 */
        }
        return;
      }
      if (job.id !== state.jobId) {
        state.jobId = job.id;
        state.jobSeq = 0;
        state.logs = [];
        state.logSeq = 0;
        state.lastStatus = '';
        $('live-logs').innerHTML = '';
        $('error-box').classList.add('hidden');
      }
      if (job.logs && job.logs.lines.length) {
        appendLogs(job.logs.lines);
        state.jobSeq = job.logs.seq;
      }
      const prevStatus = state.job?.status;
      state.job = job;
      renderJob(job);
      renderSteps();
      if (state.activeTab === 'train' && job.kind === 'train') renderTrainMonitor(job);
      if (state.activeTab === 'infer' && job.kind === 'infer') renderInferMonitor(job);
      if (job.status !== prevStatus) onJobStatusChange(job);
    } catch (e) {
      /* 轮询失败静默，避免刷屏 */
    }
  }

  function currentPercent(job) {
    const p = job.progress || {};
    if (job.kind === 'preprocess') {
      const m = /^(\d+)\/(\d+)/.exec(p.stage || '');
      if (m) {
        const idx = Number(m[1]), total = Number(m[2]);
        const inner = Number(p.percent) || 0;
        return clamp(((idx - 1) + inner / 100) / total * 100, 0, 99);
      }
    }
    return clamp(Number(p.percent) || 0, 0, 100);
  }

  function renderJob(job) {
    const pill = $('job-pill');
    const labels = { running: '运行中', completed: '已完成', stopped: '已停止', error: '出错', idle: '空闲' };
    pill.textContent = job ? labels[job.status] || job.status : '空闲';
    pill.className = `pill ${job ? job.status : ''}`;
    const banner = $('job-banner');
    banner.classList.toggle('running', !!job && job.status === 'running');
    const percent = job ? currentPercent(job) : 0;
    $('job-fill').style.width = `${percent}%`;
    $('job-pct').textContent = pct(percent);
    const stage = job
      ? (job.status === 'running'
        ? (job.progress?.stage || job.title)
        : (labels[job.status] || job.status))
      : '就绪';
    $('job-stage').textContent = job ? `${job.title} — ${stage}` : '就绪';
    const p = job?.progress || {};
    if (job) {
      const cur = p.current && p.total ? `${fmtInt(p.current)} / ${fmtInt(p.total)}` : '';
      $('job-frame').textContent = `${cur ? cur + ' · ' : ''}${fmtDur(job.elapsed_s)}`;
      $('job-eta').textContent = p.eta_s ? `ETA ${fmtDur(p.eta_s)}` : (job.kind === 'infer' && p.current ? `${(p.current / Math.max(1, job.elapsed_s)).toFixed(1)} fps` : '');
    } else {
      $('job-frame').textContent = '等待任务启动';
      $('job-eta').textContent = '';
    }
    const running = !!job && job.status === 'running';
    $('job-stop').classList.toggle('hidden', !running);
    ['prep-start', 'tr-start', 'inf-start'].forEach((id) => {
      const b = $(id); if (b) b.disabled = running;
    });
    $('live-dot').classList.toggle('on', running);
    $('log-foot-right').textContent = job ? `${job.id} · ${labels[job.status] || job.status}` : '—';
  }

  function onJobStatusChange(job) {
    if (state.lastStatus === job.status) return;
    state.lastStatus = job.status;
    if (job.status === 'completed') {
      toast(`${job.title} 已完成`, 'ok', 5000);
      $('error-box').classList.add('hidden');
      refreshOverview(true).then(() => {
        if (job.kind === 'preprocess') {
          const ds = job.meta?.dataset;
          if (ds) { $('prep-ds-select').value = ds; renderDatasetInspector(); }
        }
        if (job.kind === 'train') {
          const run = job.meta?.run;
          const runItem = (state.overview?.assets?.checkpoints || []).find((r) => r.name === run);
          if (runItem) { $('hist-run').value = runItem.path; loadHistory(); }
        }
        if (job.kind === 'infer') {
          const out = job.artifacts?.output_abs || state.lastInferOutput;
          if (out) loadResult(out);
        }
      });
    } else if (job.status === 'error') {
      toast(`${job.title} 失败：${(job.error || '').split('\n')[0]}`, 'error', 9000);
      $('error-text').textContent = job.error || '未知错误';
      $('error-box').classList.remove('hidden');
    } else if (job.status === 'stopped') {
      toast('任务已停止', 'warn');
    }
  }

  /* ────────────────────────── 日志 ────────────────────────── */
  function appendLogs(lines) {
    lines.forEach((l) => {
      state.logs.push(l);
      state.logSeq = Math.max(state.logSeq, l.seq || 0);
    });
    if (state.logs.length > 6000) state.logs = state.logs.slice(-5000);
    renderLogsDebounced();
  }

  const renderLogsDebounced = debounce(renderLogs, 160);
  function logLevel(text) {
    if (/(traceback|error|exception|failed|错误|失败)/i.test(text)) return 'err';
    if (/(warn|warning|警告|deprecated)/i.test(text)) return 'warn';
    if (/(\[done\]|已完成|\[summary\])/i.test(text)) return 'ok';
    return '';
  }
  function renderLogs() {
    const box = $('live-logs');
    if (!box) return;
    const level = $('log-level').value;
    const q = ($('log-q').value || '').toLowerCase();
    let lines = state.logs;
    if (level === 'error') lines = lines.filter((l) => ['err', 'warn'].includes(logLevel(l.text)));
    if (q) lines = lines.filter((l) => (l.text || '').toLowerCase().includes(q));
    const shown = lines.slice(-1400);
    $('log-count').textContent = `${fmtInt(lines.length)} 行` + (state.logs.length ? ` / 共 ${fmtInt(state.logs.length)}` : '');
    if (!shown.length) {
      box.innerHTML = '<div class="empty">暂无日志（新任务启动后会实时输出）</div>';
      return;
    }
    const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    box.innerHTML = shown.map((l) => {
      const lv = logLevel(l.text);
      return `<div class="ln ${lv}"><span class="t">${String(l.seq).padStart(4, '0')}</span><span class="m">${esc(l.text)}</span></div>`;
    }).join('');
    if ($('log-autoscroll').checked && atBottom) box.scrollTop = box.scrollHeight;
  }
  function copyLogs() {
    const text = state.logs.map((l) => l.text).join('\n');
    navigator.clipboard?.writeText(text).then(
      () => toast('日志已复制', 'ok', 1600),
      () => toast('复制失败', 'error', 2000));
  }
  function downloadLogs() {
    const text = state.logs.map((l) => l.text).join('\n');
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `echoface_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.log`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  /* ────────────────────────── 图表 ────────────────────────── */
  const SERIES = {
    loss: [
      { key: 'loss', label: 'total', light: '#4e6b1e', dark: '#bdf26c' },
      { key: 'pixel', label: 'pixel L1', light: '#2f6f8f', dark: '#7dd3fc' },
      { key: 'mouth', label: 'mouth L1', light: '#6c56a8', dark: '#c4b5fd' },
    ],
    aux: [
      { key: 'percep', label: 'percep', light: '#a56a14', dark: '#fbbf24' },
    ],
    temp: [
      { key: 'temp', label: 'temporal', light: '#1f7a6b', dark: '#5eead4' },
      { key: 'temp_mouth', label: 'temp-mouth', light: '#a24f86', dark: '#f0abfc' },
      { key: 'mouth_grad', label: 'mouth-grad', light: '#6b7280', dark: '#94a3b8' },
    ],
    lr: [
      { key: 'lr', label: 'learning rate', light: '#4e6b1e', dark: '#bdf26c' },
    ],
  };
  function seriesColor(s) {
    return document.documentElement.getAttribute('data-theme') === 'light'
      ? s.light : s.dark;
  }
  const CHART_META = {
    loss: { canvas: 'chart-loss', legend: 'legend-loss', empty: '等待训练数据…', clampZero: true },
    aux: { canvas: 'chart-aux', legend: 'legend-aux', empty: '当前运行没有感知损失记录', clampZero: true },
    temp: { canvas: 'chart-temp', legend: 'legend-temp', empty: '当前运行没有时序损失记录', clampZero: true },
    lr: { canvas: 'chart-lr', legend: 'legend-lr', empty: '等待学习率数据…', clampZero: true },
  };
  const CANVAS_TO_CHART = {
    'chart-loss': 'loss', 'chart-aux': 'aux', 'chart-temp': 'temp', 'chart-lr': 'lr',
  };
  state.chartLegend = { loss: {}, aux: {}, temp: {}, lr: {} };

  function seriesVisible(chartId, key) { return state.chartLegend[chartId]?.[key] !== false; }

  function rowEpoch(row, idx) {
    const e = row.epoch != null ? Number(row.epoch) : idx;
    return isFinite(e) ? Math.round(e) + 1 : idx + 1;
  }

  function chartRows() {
    const rows = state.metrics?.rows || [];
    const cmp = state.compare?.rows || [];
    return { rows, cmp };
  }

  function drawAllCharts() {
    Object.keys(CHART_META).forEach((id) => drawChart(id));
  }

  function drawChart(id) {
    const meta = CHART_META[id];
    const canvas = $(meta.canvas);
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 40) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width);
    const h = Math.floor(canvas.clientHeight || 190);
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const styles = getComputedStyle(document.documentElement);
    const cBorder = styles.getPropertyValue('--border').trim() || 'rgba(255,255,255,.12)';
    const cMuted = styles.getPropertyValue('--faint').trim() || '#6d8174';
    const cText = styles.getPropertyValue('--text-2').trim() || '#c3d4c8';

    const series = SERIES[id].filter((s) => seriesVisible(id, s.key));
    const { rows, cmp } = chartRows();
    const hasData = rows.length > 0;
    const pad = { l: 46, r: 10, t: 12, b: 22 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const drawEmpty = (msg) => {
      ctx.fillStyle = cMuted;
      ctx.font = '11px "Cascadia Code", Consolas, monospace';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(msg, w / 2, h / 2);
    };

    if (!hasData) {
      drawEmpty(meta.empty || '等待数据…');
      state.chartData[id] = null;
      return;
    }

    const xs = rows.map((r, i) => rowEpoch(r, i));
    let xmin = Math.min(...xs);
    let xmax = Math.max(...xs);
    if (xmax === xmin) xmax = xmin + 1;
    let ymin = Infinity, ymax = -Infinity;
    const active = series.filter((s) => rows.some((r) => rowValue(r, s.key) != null));
    active.forEach((s) => rows.forEach((r) => {
      const v = rowValue(r, s.key);
      if (v == null) return;
      ymin = Math.min(ymin, v); ymax = Math.max(ymax, v);
    }));
    if (!active.length || !isFinite(ymin)) { drawEmpty(meta.empty || '该指标无数据'); state.chartData[id] = null; return; }
    if (ymin === ymax) { ymin -= 0.0001; ymax += 0.0001; }
    const padY = (ymax - ymin) * 0.12;
    ymin -= padY; ymax += padY;
    if (meta.clampZero) ymin = Math.max(0, ymin);

    const X = (v) => pad.l + ((v - xmin) / (xmax - xmin)) * pw;
    const Y = (v) => pad.t + (1 - (v - ymin) / (ymax - ymin)) * ph;

    const span = ymax - ymin;
    const fmtTick = (v) => {
      if (v === 0) return '0';
      const a = Math.abs(v);
      if (span < 1e-6) return v.toPrecision(4);
      if (span < 0.002) return a >= 10 ? v.toPrecision(4) : v.toExponential(2);
      if (span < 0.02) return v.toFixed(4);
      if (a < 0.001) return v.toExponential(1);
      if (a < 1) return v.toFixed(3);
      if (a < 100) return v.toFixed(2);
      return v.toFixed(0);
    };

    // 网格 + y 轴
    ctx.font = '10px "Cascadia Code", Consolas, monospace';
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const y = pad.t + (ph / ticks) * i;
      ctx.strokeStyle = cBorder; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(pad.l, y + 0.5); ctx.lineTo(w - pad.r, y + 0.5); ctx.stroke();
      const v = ymax - ((ymax - ymin) / ticks) * i;
      ctx.fillStyle = cMuted;
      ctx.fillText(fmtTick(v), pad.l - 7, y);
    }
    // x 轴刻度
    const xTicks = Math.min(6, xs.length);
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let i = 0; i < xTicks; i++) {
      const v = xmin + ((xmax - xmin) / Math.max(1, xTicks - 1)) * i;
      const x = X(v);
      ctx.fillStyle = cMuted;
      ctx.fillText(String(Math.round(v)), x, h - pad.b + 5);
    }

    const drawSeries = (dataRows, s, dashed) => {
      const pts = [];
      dataRows.forEach((r, i) => {
        const v = rowValue(r, s.key);
        if (v == null) return;
        pts.push([X(rowEpoch(r, i)), Y(v)]);
      });
      if (!pts.length) return;
      ctx.save();
      ctx.strokeStyle = seriesColor(s);
      ctx.lineWidth = dashed ? 1.3 : 1.8;
      ctx.setLineDash(dashed ? [4, 4] : []);
      ctx.globalAlpha = dashed ? 0.55 : 1;
      ctx.beginPath();
      pts.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
      ctx.stroke();
      if (!dashed && pts.length <= 40) {
        ctx.fillStyle = seriesColor(s);
        pts.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 2.1, 0, Math.PI * 2); ctx.fill(); });
      }
      ctx.restore();
    };

    active.forEach((s) => drawSeries(rows, s, false));
    active.forEach((s) => { if (cmp.length) drawSeries(cmp, s, true); });

    // 悬停竖线
    if (state.chartHover && state.chartHover.id === id) {
      const hv = state.chartHover.epoch;
      const x = X(hv);
      ctx.save();
      ctx.strokeStyle = cText; ctx.globalAlpha = 0.35; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke();
      ctx.restore();
    }

    state.chartData[id] = {
      id, rows, cmp, series: active, pad, pw, ph, w, h, xmin, xmax, ymin, ymax, X, Y,
    };

    // 图例只在首次绘制时构建，避免悬停重绘造成 DOM 抖动
    const legend = $(meta.legend);
    if (legend && legend.dataset.built !== '1') {
      legend.innerHTML = SERIES[id].map((s) => {
        const disabled = !active.some((a) => a.key === s.key);
        return `<label style="${disabled ? 'opacity:.35;' : ''}">
          <input type="checkbox" data-chart="${id}" data-key="${s.key}" ${seriesVisible(id, s.key) ? 'checked' : ''}>
          <i style="background:${seriesColor(s)}"></i>${esc(s.label)}</label>`;
      }).join('');
      legend.dataset.built = '1';
    }
  }

  function chartHover(e) {
    const canvas = e.currentTarget;
    const id = CANVAS_TO_CHART[canvas.id];
    if (!id) return;
    const g = state.chartData[id];
    if (!g) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mx < g.pad.l || mx > g.w - g.pad.r) { hideChartTip(); return; }
    const frac = (mx - g.pad.l) / g.pw;
    const epoch = Math.round(g.xmin + frac * (g.xmax - g.xmin));
    let bestIdx = -1, bestDist = Infinity;
    g.rows.forEach((r, i) => {
      const d = Math.abs(rowEpoch(r, i) - epoch);
      if (d < bestDist) { bestDist = d; bestIdx = i; }
    });
    if (bestIdx < 0) return;
    const row = g.rows[bestIdx];
    state.chartHover = { id, epoch: rowEpoch(row, bestIdx) };
    const tip = $('chart-tip');
    const lines = [`<b>epoch ${rowEpoch(row, bestIdx)}</b>`];
    g.series.forEach((s) => {
      const v = rowValue(row, s.key);
      if (v != null) lines.push(`${s.label}: ${fmtNum(v, 5)}`);
    });
    tip.innerHTML = lines.join('<br>');
    tip.style.display = 'block';
    tip.style.left = `${e.clientX + 14}px`;
    tip.style.top = `${e.clientY + 12}px`;
    drawChart(id);
  }
  function hideChartTip() {
    $('chart-tip').style.display = 'none';
    if (state.chartHover) { const id = state.chartHover.id; state.chartHover = null; drawChart(id); }
  }

  function bindCharts() {
    Object.keys(CHART_META).forEach((id) => {
      const canvas = $(CHART_META[id].canvas);
      if (!canvas) return;
      canvas.addEventListener('mousemove', chartHover);
      canvas.addEventListener('mouseleave', hideChartTip);
    });
    document.addEventListener('change', (e) => {
      const cb = e.target.closest('input[type="checkbox"][data-chart]');
      if (!cb) return;
      const chart = cb.dataset.chart;
      state.chartLegend[chart] = state.chartLegend[chart] || {};
      state.chartLegend[chart][cb.dataset.key] = cb.checked;
      drawChart(chart);
    });
    window.addEventListener('resize', debounce(() => { if (state.activeTab === 'train') drawAllCharts(); }, 160));
  }

  /* ────────────────────────── 历史曲线 ────────────────────────── */
  async function loadHistory(force = false) {
    const run = $('hist-run').value;
    const cmp = $('hist-compare').value;
    if (!run) { toast('请选择要加载的运行', 'warn'); return; }
    try {
      const a = await api(`/api/run_metrics?dir=${encodeURIComponent(run)}`);
      let b = null;
      if (cmp && cmp !== run) b = await api(`/api/run_metrics?dir=${encodeURIComponent(cmp)}`);
      state.metrics = a;
      state.compare = b;
      const cfg = a.config || a.summary?.config || {};
      if (cfg.epochs) $('tr-epochs').value = cfg.epochs;
      if (cfg.batchsize) $('tr-bs').value = cfg.batchsize;
      if (cfg.lr) $('tr-lr').value = cfg.lr;
      if (run) $('tr-name').value = basename(run);
      const dsName = cfg.dataset_dir ? basename(cfg.dataset_dir) : '';
      if (dsName && Array.from($('tr-ds').options).some((o) => o.value === dsName)) {
        $('tr-ds').value = dsName;
      }
      if (a.variant && a.variant !== getVariant('tr')) {
        setVariant('tr', a.variant, false);
        $('tr-cfg-note').textContent = `历史运行属于 ${a.variant} 线；开始新训练前请确认 batch/lr。`;
      }
      updateTrainDatasetNote();
      drawAllCharts();
      $('hist-note').textContent = `${basename(a.dir)} · ${a.rows.length} epoch` +
        (b ? ` vs ${basename(b.dir)} · ${b.rows.length} epoch` : '') +
        (a.summary?.final_loss != null ? ` · final loss ${fmtNum(a.summary.final_loss, 5)}` : '');
      const sample = a.samples?.[0];
      if (sample) {
        $('sample-img').src = `/api/file?path=${encodeURIComponent(sample.path)}&t=${Date.now()}`;
        $('sample-img').style.display = '';
        $('sample-empty').style.display = 'none';
        $('sample-meta').textContent = `${sample.name} · ${new Date(sample.mtime * 1000).toLocaleString()}`;
      }
      renderTrainMonitor({ ...(state.job || {}), kind: 'train', metrics: a, status: 'completed', progress: {}, meta: {} });
      if (force) toast('历史曲线已加载', 'ok', 1600);
    } catch (e) {
      toast(`加载失败：${e.message}`, 'error');
    }
  }

  /* ────────────────────────── 停止 ────────────────────────── */
  async function stopJob() {
    try {
      const d = await postJSON('/api/stop', {});
      toast(d.stopped ? '已发送停止请求' : '当前没有运行中的任务', d.stopped ? 'warn' : 'info');
    } catch (e) {
      toast(`停止失败：${e.message}`, 'error');
    }
  }

  /* ────────────────────────── 事件绑定 / 启动 ────────────────────────── */
  function bindUI() {
    bindVariantSegs();
    bindPersist();
    bindCharts();

    // 预处理视频
    bindDropzone($('prep-drop'), $('prep-file'), 'video', (f) => handleVideoUpload(f, 'prep'));
    $('prep-video-path').addEventListener('change', updatePrepVideoInfo);
    $('prep-video-path').addEventListener('blur', updatePrepVideoInfo);
    $('prep-ds-select').addEventListener('change', renderDatasetInspector);
    $('tr-ds').addEventListener('change', () => {
      syncVariantToDataset();
      updateTrainDatasetNote();
    });

    // 推理源视频 / 音频
    $('inf-video-file').addEventListener('change', (e) => {
      if (e.target.files[0]) handleVideoUpload(e.target.files[0], 'infer');
      e.target.value = '';
    });
    $('inf-audio-file').addEventListener('change', (e) => {
      if (e.target.files[0]) handleAudioUpload(e.target.files[0]);
      e.target.value = '';
    });
    $('inf-source-select').addEventListener('change', () => {
      const v = $('inf-source-select').value;
      if (v === '__custom__') { $('inf-source-path').focus(); return; }
      $('inf-source-path').value = v || '';
      updateSourceInfo(); saveForm();
    });
    $('inf-audio-select').addEventListener('change', () => {
      const v = $('inf-audio-select').value;
      if (v === '__custom__') { $('inf-audio-path').focus(); return; }
      $('inf-audio-path').value = v || '';
      updateAudioInfo(); saveForm();
    });
    $('inf-source-path').addEventListener('change', () => {
      syncSelectToPath($('inf-source-select'), $('inf-source-path').value);
      updateSourceInfo(); saveForm();
    });
    $('inf-audio-path').addEventListener('change', () => {
      syncSelectToPath($('inf-audio-select'), $('inf-audio-path').value);
      updateAudioInfo(); saveForm();
    });
    $('inf-ckpt').addEventListener('change', onInferSelectionChange);
    $('inf-ds').addEventListener('change', updateSourceInfo);

    // 推理源视频拖拽
    const inferCard = $('inf-source-path').closest('.card');
    if (inferCard) {
      ['dragover', 'drop'].forEach((ev) => inferCard.addEventListener(ev, (e) => {
        if (ev === 'dragover') { e.preventDefault(); return; }
        e.preventDefault();
        const f = e.dataTransfer?.files?.[0];
        if (f && f.type.startsWith('video/')) handleVideoUpload(f, 'infer');
      }));
    }

    // 停止按钮在 Hero 等位置
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') hideChartTip();
    });

    // 历史选择自动加载
    $('hist-run').addEventListener('change', () => loadHistory(false));

    window.loadResult = loadResult;
  }

  async function init() {
    applyTheme(localStorage.getItem(LS_THEME) || 'light');
    loadForm();
    bindUI();
    updatePrepVariantUI();
    const v = getVariant('tr');
    $('tr-cfg-note').textContent = v === '328'
      ? '328：batch 8 + lr 5e-4 + EMA 0.999 + 嘴部 ROI 4.0；单卡 4080 约 10~11GB 显存。'
      : '168：batch 16 + lr 1e-3 + EMA 0.999；时序帧对 + 328 同款损失，显存约 5GB。';
    setVariant('prep', getVariant('prep'), true);
    setVariant('inf', getVariant('inf'), true);
    await refreshOverview(false);
    runEnvCheck(false);
    renderRecentResults();
    pollJob();
    setInterval(pollJob, 1200);
    setInterval(() => refreshOverview(false), 12000);
    setInterval(() => {
      if (state.job && state.job.status === 'running' && state.job.kind === 'infer') {
        $('inf-elapsed').textContent = fmtDur(state.job.elapsed_s);
      }
    }, 1000);

    // 深链：#train / #prep / #infer；?run=<run_name> 可直达某个历史运行
    const params = new URLSearchParams(location.search);
    const tab = (location.hash || '').replace('#', '');
    if (params.get('run')) {
      const run = (state.overview?.assets?.checkpoints || []).find((r) => r.name === params.get('run'));
      if (run) $('hist-run').value = run.path;
    }
    if (['env', 'prep', 'train', 'infer'].includes(tab)) switchTab(tab, false);
    else if (params.get('run')) switchTab('train', false);
    window.addEventListener('hashchange', () => {
      const t = (location.hash || '').replace('#', '');
      if (['env', 'prep', 'train', 'infer'].includes(t)) switchTab(t, false);
    });
  }

  // 供 HTML 内联 onclick 调用（脚本在 IIFE 内，必须显式挂到 window）
  Object.assign(window, {
    switchTab, toggleTheme, refreshOverview, runEnvCheck, startPreprocess,
    openDatasetInTrain, startTrain, stopJob, startInfer, loadHistory,
    renderLogs, copyLogs, downloadLogs, loadResult,
  });

  document.addEventListener('DOMContentLoaded', init);
})();
