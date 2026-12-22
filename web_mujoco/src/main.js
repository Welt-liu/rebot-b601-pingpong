import { fetchAsset, loadDemo } from './assets.js';
import { createSimulation } from './simulation.js';
import './style.css';

const byId = (id) => document.getElementById(id);
const viewport = byId('viewport');
const resetBtn = byId('reset');
const resetLabel = byId('reset-label');
const dropBtn = byId('drop-btn');
const dropLabel = byId('drop-label');
const status = byId('status');
const statusCode = byId('status-code');
const statusText = byId('status-text');
const telemetry = byId('telemetry');
const statCells = Array.from(telemetry.children, (cell) => ({
  label: cell.querySelector('dt span'),
  tag: cell.querySelector('small'),
  value: cell.querySelector('dd span'),
  unit: cell.querySelector('.unit'),
}));
const fpsEl = byId('fps');
const osdClock = byId('osd-clock');
const hint = byId('hint');
const bootOverlay = byId('boot-overlay');
const bootMessage = byId('boot-message');
const bootBar = byId('boot-bar');
const errorEl = byId('error');
const brandSub = byId('brand-sub');
const langToggle = byId('lang-toggle');
const helpToggle = byId('help-toggle');
const helpPopover = byId('help-popover');
const helpClose = byId('help-close');
const viewButtons = Array.from(document.querySelectorAll('.view-btn[data-view]'));

const modeButtons = Array.from(document.querySelectorAll('.mode-btn'));
const bounceStats = [['hits', 'HITS', ''], ['apex', 'APEX', 'cm', 100], ['bestApex', 'BEST', 'cm', 100]];
const STATS = {
  dm: bounceStats,
  bounce: bounceStats,
  balance: [['offset', 'OFFSET', 'cm', 100], ['centered', 'CENTER', 's', 1], ['bestCentered', 'BEST', 's', 1]],
  rally: [['hits', 'HITS', ''], ['score', 'SCORE', '%', 100], ['error', 'ERROR', 'cm', 100]],
};

const I18N = {
  zh: {
    htmlLang: 'zh-CN',
    title: '乒乓球仿真',
    brandSub: '颠球仿真沙盒 · PPO v10 · 50 Hz',
    viewportLabel: '三维仿真视口。点击拍上方圆圈放置单球，按空格或回车在圆心放球，拖拽可旋转视角。',
    views: { default: '默认', side: '侧视', top: '俯视' },
    langButton: 'EN',
    langTitle: 'Switch to English',
    helpTitle: '操作说明',
    help: {
      click: '点击圆圈放置单球（再点会替换当前球）',
      space: '在圆心快速放置 / 替换单球',
      drag: '拖拽画面旋转视角 · 滚轮缩放',
      reset: '重置机械臂与本轮数据',
      view: '恢复默认视角',
    },
    stats: ['击球', '峰值', '最高'],
    time: '时长',
    modeGroup: '仿真模式',
    telemetry: '本轮数据',
    modeNames: { dm: 'DM 颠球', bounce: 'RS 颠球', balance: '板球平衡', rally: '对打' },
    switching: '正在载入仿真模式…',
    switchError: '该模式加载失败 · 可点击重试',
    dropIdle: '放球',
    dropActive: '重新放球',
    reset: '重置',
    hintIdle: '点击拍上方圆圈放置单球 · 空格在圆心放球 · 拖拽旋转视角',
    hintActive: '点击圆圈或按空格可随时放置新球（旧球自动消失）· R 重置',
    bootLoading: '正在载入 MuJoCo WASM 与机械臂网格…',
    bootFail: '启动阶段发生错误，未能初始化仿真环境。',
    errorText: '请使用支持 WebGL 2 的现代浏览器打开此页面，或刷新页面后重试。',
    phases: {
      loading: { code: 'BOOT', text: '正在初始化仿真' },
      ready: { code: 'READY', text: '等待放球' },
      falling: { code: 'DROP', text: '球体下落中' },
      bouncing: { code: 'LIVE', text: '策略颠球中' },
      finished: { code: 'DONE', text: '本轮结束 · 可继续放球' },
      error: { code: 'ERR', text: '仿真加载失败' },
    },
  },
  en: {
    htmlLang: 'en',
    title: 'Ping-Pong Sandbox',
    brandSub: 'Bounce Sandbox · PPO v10 · 50 Hz',
    viewportLabel: '3D simulation viewport. Click the ring above the paddle to drop a ball, press Space or Enter for center, or drag to orbit.',
    views: { default: 'Default', side: 'Side', top: 'Top' },
    langButton: '中文',
    langTitle: '切换为中文',
    helpTitle: 'Controls',
    help: {
      click: 'Click ring to drop a ball (replaces active ball)',
      space: 'Drop or replace ball at ring center',
      drag: 'Drag to orbit camera · Scroll to zoom',
      reset: 'Reset arm and round stats',
      view: 'Reset camera view',
    },
    stats: ['Hits', 'Apex', 'Best'],
    time: 'Time',
    modeGroup: 'Simulation mode',
    telemetry: 'Round telemetry',
    modeNames: { dm: 'DM Bounce', bounce: 'RS Bounce', balance: 'Balance', rally: 'Rally' },
    switching: 'Loading simulation mode…',
    switchError: 'Mode failed to load · Click to retry',
    dropIdle: 'Drop',
    dropActive: 'Re-drop',
    reset: 'Reset',
    hintIdle: 'Click ring above paddle to drop · Space for center · Drag to orbit',
    hintActive: 'Click ring or press Space anytime to replace ball · R to reset',
    bootLoading: 'Loading MuJoCo WASM and arm meshes…',
    bootFail: 'Initialization failed before simulation could start.',
    errorText: 'Please open this page in a browser with WebGL 2 support, or refresh and try again.',
    phases: {
      loading: { code: 'BOOT', text: 'Initializing sim' },
      ready: { code: 'READY', text: 'Ready to drop' },
      falling: { code: 'DROP', text: 'Ball falling' },
      bouncing: { code: 'LIVE', text: 'Policy bouncing' },
      finished: { code: 'DONE', text: 'Round ended · Drop again' },
      error: { code: 'ERR', text: 'Failed to load' },
    },
  },
};

const MODE_TEXT = {
  zh: {
    balance: {
      brandSub: '板球平衡 · PID · 50 Hz',
      viewportLabel: '三维仿真视口。点击拍面放球，按空格或回车在拍面中心放球，拖拽可旋转视角。',
      help: { click: '点击拍面圆圈放球（再点会替换当前球）', space: '在拍面中心放球' },
      stats: ['偏离中心', '居中计时', '最长居中'],
      dropIdle: '放球',
      dropActive: '重新放球',
      hintIdle: '点击拍面放球 · 空格放在中心 · 拖拽旋转视角',
      hintActive: '球距中心小于 1 cm 时开始居中计时 · R 重置',
      phases: {
        balancing: { code: 'LIVE', text: '正在平衡球' },
        finished: { code: 'DONE', text: '球已滑落 · 可重新放球' },
      },
    },
    rally: {
      brandSub: '乒乓球对打 · PPO v4 · 50 Hz',
      viewportLabel: '三维仿真视口。点击拍面高度的瞄准区向该处发球，按空格或回车发默认球，拖拽可旋转视角。',
      help: { click: '在拍面高度的圆圈内瞄准，点击发球', space: '按空格或点击「发球」使用默认来球' },
      stats: ['击球', '回球得分', '目标误差'],
      dropIdle: '发球',
      dropActive: '重新发球',
      hintIdle: '移动鼠标瞄准 · 点击发球 · 空格发默认球',
      hintActive: '点击瞄准区可重新发球 · 橙色圆圈是回球目标',
      phases: {
        ready: { code: 'READY', text: '等待发球' },
        incoming: { code: 'LOB', text: '高抛球飞来' },
        returning: { code: 'LIVE', text: '策略回击中' },
      },
      results: { returned: '回球到达目标平面', short: '回球未到目标平面', missed: '未击中来球', skipped: '来球超出击球区' },
    },
  },
  en: {
    balance: {
      brandSub: 'Ball-on-Plate Balance · PID · 50 Hz',
      viewportLabel: '3D simulation viewport. Click the paddle to place a ball, press Space or Enter for center, or drag to orbit.',
      help: { click: 'Click the paddle ring to place or replace the ball', space: 'Place a ball at the paddle center' },
      stats: ['Offset', 'On Center', 'Longest'],
      dropIdle: 'Place',
      dropActive: 'Re-place',
      hintIdle: 'Click paddle to place · Space for center · Drag to orbit',
      hintActive: 'Time counts while the ball is within 1 cm of center · R to reset',
      phases: {
        ready: { code: 'READY', text: 'Ready to place' },
        balancing: { code: 'LIVE', text: 'Balancing the ball' },
        finished: { code: 'DONE', text: 'Ball fell off · Place again' },
      },
    },
    rally: {
      brandSub: 'Table Tennis Rally · PPO v4 · 50 Hz',
      viewportLabel: '3D simulation viewport. Click within the aiming area to serve there, press Space or Enter for a default lob, or drag to orbit.',
      help: { click: 'Aim inside the horizontal ring, then click to serve there', space: 'Press Space or click Serve for a default lob' },
      stats: ['Hits', 'Return Score', 'Target Error'],
      dropIdle: 'Serve',
      dropActive: 'Re-serve',
      hintIdle: 'Move to aim · Click to serve · Space for a default lob',
      hintActive: 'Click the aiming area to serve again · The orange ring is the return target',
      phases: {
        ready: { code: 'READY', text: 'Ready to serve' },
        incoming: { code: 'LOB', text: 'Incoming lob' },
        returning: { code: 'LIVE', text: 'Policy returning' },
      },
      results: { returned: 'Return crossed the target plane', short: 'Return fell short', missed: 'Missed the ball', skipped: 'Ball outside the hit zone' },
    },
  },
};

function detectLanguage() {
  const param = new URLSearchParams(window.location.search).get('lang');
  if (param === 'en' || param === 'zh') return param;
  try {
    const saved = localStorage.getItem('rebot_lang');
    if (saved === 'en' || saved === 'zh') return saved;
  } catch { /* ignore storage restrictions */ }
  return 'zh';
}

let lang = detectLanguage();
let activePhase = 'loading';
let activeBall = false;
let activeMode = 'dm';
let activeResult = null;
let switching = false;
let switchError = false;

function applyLanguage() {
  const t = I18N[lang];
  const mode = MODE_TEXT[lang][activeMode] ?? t;
  document.documentElement.lang = t.htmlLang;
  const arm = activeMode === 'dm' ? 'B601-DM' : 'B601-RS';
  document.title = `reBot ${arm} · ${t.title}`;
  byId('arm-name').textContent = `REBOT ${arm}`;
  document.querySelector('main').setAttribute('aria-label', `reBot ${arm}`);
  byId('duel-link').textContent = lang === 'zh' ? '双机对打' : 'Robot vs Robot';
  byId('duel-link').href = `./duel.html?lang=${lang}`;
  viewport.setAttribute('aria-label', mode.viewportLabel);
  brandSub.textContent = activeMode === 'dm'
    ? `${lang === 'zh' ? '颠球' : 'Bounce'} · Scratch 120 · 50 Hz`
    : mode.brandSub;
  for (const button of viewButtons) {
    button.textContent = t.views[button.dataset.view];
  }
  langToggle.textContent = t.langButton;
  langToggle.title = t.langTitle;
  langToggle.setAttribute('aria-label', t.langTitle);
  langToggle.classList.toggle('is-active', lang === 'en');
  helpToggle.title = t.helpTitle;
  byId('help-click').textContent = mode.help.click;
  byId('help-space').textContent = mode.help.space;
  byId('help-drag').textContent = t.help.drag;
  byId('help-reset').textContent = t.help.reset;
  byId('help-view').textContent = t.help.view;
  byId('mode-controls').setAttribute('aria-label', t.modeGroup);
  telemetry.setAttribute('aria-label', t.telemetry);
  for (const button of modeButtons) {
    const selected = button.dataset.mode === activeMode;
    button.textContent = t.modeNames[button.dataset.mode];
    button.classList.toggle('is-active', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  statCells.forEach(({ label, tag, unit }, i) => {
    label.textContent = i === 3 ? t.time : mode.stats[i];
    tag.textContent = i === 3 ? 'TIME' : STATS[activeMode][i][1];
    unit.textContent = i === 3 ? 's' : STATS[activeMode][i][2];
  });
  resetLabel.textContent = t.reset;
  updateStatus();

  if (activePhase === 'loading') bootMessage.textContent = t.bootLoading;
  if (activePhase === 'error') {
    bootMessage.textContent = t.bootFail;
    errorEl.textContent = t.errorText;
  }
}

function updateStatus() {
  const t = I18N[lang];
  const mode = MODE_TEXT[lang][activeMode] ?? t;
  dropLabel.textContent = activeBall ? mode.dropActive : mode.dropIdle;
  hint.textContent = activeBall ? mode.hintActive : mode.hintIdle;
  hint.classList.toggle('is-quiet', activeBall);

  const phase = switching ? 'loading' : switchError ? 'error' : activePhase;
  const meta = mode.phases[phase] ?? t.phases[phase];
  status.dataset.phase = phase;
  statusCode.textContent = meta.code;
  statusText.textContent = switching ? t.switching : switchError ? t.switchError : (mode.results?.[activeResult] ?? meta.text);
}

langToggle.addEventListener('click', () => {
  lang = lang === 'zh' ? 'en' : 'zh';
  try { localStorage.setItem('rebot_lang', lang); } catch { /* ignore */ }
  applyLanguage();
});

applyLanguage();

async function start() {
  bootMessage.textContent = I18N[lang].bootLoading;
  const [{ default: loadMujoco }, { createView }] = await Promise.all([
    import('@mujoco/mujoco'), import('./view.js'),
  ]);
  const mujoco = await loadMujoco();
  const view = createView(viewport);
  let model;
  let config;
  let simulation;
  let viewPreset = 'default';

  let lastFrame;
  let lastDisplay;
  let remaining = 0;
  let dirty = true;
  let pointerDownAt = null;
  let draggedViewport = false;
  let fpsFrames = 0;
  let fpsStamp = performance.now();

  function setHelpOpen(open) {
    helpPopover.hidden = !open;
    helpToggle.setAttribute('aria-expanded', String(open));
  }

  function selectView(name) {
    viewPreset = name;
    view.setPreset(name);
    for (const button of viewButtons) {
      button.classList.toggle('is-active', button.dataset.view === name);
    }
    dirty = true;
  }

  function updateDisplay() {
    const { state, ball } = simulation;
    if (activePhase !== state.phase || activeBall !== ball.active || activeResult !== state.result) {
      activePhase = state.phase;
      activeBall = ball.active;
      activeResult = state.result;
      updateStatus();
    }
    resetBtn.disabled = switching || (state.phase === 'ready' && state.bestApex === null);
    const elapsed = state.seconds.toFixed(1);
    const values = STATS[activeMode].map(([key, , , multiplier]) => {
      const value = state[key];
      if (value === null) return '—';
      return multiplier ? (value * multiplier).toFixed(1) : String(value);
    });
    values.push(elapsed);
    const display = values.join('|');
    if (lastDisplay === display) return;
    statCells.forEach(({ value }, i) => { value.textContent = values[i]; });
    osdClock.textContent = `T+${elapsed.padStart(4, '0')}s`;
    lastDisplay = display;
  }

  function setModeBusy(busy) {
    switching = busy;
    for (const button of modeButtons) button.disabled = busy;
    dropBtn.disabled = busy || !simulation;
    resetBtn.disabled = busy || !simulation;
    if (busy || !simulation) viewport.setAttribute('aria-disabled', 'true');
    else viewport.removeAttribute('aria-disabled');
    updateStatus();
  }

  async function selectMode(mode) {
    if (switching || (simulation && mode === activeMode)) return;
    const starting = !bootOverlay.classList.contains('is-hidden');
    switchError = false;
    setModeBusy(true);
    async function load(target) {
      const next = await loadDemo(mujoco, fetchAsset, target, () => {
        // Compiling a second set of CAD meshes can exceed the browser's WASM heap limit.
        view.freezeSimulation();
        simulation?.dispose();
        model?.delete();
        simulation = null;
        model = null;
      });
      let nextSimulation;
      try {
        nextSimulation = createSimulation(mujoco, next.model, next.config, next.weights, target);
        view.setSimulation(next.model, nextSimulation, next.config, viewPreset);
      } catch (error) {
        nextSimulation?.dispose();
        next.model.delete();
        throw error;
      }
      ({ model, config } = next);
      simulation = nextSimulation;
      activeMode = target;
    }
    try {
      await load(mode);
    } catch (error) {
      if (starting) throw error;
      console.error(`Failed to load ${mode}`, error);
      switchError = true;
      if (!simulation && mode !== activeMode) {
        try { await load(activeMode); }
        catch (recoveryError) { console.error(`Failed to restore ${activeMode}`, recoveryError); }
      }
    }
    remaining = 0;
    lastFrame = undefined;
    lastDisplay = undefined;
    dirty = true;
    setModeBusy(false);
    if (simulation) updateDisplay();
    applyLanguage();
    bootOverlay.classList.add('is-hidden');
  }

  function setAim(point) {
    view.setAim(point);
    dirty = true;
  }

  function triggerDrop(x, y) {
    if (!switching && simulation?.release(x, y)) {
      switchError = false;
      dirty = true;
      updateDisplay();
    }
  }

  function triggerReset() {
    if (switching || !simulation) return;
    switchError = false;
    simulation.reset();
    remaining = 0;
    dirty = true;
    updateDisplay();
  }

  await selectMode(activeMode);

  viewport.addEventListener('pointerdown', (event) => {
    pointerDownAt = [event.clientX, event.clientY];
    draggedViewport = false;
  });

  viewport.addEventListener('pointermove', (event) => {
    if (pointerDownAt && Math.hypot(event.clientX - pointerDownAt[0], event.clientY - pointerDownAt[1]) > 5) {
      pointerDownAt = null;
      draggedViewport = true;
    }
    if (event.pointerType !== 'touch') {
      setAim(draggedViewport && event.buttons ? null : view.aimAt(event.clientX, event.clientY));
    }
  });

  viewport.addEventListener('pointerleave', () => setAim(null));

  viewport.addEventListener('click', (event) => {
    if (draggedViewport) return;
    if (pointerDownAt) {
      const moved = Math.hypot(event.clientX - pointerDownAt[0], event.clientY - pointerDownAt[1]);
      pointerDownAt = null;
      if (moved > 5) return;
    }
    const point = view.aimAt(event.clientX, event.clientY);
    if (point) triggerDrop(...point);
  });

  window.addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey || switching) return;
    if (event.key === 'Escape') {
      setHelpOpen(false);
      return;
    }
    if (event.key === '?' || (event.key === '/' && event.shiftKey)) {
      setHelpOpen(helpPopover.hidden);
      return;
    }
    if (event.key === 'r' || event.key === 'R') {
      if (!event.repeat) triggerReset();
      return;
    }
    if (event.key === 'v' || event.key === 'V') {
      if (!event.repeat) selectView('default');
      return;
    }
    if (event.key === 'Enter' || event.code === 'Space') {
      if (document.activeElement?.tagName === 'BUTTON' && document.activeElement !== dropBtn) return;
      event.preventDefault();
      if (!event.repeat) triggerDrop();
    }
  });

  for (const button of modeButtons) {
    button.addEventListener('click', () => selectMode(button.dataset.mode));
  }
  dropBtn.addEventListener('click', () => triggerDrop());
  resetBtn.addEventListener('click', triggerReset);
  helpToggle.addEventListener('click', () => setHelpOpen(helpPopover.hidden));
  helpClose.addEventListener('click', () => setHelpOpen(false));
  for (const button of viewButtons) {
    button.addEventListener('click', () => selectView(button.dataset.view));
  }

  document.addEventListener('visibilitychange', () => {
    lastFrame = undefined;
    remaining = 0;
  });

  function frame(now) {
    remaining += Math.min(0.08, (now - (lastFrame ?? now)) / 1000);
    lastFrame = now;
    fpsFrames++;
    if (now - fpsStamp >= 500) {
      const rate = Math.round((fpsFrames * 1000) / (now - fpsStamp));
      fpsEl.textContent = `${rate} FPS`;
      fpsFrames = 0;
      fpsStamp = now;
    }

    const previousTime = simulation?.data.time;
    while (simulation && !switching && remaining >= config.servoDt) {
      simulation.step();
      remaining -= config.servoDt;
    }
    const cameraMoved = view.stepCamera();
    if (simulation) updateDisplay();
    if (dirty || cameraMoved || previousTime !== simulation?.data.time) {
      view.render();
      dirty = false;
    }
    requestAnimationFrame(frame);
  }

  updateDisplay();
  requestAnimationFrame(frame);
}

start().catch((failure) => {
  console.error('Simulation initialization failed', failure);
  activePhase = 'error';
  switching = false;
  status.dataset.phase = 'error';
  applyLanguage();
  bootBar.hidden = true;
  errorEl.hidden = false;
});
