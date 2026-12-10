import { loadDemo } from './assets.js';
import { createSimulation } from './simulation.js';
import './style.css';

const byId = (id) => document.getElementById(id);
const viewport = byId('viewport');
const resetBtn = byId('reset');
const dropBtn = byId('drop-btn');
const dropLabel = byId('drop-label');
const status = byId('status');
const statusCode = byId('status-code');
const statusText = byId('status-text');
const hits = byId('hits');
const apex = byId('apex');
const best = byId('best');
const seconds = byId('seconds');
const fpsEl = byId('fps');
const osdClock = byId('osd-clock');
const hint = byId('hint');
const bootOverlay = byId('boot-overlay');
const bootMessage = byId('boot-message');
const bootBar = byId('boot-bar');
const errorEl = byId('error');
const helpToggle = byId('help-toggle');
const helpPopover = byId('help-popover');
const helpClose = byId('help-close');
const viewButtons = Array.from(document.querySelectorAll('.view-btn'));

const PHASES = {
  ready: { code: 'READY', text: '等待放球' },
  falling: { code: 'DROP', text: '球体下落中' },
  bouncing: { code: 'LIVE', text: '策略颠球中' },
  finished: { code: 'DONE', text: '本轮结束 · 可继续放球' },
};

async function fetchAsset(name, compressed) {
  const url = new URL(`demo/${name}`, document.baseURI);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${name} (HTTP ${response.status})`);
  if (!compressed) return response.arrayBuffer();
  const inflated = response.body.pipeThrough(new DecompressionStream('gzip'));
  return new Response(inflated).arrayBuffer();
}

async function start() {
  bootMessage.textContent = '正在载入 MuJoCo WASM 与机械臂网格…';
  const [{ default: loadMujoco }, { createView }] = await Promise.all([
    import('@mujoco/mujoco'), import('./view.js'),
  ]);
  const mujoco = await loadMujoco();
  const { model, config, weights } = await loadDemo(mujoco, fetchAsset);
  const simulation = createSimulation(mujoco, model, config, weights);
  const view = createView(viewport, model, simulation, config);
  const { state, ball } = simulation;

  viewport.removeAttribute('aria-disabled');
  dropBtn.disabled = false;
  bootOverlay.classList.add('is-hidden');

  let lastFrame;
  let lastDisplay;
  let remaining = 0;
  let dirty = true;
  let pointerDownAt = null;
  let fpsFrames = 0;
  let fpsStamp = performance.now();

  function setHelpOpen(open) {
    helpPopover.hidden = !open;
    helpToggle.setAttribute('aria-expanded', String(open));
  }

  function selectView(name) {
    view.setPreset(name);
    for (const button of viewButtons) {
      button.classList.toggle('is-active', button.dataset.view === name);
    }
    dirty = true;
  }

  function updateDisplay() {
    if (status.dataset.phase !== state.phase) {
      const meta = PHASES[state.phase];
      status.dataset.phase = state.phase;
      statusCode.textContent = meta.code;
      statusText.textContent = meta.text;
      resetBtn.disabled = state.phase === 'ready' && state.bestApex === null;
      dropBtn.disabled = false;
      dropLabel.textContent = ball.active ? '重新放球' : '放球';
      hint.classList.toggle('is-quiet', ball.active);
      hint.textContent = ball.active
        ? '点击圆圈或按空格可随时放置新球（旧球自动消失）· R 重置'
        : '点击拍上方圆圈放置单球 · 空格在圆心放球 · 拖拽旋转视角';
    }
    const elapsed = state.seconds.toFixed(1);
    const display = `${state.phase}:${state.hits}:${state.apex}:${state.bestApex}:${elapsed}:${ball.active}`;
    if (lastDisplay === display) return;
    hits.textContent = state.hits;
    apex.textContent = state.apex === null ? '—' : (state.apex * 100).toFixed(1);
    best.textContent = state.bestApex === null ? '—' : (state.bestApex * 100).toFixed(1);
    seconds.textContent = elapsed;
    osdClock.textContent = `T+${elapsed.padStart(4, '0')}s`;
    lastDisplay = display;
  }

  function setAim(point) {
    view.setAim(point);
    dirty = true;
  }

  function triggerDrop(x, y) {
    if (simulation.release(x, y)) {
      dirty = true;
      updateDisplay();
    }
  }

  function triggerReset() {
    simulation.reset();
    remaining = 0;
    dirty = true;
    updateDisplay();
  }

  viewport.addEventListener('pointerdown', (event) => {
    pointerDownAt = [event.clientX, event.clientY];
  });

  viewport.addEventListener('pointermove', (event) => {
    if (event.pointerType !== 'touch') setAim(view.aimAt(event.clientX, event.clientY));
  });

  viewport.addEventListener('pointerleave', () => setAim(null));

  viewport.addEventListener('click', (event) => {
    if (pointerDownAt) {
      const moved = Math.hypot(event.clientX - pointerDownAt[0], event.clientY - pointerDownAt[1]);
      pointerDownAt = null;
      if (moved > 5) return;
    }
    const point = view.aimAt(event.clientX, event.clientY);
    if (point) triggerDrop(...point);
  });

  window.addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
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

    const previousTime = simulation.data.time;
    while (remaining >= config.servoDt) {
      simulation.step();
      remaining -= config.servoDt;
    }
    const cameraMoved = view.stepCamera();
    updateDisplay();
    if (dirty || cameraMoved || previousTime !== simulation.data.time) {
      view.render();
      dirty = false;
    }
    requestAnimationFrame(frame);
  }

  updateDisplay();
  requestAnimationFrame(frame);
}

start().catch((failure) => {
  console.error('Bounce simulation initialization failed', failure);
  status.dataset.phase = 'error';
  statusCode.textContent = 'ERR';
  statusText.textContent = '仿真加载失败';
  bootMessage.textContent = '启动阶段发生错误，未能初始化仿真环境。';
  bootBar.hidden = true;
  errorEl.textContent = '请使用支持 WebGL 2 的现代浏览器打开此页面，或刷新页面后重试。';
  errorEl.hidden = false;
});
