import { fetchAsset, loadDemo } from './assets.js';
import { createDuel } from './duel.js';
import './style.css';

const byId = (id) => document.getElementById(id);
const viewport = byId('viewport');
const status = byId('status');
const serveBtn = byId('serve');
const resetBtn = byId('reset');
const langBtn = byId('lang-toggle');
const viewButtons = Array.from(document.querySelectorAll('.view-btn[data-view]'));

const locales = {
  zh: {
    language: 'zh-CN', toggle: 'EN', toggleLabel: 'Switch to English',
    title: '双机对打', subtitle: '双机对打 · PPO v4 · 50 Hz', back: '返回单机沙盒',
    viewport: '三维仿真视口。拖拽旋转视角，滚轮缩放。', viewGroup: '视角预设与语言', telemetry: '本轮数据',
    views: { default: '默认', side: '侧视', top: '俯视' },
    stats: ['A 机击球', 'B 机击球', '总拍数', '时长'], serve: '开球', replay: '再开一球', reset: '重置',
    hint: '按空格开球 · 拖拽旋转视角',
    loading: '正在载入两台机械臂和 MuJoCo WASM…',
    error: '加载失败，请刷新页面或使用支持 WebGL 2 的浏览器。',
    phases: {
      loading: '正在初始化仿真', ready: '等待开球', incoming: '首球飞来',
      returning: '双机回击中', finished: '本轮结束', error: '仿真加载失败',
    },
  },
  en: {
    language: 'en', toggle: '中文', toggleLabel: '切换为中文',
    title: 'Robot vs Robot', subtitle: 'Robot vs Robot · PPO v4 · 50 Hz', back: 'Back to Sandbox',
    viewport: '3D simulation viewport. Drag to orbit and scroll to zoom.', viewGroup: 'Camera presets and language', telemetry: 'Round telemetry',
    views: { default: 'Default', side: 'Side', top: 'Top' },
    stats: ['Arm A Hits', 'Arm B Hits', 'Total Hits', 'Time'], serve: 'Serve', replay: 'Serve Again', reset: 'Reset',
    hint: 'Space to serve · Drag to orbit',
    loading: 'Loading both robot arms and MuJoCo WASM…',
    error: 'Loading failed. Refresh the page or open it in a browser that supports WebGL 2.',
    phases: {
      loading: 'Initializing sim', ready: 'Ready to serve', incoming: 'Opening lob',
      returning: 'Rally in play', finished: 'Round ended', error: 'Failed to load',
    },
  },
};
const phaseCodes = { loading: 'BOOT', ready: 'READY', incoming: 'LOB', returning: 'LIVE', finished: 'DONE', error: 'ERR' };
const statLabels = ['label-a', 'label-b', 'label-total', 'label-time'].map(byId);
const statValues = ['hits-a', 'hits-b', 'hits-total', 'seconds'].map(byId);

function detectLanguage() {
  const param = new URLSearchParams(window.location.search).get('lang');
  if (param === 'en' || param === 'zh') return param;
  try { if (localStorage.getItem('rebot_lang') === 'en') return 'en'; } catch { /* ignore storage restrictions */ }
  return 'zh';
}

let language = detectLanguage();
let phase = 'loading';

function updateStatus() {
  const t = locales[language];
  status.dataset.phase = phase;
  byId('status-code').textContent = phaseCodes[phase];
  byId('status-text').textContent = t.phases[phase];
  byId('serve-label').textContent = phase === 'ready' || phase === 'loading' ? t.serve : t.replay;
  resetBtn.disabled = phase === 'ready' || phase === 'loading' || phase === 'error';
}

function applyLanguage() {
  const t = locales[language];
  document.documentElement.lang = t.language;
  document.title = `reBot B601-RS · ${t.title}`;
  byId('mode-title').textContent = t.title;
  byId('brand-sub').textContent = t.subtitle;
  const back = byId('sandbox-link');
  back.textContent = t.back;
  back.href = `./?lang=${language}`;
  langBtn.textContent = t.toggle;
  langBtn.classList.toggle('is-active', language === 'en');
  langBtn.setAttribute('aria-label', t.toggleLabel);
  viewport.setAttribute('aria-label', t.viewport);
  byId('view-controls').setAttribute('aria-label', t.viewGroup);
  byId('telemetry').setAttribute('aria-label', t.telemetry);
  viewButtons.forEach((button) => { button.textContent = t.views[button.dataset.view]; });
  statLabels.forEach((node, i) => { node.textContent = t.stats[i]; });
  byId('reset-label').textContent = t.reset;
  byId('hint').textContent = t.hint;
  byId('boot-message').textContent = phase === 'error' ? t.error : t.loading;
  updateStatus();
}

langBtn.addEventListener('click', () => {
  language = language === 'zh' ? 'en' : 'zh';
  try { localStorage.setItem('rebot_lang', language); } catch { /* ignore storage restrictions */ }
  applyLanguage();
});

async function start() {
  const [{ default: loadMujoco }, { createView }] = await Promise.all([
    import('@mujoco/mujoco'), import('./view.js'),
  ]);
  const mujoco = await loadMujoco();
  const { model, config, weights } = await loadDemo(mujoco, fetchAsset, 'duel');
  const sim = createDuel(mujoco, model, config, weights);
  const view = createView(viewport);
  view.setSimulation(model, sim, config, 'default');
  serveBtn.disabled = false;
  byId('boot-overlay').classList.add('is-hidden');

  let lastFrame;
  let remaining = 0;
  let dirty = true;
  let lastValues = '';

  function updateDisplay() {
    const { state } = sim;
    if (phase !== state.phase) {
      phase = state.phase;
      updateStatus();
    }
    const [a, b] = state.hits;
    const values = [a, b, a + b, state.seconds.toFixed(1)];
    if (values.join('|') === lastValues) return;
    lastValues = values.join('|');
    statValues.forEach((node, i) => { node.textContent = values[i]; });
  }

  function selectView(name) {
    view.setPreset(name);
    for (const button of viewButtons) {
      const selected = button.dataset.view === name;
      button.classList.toggle('is-active', selected);
      button.setAttribute('aria-pressed', String(selected));
    }
  }

  function restart(action) {
    action();
    remaining = 0;
    dirty = true;
    updateDisplay();
  }

  serveBtn.addEventListener('click', () => restart(sim.release));
  resetBtn.addEventListener('click', () => restart(sim.reset));
  for (const button of viewButtons) button.addEventListener('click', () => selectView(button.dataset.view));
  window.addEventListener('keydown', (event) => {
    if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key.toLowerCase() === 'r') restart(sim.reset);
    if (event.key.toLowerCase() === 'v') selectView('default');
    if (event.code === 'Space' && !document.activeElement?.closest('button, a')) {
      event.preventDefault();
      restart(sim.release);
    }
  });
  document.addEventListener('visibilitychange', () => {
    lastFrame = undefined;
    remaining = 0;
  });

  function frame(now) {
    remaining += Math.min(0.08, (now - (lastFrame ?? now)) / 1000);
    lastFrame = now;
    const previousTime = sim.data.time;
    while (remaining >= config.servoDt) {
      sim.step();
      remaining -= config.servoDt;
    }
    const cameraMoved = view.stepCamera();
    updateDisplay();
    if (dirty || cameraMoved || previousTime !== sim.data.time) {
      view.render();
      dirty = false;
    }
    requestAnimationFrame(frame);
  }

  updateDisplay();
  requestAnimationFrame(frame);
}

applyLanguage();
start().catch((error) => {
  console.error('Duel simulation initialization failed', error);
  phase = 'error';
  byId('boot-bar').hidden = true;
  applyLanguage();
});
