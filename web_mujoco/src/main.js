import { loadDemo } from './assets.js';
import { createSimulation } from './simulation.js';
import './style.css';

const byId = (id) => document.getElementById(id);
const viewport = byId('viewport');
const reset = byId('reset');
const status = byId('status');
const balls = byId('balls');
const hits = byId('hits');
const apex = byId('apex');
const seconds = byId('seconds');
const phases = { ready: '等待放球', falling: '球正在下落', bouncing: '策略运行中', finished: '可以继续放球' };

async function fetchAsset(name, compressed) {
  const url = new URL(`demo/${name}`, document.baseURI);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${name} (HTTP ${response.status})`);
  if (!compressed) return response.arrayBuffer();
  const inflated = response.body.pipeThrough(new DecompressionStream('gzip'));
  return new Response(inflated).arrayBuffer();
}

async function start() {
  const [{ default: loadMujoco }, { createView }] = await Promise.all([
    import('@mujoco/mujoco'), import('./view.js'),
  ]);
  const mujoco = await loadMujoco();
  const { model, config, weights } = await loadDemo(mujoco, fetchAsset);
  const simulation = createSimulation(mujoco, model, config, weights);
  const view = createView(viewport, model, simulation, config);
  const { state } = simulation;
  viewport.removeAttribute('aria-disabled');
  let lastFrame;
  let lastDisplay;
  let remaining = 0;
  let dirty = false;

  function updateDisplay() {
    if (status.dataset.phase !== state.phase) {
      status.dataset.phase = state.phase;
      status.textContent = phases[state.phase];
      reset.disabled = state.phase === 'ready';
    }
    const elapsed = state.seconds.toFixed(1);
    const display = `${state.phase}:${state.balls}:${state.hits}:${state.apex}:${elapsed}`;
    if (lastDisplay === display) return;
    balls.textContent = state.balls;
    hits.textContent = state.hits;
    apex.textContent = state.apex === null ? '—' : (state.apex * 100).toFixed(1);
    seconds.textContent = elapsed;
    lastDisplay = display;
  }

  function setAim(point) {
    view.setAim(point);
    dirty = true;
  }

  viewport.addEventListener('pointermove', (event) => {
    if (event.pointerType !== 'touch') setAim(view.aimAt(event.clientX, event.clientY));
  });
  viewport.addEventListener('pointerleave', () => setAim(null));
  viewport.addEventListener('click', (event) => {
    const point = view.aimAt(event.clientX, event.clientY);
    if (point && simulation.release(...point)) {
      dirty = true;
      updateDisplay();
    }
  });
  viewport.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.code !== 'Space') return;
    event.preventDefault();
    if (!event.repeat && simulation.release()) {
      dirty = true;
      updateDisplay();
    }
  });
  reset.addEventListener('click', () => {
    simulation.reset();
    remaining = 0;
    dirty = true;
    updateDisplay();
  });
  document.addEventListener('visibilitychange', () => {
    lastFrame = undefined;
    remaining = 0;
  });

  function frame(now) {
    remaining += Math.min(0.08, (now - (lastFrame ?? now)) / 1000);
    lastFrame = now;
    const previousTime = simulation.data.time;
    while (remaining >= config.servoDt) {
      simulation.step();
      remaining -= config.servoDt;
    }
    updateDisplay();
    if (dirty || previousTime !== simulation.data.time) {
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
  status.textContent = '仿真加载失败';
  const error = byId('error');
  error.textContent = '请用支持 WebGL 2 的浏览器打开此页面，或刷新后重试。';
  error.hidden = false;
});
