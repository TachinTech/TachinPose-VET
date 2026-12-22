// Use the links as direct video downloads when scripts are unavailable.
const player = document.querySelector('video');
const scenes = [...document.querySelectorAll('.scene')];
const fallback = document.querySelector('.fallback');
let selected = scenes[0];

function showStatus() {
  fallback.hidden = !player.error;
  selected.querySelector('small').textContent =
    (player.error ? 'Unavailable' : player.paused ? 'Selected' : 'Playing') + ' · 0:30';
}

for (const event of ['playing', 'pause', 'error', 'loadedmetadata']) {
  player.addEventListener(event, showStatus);
}
for (const scene of scenes) {
  scene.addEventListener('click', event => {
    if (event.ctrlKey || event.shiftKey || event.altKey || event.metaKey) return;
    event.preventDefault();
    if (selected !== scene || player.error) {
      selected.removeAttribute('aria-current');
      selected.querySelector('small').textContent = '0:30';
      selected = scene;
      scene.setAttribute('aria-current', 'true');
      player.poster = scene.querySelector('img').src;
      player.setAttribute('aria-label', scene.querySelector('b').textContent + ' with projected hand landmarks');
      player.src = fallback.href = scene.href;
      fallback.hidden = true;
    }
    player.play().catch(showStatus);
  });
}
if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData) {
  player.play().catch(showStatus);
}
showStatus();

const sections = [...document.querySelectorAll('main section')];
const links = [...document.querySelectorAll('nav a:not(.home)')];
function markSection() {
  const current = sections.filter(s => s.getBoundingClientRect().top <= 140).pop() || sections[0];
  const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
  const id = atEnd ? sections.at(-1).id : current.id;
  links.forEach(link => {
    if (link.hash === '#' + id) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', markSection, {passive: true});
window.addEventListener('resize', markSection);
markSection();

const stages = document.querySelectorAll('[data-stage]');
const notes = document.querySelectorAll('[data-note]');
function highlight(stage) {
  for (const btn of stages) btn.setAttribute('aria-pressed', btn.dataset.stage === stage);
  for (const note of notes) note.hidden = note.dataset.note !== stage;
}
for (const btn of stages) btn.addEventListener('click', () => highlight(btn.dataset.stage));
highlight('a');

// Keep the table as the single source for chart labels and values.
const metricButtons = [...document.querySelectorAll('.metrics button')];
const descriptions = [
  'Mean joint error after Procrustes alignment',
  'Mean joint error relative to the wrist',
  'Mean joint error in camera coordinates'
];
const rows = [...document.querySelectorAll('tbody tr')];
const bars = document.querySelector('.bars');
function drawChart(index) {
  const values = rows.map(row => row.cells[index + 1].textContent);
  const max = Math.ceil(Math.max(...values));
  document.querySelector('#metric-description').textContent = descriptions[index] + ' (mm) · Lower is better';
  metricButtons.forEach((button, i) => button.setAttribute('aria-pressed', i === index));
  bars.replaceChildren(...rows.map((row, i) => {
    const bar = document.createElement('div');
    const track = document.createElement('span');
    const fill = document.createElement('i');
    const number = document.createElement('b');
    number.textContent = values[i];
    fill.style.width = (Number(values[i]) / max * 100) + '%';
    track.append(fill);
    bar.append(row.cells[0].textContent, track, number);
    return bar;
  }));
}
metricButtons.forEach((button, i) => button.addEventListener('click', () => drawChart(i)));
drawChart(0);
document.querySelector('.chart').hidden = false;
document.querySelector('#results details').open = false;
document.documentElement.classList.add('interactive');

for (const button of document.querySelectorAll('.copy')) {
  const original = button.textContent;
  const code = button.nextElementSibling.querySelector('code');
  button.hidden = false;
  button.setAttribute('aria-live', 'polite');
  let reset;
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected · Copy manually';
    }
    clearTimeout(reset);
    reset = setTimeout(() => { button.textContent = original; }, 2400);
  });
}
