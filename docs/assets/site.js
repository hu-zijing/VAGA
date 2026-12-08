'use strict';
const $ = (selector) => document.querySelector(selector);
const main = $('#main-video');
const wrists = [$('#left-video'), $('#right-video')];
let cases = [], currentCase, selectedMethod = 'ours';
const formatTime = (n) => `${n.toFixed(2)}s`;
function syncWrists(force = false) {
  for (const video of wrists) {
    if (video.readyState && (force || Math.abs(video.currentTime - main.currentTime) > 0.15)) {
      video.currentTime = Math.min(main.currentTime, video.duration || main.currentTime);
    }
  }
}
function updateTime() {
  if (!currentCase) return;
  const t = main.currentTime;
  $('#timecode').textContent = `${t.toFixed(2)} / ${formatTime(currentCase.duration)}`;
  const position = Math.min(100, 100 * t / currentCase.duration);
  document.querySelectorAll('#timelines .playhead').forEach(el => { el.style.left = `${position}%`; });
  document.querySelectorAll('#timelines .interval').forEach(el => {
    el.classList.toggle('active', t >= Number(el.dataset.start) && t < Number(el.dataset.end));
  });
  const track = currentCase.tracks.find(row => row.id === selectedMethod);
  const active = track?.segments.filter(s => t >= s.start_sec && t < s.end_sec) || [];
  $('#instruction-label').textContent = `${track?.label || 'VAGA'} · CURRENT SUBTASK`;
  $('#current-instruction').textContent = active.length ? active.map(s => s.instruction).join(' / ') : 'No subtask is annotated at this moment.';
  syncWrists();
}
function renderTracks(example) {
  const container = $('#timelines'); container.replaceChildren();
  const order = ['ours', 'gt', 'refiner', 'roboatom', 'flora'];
  for (const id of order) {
    const track = example.tracks.find(t => t.id === id); if (!track) continue;
    const row = document.createElement('div'); row.className = 'track'; row.dataset.method = id;
    const label = document.createElement('span'); label.className = 'track-name'; label.textContent = track.label;
    const area = document.createElement('div'); area.className = 'track-area';
    const laneCount = Math.max(0, ...track.segments.map(s => s.lane || 0)) + 1;
    const lanes = Array.from({length: laneCount}, () => {
      const lane = document.createElement('div'); lane.className = 'lane'; area.append(lane); return lane;
    });
    track.segments.forEach((segment, i) => {
      const button = document.createElement('button'); button.type = 'button'; button.className = 'interval';
      const start = Math.max(0, segment.start_sec), end = Math.min(example.duration, segment.end_sec);
      button.style.left = `${100 * start / example.duration}%`;
      button.style.width = `calc(${100 * Math.max(0, end - start) / example.duration}% - 2px)`;
      button.dataset.start = start; button.dataset.end = end;
      button.textContent = end - start > example.duration * .035 ? `${i + 1}` : '';
      button.title = `${track.label}: ${formatTime(start)}–${formatTime(end)} — ${segment.instruction}`;
      button.setAttribute('aria-label', button.title);
      button.addEventListener('click', () => {
        selectedMethod = id; main.currentTime = Math.min(start + .001, end); syncWrists(true); updateTime();
      });
      lanes[segment.lane || 0].append(button);
    });
    const cursor = document.createElement('span'); cursor.className = 'playhead'; area.append(cursor);
    row.append(label, area); container.append(row);
  }
  const axis = document.createElement('div'); axis.className = 'timeline-axis';
  for (const t of [0, example.duration / 2, example.duration]) {
    const tick = document.createElement('span'); tick.textContent = `${t.toFixed(1)}s`; axis.append(tick);
  }
  container.append(axis);
}
function selectCase(index) {
  main.pause(); wrists.forEach(v => v.pause()); currentCase = cases[index]; selectedMethod = 'ours';
  $('#case-title').textContent = currentCase.title;
  $('#case-robot').textContent = currentCase.robot;
  main.preload = 'metadata'; main.poster = currentCase.poster; main.src = currentCase.views.main;
  wrists.forEach((video, i) => {
    const view = i === 0 ? 'left_wrist' : 'right_wrist';
    video.src = currentCase.views[view]; video.preload = 'metadata';
    if (currentCase.posters?.[view]) video.poster = currentCase.posters[view];
    video.load();
  });
  main.load();
  document.querySelectorAll('.case-tabs button').forEach((b, i) => {
    b.setAttribute('aria-selected', String(i === index)); b.tabIndex = i === index ? 0 : -1;
  });
  $('#demo').setAttribute('role', 'tabpanel'); $('#demo').setAttribute('aria-labelledby', `case-tab-${index}`);
  renderTracks(currentCase); updateTime(); $('#demo').setAttribute('aria-busy', 'false');
}
main.addEventListener('timeupdate', updateTime);
main.addEventListener('seeking', () => { syncWrists(true); updateTime(); });
main.addEventListener('play', () => { syncWrists(true); wrists.forEach(v => v.play().catch(() => {})); });
main.addEventListener('pause', () => wrists.forEach(v => v.pause()));
main.addEventListener('ratechange', () => wrists.forEach(v => { v.playbackRate = main.playbackRate; }));
wrists.forEach(v => v.addEventListener('loadedmetadata', () => syncWrists(true)));
async function loadExamples() {
  const response = await fetch('data/cases.json', {cache: 'no-cache'}); if (!response.ok) throw new Error('Examples unavailable');
  cases = await response.json();
  cases.forEach((example, i) => {
    const tab = document.createElement('button'); tab.type = 'button'; tab.role = 'tab';
    tab.id = `case-tab-${i}`; tab.textContent = example.title; tab.setAttribute('aria-controls', 'demo');
    tab.addEventListener('click', () => selectCase(i));
    tab.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? cases.length - 1 : (i + (event.key === 'ArrowRight' ? 1 : -1) + cases.length) % cases.length;
      selectCase(next); $('#case-tabs').children[next].focus();
    });
    $('#case-tabs').append(tab);
  });
  selectCase(0);
}
async function loadStatistics() {
  const response = await fetch('data/statistics.json?v=2', {cache: 'no-cache'}); if (!response.ok) throw new Error('Statistics unavailable');
  const stats = await response.json();
  stats.task_distribution.forEach(({category, count}) => {
    const percent = count / stats.episodes * 100;
    const row = document.createElement('div'); row.className = 'task-row';
    row.title = `${count} of ${stats.episodes} episodes`;
    const label = document.createElement('span'); label.textContent = category;
    const bar = document.createElement('div'); bar.className = 'bar-track'; bar.setAttribute('aria-hidden', 'true');
    const fill = document.createElement('div'); fill.className = 'bar-fill'; fill.style.width = `${percent / 20 * 100}%`;
    bar.append(fill);
    const value = document.createElement('span'); value.className = 'proportion'; value.textContent = `${percent.toFixed(1)}%`;
    row.append(label, bar, value); $('#task-bars').append(row);
  });
}
document.querySelectorAll('[data-link]').forEach(anchor => {
  anchor.addEventListener('click', event => {
    if (anchor.getAttribute('aria-disabled') === 'true') event.preventDefault();
  });
});
async function loadLinks() {
  const response = await fetch('data/site.json', {cache: 'no-cache'}); if (!response.ok) return;
  const links = await response.json();
  document.querySelectorAll('[data-link]').forEach(anchor => {
    const url = links[anchor.dataset.link]; if (!url || !/^https:\/\//.test(url)) return;
    anchor.href = url; anchor.target = '_blank'; anchor.rel = 'noopener';
    anchor.removeAttribute('aria-disabled'); anchor.removeAttribute('title');
  });
}
$('#copy-citation').addEventListener('click', async () => {
  const citation = $('#bibtex').textContent;
  try {
    if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(citation);
    else {
      const field = document.createElement('textarea'); field.value = citation;
      field.style.position = 'fixed'; field.style.opacity = '0'; document.body.append(field);
      field.select(); const copied = document.execCommand('copy'); field.remove();
      if (!copied) throw new Error('Clipboard unavailable');
    }
    $('#copy-status').textContent = 'BibTeX copied.';
  } catch (_) { $('#copy-status').textContent = 'Select the BibTeX text and copy it manually.'; }
});
loadExamples().catch(() => {
  $('#case-title').textContent = 'Examples could not be loaded.';
  $('#current-instruction').textContent = 'Serve this directory over HTTP, then reload the page.';
  $('#demo').setAttribute('aria-busy', 'false');
});
loadStatistics().catch(() => { $('#task-bars').textContent = 'Task statistics could not be loaded.'; });
loadLinks().catch(() => {});
