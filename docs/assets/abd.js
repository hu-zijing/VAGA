(() => {
  'use strict';
  const root = document.querySelector('#abd-demo');
  const q = s => root.querySelector(s);
  const video = q('#abd-main-video');
  const wrists = [q('#abd-left-video'), q('#abd-right-video')];
  const chart = q('#abd-chart'), track = q('#abd-events');
  const ns = 'http://www.w3.org/2000/svg';
  let data, edges, intervals, cursor, dot, lastActive = -1, width = 800, raf;
  const margin = {left: 44, right: 12, top: 16, bottom: 28};
  const height = 200;
  const fmt = t => `${t.toFixed(2)}s`;
  const x = t => margin.left + t / data.duration * (width - margin.left - margin.right);
  const y = p => height - margin.bottom - p * (height - margin.top - margin.bottom);
  function svg(tag, attrs = {}, text) {
    const el = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    if (text !== undefined) el.textContent = text;
    chart.append(el); return el;
  }
  function sync(force = false) {
    wrists.forEach(w => {
      if (w.readyState && (force || Math.abs(w.currentTime - video.currentTime) > .15)) {
        w.currentTime = Math.min(video.currentTime, w.duration || video.currentTime);
      }
    });
  }
  function seek(t) {
    video.currentTime = Math.max(0, Math.min(data.duration - .001, t));
    sync(true); update();
  }
  function update() {
    if (!data || !cursor) return;
    const t = Math.min(video.currentTime, data.duration);
    const frame = Math.min(data.frame_count - 1, Math.max(0, Math.round(t * data.fps)));
    cursor.setAttribute('x1', x(t)); cursor.setAttribute('x2', x(t));
    dot.setAttribute('cx', x(data.timestamps[frame])); dot.setAttribute('cy', y(data.scores[frame]));
    q('#abd-event-cursor').style.left = `${100 * t / data.duration}%`;
    q('#abd-timecode').textContent = `${t.toFixed(2)} / ${fmt(data.duration)}`;
    q('#abd-active-score').textContent = `p = ${data.scores[frame].toFixed(3)}`;
    let active = edges.findIndex((start, i) => i < edges.length - 1 && t >= start && t < edges[i + 1]);
    if (active < 0) active = edges.length - 2;
    if (active !== lastActive) {
      if (lastActive >= 0) intervals[lastActive].classList.remove('active');
      intervals[active].classList.add('active'); lastActive = active;
      q('#abd-active-event').textContent = `Action event ${active + 1} · ${fmt(edges[active])}–${fmt(edges[active + 1])}`;
    }
    chart.setAttribute('aria-valuenow', t.toFixed(2));
    chart.setAttribute('aria-valuetext', `${fmt(t)}, boundary probability ${data.scores[frame].toFixed(3)}`);
    sync();
  }
  function draw() {
    width = Math.max(240, chart.clientWidth);
    chart.setAttribute('viewBox', `0 0 ${width} ${height}`); chart.replaceChildren();
    for (const p of [0, .5, 1]) {
      svg('line', {x1: x(0), x2: x(data.duration), y1: y(p), y2: y(p), class: 'abd-grid'});
      svg('text', {x: margin.left - 9, y: y(p) + 4, 'text-anchor': 'end'}, String(p));
    }
    const step = width < 500 ? 20 : 10;
    for (let t = 0; t < data.duration - 3; t += step) {
      if (t > 0 && x(data.duration) - x(t) < 55) continue;
      svg('text', {x: x(t), y: height - 7, 'text-anchor': 'middle'}, `${t}s`);
    }
    svg('text', {x: x(data.duration), y: height - 7, 'text-anchor': 'end'}, `${data.duration.toFixed(1)}s`);
    svg('line', {x1:x(0), x2:x(data.duration), y1:y(data.threshold), y2:y(data.threshold), class:'abd-threshold'});
    const path = data.scores.map((p, i) => `${i ? 'L' : 'M'}${x(data.timestamps[i]).toFixed(2)},${y(p).toFixed(2)}`).join(' ');
    svg('path', {d:path, class:'abd-probability'});
    data.boundaries.forEach(i => svg('circle', {cx:x(data.timestamps[i]), cy:y(data.scores[i]), r:2.4, class:'abd-peak'}));
    cursor = svg('line', {x1:x(0), x2:x(0), y1:y(1), y2:y(0), class:'abd-cursor'});
    dot = svg('circle', {cx:x(0),cy:y(data.scores[0]),r:4,class:'abd-current-point'});
    update();
  }
  async function load() {
    const res = await fetch('data/abd.json', {cache: 'no-cache'}); if (!res.ok) throw new Error('ABD example unavailable');
    data = await res.json(); edges = [0, ...data.boundary_seconds, data.duration];
    q('#abd-case-title').textContent = data.title;
    chart.setAttribute('aria-valuemax', data.duration);
    intervals = edges.slice(0, -1).map((start, i) => {
      const end = edges[i + 1];
      const b = document.createElement('button'); b.type = 'button'; b.className = 'abd-event';
      b.style.left = `${100 * start / data.duration}%`;
      b.style.width = `calc(${100 * (end - start) / data.duration}% - 1px)`;
      b.title = `Action event ${i + 1}: ${fmt(start)}–${fmt(end)}`;
      b.setAttribute('aria-label', b.title);
      b.addEventListener('click', () => seek(start + .001)); track.append(b); return b;
    });
    const marker = document.createElement('span'); marker.id = 'abd-event-cursor'; track.append(marker);
    ['main', 'left_wrist', 'right_wrist'].forEach((view, i) => {
      const v = [video, ...wrists][i]; v.poster = data.posters[view]; v.src = data.views[view]; v.load();
    });
    new ResizeObserver(draw).observe(chart); draw();
    root.setAttribute('aria-busy', 'false');
  }
  function animate() {
    update(); if (!video.paused && !video.ended) raf = requestAnimationFrame(animate);
  }
  video.addEventListener('timeupdate', update);
  video.addEventListener('seeking', () => { sync(true); update(); });
  video.addEventListener('play', () => {
    sync(true); wrists.forEach(w => w.play().catch(() => {})); cancelAnimationFrame(raf); animate();
  });
  for (const event of ['pause', 'ended']) video.addEventListener(event, () => {
    cancelAnimationFrame(raf); wrists.forEach(w => w.pause()); update();
  });
  video.addEventListener('ratechange', () => wrists.forEach(w => { w.playbackRate = video.playbackRate; }));
  wrists.forEach(w => w.addEventListener('loadedmetadata', () => sync(true)));
  chart.addEventListener('pointerdown', e => {
    if (!data) return;
    const rect = chart.getBoundingClientRect(); seek((e.clientX - rect.left - margin.left) / (width - margin.left - margin.right) * data.duration);
  });
  chart.addEventListener('keydown', e => {
    if (!data || !['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return;
    e.preventDefault();
    const t = e.key === 'Home' ? 0 : e.key === 'End' ? data.duration : video.currentTime + (e.key === 'ArrowRight' ? 1 : -1) / data.fps;
    seek(t);
  });
  load().catch(() => { q('#abd-case-title').textContent = 'ABD example could not be loaded.'; root.setAttribute('aria-busy', 'false'); });
})();
