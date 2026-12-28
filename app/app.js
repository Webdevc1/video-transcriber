const $ = id => document.getElementById(id);
const make = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
const clock = t => { t = Math.floor(t); const m = String(Math.floor(t / 60) % 60), s = String(t % 60).padStart(2, '0'); return t >= 3600 ? `${Math.floor(t / 3600)}:${m.padStart(2, '0')}:${s}` : `${m}:${s}`; };
const toSeconds = c => c.split(':').reduce((a, b) => a * 60 + +b, 0);

const STEPS = ['Get the audio', 'Listen to every word', 'Time the words', 'Check with a second listener', 'Tell the voices apart', 'Cut the subtitles', 'Look at the screen', 'Write the chapters and summary'];
let videos = [], waiting = [], work = null, shown = null, video = null, here = -1, follow = false;

// ---------- messages ----------
function note(text) { $('note').querySelector('span').textContent = text; $('note').hidden = !text; }
$('noteX').onclick = () => note('');
const trying = fn => async (...a) => { try { return await fn(...a); } catch (e) { note(String(e.message || e).replace(/^Error: /, '')); } };
async function flash(button, text) { const old = button.dataset.label ||= button.textContent; button.textContent = text; clearTimeout(button.timer); button.timer = setTimeout(() => button.textContent = old, 1600); }

// ---------- which screen ----------
function screen(name) { for (const s of ['empty', 'setup', 'work', 'result']) $(s).hidden = s !== name; }
function list() {
  const items = [];
  const entry = (title, small, current, click, pct) => {
    const b = make('button'); b.append(make('b', title), make('small', small)); b.setAttribute('aria-current', current); b.onclick = click;
    if (pct !== undefined) { const bar = make('span', '', 'bar'), i = make('i'); i.style.width = pct + '%'; bar.append(i); b.append(bar); }
    items.push(b);
  };
  if (work) entry(work.name || 'Starting', STEPS[work.step] ?? 'Starting', shown === '*work', showWork, (work.step + work.pct / 100) / STEPS.length * 100);
  for (const w of waiting) entry(w, 'Waiting', false, () => work && showWork());
  for (const v of videos) if (!work || v.name !== work.name) entry(v.name, clock(v.seconds), shown === v.name, () => showVideo(v.name));
  $('list').replaceChildren(...items);
}

// ---------- working ----------
function showWork() { shown = '*work'; screen('work'); drawWork(); list(); }
function drawWork() {
  if (!work) return;
  $('workName').textContent = work.name || 'Starting';
  $('steps').replaceChildren(...STEPS.map((s, n) => {
    const li = make('li', undefined, n < work.step ? 'done' : n === work.step ? 'now' : '');
    li.append(make('span', s));
    if (n === work.step && work.pct) li.append(make('output', work.pct + '%'));
    if (n === work.step) { const bar = make('div', '', 'bar'), i = make('i'); i.style.width = work.pct + '%'; bar.append(i); li.append(bar); }
    return li;
  }));
  $('stop').textContent = waiting.length ? 'Stop all' : 'Stop';
  $('log').replaceChildren(...work.log.map(l => make('li', l, /^(SKIPPED|WARNING|PROBLEM)/.test(l) ? 'warn' : '')));
}
function heard(e) {
  if (!work) return;
  if (e.progress !== undefined) {
    if (e.doing === 'download') work.log = [...work.log.filter(l => !l.startsWith('Downloaded ')), `Downloaded ${e.progress}% of the model`];
    else work.pct = e.progress;
  } else if (e.say) {
    const step = e.say.match(/^\[(?:\d-)?(\d)\/8\]\s*(.*)/s);
    if (step) { work.step = +step[1] - 1; work.pct = 0; if (/^Already|^\(keeping/.test(step[2])) work.log.push(step[2]); }
    else if (!/^(===|Done in|PROBLEM: that crashed)/.test(e.say)) for (const l of e.say.split('\n')) if (l.trim()) work.log.push(l.trim());
    work.log = work.log.slice(-40);
  }
  if (shown === '*work') drawWork();
  list();
}
$('stop').onclick = trying(() => bridge.stop());

// ---------- a finished video ----------
const showVideo = trying(async name => {
  video = await bridge.open(name);
  shown = name; here = -1;
  video.chapterList = video.chapters.split('\n').filter(Boolean).map(l => { const [, at, title] = l.match(/^([\d:]+) (.*)$/) || []; return { at: toSeconds(at || '0'), time: at, title }; });
  // "- **1:21** Title. What happens" (older files have no title in front)
  const points = [...video.points.matchAll(/^- (?:\*\*([\d:]+)\*\* )?(.*)$/gm)].map(m => ({ at: m[1] ? toSeconds(m[1]) : 0, time: m[1] || '', text: m[2] }));
  for (const c of video.chapterList) c.what = (points.find(p => p.time === c.time)?.text || '').replace(c.title + '. ', '');
  if (!video.chapterList.length) video.chapterList = points.map(p => ({ at: p.at, time: p.time, title: p.text, what: '' }));
  screen('result');
  $('name').textContent = name;
  $('copyChapters').hidden = !video.chapters; $('copySummary').hidden = !video.summary; $('again').hidden = !video.videoExists;
  $('summary').textContent = video.summary || 'This video has no summary yet. Run it again to get one.';
  $('chapters').replaceChildren(...video.chapterList.map(c => {
    const li = make('li'), b = make('button'); b.append(make('time', c.time), make('b', c.title)); if (c.what) b.append(make('span', c.what));
    b.onclick = () => go(c.at); li.append(b); return li;
  }));
  $('transcript').replaceChildren(...video.transcript.trim().split('\n\n').filter(Boolean).map(p => {
    const [, time, text] = p.match(/^\[([\d:]+)\] ([\s\S]*)$/) || [null, '', p];
    const game = /^(Game|Other voice): /.test(text), el = make('p', undefined, game ? 'game' : '');
    el.append(make('time', time), make('span', text)); el.dataset.at = toSeconds(time || '0'); return el;
  }));
  const wrong = [...video.misheard.matchAll(/^- ([\d:]+): `(.+?) => (.+?)`$/gm)];
  $('misheard').hidden = !wrong.length;
  $('misheard').querySelector('ul').replaceChildren(...wrong.map(([, time, said, name_]) => {
    const li = make('li'), at = make('button', time, 'plain'), t = make('span'), heard_ = make('span', said, 'heard'), fix = make('button', 'Fix it');
    at.onclick = () => go(toSeconds(time), true); at.title = 'Show it in the transcript';
    t.append(heard_, ' should be ', make('b', name_));
    fix.onclick = trying(async () => { await bridge.teach(video.name, `${said} => ${name_}`); fix.disabled = true; fix.textContent = 'Fixed'; note('Added to your glossary. Fix the others too, then press Run again to update this video.'); });
    li.append(at, t, fix); return li;
  }));
  $('left').scrollTop = $('transcript').scrollTop = 0;
  list(); draw();
});

function go(at, stay) {
  here = at;
  const ps = [...$('transcript').children], p = ps.findLast(p => +p.dataset.at <= at + 1) || ps[0];
  ps.forEach(x => x.classList.toggle('here', x === p));
  p?.scrollIntoView({ block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
  const n = video.chapterList.findLastIndex(c => c.at <= at + 1);
  [...$('chapters').children].forEach((li, i) => { li.classList.toggle('here', i === n); if (i === n && !stay) li.scrollIntoView({ block: 'nearest' }); });
  draw();
}

// ---------- the voice strip: him above the line, everyone else below it ----------
const map = $('map');
function draw() {
  if (!video || $('result').hidden) return;
  const scale = devicePixelRatio, W = map.clientWidth, H = map.clientHeight, g = map.getContext('2d');
  map.width = W * scale; map.height = H * scale; g.scale(scale, scale);
  const css = getComputedStyle(document.documentElement), color = n => css.getPropertyValue(n).trim();
  g.fillStyle = color('--panel'); g.fillRect(0, 0, W, H);
  const others = video.speech.some(s => s[2]), axis = 24, middle = others ? Math.round((H - axis) * .58) : H - axis;
  const x = t => t / video.seconds * W, step = 4, bins = Math.ceil(W / step);

  const now = here < 0 ? -1 : video.chapterList.findLastIndex(c => c.at <= here + 1);
  if (now >= 0) { const a = x(video.chapterList[now].at), b = x(video.chapterList[now + 1]?.at ?? video.seconds); g.fillStyle = color('--raise'); g.fillRect(a, 0, b - a, H - axis); }

  const loud = [new Float32Array(bins), new Float32Array(bins)], wide = video.seconds / bins;
  for (const [a, b, who] of video.speech) for (let n = Math.floor(a / wide); n <= b / wide && n < bins; n++) loud[who][n] += Math.max(0, Math.min(b, (n + 1) * wide) - Math.max(a, n * wide)) / wide;
  for (const who of [0, 1]) {
    g.fillStyle = color(who ? '--amber' : '--cyan');
    const room = who ? H - axis - middle - 8 : middle - 12;
    loud[who].forEach((v, n) => { if (v > .02) { const h = Math.max(2, Math.min(1, v) * room); g.fillRect(n * step, who ? middle + 1 : middle - 1 - h, step - 1.5, h); } });
  }
  g.fillStyle = color('--line'); g.fillRect(0, middle - .5, W, 1);

  g.font = '500 13px Atkinson, sans-serif'; g.textBaseline = 'middle';
  let free = 0;
  for (const c of video.chapterList) {
    const a = x(c.at); g.fillStyle = color('--dim'); g.fillRect(a, H - axis, 1, 7);
    const w = g.measureText(c.time).width; if (a >= free && a + 5 + w < W) { g.fillText(c.time, a + 5, H - axis / 2 + 1); free = a + w + 14; }
  }
  if (here >= 0) { g.fillStyle = color('--text'); g.fillRect(x(here) - 1, 0, 2, H - axis); }
  if (others) {
    for (const [label, y, c] of [['You', 12, '--cyan'], [/^\[[\d:]+\] Other voice: /m.test(video.transcript) ? 'Other voices' : 'Game', H - axis - 10, '--amber']]) {
      g.font = '700 13px Atkinson, sans-serif'; const w = g.measureText(label).width;
      g.fillStyle = color('--panel'); g.fillRect(4, y - 9, w + 10, 18); g.fillStyle = color(c); g.fillText(label, 9, y);
    }
  }
  map.setAttribute('aria-valuemax', Math.round(video.seconds)); map.setAttribute('aria-valuenow', Math.max(0, Math.round(here))); map.setAttribute('aria-valuetext', clock(Math.max(0, here)));
}
const timeAt = e => Math.max(0, Math.min(1, e.offsetX / map.clientWidth)) * video.seconds;
map.onclick = e => go(timeAt(e));
map.onmousemove = e => {
  const t = timeAt(e), c = video.chapterList.findLast(c => c.at <= t), tip = $('tip');
  tip.textContent = clock(t) + (c && c.title ? '  ' + c.title.slice(0, 60) : ''); tip.hidden = false;
  const half = tip.offsetWidth / 2; tip.style.left = Math.max(half, Math.min(map.clientWidth - half, e.offsetX)) + 'px';
};
map.onmouseleave = () => $('tip').hidden = true;
map.onkeydown = e => { const d = { ArrowRight: 10, ArrowLeft: -10, PageDown: 60, PageUp: -60 }[e.key]; if (d) { e.preventDefault(); go(Math.max(0, Math.min(video.seconds - 1, Math.max(0, here) + d))); } };
new ResizeObserver(draw).observe(map);
document.fonts.ready.then(draw);

$('copyChapters').onclick = trying(async e => { await bridge.copy(video.chapters); flash(e.target, 'Copied'); });
$('copySummary').onclick = trying(async e => { await bridge.copy(video.summary); flash(e.target, 'Copied'); });
$('files').onclick = trying(() => bridge.files(video.name));
$('again').onclick = trying(async () => { note(''); follow = true; await bridge.again(video.name); });

// ---------- adding videos ----------
const added = r => { if (r?.added) { follow = true; if (work) showWork(); } if (r?.refused) note(r.refused === 1 ? 'One file was left out, because it isn\'t a video or audio file.' : `${r.refused} files were left out, because they aren't video or audio files.`); };
const browse = trying(async () => { follow = true; added(await bridge.browse()); });
$('add').onclick = $('browse').onclick = browse;
$('setupGo').onclick = trying(() => bridge.setup());
let inside = 0;
addEventListener('dragenter', e => { e.preventDefault(); if (e.dataTransfer.types.includes('Files')) { inside++; $('drop').hidden = false; } });
addEventListener('dragleave', () => { inside = Math.max(0, inside - 1); if (!inside) $('drop').hidden = true; });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', trying(async e => { e.preventDefault(); inside = 0; $('drop').hidden = true; if (e.dataTransfer.files.length) { follow = true; added(await bridge.add([...e.dataTransfer.files])); } }));

for (const box of document.querySelectorAll('#settings input')) box.onchange = trying(async () => fill(await bridge.change(box.dataset.key, box.checked)));
const fill = s => document.querySelectorAll('#settings input').forEach(b => b.checked = s[b.dataset.key]);

// ---------- news from the worker ----------
bridge.on(async (name, data) => {
  if (name === 'queue') { waiting = data.waiting; list(); if (work) $('stop').textContent = waiting.length ? 'Stop all' : 'Stop'; }
  if (name === 'started') { work = { name: data.name, step: 0, pct: 0, log: [] }; if (follow || shown === null || shown === '*work' || shown === data.name) showWork(); else list(); follow = false; }
  if (name === 'progress') heard(data);
  if (name === 'finished') {
    const watching = shown === '*work', skipped = (work?.log || []).filter(l => l.startsWith('SKIPPED'));
    work = null; videos = await bridge.library();
    if (data.problem) note(`${data.name}: ${data.problem}`);
    else if (skipped.length && !data.stopped) note(`${data.name}: ${skipped.map(l => l.replace(/^SKIPPED (.)/, 'Skipped $1').replace(/([^.])$/, '$1.')).join(' ')}`);
    if (watching || shown === data.name) videos.some(v => v.name === data.name) && !data.stopped ? showVideo(data.name) : home(); else list();
  }
});
function home() { videos.length ? showVideo(videos[0].name) : (shown = null, screen('empty'), list()); }

(async () => {
  const s = await bridge.start();
  videos = s.library; waiting = s.waiting; fill(s.settings);
  if (!s.ready) { screen('setup'); list(); addEventListener('focus', async () => { if (!$('setup').hidden && (await bridge.start()).ready) home(); }); return; }
  home();
})();
