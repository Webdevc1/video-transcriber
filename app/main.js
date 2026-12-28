// Video Transcriber: the window. transcribe.py does the work; this starts it, shows its progress and the results.
const { app, BrowserWindow, Menu, Notification, clipboard, dialog, ipcMain, shell } = require('electron');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const ROOT = process.env.VT_ROOT || path.join(__dirname, '..');
const OUTPUT = path.join(ROOT, 'output');
const CONFIG = path.join(ROOT, 'config.json');
const PYTHON = process.env.VT_PYTHON || path.join(ROOT, '.venv', 'Scripts', 'python.exe');
const MEDIA = ['mp4', 'mkv', 'mov', 'avi', 'webm', 'flv', 'ts', 'm4v', 'mp3', 'wav', 'm4a', 'flac', 'ogg'];

app.setName('Video Transcriber');
app.setPath('userData', process.env.VT_DATA || path.join(app.getPath('appData'), 'video-transcriber'));
app.setAppUserModelId('The5Seas.VideoTranscriber');
if (!app.requestSingleInstanceLock()) app.exit();

let win = null, job = null;
const queue = [];
const send = (name, data) => { if (win && !win.isDestroyed()) win.webContents.send('event', name, data); };
const readJSON = (file, other) => { try { return JSON.parse(fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '')); } catch { return other; } };
const readText = file => { try { return fs.readFileSync(file, 'utf8').replace(/\r/g, ''); } catch { return ''; } };

// ---------- finished videos ----------
function library() {
  let names = [];
  try { names = fs.readdirSync(OUTPUT, { withFileTypes: true }).filter(d => d.isDirectory()).map(d => d.name); } catch { }
  return names.map(name => {
    const file = path.join(OUTPUT, name, 'words.json');
    try { return { name, at: Math.max(...fs.readdirSync(path.join(OUTPUT, name)).map(f => fs.statSync(path.join(OUTPUT, name, f)).mtimeMs)), seconds: readJSON(file, {}).seconds || 0 }; } catch { return null; }
  }).filter(v => v && v.seconds).sort((a, b) => b.at - a.at);
}

const folderOf = name => {
  const dir = path.join(OUTPUT, path.basename(String(name)));
  if (!fs.existsSync(dir)) throw new Error('That video is no longer in the output folder.');
  return dir;
};

// "## Heading" sections of summary.md
function sections(text) {
  const out = {};
  for (const part of text.split(/^## /m).slice(1)) out[part.slice(0, part.indexOf('\n')).trim()] = part.slice(part.indexOf('\n')).split(/^---$/m)[0].trim();
  return out;
}

function open(name) {
  const dir = folderOf(name);
  const words = readJSON(path.join(dir, 'words.json'), { words: [] });
  const others = new Set(readJSON(path.join(dir, 'voices.json'), { others: [] }).others);
  const s = sections(readText(path.join(dir, `${name} summary.md`)));
  const chapters = readText(path.join(dir, `${name} chapters.txt`)).trim();
  return {
    name, seconds: words.seconds || 0, video: words.video || '', videoExists: !!words.video && fs.existsSync(words.video),
    speech: words.words.map((w, i) => [w.start, w.end, others.has(i) ? 1 : 0]),
    transcript: readText(path.join(dir, `${name}.txt`)),
    summary: s.Summary || '', points: s['What happens'] || s['Main points'] || '', chapters, misheard: s['Maybe misheard'] || '',
    subtitles: fs.existsSync(path.join(dir, `${name}.srt`)),
  };
}

// ---------- running transcribe.py ----------
const ready = () => !!process.env.VT_PYTHON || (fs.existsSync(PYTHON) && fs.existsSync(path.join(ROOT, '.venv', 'setup-ok.txt')));
const waiting = () => [...(job ? job.left : []), ...queue.flat()];

function add(files) {
  if (!ready()) throw new Error('Finish the one-time setup first.');
  const good = files.filter(f => { try { return fs.statSync(f).isFile() && MEDIA.includes(path.extname(f).slice(1).toLowerCase()); } catch { return false; } });
  const busy = new Set([...waiting(), ...(job ? job.files : [])]);
  const fresh = good.filter(f => !busy.has(f));
  if (fresh.length) { queue.push(fresh); next(); }
  return { added: fresh.length, refused: files.length - good.length };
}

function next() {
  send('queue', { waiting: waiting().map(f => path.parse(f).name) });
  if (job || !queue.length) return;
  const files = queue.shift();
  const child = spawn(PYTHON, ['-u', path.join(ROOT, 'transcribe.py'), '--events', '--', ...files],
    { cwd: ROOT, windowsHide: true, detached: process.platform !== 'win32', env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' } });
  job = { child, files, left: files.slice(1), current: '', stopped: false, noise: '', ended: false, last: '' };
  const mine = job;
  let rest = '';
  child.stdout.setEncoding('utf8');
  child.stdout.on('data', text => {
    const lines = (rest + text).split('\n'); rest = lines.pop();
    for (const line of lines) {
      let e; try { e = JSON.parse(line); } catch { continue; }      // libraries print their own chatter
      if (e.video) {
        mine.current = path.parse(e.video).name;
        const seen = mine.seen ||= new Set(); seen.add(path.resolve(e.video));
        mine.left = files.filter(f => !seen.has(path.resolve(f)));
        send('queue', { waiting: waiting().map(f => path.parse(f).name) });
        send('started', { name: mine.current });
      }
      else if (e.finished) { mine.ended = true; finished(path.parse(e.finished).name, e.problem); }
      else { if (e.say) mine.last = e.say; send('progress', e); }
    }
  });
  child.stderr.setEncoding('utf8');
  child.stderr.on('data', t => { mine.noise = (mine.noise + t).slice(-3000); });
  const end = why => {
    if (job !== mine) return;
    job = null;
    if (mine.stopped) send('finished', { name: mine.current, stopped: true });
    else if (!mine.ended) {
      fs.writeFile(path.join(ROOT, 'last_error.txt'), `${files.join('\n')}\n${why}\n${mine.noise}`, () => { });
      finished(mine.current || path.parse(files[0]).name, mine.last.startsWith('PROBLEM: ') ? mine.last.slice(9) : 'It stopped before it could finish. Tell Claude; the details are in last_error.txt');
    }
    next();
  };
  child.on('error', e => end(String(e)));
  child.on('close', code => end(`exit code ${code}`));
  send('queue', { waiting: waiting().map(f => path.parse(f).name) });
}

function finished(name, problem) {
  send('finished', { name, problem: problem || '' });
  if (win && !win.isFocused()) {
    win.flashFrame(true);
    if (Notification.isSupported()) {
      const n = new Notification({ title: problem ? 'A video needs your attention' : 'Subtitles are ready', body: problem ? `${name}: ${problem}` : name });
      n.on('click', () => { win.show(); win.focus(); });
      n.show();
    }
  }
}

function stop() {
  queue.length = 0;
  if (!job) return;
  job.stopped = true;
  if (process.platform === 'win32') spawn('taskkill', ['/pid', String(job.child.pid), '/T', '/F'], { windowsHide: true });
  else try { process.kill(-job.child.pid, 'SIGKILL'); } catch { job.child.kill('SIGKILL'); }
}

// ---------- glossary ----------
const squash = s => s.replace(/[\W_]+/g, '').toLowerCase();
function glossaryFor(video) {
  const parts = String(video).split(/[\\/]/).map(squash);
  try {
    for (const f of fs.readdirSync(path.join(ROOT, 'glossaries')).filter(f => f.endsWith('.txt')))
      if (parts.some(p => p.includes(squash(path.parse(f).name)))) return path.join(ROOT, 'glossaries', f);
  } catch { }
  return path.join(ROOT, 'glossary.txt');
}
function teach(name, line) {
  if (!/^[^\n]{1,80} => [^\n]{1,80}$/.test(line)) throw new Error('That line is not a correction.');
  const file = glossaryFor(readJSON(path.join(folderOf(name), 'words.json'), {}).video || '');
  const text = readText(file);
  if (!text.split('\n').includes(line)) fs.writeFileSync(file, text.replace(/\n*$/, '\n') + line + '\n');
}

// ---------- settings ----------
const SWITCHES = ['look_at_screen', 'second_listener', 'tell_voices_apart', 'voices_in_subtitles', 'keep_stumbles'];
function settings() {
  const c = readJSON(CONFIG, {});
  return { look_at_screen: c.look_at_screen !== false, second_listener: c.second_listener !== false, tell_voices_apart: c.tell_voices_apart !== false, voices_in_subtitles: !!c.voices_in_subtitles, keep_stumbles: c.subtitle_stumbles === 'keep' };
}
function change(key, on) {
  if (!SWITCHES.includes(key)) return settings();
  const c = readJSON(CONFIG, null);
  if (!c) throw new Error('config.json has a typo in it, so settings can\'t be changed here.');
  if (key === 'keep_stumbles') c.subtitle_stumbles = on ? 'keep' : 'remove'; else c[key] = !!on;
  fs.writeFileSync(CONFIG, JSON.stringify(c, null, 2));
  return settings();
}

// ---------- window ----------
const handle = (name, fn) => ipcMain.handle(name, async (_e, ...a) => { try { return { ok: await fn(...a) }; } catch (e) { return { error: String(e.message || e) }; } });
handle('start', () => ({ ready: ready(), library: library(), settings: settings(), waiting: waiting().map(f => path.parse(f).name), running: job ? job.current : '' }));
handle('library', library);
handle('open', open);
handle('add', add);
handle('browse', async () => {
  const r = await dialog.showOpenDialog(win, { title: 'Pick videos', buttonLabel: 'Add', properties: ['openFile', 'multiSelections'], filters: [{ name: 'Video and audio', extensions: MEDIA }] });
  return r.canceled ? { added: 0, refused: 0 } : add(r.filePaths);
});
handle('again', name => { const v = readJSON(path.join(folderOf(name), 'words.json'), {}).video; if (!v || !fs.existsSync(v)) throw new Error('The video file has moved. Drop it in again.'); return add([v]); });
handle('stop', stop);
handle('copy', text => clipboard.writeText(String(text)));
handle('files', name => shell.openPath(folderOf(name)));
handle('teach', teach);
handle('change', change);
handle('setup', () => { spawn('cmd.exe', ['/c', 'start', '', path.join(ROOT, 'setup.bat')], { cwd: ROOT, detached: true, stdio: 'ignore' }).unref(); });

function show() {
  win = new BrowserWindow({
    width: 1120, height: 760, minWidth: 720, minHeight: 520, backgroundColor: '#08262f', show: false, title: 'Video Transcriber', icon: path.join(__dirname, 'app.ico'),
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  Menu.setApplicationMenu(null);
  win.webContents.on('will-navigate', e => e.preventDefault());       // a video dropped outside the drop code must not replace the page
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  win.once('ready-to-show', () => win.show());
  win.on('focus', () => win.flashFrame(false));
  win.on('close', e => {
    if (!job) return;
    const pick = dialog.showMessageBoxSync(win, { type: 'question', buttons: ['Keep working', 'Stop and close'], defaultId: 0, cancelId: 0, message: 'A video is still being transcribed.', detail: 'If you stop now, the finished steps are kept and the next run continues from there.' });
    if (pick === 0) e.preventDefault(); else stop();
  });
  win.loadFile(path.join(__dirname, 'index.html'));
}
app.on('second-instance', () => { if (win) { if (win.isMinimized()) win.restore(); win.show(); win.focus(); } });
app.on('window-all-closed', () => app.quit());
app.whenReady().then(show);
