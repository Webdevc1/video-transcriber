const { contextBridge, ipcRenderer, webUtils } = require('electron');
const ask = name => async (...a) => { const r = await ipcRenderer.invoke(name, ...a); if (r.error) throw new Error(r.error); return r.ok; };
const calls = ['start', 'library', 'open', 'browse', 'again', 'stop', 'copy', 'files', 'teach', 'change', 'setup'];
contextBridge.exposeInMainWorld('bridge', {
  ...Object.fromEntries(calls.map(c => [c, ask(c)])),
  add: files => ask('add')([...files].map(f => webUtils.getPathForFile(f)).filter(Boolean)),
  on: fn => { ipcRenderer.on('event', (_e, name, data) => fn(name, data)); },
});
