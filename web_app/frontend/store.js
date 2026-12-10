/* Scan history kept only on this device (IndexedDB, with a localStorage fallback).
   Nothing here is sent to the server. */
(function (root) {
  'use strict';
  const DB = 'dermascanai';
  const STORE = 'scans';
  const LS_KEY = 'dermascanai.scans';
  let dbp = null;

  function openDb() {
    if (dbp) return dbp;
    dbp = new Promise((resolve) => {
      if (!root.indexedDB) { resolve(null); return; }
      let req;
      try { req = root.indexedDB.open(DB, 1); } catch (e) { resolve(null); return; }
      req.onupgradeneeded = () => {
        const s = req.result.createObjectStore(STORE, { keyPath: 'id' });
        s.createIndex('lesion', 'lesion');
        s.createIndex('at', 'at');
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    });
    return dbp;
  }

  function lsRead() {
    try { return JSON.parse(root.localStorage.getItem(LS_KEY) || '[]'); } catch (e) { return []; }
  }
  function lsWrite(list) {
    try { root.localStorage.setItem(LS_KEY, JSON.stringify(list)); return true; } catch (e) { return false; }
  }

  function tx(db, mode, fn) {
    return new Promise((resolve, reject) => {
      const t = db.transaction(STORE, mode);
      const s = t.objectStore(STORE);
      const r = fn(s);
      t.oncomplete = () => resolve(r && 'result' in r ? r.result : undefined);
      t.onerror = () => reject(t.error);
      t.onabort = () => reject(t.error);
    });
  }

  async function add(scan) {
    const db = await openDb();
    if (db) return tx(db, 'readwrite', (s) => s.put(scan));
    const list = lsRead().filter((x) => x.id !== scan.id);
    list.push(scan);
    while (list.length && !lsWrite(list)) { list.shift(); } // drop the oldest if storage is full
    return undefined;
  }

  async function all() {
    const db = await openDb();
    const list = db ? await tx(db, 'readonly', (s) => s.getAll()) : lsRead();
    return (list || []).sort((a, b) => b.at - a.at);
  }

  async function remove(id) {
    const db = await openDb();
    if (db) return tx(db, 'readwrite', (s) => s.delete(id));
    lsWrite(lsRead().filter((x) => x.id !== id));
    return undefined;
  }

  async function clear() {
    const db = await openDb();
    if (db) return tx(db, 'readwrite', (s) => s.clear());
    lsWrite([]);
    return undefined;
  }

  // group scans by lesion name, newest first inside each group
  function groupByLesion(list) {
    const groups = new Map();
    for (const s of list) {
      const k = (s.lesion || '').trim() || '';
      if (!groups.has(k)) groups.set(k, []);
      groups.get(k).push(s);
    }
    return groups;
  }

  // change between two scans of the same lesion (older a, newer b)
  function compare(a, b) {
    const classes = Object.keys(Object.assign({}, a.probs || {}, b.probs || {}));
    const rows = classes.map((k) => ({ cls: k, before: (a.probs || {})[k] || 0, after: (b.probs || {})[k] || 0 }))
      .map((r) => Object.assign(r, { delta: r.after - r.before }))
      .sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta));
    const days = Math.round((b.at - a.at) / 86400000);
    return { rows: rows, days: days, levelChanged: a.level !== b.level, from: a.level, to: b.level };
  }

  const api = { add, all, remove, clear, groupByLesion, compare };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DSStore = api;
})(typeof window !== 'undefined' ? window : this);
