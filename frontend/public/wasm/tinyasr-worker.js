// Dedicated Web Worker for dkaraush/tinyasr (Apache 2.0) Rust WebAssembly ASR + TinyLID.
// Runs 100% on-device with Silero VAD, INT4 Zipformer models, and TinyPar punctuation.

let x = null;
let MEM = null;
let vad = null;
let para = null;
const models = {};
const BEAM = 1;
let session = 0;
let activeModel = 0;
let lidHandle = 0;
let lidLangs = [];

const mem = () => new Uint8Array(MEM.buffer);
function readStr(p) {
  if (!p) return "";
  const m = mem();
  let e = p;
  while (m[e]) e++;
  return new TextDecoder().decode(m.slice(p, e));
}

function put(bytes) {
  const p = x.tinyasr_alloc(bytes.length);
  mem().set(bytes, p);
  return [p, bytes.length];
}
function cstr(s) {
  return put(new TextEncoder().encode(s + "\0"));
}
function free([p, n]) {
  x.tinyasr_dealloc(p, n);
}
function withPcm(arr, fn) {
  const p = x.tinyasr_alloc(arr.length * 4);
  new Float32Array(MEM.buffer, p, arr.length).set(arr);
  try {
    return fn(p);
  } finally {
    x.tinyasr_dealloc(p, arr.length * 4);
  }
}

function create(make, lang) {
  const l = cstr(lang || "");
  const err = x.tinyasr_alloc(512);
  mem()[err] = 0;
  const p = make(l[0], err, 512);
  const msg = readStr(err);
  free(l);
  x.tinyasr_dealloc(err, 512);
  if (!p) throw new Error(msg || "Unable to initialize TinyASR session");
  return p;
}

function stopSession() {
  if (!session) return;
  const raw = readStr(x.tinyasr_session_finish(session));
  if (raw) postMessage({ type: "events", ev: JSON.parse(raw) });
  x.tinyasr_session_free(session);
  session = 0;
}

onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.type === "init") {
      vad = new Uint8Array(m.vad);
      para = m.para ? new Uint8Array(m.para) : null;
      const mod = await WebAssembly.compile(m.wasm);
      const inst = await WebAssembly.instantiate(mod, {
        env: { now: () => performance.now() / 1000 },
      });
      x = inst.exports;
      MEM = x.memory;
      if (m.lid) {
        const lb = new Uint8Array(m.lid);
        const lp = x.tinylid_alloc(lb.length);
        mem().set(lb, lp);
        lidHandle = x.tinylid_load(lp, lb.length);
        x.tinylid_dealloc(lp, lb.length);
        const n = x.tinylid_num_languages(lidHandle);
        lidLangs = [];
        for (let i = 0; i < n; i++) lidLangs.push(readStr(x.tinylid_language(lidHandle, i)));
      }
      postMessage({ type: "ready", lidLangs });
    } else if (m.type === "model") {
      if (!models[m.file]) {
        const t = performance.now();
        const a = put(new Uint8Array(m.buf));
        const v = put(vad);
        const err = x.tinyasr_alloc(256);
        const handle = x.tinyasr_load(a[0], a[1], v[0], v[1], err, 256);
        free(a);
        free(v);
        const msg = readStr(err);
        x.tinyasr_dealloc(err, 256);
        if (!handle) throw new Error(msg || "Failed to load model " + m.file);
        if (para) {
          const pb = put(para);
          const pe = x.tinyasr_alloc(256);
          x.tinyasr_set_para(handle, pb[0], pb[1], pe, 256);
          free(pb);
          x.tinyasr_dealloc(pe, 256);
        }
        models[m.file] = handle;
        postMessage({ type: "loaded", file: m.file, ms: performance.now() - t });
      } else {
        postMessage({ type: "loaded", file: m.file, ms: 0 });
      }
    } else if (m.type === "lid") {
      if (!lidHandle || !lidLangs.length) {
        postMessage({ type: "lid", id: m.id, lang: "en", p: 1 });
        return;
      }
      const len = Math.min(m.x.length, 16000 * 30);
      const a = x.tinylid_alloc(len * 4);
      const o = x.tinylid_alloc(lidLangs.length * 4);
      new Float32Array(MEM.buffer, a, len).set(m.x.subarray(0, len));
      const rc = x.tinylid_predict(lidHandle, a, len, 16000, 0, o);
      const probs = new Float32Array(MEM.buffer, o, lidLangs.length).slice();
      x.tinylid_dealloc(a, len * 4);
      x.tinylid_dealloc(o, lidLangs.length * 4);
      let bestIdx = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[bestIdx]) bestIdx = i;
      postMessage({
        type: "lid",
        id: m.id,
        lang: rc === 0 ? lidLangs[bestIdx] : "en",
        p: rc === 0 ? probs[bestIdx] : 0,
      });
    } else if (m.type === "start") {
      stopSession();
      activeModel = models[m.file];
      session = create((l, err, n) => x.tinyasr_session_new(activeModel, l, x.tinyasr_clock(), BEAM, 0, err, n), m.lang);
    } else if (m.type === "audio") {
      if (session) {
        const raw = readStr(withPcm(m.x, (p) => x.tinyasr_session_push(session, p, m.x.length)));
        if (raw) postMessage({ type: "events", ev: JSON.parse(raw) });
      }
    } else if (m.type === "stop") {
      stopSession();
      postMessage({ type: "stopped" });
    } else if (m.type === "file") {
      stopSession();
      const t = performance.now();
      const totalSec = m.x.length / 16000;
      const f = create((l, err, n) => x.tinyasr_file_new(models[m.file], l, BEAM, err, n), m.lang);
      const drain = () => {
        for (let r; (r = x.tinyasr_file_next(f)); ) {
          postMessage({ type: "events", ev: [{ type: "commit", words: JSON.parse(readStr(r)) }] });
          postMessage({
            type: "progress",
            done: totalSec > 0 ? Math.min(1, x.tinyasr_file_position(f) / totalSec) : 1,
            lang: readStr(x.tinyasr_file_lang(f)),
          });
        }
      };
      for (let off = 0; off < m.x.length; off += 80000) {
        const ch = m.x.subarray(off, Math.min(off + 80000, m.x.length));
        withPcm(ch, (p) => x.tinyasr_file_push(f, p, ch.length));
        drain();
      }
      x.tinyasr_file_finish(f);
      drain();
      const lang = readStr(x.tinyasr_file_lang(f));
      x.tinyasr_file_free(f);
      postMessage({
        type: "filedone",
        rtf: totalSec > 0 ? (performance.now() - t) / 1000 / totalSec : 0.1,
        lang,
      });
    }
  } catch (err) {
    postMessage({ type: "error", text: String((err && err.stack) || err) });
  }
};
