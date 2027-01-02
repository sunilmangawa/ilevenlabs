// Client-side on-device TinyASR (dkaraush/tinyasr) orchestrator for ilevenlabs.
// Lazy-loads /wasm/tinyasr.wasm + cached .tzf.gz models only when requested,
// preserving 100/100 initial Lighthouse performance.

export interface TinyASRWord {
  text: string;
  start: number;
  end: number;
  join?: boolean;
}

export interface TinyASRResult {
  text: string;
  words: TinyASRWord[];
  language: string;
  durationS: number;
  rtf: number;
}

const LANG_TO_PACK: Record<string, string> = {
  en: "en-ru-uk.tzf.gz",
  ru: "en-ru-uk.tzf.gz",
  uk: "en-ru-uk.tzf.gz",
  es: "en-es-it-pt.tzf.gz",
  it: "en-es-it-pt.tzf.gz",
  pt: "en-es-it-pt.tzf.gz",
  fr: "fr-de.tzf.gz",
  de: "fr-de.tzf.gz",
  hi: "hi-mr-ur.tzf.gz",
  mr: "hi-mr-ur.tzf.gz",
  ur: "hi-mr-ur.tzf.gz",
  ja: "ja.tzf.gz",
  ko: "ko.tzf.gz",
  zh: "zh.tzf.gz",
  "zh-Hans": "zh.tzf.gz",
  "zh-Hant": "zh.tzf.gz",
  ar: "ar.tzf.gz",
  bn: "gu-bn-pa-si-or-as.tzf.gz",
  gu: "gu-bn-pa-si-or-as.tzf.gz",
  pa: "gu-bn-pa-si-or-as.tzf.gz",
  ta: "ta-te-kn-ml.tzf.gz",
  te: "ta-te-kn-ml.tzf.gz",
  nl: "nl-sv-no-da-is-af.tzf.gz",
  sv: "nl-sv-no-da-is-af.tzf.gz",
  da: "nl-sv-no-da-is-af.tzf.gz",
  pl: "pl-cs-sk.tzf.gz",
  cs: "pl-cs-sk.tzf.gz",
  tr: "tr-az.tzf.gz",
  vi: "vi.tzf.gz",
};

let worker: Worker | null = null;
let readyPromise: Promise<void> | null = null;
const loadedModels = new Set<string>();

async function gunzip(buf: ArrayBuffer): Promise<ArrayBuffer> {
  const head = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (head[0] !== 0x1f || head[1] !== 0x8b) return buf;
  return new Response(
    new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))
  ).arrayBuffer();
}

async function fetchCachedAsset(url: string, onStatus?: (s: string) => void, label?: string): Promise<ArrayBuffer> {
  const cacheName = "ilevenlabs-tinyasr-v1";
  try {
    const cache = await caches.open(cacheName);
    const hit = await cache.match(url);
    if (hit) return await hit.arrayBuffer();
    if (onStatus && label) onStatus(`Downloading ${label} (cached after first run)…`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
    await cache.put(url, res.clone());
    return await res.arrayBuffer();
  } catch {
    if (onStatus && label) onStatus(`Fetching ${label}…`);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
    return await res.arrayBuffer();
  }
}

async function ensureWorker(onStatus?: (s: string) => void): Promise<Worker> {
  if (worker && readyPromise) {
    await readyPromise;
    return worker;
  }
  const w = new Worker("/wasm/tinyasr-worker.js");
  worker = w;
  readyPromise = (async () => {
    onStatus?.("Loading TinyASR Rust WebAssembly + Silero VAD + TinyLID…");
    const [wasmBuf, vadGz, paraGz, lidGz] = await Promise.all([
      fetchCachedAsset("/wasm/tinyasr.wasm"),
      fetchCachedAsset("/api/tinyasr/models/silero_vad.onnx.gz", onStatus, "Silero VAD (1.9 MB)"),
      fetchCachedAsset("/api/tinyasr/models/tinypar.tpar.gz"),
      fetchCachedAsset("/api/tinyasr/models/tinylid.bin.gz", onStatus, "TinyLID (3.9 MB)"),
    ]);
    const [vad, para, lid] = await Promise.all([gunzip(vadGz), gunzip(paraGz), gunzip(lidGz)]);
    await new Promise<void>((resolve, reject) => {
      const onMsg = (ev: MessageEvent) => {
        if (ev.data.type === "ready") {
          w.removeEventListener("message", onMsg);
          resolve();
        } else if (ev.data.type === "error") {
          w.removeEventListener("message", onMsg);
          reject(new Error(ev.data.text));
        }
      };
      w.addEventListener("message", onMsg);
      w.postMessage({ type: "init", wasm: wasmBuf, vad, para, lid }, [wasmBuf, vad, para, lid]);
    });
  })();
  await readyPromise;
  return w;
}

async function ensureModelPack(w: Worker, langCode: string, onStatus?: (s: string) => void): Promise<{ file: string; lang: string }> {
  const cleanLang = langCode === "zh" ? "zh-Hans" : langCode;
  const pack = LANG_TO_PACK[cleanLang] || LANG_TO_PACK[cleanLang.split("-")[0]] || "en-ru-uk.tzf.gz";
  const resolvedLang = LANG_TO_PACK[cleanLang] ? cleanLang : cleanLang in LANG_TO_PACK ? cleanLang : "en";
  if (!loadedModels.has(pack)) {
    const gz = await fetchCachedAsset(`/api/tinyasr/models/${pack}`, onStatus, `TinyASR ${pack} (~32 MB)`);
    onStatus?.(`Unpacking & loading ${pack} into WebAssembly…`);
    const buf = await gunzip(gz);
    await new Promise<void>((resolve, reject) => {
      const onMsg = (ev: MessageEvent) => {
        if (ev.data.type === "loaded" && ev.data.file === pack) {
          w.removeEventListener("message", onMsg);
          loadedModels.add(pack);
          resolve();
        } else if (ev.data.type === "error") {
          w.removeEventListener("message", onMsg);
          reject(new Error(ev.data.text));
        }
      };
      w.addEventListener("message", onMsg);
      w.postMessage({ type: "model", file: pack, buf }, [buf]);
    });
  }
  return { file: pack, lang: resolvedLang };
}

export async function decodeAudioTo16kMono(blob: Blob): Promise<{ pcm: Float32Array; durationS: number }> {
  const tmp = new AudioContext();
  try {
    const decoded = await tmp.decodeAudioData(await blob.arrayBuffer());
    const len = Math.max(1, Math.ceil(decoded.duration * 16000));
    const off = new OfflineAudioContext(1, len, 16000);
    const src = off.createBufferSource();
    src.buffer = decoded;
    src.connect(off.destination);
    src.start();
    const rendered = await off.startRendering();
    return { pcm: rendered.getChannelData(0).slice(), durationS: decoded.duration };
  } finally {
    tmp.close().catch(() => {});
  }
}

export function joinTinyASRWords(words: TinyASRWord[]): string {
  return words
    .map((w, i) => {
      if (w.text === "\n" || w.text === "\n\n") return w.text;
      return (i > 0 && !w.join ? " " : "") + w.text;
    })
    .join("")
    .trim();
}

export async function transcribeFileWithTinyASR(
  file: Blob,
  opts: {
    lang?: string;
    onProgress?: (pct: number) => void;
    onStatus?: (msg: string) => void;
  } = {}
): Promise<TinyASRResult> {
  const w = await ensureWorker(opts.onStatus);
  opts.onStatus?.("Decoding audio to 16 kHz mono PCM…");
  const { pcm, durationS } = await decodeAudioTo16kMono(file);

  let targetLang = opts.lang || "auto";
  if (targetLang === "auto") {
    opts.onStatus?.("Detecting spoken language via TinyLID…");
    const lid = await new Promise<{ lang: string; p: number }>((resolve) => {
      const id = Math.random().toString(36).slice(2);
      const onMsg = (ev: MessageEvent) => {
        if (ev.data.type === "lid" && ev.data.id === id) {
          w.removeEventListener("message", onMsg);
          resolve({ lang: ev.data.lang || "en", p: ev.data.p || 0 });
        }
      };
      w.addEventListener("message", onMsg);
      w.postMessage({ type: "lid", id, x: pcm });
    });
    targetLang = lid.lang;
    opts.onStatus?.(`Detected language: ${targetLang} (${Math.round(lid.p * 100)}%)`);
  }

  const { file: pack, lang } = await ensureModelPack(w, targetLang, opts.onStatus);
  opts.onStatus?.(`Transcribing on-device in Rust WASM (${lang})…`);

  const words: TinyASRWord[] = [];
  return await new Promise<TinyASRResult>((resolve, reject) => {
    const onMsg = (ev: MessageEvent) => {
      const m = ev.data;
      if (m.type === "events") {
        for (const e of m.ev || []) {
          if (e.type === "commit" && Array.isArray(e.words)) {
            words.push(...e.words);
          } else if (e.type === "replace" && Array.isArray(e.words)) {
            words.splice(0, words.length, ...e.words);
          }
        }
      } else if (m.type === "progress") {
        opts.onProgress?.(Math.round((m.done || 0) * 100));
      } else if (m.type === "filedone") {
        w.removeEventListener("message", onMsg);
        opts.onProgress?.(100);
        resolve({
          text: joinTinyASRWords(words),
          words,
          language: m.lang || lang,
          durationS,
          rtf: m.rtf || 0.1,
        });
      } else if (m.type === "error") {
        w.removeEventListener("message", onMsg);
        reject(new Error(m.text));
      }
    };
    w.addEventListener("message", onMsg);
    w.postMessage({ type: "file", file: pack, lang, x: pcm }, [pcm.buffer]);
  });
}

export async function startTinyASRLiveMic(opts: {
  lang?: string;
  onUpdate: (text: string) => void;
  onStatus?: (msg: string) => void;
}): Promise<{ stop: () => Promise<void> }> {
  const w = await ensureWorker(opts.onStatus);
  const langChoice = opts.lang && opts.lang !== "auto" ? opts.lang : "en";
  const { file: pack, lang } = await ensureModelPack(w, langChoice, opts.onStatus);

  const committed: TinyASRWord[] = [];
  let openW: TinyASRWord[] = [];
  let tailW: TinyASRWord[] = [];

  const onMsg = (ev: MessageEvent) => {
    const m = ev.data;
    if (m.type === "events") {
      for (const e of m.ev || []) {
        if (e.type === "commit") {
          committed.push(...(e.words || []));
          openW = [];
          tailW = [];
        } else if (e.type === "replace") {
          committed.splice(0, committed.length, ...(e.words || []));
          openW = [];
          tailW = [];
        } else if (e.type === "partial") {
          openW = e.open || [];
          tailW = e.tail || [];
        }
      }
      opts.onUpdate(joinTinyASRWords([...committed, ...openW, ...tailW]));
    }
  };
  w.addEventListener("message", onMsg);
  w.postMessage({ type: "start", file: pack, lang });

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const ctx = new AudioContext();
  const procSrc = `class TinyResampler extends AudioWorkletProcessor{constructor(){super();this.r=sampleRate/16000;this.t=0;this.p=0;this.q=0;this.o=[]}
process(i){const c=i[0][0];if(!c)return true;const r=this.r,n=c.length,x=new Float32Array(n);
for(let j=0;j<n;j++){const a=j>0?c[j-1]:this.p,b=c[j],d=j+1<n?c[j+1]:c[j];x[j]=r>=2?(a+b+d)/3:b}
let t=this.t;while(t<n-1){const k=Math.floor(t),f=t-k,a=k<0?this.q:x[k];this.o.push(a+(x[k+1]-a)*f);t+=r}
this.t=t-n;this.p=c[n-1];this.q=x[n-1];
if(this.o.length>=640){const o=Float32Array.from(this.o);this.o=[];this.port.postMessage(o,[o.buffer])}return true}}
registerProcessor("tiny-resampler",TinyResampler)`;
  const workletUrl = URL.createObjectURL(new Blob([procSrc], { type: "text/javascript" }));
  await ctx.audioWorklet.addModule(workletUrl);
  URL.revokeObjectURL(workletUrl);

  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "tiny-resampler");
  node.port.onmessage = (ev) => {
    const pcm = ev.data as Float32Array;
    w.postMessage({ type: "audio", x: pcm }, [pcm.buffer]);
  };
  src.connect(node);
  if (ctx.state === "suspended") await ctx.resume();
  opts.onStatus?.(`TinyASR Live Mic listening (${lang})…`);

  return {
    stop: async () => {
      stream.getTracks().forEach((t) => t.stop());
      await ctx.close().catch(() => {});
      await new Promise<void>((resolve) => {
        const onStop = (ev: MessageEvent) => {
          if (ev.data.type === "stopped") {
            w.removeEventListener("message", onStop);
            w.removeEventListener("message", onMsg);
            resolve();
          }
        };
        w.addEventListener("message", onStop);
        w.postMessage({ type: "stop" });
      });
    },
  };
}
