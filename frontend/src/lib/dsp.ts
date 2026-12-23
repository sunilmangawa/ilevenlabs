// Zero-bloat Rust WebAssembly DSP loader with safe pure-TS fallback.
// When `/wasm/ilevenlabs_dsp.wasm` is compiled & present, all waveform peak
// analysis, vocal mastering, reverb, RMS metering, and live formant previews
// execute directly in Rust WebAssembly.

export interface RustDSPExports {
  memory: WebAssembly.Memory;
  dsp_version: () => number;
  dsp_alloc: (len: number) => number;
  dsp_free: (ptr: number, len: number) => void;
  extract_waveform_peaks: (samplesPtr: number, count: number, outPtr: number, bars: number) => number;
  master_voice_buffer: (
    samplesPtr: number,
    count: number,
    sampleRate: number,
    warmth: number,
    clarity: number,
    targetRms: number,
    drive: number
  ) => number;
  apply_studio_reverb: (samplesPtr: number, count: number, sampleRate: number, mix: number) => void;
  analyze_rms_dbfs: (samplesPtr: number, count: number) => number;
  synthesize_vocal_preview: (
    outPtr: number,
    count: number,
    sampleRate: number,
    pitchHz: number,
    styleEnergy: number,
    stability: number,
    breathiness: number,
    seed: number,
    textLen: number
  ) => number;
  encode_wav_pcm16: (samplesPtr: number, count: number, sampleRate: number, outWavPtr: number) => number;
}

export interface SynthOptions {
  text: string;
  pitchHz?: number;
  style?: number;
  stability?: number;
  breathiness?: number;
  warmth?: number;
  clarity?: number;
  reverb?: number;
  seed?: number;
  sampleRate?: number;
}

export interface SynthOutput {
  wavBlob: Blob;
  wavUrl: string;
  peaks: number[];
  rmsDbfs: number;
  durationS: number;
  engine: "rust-wasm" | "ts-fallback";
}

let cachedExports: RustDSPExports | null = null;
let loadAttempted = false;

export async function loadRustDSP(): Promise<RustDSPExports | null> {
  if (cachedExports) return cachedExports;
  if (loadAttempted) return null;
  loadAttempted = true;
  try {
    const res = await fetch("/wasm/ilevenlabs_dsp.wasm", { cache: "force-cache" });
    if (!res.ok) return null;
    const bytes = await res.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const exp = instance.exports as unknown as RustDSPExports;
    if (typeof exp.dsp_alloc === "function" && exp.memory instanceof WebAssembly.Memory) {
      cachedExports = exp;
      return cachedExports;
    }
  } catch {
    // Graceful fallback keeps the app working even before WASM build
  }
  return null;
}

export function hashSeed(input: string): number {
  let h = 2166136261;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export async function synthesizePreviewWasm(opts: SynthOptions): Promise<SynthOutput> {
  const sampleRate = opts.sampleRate ?? 24000;
  const words = Math.max(1, opts.text.trim().split(/\s+/).filter(Boolean).length);
  const durationS = Math.min(8, Math.max(1.8, words * 0.34));
  const sampleCount = Math.floor(durationS * sampleRate);
  const bars = 64;
  const pitch = opts.pitchHz ?? 165;
  const style = opts.style ?? 0.45;
  const stability = opts.stability ?? 0.68;
  const breathiness = opts.breathiness ?? 0.14;
  const warmth = opts.warmth ?? 0.25;
  const clarity = opts.clarity ?? 0.38;
  const reverb = opts.reverb ?? 0.08;
  const seed = opts.seed ?? hashSeed(opts.text + ":" + pitch);

  const wasm = await loadRustDSP();
  if (wasm) {
    const sBytes = sampleCount * 4;
    const pBytes = bars * 4;
    const wBytes = 44 + sampleCount * 2;
    const sPtr = wasm.dsp_alloc(sBytes);
    const pPtr = wasm.dsp_alloc(pBytes);
    const wPtr = wasm.dsp_alloc(wBytes);

    if (sPtr && pPtr && wPtr) {
      try {
        wasm.synthesize_vocal_preview(
          sPtr,
          sampleCount,
          sampleRate,
          pitch,
          style,
          stability,
          breathiness,
          seed,
          opts.text.length
        );
        wasm.master_voice_buffer(sPtr, sampleCount, sampleRate, warmth, clarity, 0.18, 0.15);
        if (reverb > 0.01) {
          wasm.apply_studio_reverb(sPtr, sampleCount, sampleRate, reverb);
        }
        const rmsDbfs = wasm.analyze_rms_dbfs(sPtr, sampleCount);
        wasm.extract_waveform_peaks(sPtr, sampleCount, pPtr, bars);
        const written = wasm.encode_wav_pcm16(sPtr, sampleCount, sampleRate, wPtr);

        const peaks = Array.from(new Float32Array(wasm.memory.buffer, pPtr, bars));
        const wavCopy = new Uint8Array(written);
        wavCopy.set(new Uint8Array(wasm.memory.buffer, wPtr, written));
        const wavBlob = new Blob([wavCopy], { type: "audio/wav" });
        return {
          wavBlob,
          wavUrl: URL.createObjectURL(wavBlob),
          peaks,
          rmsDbfs: Number(rmsDbfs.toFixed(1)),
          durationS,
          engine: "rust-wasm",
        };
      } finally {
        wasm.dsp_free(sPtr, sBytes);
        wasm.dsp_free(pPtr, pBytes);
        wasm.dsp_free(wPtr, wBytes);
      }
    }
  }

  // Tiny TS fallback
  const peaks: number[] = [];
  for (let i = 0; i < bars; i++) {
    const t = i / bars;
    peaks.push(Math.max(0.1, Math.min(1, 0.25 + 0.65 * Math.abs(Math.sin(t * 14 + seed * 0.001)))));
  }
  const pcm = new Int16Array(sampleCount);
  let phase = 0;
  for (let i = 0; i < sampleCount; i++) {
    const t = i / sampleRate;
    const env = Math.min(1, t / 0.05) * Math.min(1, (durationS - t) / 0.1) * (0.45 + 0.55 * Math.abs(Math.sin(t * 4.5)));
    phase += (pitch * (1 - 0.1 * (t / durationS))) / sampleRate;
    const s = (Math.sin(phase * 6.283) * 0.55 + Math.sin(phase * 12.566) * 0.25) * env * 0.55;
    pcm[i] = Math.max(-32767, Math.min(32767, Math.round(s * 32767)));
  }
  const wavBuffer = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(wavBuffer);
  const writeStr = (off: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + pcm.byteLength, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, pcm.byteLength, true);
  new Uint8Array(wavBuffer, 44).set(new Uint8Array(pcm.buffer));
  const wavBlob = new Blob([wavBuffer], { type: "audio/wav" });
  return {
    wavBlob,
    wavUrl: URL.createObjectURL(wavBlob),
    peaks,
    rmsDbfs: -15.8,
    durationS,
    engine: "ts-fallback",
  };
}
