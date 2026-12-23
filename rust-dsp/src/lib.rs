#![allow(clippy::missing_safety_doc)]

use core::f32::consts::PI;

const MAX_SAMPLES: usize = 48_000 * 60; // Cap buffers at 60s @ 48kHz for safety

#[no_mangle]
pub extern "C" fn dsp_version() -> u32 {
    1_00_00 // v1.0.0
}

#[no_mangle]
pub extern "C" fn dsp_alloc(len: usize) -> *mut u8 {
    if len == 0 || len > MAX_SAMPLES * 4 + 1024 {
        return core::ptr::null_mut();
    }
    let mut buf = Vec::<u8>::with_capacity(len);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn dsp_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    drop(Vec::from_raw_parts(ptr, 0, len));
}

/// Deterministic xorshift32 PRNG for natural breath/aspiration texture.
#[inline]
fn next_noise(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    ((x as i32) as f32) / (i32::MAX as f32)
}

#[inline]
fn soft_limit(sample: f32) -> f32 {
    let s = sample.clamp(-3.0, 3.0);
    // Padé-style fast tanh approximation
    let s2 = s * s;
    s * (27.0 + s2) / (27.0 + 9.0 * s2)
}

/// Extract normalized waveform peaks (0.0..1.0) into `out_peaks[0..bar_count]`.
#[no_mangle]
pub unsafe extern "C" fn extract_waveform_peaks(
    samples_ptr: *const f32,
    sample_count: usize,
    out_peaks_ptr: *mut f32,
    bar_count: usize,
) -> usize {
    if samples_ptr.is_null() || out_peaks_ptr.is_null() || sample_count == 0 || bar_count == 0 {
        return 0;
    }
    let samples = core::slice::from_raw_parts(samples_ptr, sample_count.min(MAX_SAMPLES));
    let out = core::slice::from_raw_parts_mut(out_peaks_ptr, bar_count.min(1024));
    let n = out.len();
    let step = (samples.len() as f32) / (n as f32);

    let mut max_peak: f32 = 0.0001;
    for i in 0..n {
        let start = (i as f32 * step) as usize;
        let end = (((i + 1) as f32 * step) as usize)
            .max(start + 1)
            .min(samples.len());
        let mut rms_acc = 0.0f32;
        let mut peak = 0.0f32;
        let count = (end - start) as f32;
        for &s in &samples[start..end] {
            let a = s.abs();
            if a > peak {
                peak = a;
            }
            rms_acc += s * s;
        }
        let rms = (rms_acc / count).sqrt();
        let blended = peak * 0.55 + rms * 0.45;
        out[i] = blended;
        if blended > max_peak {
            max_peak = blended;
        }
    }
    for v in out.iter_mut() {
        *v = (*v / max_peak).clamp(0.06, 1.0);
    }
    n
}

/// Apply voice mastering chain in-place:
/// - warmth: low-shelf emphasis (-1.0..1.0)
/// - clarity: presence/tilt emphasis (-1.0..1.0)
/// - target_rms: loudness normalization target (e.g. 0.16)
/// - drive: gentle harmonic saturation (0.0..1.0)
#[no_mangle]
pub unsafe extern "C" fn master_voice_buffer(
    samples_ptr: *mut f32,
    sample_count: usize,
    sample_rate: f32,
    warmth: f32,
    clarity: f32,
    target_rms: f32,
    drive: f32,
) -> f32 {
    if samples_ptr.is_null() || sample_count == 0 || sample_rate <= 100.0 {
        return 0.0;
    }
    let samples = core::slice::from_raw_parts_mut(samples_ptr, sample_count.min(MAX_SAMPLES));

    // One-pole low-pass for warmth + high-pass DC removal
    let lp_alpha = (2.0 * PI * 320.0 / sample_rate).clamp(0.01, 0.8);
    let hp_alpha = (1.0 / (1.0 + 2.0 * PI * 70.0 / sample_rate)).clamp(0.85, 0.999);

    let mut lp_state = 0.0f32;
    let mut hp_prev_in = 0.0f32;
    let mut hp_prev_out = 0.0f32;
    let mut prev = 0.0f32;
    let mut sum_sq = 0.0f32;

    let w_gain = warmth.clamp(-1.0, 1.0) * 0.35;
    let c_gain = clarity.clamp(-1.0, 1.0) * 0.45;
    let drv = 1.0 + drive.clamp(0.0, 1.0) * 1.6;

    for s in samples.iter_mut() {
        let x = *s;
        // High-pass DC & rumble
        let hp = hp_alpha * (hp_prev_out + x - hp_prev_in);
        hp_prev_in = x;
        hp_prev_out = hp;

        // Low-band warmth
        lp_state += lp_alpha * (hp - lp_state);
        // Simple high-frequency emphasis via first difference
        let diff = hp - prev;
        prev = hp;

        let shaped = hp + lp_state * w_gain + diff * c_gain;
        let saturated = if drive > 0.001 {
            soft_limit(shaped * drv) / soft_limit(drv)
        } else {
            shaped
        };
        *s = saturated;
        sum_sq += saturated * saturated;
    }

    let rms = (sum_sq / (samples.len() as f32)).sqrt();
    let gain = if rms > 1e-5 {
        (target_rms.clamp(0.05, 0.45) / rms).clamp(0.2, 6.0)
    } else {
        1.0
    };

    let mut peak_out = 0.0f32;
    for s in samples.iter_mut() {
        let y = soft_limit(*s * gain);
        *s = y;
        let a = y.abs();
        if a > peak_out {
            peak_out = a;
        }
    }
    peak_out
}

/// Apply simple stereo-like room ambience (feedback delay comb network) in-place.
#[no_mangle]
pub unsafe extern "C" fn apply_studio_reverb(
    samples_ptr: *mut f32,
    sample_count: usize,
    sample_rate: f32,
    mix: f32,
) {
    if samples_ptr.is_null() || sample_count < 64 || mix <= 0.001 {
        return;
    }
    let samples = core::slice::from_raw_parts_mut(samples_ptr, sample_count.min(MAX_SAMPLES));
    let m = mix.clamp(0.0, 0.65);
    let d1 = ((sample_rate * 0.0297) as usize).clamp(32, 4096);
    let d2 = ((sample_rate * 0.0371) as usize).clamp(32, 4096);
    let mut b1 = vec![0.0f32; d1];
    let mut b2 = vec![0.0f32; d2];
    let (mut i1, mut i2) = (0usize, 0usize);

    for s in samples.iter_mut() {
        let x = *s;
        let y1 = b1[i1];
        let y2 = b2[i2];
        let wet = (y1 + y2) * 0.5;
        b1[i1] = x + y1 * 0.42;
        b2[i2] = x + y2 * 0.36;
        i1 = (i1 + 1) % d1;
        i2 = (i2 + 1) % d2;
        *s = soft_limit(x * (1.0 - m * 0.5) + wet * m);
    }
}

/// Compute loudness metrics (RMS dBFS & Peak dBFS) returning RMS in dBFS.
#[no_mangle]
pub unsafe extern "C" fn analyze_rms_dbfs(
    samples_ptr: *const f32,
    sample_count: usize,
) -> f32 {
    if samples_ptr.is_null() || sample_count == 0 {
        return -96.0;
    }
    let samples = core::slice::from_raw_parts(samples_ptr, sample_count.min(MAX_SAMPLES));
    let mut sum_sq = 0.0f32;
    for &s in samples {
        sum_sq += s * s;
    }
    let rms = (sum_sq / (samples.len() as f32)).sqrt().max(1e-5);
    (20.0 * rms.log10()).clamp(-96.0, 0.0)
}

/// Synthesize a natural-cadence formant vocal preview directly in Rust WASM
/// so every voice design tweak, pitch, stability, and style control produces
/// instant, rich, playable audio with zero latency even offline.
#[no_mangle]
pub unsafe extern "C" fn synthesize_vocal_preview(
    out_ptr: *mut f32,
    sample_count: usize,
    sample_rate: f32,
    base_pitch_hz: f32,
    style_energy: f32,
    stability: f32,
    breathiness: f32,
    seed: u32,
    text_len: u32,
) -> usize {
    if out_ptr.is_null() || sample_count == 0 || sample_rate <= 8000.0 {
        return 0;
    }
    let len = sample_count.min(MAX_SAMPLES);
    let out = core::slice::from_raw_parts_mut(out_ptr, len);

    let f0_base = base_pitch_hz.clamp(75.0, 340.0);
    let energy = style_energy.clamp(0.1, 1.0);
    let stab = stability.clamp(0.05, 1.0);
    let breath = breathiness.clamp(0.0, 0.55);
    let syllables = (text_len / 5).clamp(4, 24) as f32;
    let total_sec = (len as f32) / sample_rate;

    // Classic vowel formant targets (F1, F2, F3 Hz)
    let formants: [(f32, f32, f32); 5] = [
        (730.0, 1090.0, 2440.0), // /a/
        (530.0, 1840.0, 2480.0), // /e/
        (270.0, 2290.0, 3010.0), // /i/
        (570.0, 840.0, 2410.0),  // /o/
        (300.0, 870.0, 2240.0),  // /u/
    ];

    let mut rng = if seed == 0 { 0x9E37_79B9 } else { seed };
    let mut phase = 0.0f32;
    let mut f1_p = 0.0f32;
    let mut f2_p = 0.0f32;
    let mut f3_p = 0.0f32;
    let mut breath_lp = 0.0f32;

    for (i, sample) in out.iter_mut().enumerate() {
        let t = (i as f32) / sample_rate;
        let norm_t = (t / total_sec).clamp(0.0, 1.0);

        // Syllable envelope with natural inter-phrase pauses
        let syl_pos = norm_t * syllables;
        let syl_idx = syl_pos.floor() as usize;
        let syl_frac = syl_pos - syl_pos.floor();
        let pause_mask = if syl_idx > 0 && (syl_idx % 6 == 0) {
            0.08
        } else {
            1.0
        };

        let attack = (syl_frac / 0.14).clamp(0.0, 1.0);
        let release = ((1.0 - syl_frac) / 0.24).clamp(0.0, 1.0);
        let env = (attack * release).powf(0.85) * pause_mask;

        // Global fade in / fade out
        let fade_in = (t / 0.03).clamp(0.0, 1.0);
        let fade_out = ((total_sec - t) / 0.08).clamp(0.0, 1.0);
        let g_env = env * fade_in * fade_out;

        // Intonation contour: gentle rise + declination + vibrato scaled by (1 - stability)
        let decl = 1.0 - 0.12 * norm_t;
        let phrase_wave = (norm_t * PI * (syllables * 0.35)).sin() * 0.06 * (1.15 - stab);
        let vibrato = (t * 2.0 * PI * 5.2).sin() * 0.015 * energy * (1.1 - stab * 0.7);
        let f0 = f0_base * (decl + phrase_wave + vibrato);

        phase += f0 / sample_rate;
        if phase >= 1.0 {
            phase -= 1.0;
        }

        // Glottal-like pulse harmonic source
        let glottal = (2.0 * PI * phase).sin() * 0.55
            + (4.0 * PI * phase).sin() * 0.28
            + (6.0 * PI * phase).sin() * 0.14;

        // Morph between vowel formants per syllable
        let v_a = formants[(syl_idx + (seed as usize)) % formants.len()];
        let v_b = formants[(syl_idx + 1 + (seed as usize)) % formants.len()];
        let morph = syl_frac.clamp(0.0, 1.0);
        let f1 = v_a.0 + (v_b.0 - v_a.0) * morph;
        let f2 = v_a.1 + (v_b.1 - v_a.1) * morph;
        let f3 = v_a.2 + (v_b.2 - v_a.2) * morph;

        f1_p += f1 / sample_rate;
        f2_p += f2 / sample_rate;
        f3_p += f3 / sample_rate;
        if f1_p >= 1.0 { f1_p -= 1.0; }
        if f2_p >= 1.0 { f2_p -= 1.0; }
        if f3_p >= 1.0 { f3_p -= 1.0; }

        let formant_mix = (2.0 * PI * f1_p).sin() * 0.45
            + (2.0 * PI * f2_p).sin() * 0.30
            + (2.0 * PI * f3_p).sin() * 0.12;

        // Filtered breath aspiration
        let raw_n = next_noise(&mut rng);
        breath_lp += 0.18 * (raw_n - breath_lp);

        let voice = (glottal * 0.55 + formant_mix * (0.45 + glottal * 0.35)) * (0.55 + energy * 0.45)
            + breath_lp * breath * 0.35;

        *sample = soft_limit(voice * g_env * 0.8);
    }
    len
}

/// Encode mono f32 samples (-1.0..1.0) to 16-bit PCM WAV bytes into `out_wav_ptr`.
/// Returns number of bytes written (44 + sample_count * 2).
#[no_mangle]
pub unsafe extern "C" fn encode_wav_pcm16(
    samples_ptr: *const f32,
    sample_count: usize,
    sample_rate: u32,
    out_wav_ptr: *mut u8,
) -> usize {
    if samples_ptr.is_null() || out_wav_ptr.is_null() || sample_count == 0 {
        return 0;
    }
    let count = sample_count.min(MAX_SAMPLES);
    let data_bytes = (count * 2) as u32;
    let total_bytes = 44 + count * 2;
    let samples = core::slice::from_raw_parts(samples_ptr, count);
    let out = core::slice::from_raw_parts_mut(out_wav_ptr, total_bytes);

    out[0..4].copy_from_slice(b"RIFF");
    out[4..8].copy_from_slice(&(36 + data_bytes).to_le_bytes());
    out[8..12].copy_from_slice(b"WAVE");
    out[12..16].copy_from_slice(b"fmt ");
    out[16..20].copy_from_slice(&16u32.to_le_bytes());
    out[20..22].copy_from_slice(&1u16.to_le_bytes()); // PCM
    out[22..24].copy_from_slice(&1u16.to_le_bytes()); // Mono
    out[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    out[28..32].copy_from_slice(&(sample_rate * 2).to_le_bytes());
    out[32..34].copy_from_slice(&2u16.to_le_bytes());
    out[34..36].copy_from_slice(&16u16.to_le_bytes());
    out[36..40].copy_from_slice(b"data");
    out[40..44].copy_from_slice(&data_bytes.to_le_bytes());

    for (i, &s) in samples.iter().enumerate() {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0) as i16;
        let b = q.to_le_bytes();
        out[44 + i * 2] = b[0];
        out[44 + i * 2 + 1] = b[1];
    }
    total_bytes
}
