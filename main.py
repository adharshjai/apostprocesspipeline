"""Franka robot audio pre-processing: motion segmentation, denoising and gating (V4).

Pipeline
 1. Analysis pass, streamed over the file in blocks (audio is never fully loaded; the analysis features take about
    0.6 MB per second of audio):
    * a long-window STFT (~85 ms) per channel keeps only the 100-1000 Hz log-magnitude, where the joint motors'
      velocity-tracking tones live;
    * a processing-resolution STFT keeps a time-decimated magnitude copy for noise estimation and the 25-38 kHz
      band level (the robot is silent there, so energy in that band marks non-robot interference);
    * clipped samples are counted.
 2. Detection: per-bin rolling background removal, peak over bins ("tonal peak"), mean over channels, 0.1 s median,
    minus a 60 s rolling floor, hysteresis thresholding, then gap filling and a minimum segment length. Segments longer
    than 4 s (back-to-back moves) are split where the 1-17 kHz broadband level dips back to its floor. The first 1 s
    (recorder start transient) is ignored, and a final segment shorter than 1 s that runs into the end of the file
    (recorder stop) is dropped.
 3. Noise profile per channel, re-estimated every 60 s from frames away from detected motion.
 4. Synthesis pass, streamed: per time-frequency gain sqrt(xi / (1 + xi)) with floor -25 dB, where xi is the a-priori
    SNR from power smoothed over 9 frames x 3 bins against 2x the unbiased noise power; the smoothing removes the
    musical-noise "static" of instantaneous gains. The gate has a 50 ms cosine attack before and a 300 ms release after
    each movement (shortened so pauses between moves stay closed). Inverse STFT, 24-bit output.
    The clean output is low-passed at 20 kHz (removes a 40 kHz tone present in the recordings; no motion content was
    found above 20 kHz). The raw_gated output keeps the full band.

Segments CSV columns: start_sec, end_sec, interference (1 when more than half of the segment has 25-38 kHz energy
more than 6 dB above its floor, i.e. broadband non-robot noise overlaps it).

All STFT frames follow the scipy.signal.stft convention: frame k is centred on sample k*hop.
"""
import os
import csv
import math
import warnings

import numpy as np
import soundfile as sf
import scipy.signal as sps
import scipy.ndimage as ndi


def _odd(n):
    return max(1, int(round(n))) | 1


def _read_span(f, start, stop):
    """Samples [start, stop) of an open SoundFile as float32 (frames, channels), zero-padded outside the file."""
    out = np.zeros((stop - start, f.channels), np.float32)
    a, b = max(start, 0), min(stop, f.frames)
    if b > a:
        f.seek(a)
        blk = f.read(b - a, dtype='float32', always_2d=True)
        out[a - start:a - start + len(blk)] = blk
    return out


def _runs(mask):
    """Start (inclusive) and end (exclusive) indices of the True runs of a boolean array."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _clamp_edges(v, first, last):
    """Replace values outside [first, last] with the edge values (frames whose window runs past the file)."""
    if last > first:
        v[..., :first] = v[..., first:first + 1]
        v[..., last + 1:] = v[..., last:last + 1]
    return v


def _block_interp(values, n_frames, n_blocks):
    """values (..., n_blocks) measured on equal frame blocks -> (..., n_frames), linear between block centres."""
    edges = np.linspace(0, n_frames, n_blocks + 1)
    if n_blocks == 1:
        return np.repeat(values, n_frames, axis=-1)
    centres = (edges[:-1] + edges[1:]) / 2
    x = np.arange(n_frames)
    j = np.clip(np.searchsorted(centres, x) - 1, 0, n_blocks - 2)
    w = np.clip((x - centres[j]) / (centres[j + 1] - centres[j]), 0.0, 1.0).astype(np.float32)
    return values[..., j] * (1 - w) + values[..., j + 1] * w


def _rolling_floor(v, fps, window_s):
    """Slow floor of a feature: 20th percentile per second, then 10th percentile over window_s seconds."""
    step = max(1, int(round(fps)))
    nd = -(-len(v) // step)
    padded = np.pad(v, (0, nd * step - len(v)), mode='edge').reshape(nd, step)
    per_sec = np.percentile(padded, 20, axis=1)
    size = _odd(window_s)
    half = size // 2
    # pad explicitly: scipy's percentile_filter returns zeros when size exceeds ~3x the input length
    floor = ndi.percentile_filter(np.pad(per_sec, half, mode='edge'), 10, size=size, mode='nearest')[half:half + nd]
    return np.interp(np.arange(len(v)), np.arange(nd) * step + step / 2, floor)


class FrankaProcessorV4:
    # Detection
    DET_BAND_HZ = (100.0, 1000.0)
    DET_WINDOW_S = 0.085        # 8192 samples at 96 kHz
    BG_BLOCK_S = 30.0
    BG_PERCENTILE = 40
    FEAT_MEDIAN_S = 0.1
    FLOOR_WINDOW_S = 60.0
    OFF_FRACTION = 0.6          # hysteresis: leave a segment below OFF_FRACTION * enter threshold
    MIN_GAP_S = 0.2
    MIN_SEGMENT_S = 0.3
    # Dense motion: split segments longer than SPLIT_MIN_S where the 1-17 kHz excess dips for SPLIT_DIP_S
    SPLIT_BANDS_HZ = ((1000, 2000), (2000, 4000), (4000, 9000), (9000, 12000), (12000, 17000))
    SPLIT_MIN_S = 4.0
    SPLIT_DIP_DB = 2.5
    SPLIT_DIP_S = 0.2           # real pauses between back-to-back moves give ~0.2 s dips; keep >= MIN_GAP_S
    # Noise estimation and denoising
    NOISE_GUARD_S = 0.25
    NOISE_BLOCK_S = 60.0
    NOISE_MIN_FRAMES = 50
    NOISE_FRAMES_PER_S = 20
    GAIN_FLOOR = 0.2            # legacy rule only
    FADE_S = 0.05
    # V5 denoiser: Wiener gain on a time-smoothed a-priori SNR with an unbiased (mean-power) noise estimate
    GAIN_RULE = 'smoothed_snr'  # or 'legacy'
    SNR_SMOOTH_FRAMES = 9       # ~48 ms: averaging the noise power estimate removes musical-noise flicker
    SNR_SMOOTH_BINS = 3
    BETA_REF = 2.0              # noise over-estimation at denoise 0.6
    GMIN_DB_REF = -25.0         # suppression floor at denoise 0.6
    GAIN_SMOOTH_FRAMES = 3
    GAIN_EXP = 0.5              # square-root Wiener: gentler than the power gain on moderate-SNR robot sound
    SYNTH_EXTRA_MARGIN = 16
    # Gate shape: cosine attack before and release after each segment, never closing a pause completely
    PRE_PAD_S = 0.05
    POST_PAD_S = 0.3
    MIN_PAUSE_S = 0.08
    # Interference and input checks
    ULTRA_BAND_HZ = (25000.0, 38000.0)
    ULTRA_FLAG_DB = 6.0
    CLIP_LEVEL = 0.999

    def __init__(self, n_fft=2048, hop=512, block_seconds=20.0, lowpass_hz=20000.0, startup_guard_s=1.0):
        self.n_fft = int(n_fft)
        self.hop = int(hop)
        if self.n_fft < 64 or self.n_fft % 2:
            raise ValueError(f"n_fft must be an even number >= 64 (got {self.n_fft})")
        if not 1 <= self.hop <= self.n_fft // 2:
            raise ValueError(f"hop must be between 1 and n_fft/2 = {self.n_fft // 2} for a Hann window (got {self.hop})")
        self.block_seconds = float(block_seconds)
        self.lowpass_hz = None if lowpass_hz is None else float(lowpass_hz)
        self.startup_guard_s = float(startup_guard_s)
        self.report = {}

    @staticmethod
    def sensitivity_to_db(sensitivity):
        """Detection threshold in dB above the local floor: 1.0 -> 3.5 dB, 0.75 -> 5 dB, 0.0 -> 9.5 dB.
        Below ~3.5 dB the background of a motion-free recording starts to produce segments."""
        return 3.5 + 6.0 * (1.0 - float(np.clip(sensitivity, 0.0, 1.0)))

    @staticmethod
    def denoise_to_oversubtraction(strength):
        """Relative denoise strength: 0 -> 0 (no spectral denoising; still gated and low-passed), 0.6 -> 1.0 (default:
        noise over-estimation BETA_REF and floor GMIN_DB_REF), 1.0 -> 1.25 (capped). Both scale with this factor."""
        strength = float(np.clip(strength, 0.0, 1.0))
        return strength / 0.6 if strength <= 0.6 else 1.0 + 0.25 * (strength - 0.6) / 0.4

    # ------------------------------------------------------------------ public API
    def process(self, input_path, out_dir, sensitivity=0.75, denoise_strength=0.6, progress=None):
        """Returns (clean_wav_path, raw_gated_wav_path, segments_csv_path, n_segments). Details in self.report.
        See the module docstring for the CSV columns."""
        say = progress or (lambda frac, desc: None)
        os.makedirs(out_dir, exist_ok=True)
        info = sf.info(input_path)
        if info.frames == 0:
            raise ValueError("input audio is empty")
        if info.samplerate / 2 <= self.DET_BAND_HZ[1]:
            raise ValueError(f"sample rate {info.samplerate} Hz is too low for the {self.DET_BAND_HZ} Hz detection band")

        say(0.0, "Analysing")
        ana = self._analyze(input_path, lambda f: say(0.45 * f, "Analysing"))
        say(0.45, "Detecting motion")
        motion, on_db = self._detect(ana, sensitivity)
        interference = self._interference_frames(ana)
        segments = self._segments(motion, interference, ana)
        profiles = self._noise_profiles(ana, motion, interference)

        base = os.path.splitext(os.path.basename(input_path))[0]
        clean_path = os.path.abspath(os.path.join(out_dir, f"{base}_clean.wav"))
        raw_path = os.path.abspath(os.path.join(out_dir, f"{base}_raw_gated.wav"))
        csv_path = os.path.abspath(os.path.join(out_dir, f"{base}_segments.csv"))

        out_clipped = self._synthesize(input_path, clean_path, raw_path, ana, motion, profiles,
                         float(np.clip(denoise_strength, 0.0, 1.0)), info,
                         lambda f: say(0.5 + 0.5 * f, "Denoising and gating"))

        with open(csv_path, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['start_sec', 'end_sec', 'interference'])
            for s, t, flag in segments:
                w.writerow([round(s, 3), round(t, 3), int(flag)])

        durations = np.array([t - s for s, t, _ in segments]) if segments else np.zeros(0)
        self.report = dict(
            sample_rate=ana['sr'], channels=ana['C'], duration_s=round(ana['N'] / ana['sr'], 3),
            n_segments=len(segments), active_s=round(float(durations.sum()), 2),
            active_fraction=round(float(motion.mean()), 3),
            median_segment_s=round(float(np.median(durations)), 2) if len(durations) else None,
            threshold_db=round(on_db, 2),
            n_interference_segments=int(sum(flag for _, _, flag in segments)),
            interference_check=ana['us'] is not None,
            clipped_samples=ana['clipped'].tolist(), output_clipped_samples=out_clipped.tolist(),
            dead_channels=[ch for ch in range(ana['C']) if np.ptp(np.median(ana['lf'][ch], axis=0)) < 1.0],
            noise_profile_blocks=profiles['n_blocks'], noise_blocks_using_global=profiles['n_fallback'],
            detection_window=ana['nfft_det'], lowpass_hz=self.lowpass_hz,
        )
        say(1.0, "Done")
        return clean_path, raw_path, csv_path, len(segments)

    # ------------------------------------------------------------------ pass 1
    def _analyze(self, path, progress):
        hop, nfft = self.hop, self.n_fft
        with sf.SoundFile(path) as f:
            sr, N, C = f.samplerate, f.frames, f.channels
            fps = sr / hop
            nfft_det = max(nfft, 2 ** int(round(math.log2(self.DET_WINDOW_S * sr))))
            n_frames = -(-N // hop) + 1
            f_det = np.fft.rfftfreq(nfft_det, 1 / sr)
            det_bins = (f_det >= self.DET_BAND_HZ[0]) & (f_det < self.DET_BAND_HZ[1])
            f_proc = np.fft.rfftfreq(nfft, 1 / sr)
            ultra_bins = (f_proc >= self.ULTRA_BAND_HZ[0]) & (f_proc < self.ULTRA_BAND_HZ[1])
            has_ultra = sr / 2 >= self.ULTRA_BAND_HZ[1] and ultra_bins.any()
            split_bins = [(f_proc >= lo) & (f_proc < hi) for lo, hi in self.SPLIT_BANDS_HZ if hi <= sr / 2]
            split_bins = [m for m in split_bins if m.any()]
            decim = max(1, int(round(fps / self.NOISE_FRAMES_PER_S)))

            lf = np.empty((C, int(det_bins.sum()), n_frames), np.float32)
            noise_mag = np.empty((C, nfft // 2 + 1, -(-n_frames // decim)), np.float32)
            us = np.empty((C, n_frames), np.float32) if has_ultra else None
            hf = np.empty((C, len(split_bins), n_frames), np.float32)
            clipped = np.zeros(C, np.int64)

            blk = max(1, int(self.block_seconds * fps))
            crop = nfft_det // 2 - nfft // 2
            for k0 in range(0, n_frames, blk):
                k1 = min(n_frames - 1, k0 + blk - 1)
                x = _read_span(f, k0 * hop - nfft_det // 2, k1 * hop + nfft_det // 2)
                a = nfft_det // 2
                seg = x[a:a + min(N, (k1 + 1) * hop) - k0 * hop]
                clipped += (np.abs(seg) >= self.CLIP_LEVEL).sum(axis=0)
                first_sub = -(-k0 // decim)
                sub_frames = np.arange(first_sub * decim, k1 + 1, decim) - k0
                for ch in range(C):
                    _, _, Z = sps.stft(x[:, ch], nperseg=nfft_det, noverlap=nfft_det - hop, boundary=None, padded=False)
                    lf[ch, :, k0:k1 + 1] = 20 * np.log10(np.abs(Z[det_bins]) + 1e-9)
                    _, _, Z = sps.stft(x[crop:len(x) - crop, ch], nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
                    if len(sub_frames):
                        noise_mag[ch, :, first_sub:first_sub + len(sub_frames)] = np.abs(Z[:, sub_frames])
                    if has_ultra or split_bins:
                        P = Z.real ** 2 + Z.imag ** 2
                        if has_ultra:
                            us[ch, k0:k1 + 1] = 10 * np.log10(P[ultra_bins].mean(axis=0) + 1e-20)
                        for j, m in enumerate(split_bins):
                            hf[ch, j, k0:k1 + 1] = 10 * np.log10(P[m].mean(axis=0) + 1e-20)
                        del P
                    del Z
                progress((k1 + 1) / n_frames)
        return dict(sr=sr, N=N, C=C, fps=fps, n_frames=n_frames, nfft_det=nfft_det, lf=lf, noise_mag=noise_mag,
                    decim=decim, us=us, hf=hf, clipped=clipped, f_proc=f_proc)

    def _valid_frames(self, ana, window):
        """First and last frame whose analysis window lies fully inside the file."""
        return math.ceil((window // 2) / self.hop), (ana['N'] - window // 2) // self.hop

    # ------------------------------------------------------------------ detection
    def _feature(self, ana):
        fps, n_frames = ana['fps'], ana['n_frames']
        first, last = self._valid_frames(ana, ana['nfft_det'])
        n_blocks = max(1, int(round(n_frames / (self.BG_BLOCK_S * fps))))
        edges = np.linspace(0, n_frames, n_blocks + 1).astype(int)
        peaks = np.zeros(n_frames, np.float32)
        for ch in range(ana['C']):
            L = _clamp_edges(ana['lf'][ch], first, last)
            bg = np.stack([np.percentile(L[:, edges[i]:edges[i + 1]], self.BG_PERCENTILE, axis=1)
                           for i in range(n_blocks)], axis=1).astype(np.float32)
            peaks += (L - _block_interp(bg, n_frames, n_blocks)).max(axis=0)
        v = ndi.median_filter(peaks / ana['C'], size=_odd(self.FEAT_MEDIAN_S * fps), mode='nearest')
        return v - _rolling_floor(v, fps, self.FLOOR_WINDOW_S)

    def _broadband_excess(self, ana):
        """Mean over channels and 1-17 kHz bands of the level above each band's rolling floor, clipped to [0, 20] dB."""
        C, n_bands, n_frames = ana['hf'].shape
        if n_bands == 0:
            return None
        first, last = self._valid_frames(ana, self.n_fft)
        total = np.zeros(n_frames, np.float32)
        for ch in range(C):
            for j in range(n_bands):
                v = _clamp_edges(ana['hf'][ch, j], first, last)
                total += np.clip(v - _rolling_floor(v, ana['fps'], self.FLOOR_WINDOW_S), 0, 20).astype(np.float32)
        return ndi.median_filter(total / (C * n_bands), size=_odd(self.FEAT_MEDIAN_S * ana['fps']), mode='nearest')

    def _split_long(self, mask, broadband, fps):
        if broadband is None:
            return mask
        mask = mask.copy()
        for a, b in zip(*_runs(mask)):
            if b - a > self.SPLIT_MIN_S * fps:
                for c, d in zip(*_runs(broadband[a:b] < self.SPLIT_DIP_DB)):
                    if d - c >= self.SPLIT_DIP_S * fps:
                        mask[a + c:a + d] = False
        return self._tidy(mask, fps)

    def _tidy(self, mask, fps):
        """Fill interior gaps shorter than MIN_GAP_S, then drop segments shorter than MIN_SEGMENT_S."""
        starts, ends = _runs(~mask)
        for a, b in zip(starts, ends):
            if a > 0 and b < len(mask) and b - a < self.MIN_GAP_S * fps:
                mask[a:b] = True
        starts, ends = _runs(mask)
        for a, b in zip(starts, ends):
            if b - a < self.MIN_SEGMENT_S * fps:
                mask[a:b] = False
        return mask

    def _segment_mask(self, e, on_db, fps):
        strong = e > on_db
        if not strong.any():
            return np.zeros(len(e), bool)
        labels, _ = ndi.label(e > self.OFF_FRACTION * on_db)
        keep = np.zeros(labels.max() + 1, bool)
        keep[np.unique(labels[strong])] = True
        keep[0] = False
        return self._tidy(keep[labels], fps)

    def _detect(self, ana, sensitivity):
        fps = ana['fps']
        e = self._feature(ana)
        e[:int(self.startup_guard_s * fps)] = -np.inf     # recorder start transient
        on_db = self.sensitivity_to_db(sensitivity)
        mask = self._segment_mask(e, on_db, fps)           # zero segments is a valid answer (robot idle)
        mask = self._split_long(mask, self._broadband_excess(ana), fps)
        starts, ends = _runs(mask)
        if len(ends) and ends[-1] >= len(mask) - 1 and ends[-1] - starts[-1] < self.startup_guard_s * fps:
            mask[starts[-1]:] = False                         # recorder stop transient
        return mask, on_db

    def _interference_frames(self, ana):
        if ana['us'] is None:
            return np.zeros(ana['n_frames'], bool)
        first, last = self._valid_frames(ana, self.n_fft)
        u = _clamp_edges(ana['us'].mean(axis=0), first, last)
        u = ndi.uniform_filter1d(u, _odd(0.25 * ana['fps']), mode='nearest')
        return (u - _rolling_floor(u, ana['fps'], self.FLOOR_WINDOW_S)) > self.ULTRA_FLAG_DB

    def _segments(self, motion, interference, ana):
        t = self.hop / ana['sr']
        out = []
        for a, b in zip(*_runs(motion)):
            flagged = interference[a:b].mean() > 0.5
            out.append((a * t, min(b * t, ana['N'] / ana['sr']), flagged))
        return out

    # ------------------------------------------------------------------ noise profile
    def _noise_profiles(self, ana, motion, interference):
        fps, n_frames, decim = ana['fps'], ana['n_frames'], ana['decim']
        guard = int(self.NOISE_GUARD_S * fps)
        busy = ndi.binary_dilation(motion, structure=np.ones(2 * guard + 1, bool)) if guard else motion.copy()
        busy |= interference
        busy[:int(self.startup_guard_s * fps)] = True
        first, last = self._valid_frames(ana, self.n_fft)
        busy[:first] = True
        busy[last + 1:] = True
        sub = np.arange(ana['noise_mag'].shape[-1]) * decim
        quiet = ~busy[sub]
        n_blocks = max(1, int(round(n_frames / (self.NOISE_BLOCK_S * fps))))
        block_of = np.minimum((sub * n_blocks) // n_frames, n_blocks - 1)
        profiles = np.empty((ana['C'], ana['noise_mag'].shape[1], n_blocks), np.float32)
        n_fallback = 0
        for ch in range(ana['C']):
            M = ana['noise_mag'][ch]
            if quiet.sum() >= self.NOISE_MIN_FRAMES:
                global_prof = np.median(M[:, quiet], axis=1)
            else:
                global_prof = np.percentile(M, 20, axis=1)
            for i in range(n_blocks):
                sel = quiet & (block_of == i)
                if sel.sum() >= self.NOISE_MIN_FRAMES:
                    profiles[ch, :, i] = np.median(M[:, sel], axis=1)
                else:
                    profiles[ch, :, i] = global_prof
                    n_fallback += ch == 0
        return dict(values=profiles, n_blocks=n_blocks, n_fallback=int(n_fallback))

    def _gate(self, motion, fps):
        """Soft gate: 1 inside segments, cosine attack/release ramps in the padding, limited so pauses stay open."""
        if self.PRE_PAD_S <= 0 and self.POST_PAD_S <= 0:
            return ndi.uniform_filter1d(motion.astype(np.float32), _odd(self.FADE_S * fps), mode='nearest')
        n = len(motion)
        gate = motion.astype(np.float32)
        starts, ends = _runs(motion)
        pre, post, keep = self.PRE_PAD_S * fps, self.POST_PAD_S * fps, self.MIN_PAUSE_S * fps
        for i, (a, b) in enumerate(zip(starts, ends)):
            gap_before = a - ends[i - 1] if i > 0 else np.inf
            gap_after = starts[i + 1] - b if i + 1 < len(starts) else np.inf
            scale_b = min(1.0, max(0.0, (gap_before - keep) / (pre + post))) if np.isfinite(gap_before) else 1.0
            scale_a = min(1.0, max(0.0, (gap_after - keep) / (pre + post))) if np.isfinite(gap_after) else 1.0
            p_len = int(round(pre * scale_b))
            if p_len > 0:
                lo = max(0, a - p_len)
                r = 0.5 * (1 - np.cos(np.pi * (np.arange(lo, a) - (a - p_len) + 1) / (p_len + 1)))
                gate[lo:a] = np.maximum(gate[lo:a], r.astype(np.float32))
            q_len = int(round(post * scale_a))
            if q_len > 0:
                hi = min(n, b + q_len)
                r = 0.5 * (1 + np.cos(np.pi * (np.arange(b, hi) - b + 1) / (q_len + 1)))
                gate[b:hi] = np.maximum(gate[b:hi], r.astype(np.float32))
        return ndi.uniform_filter1d(gate, 3, mode='nearest')

    def _gain(self, Z, noise_mag_sq, denoise_strength):
        P = Z.real ** 2 + Z.imag ** 2
        if self.GAIN_RULE == 'legacy':
            Ps = ndi.convolve1d(P, np.array([0.25, 0.5, 0.25], np.float32), axis=1, mode='nearest')
            return np.clip(1.0 - self.denoise_to_oversubtraction(denoise_strength) * noise_mag_sq / (Ps + 1e-20), self.GAIN_FLOOR, 1.0)
        rel = self.denoise_to_oversubtraction(denoise_strength)          # 1.0 at the default 0.6
        if rel <= 0:
            return np.ones_like(P)
        lam = noise_mag_sq / np.log(2.0)                                 # median |Z|^2 -> mean noise power
        Ps = ndi.uniform_filter1d(P, self.SNR_SMOOTH_FRAMES, axis=1, mode='nearest')
        if self.SNR_SMOOTH_BINS > 1:
            Ps = ndi.uniform_filter1d(Ps, self.SNR_SMOOTH_BINS, axis=0, mode='nearest')
        xi = np.maximum(Ps / (self.BETA_REF * rel * lam + 1e-30) - 1.0, 0.0)
        gmin = 10 ** (self.GMIN_DB_REF * rel / 20.0)
        gain = np.maximum((xi / (1.0 + xi)) ** self.GAIN_EXP, gmin).astype(np.float32)
        if self.GAIN_SMOOTH_FRAMES > 1:
            gain = ndi.uniform_filter1d(gain, self.GAIN_SMOOTH_FRAMES, axis=1, mode='nearest')
        return gain

    # ------------------------------------------------------------------ pass 2
    def _synthesize(self, path, clean_path, raw_path, ana, motion, profiles, denoise_strength, info, progress):
        sr, N, C, hop, nfft, n_frames = ana['sr'], ana['N'], ana['C'], self.hop, self.n_fft, ana['n_frames']
        soft = self._gate(motion, ana['fps'])
        hf_cut = ana['f_proc'] > self.lowpass_hz if self.lowpass_hz else None
        noise_pow = profiles['values'] ** 2                   # (C, bins, blocks)
        n_blocks = profiles['n_blocks']
        subtype = 'FLOAT' if info.subtype in ('FLOAT', 'DOUBLE') else 'PCM_24'
        fmt = 'RF64' if N * C * (4 if subtype == 'FLOAT' else 3) > 3.9e9 else 'WAV'
        step = max(1, int(self.block_seconds * sr / hop)) * hop
        margin = nfft // hop + 1 + self.SYNTH_EXTRA_MARGIN
        out_clipped = np.zeros(C, np.int64)
        with sf.SoundFile(path) as fin, \
                sf.SoundFile(clean_path, 'w', sr, C, subtype=subtype, format=fmt) as fclean, \
                sf.SoundFile(raw_path, 'w', sr, C, subtype=subtype, format=fmt) as fraw, \
                warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='.*NOLA.*')
            for a in range(0, N, step):
                b = min(N, a + step)
                k0 = max(0, a // hop - margin)
                k1 = min(n_frames - 1, -(-b // hop) + margin)
                off = k0 * hop - nfft // 2
                x = _read_span(fin, off, k1 * hop + nfft // 2)
                sm = soft[k0:k1 + 1]
                frames = np.arange(k0, k1 + 1)
                edges_c = (np.arange(n_blocks) + 0.5) * n_frames / n_blocks
                if n_blocks > 1:
                    j = np.clip(np.searchsorted(edges_c, frames) - 1, 0, n_blocks - 2)
                    w = np.clip((frames - edges_c[j]) / (edges_c[j + 1] - edges_c[j]), 0, 1).astype(np.float32)
                y = np.empty((b - a, C), np.float32)
                for ch in range(C):
                    _, _, Z = sps.stft(x[:, ch], nperseg=nfft, noverlap=nfft - hop, boundary=None, padded=False)
                    if sm.any():
                        npow = noise_pow[ch, :, :1] if n_blocks == 1 else noise_pow[ch][:, j] * (1 - w) + noise_pow[ch][:, j + 1] * w
                        gain = self._gain(Z, npow, denoise_strength)
                        if hf_cut is not None:
                            gain[hf_cut] = 0.0
                        Z *= (gain * sm[None, :]).astype(np.float32)
                        _, xr = sps.istft(Z, nperseg=nfft, noverlap=nfft - hop, boundary=False)
                        y[:, ch] = xr[a - off:b - off]
                    else:
                        y[:, ch] = 0.0
                out_clipped += (np.abs(y) > 1.0).sum(axis=0)
                fclean.write(y)
                sample_mask = np.interp(np.arange(a, b) / hop, frames, sm).astype(np.float32)
                fraw.write(x[a - off:b - off] * sample_mask[:, None])
                progress(b / N)
        return out_clipped


# older scripts import the V3 name
FrankaProcessorV3 = FrankaProcessorV4
