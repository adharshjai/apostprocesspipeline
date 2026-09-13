import os
import csv
import numpy as np
import soundfile as sf
import scipy.signal as sps


class FrankaProcessorV3:
    def __init__(self, n_fft=2048, hop=512):
        self.n_fft = int(n_fft)
        self.hop = int(hop)

    def process(self, input_path, out_dir, sensitivity, denoise_strength):
        os.makedirs(out_dir, exist_ok=True)
        data, sr = sf.read(input_path, always_2d=True, dtype='float32')
        n_samples, n_chans = data.shape

        # --- PHASE 1: Detection on Channel 4 ---
        # STFT parameters must be identical for all steps
        _, _, Z_det = sps.stft(data[:, 3], fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)
        freqs = np.fft.rfftfreq(self.n_fft, d=1 / sr)
        mag_det = np.abs(Z_det)
        n_frames = mag_det.shape[1]

        # Target the servo whine band (2kHz - 9kHz)
        servo_band = (freqs > 2000) & (freqs < 9000)
        flux = np.sum(np.maximum(0, np.diff(mag_det[servo_band, :], axis=1)), axis=0)
        flux = np.pad(flux, (1, 0), mode='edge')  # Align with n_frames

        # Self-tuning threshold
        base_level = np.percentile(flux, 15)
        std_level = np.std(flux[flux < np.percentile(flux, 50)])
        thresh = base_level + ((1.1 - sensitivity) * 12.0 * std_level)

        # Binary Motion Mask (Frame Domain)
        motion_mask = (flux > thresh).astype(float)
        # Smoothing (Morphology in frame domain)
        close_frames = int(0.4 * (sr / self.hop))
        motion_mask = sps.medfilt(motion_mask, kernel_size=max(3, close_frames | 1))

        # Emergency Fallback
        if np.sum(motion_mask) == 0:
            motion_mask = (flux > np.percentile(flux, 95)).astype(float)

        # --- PHASE 2: Denoise Profile ---
        noise_frames = motion_mask < 0.5
        if np.sum(noise_frames) < 10:
            noise_prof = np.percentile(mag_det, 10, axis=1, keepdims=True)
        else:
            noise_prof = np.median(mag_det[:, noise_frames], axis=1, keepdims=True)

        # --- PHASE 3: Processing Loop ---
        final_audio = np.zeros((n_samples, n_chans), dtype='float32')
        # Soften mask edges to prevent pops (50ms fade)
        fade_len = int(0.05 * (sr / self.hop))
        soft_mask = np.convolve(motion_mask, np.ones(fade_len) / fade_len, mode='same')
        soft_mask = soft_mask[:n_frames]  # Ensure exact frame match

        for i in range(n_chans):
            # Transform channel i
            _, _, Z = sps.stft(data[:, i], fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)

            # 1. Soft Denoise (Wiener)
            mag = np.abs(Z)
            gain = np.clip(1.0 - denoise_strength * (noise_prof / (mag + 1e-9)), 0.2, 1.0)

            # 2. Apply Gating (Mask)
            # Both gain and soft_mask are (Freqs, Frames) compatible
            Z_processed = Z * gain * soft_mask[None, :]

            # 3. Inverse Transform
            _, x_rec = sps.istft(Z_processed, fs=sr, nperseg=self.n_fft, noverlap=self.n_fft - self.hop)

            # Correct for ISTFT length variations
            actual_len = min(n_samples, len(x_rec))
            final_audio[:actual_len, i] = x_rec[:actual_len]

        # --- PHASE 4: Save & Stats ---
        base = os.path.splitext(os.path.basename(input_path))[0]
        clean_path = os.path.abspath(os.path.join(out_dir, f"{base}_clean.wav"))
        raw_path = os.path.abspath(os.path.join(out_dir, f"{base}_raw_gated.wav"))
        csv_path = os.path.abspath(os.path.join(out_dir, f"{base}_segments.csv"))

        sf.write(clean_path, final_audio, sr)

        # Raw Gating (Do this in time domain properly via interpolation)
        # Resample frame-mask to sample-mask to avoid the broadcast error
        sample_mask = np.interp(np.linspace(0, 1, n_samples), np.linspace(0, 1, n_frames), soft_mask)
        sf.write(raw_path, data * sample_mask[:, None], sr)

        # Generate CSV
        diff = np.diff((motion_mask > 0.5).astype(int))
        starts = np.where(diff == 1)[0] * (self.hop / sr)
        ends = np.where(diff == -1)[0] * (self.hop / sr)

        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['start_sec', 'end_sec'])
            for s, e in zip(starts, ends):
                writer.writerow([round(float(s), 3), round(float(e), 3)])

        return clean_path, raw_path, csv_path, len(starts)