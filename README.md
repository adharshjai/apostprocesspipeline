# apostprocesspipeline

Pre-processing for acoustic side-channel recordings of a Franka Emika robot arm. It finds the robot's movements in multichannel recordings, removes background interference (HVAC, room noise, ultrasonic tones) and writes isolated audio plus movement timestamps.

## Run

```bash
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860, paste one or more file or folder paths (or upload a file) and press START PROCESSING.

From Python:

```python
from main import FrankaProcessorV4
clean_wav, raw_gated_wav, segments_csv, n = FrankaProcessorV4().process("recording.wav", "outputs", sensitivity=0.75, denoise_strength=0.6)
```

## Outputs

- `<name>_clean.wav`: denoised audio, low-passed at 20 kHz, silent outside detected movements except for a fade-in of up to 0.05 s before and a fade-out of up to 0.3 s after each, 24-bit PCM (32-bit float for floating-point input), all channels.
- `<name>_raw_gated.wav`: original full-band audio with the same gate (silent outside movements and their fades).
- `<name>_segments.csv`: `start_sec, end_sec, interference` per movement (seconds, rounded to 1 ms); `interference` is 1 when broadband non-robot noise is detected in more than half of the movement.

## How it works

A per-file, two-pass pipeline: an analysis pass extracts detection and noise statistics, detection and noise estimation run on those statistics, and a synthesis pass applies a spectral gain and a movement gate. Both passes stream the file in blocks, so the audio is never loaded whole; the retained analysis features grow by about 0.15 MB per channel per second of 96 kHz audio, 0.6 MB/s for 4 channels (measured: 1.4 GB peak memory and 41 s wall time for a 751 s, 4-channel, 96 kHz file on a 10-core laptop). The processor's previous version is kept as `legacy_v3.py`. All parameter values below are the defaults in `main.py`.

### Technical description

**Signals and time-frequency grid.** Input $x_c[n]$, channels $c = 1..C$ ($C = 4$ in our recordings), sample rate $f_s = 96$ kHz, $N$ samples. All short-time Fourier transforms (STFTs) use a periodic Hann window and a hop of $H = 512$ samples (5.33 ms, frame rate $r = f_s/H = 187.5$ frames/s). Frame $k$ is centred on sample $kH$, $k = 0, \dots, K-1$ with $K = \lceil N/H \rceil + 1$, and samples outside the file are zero. Two window lengths share this frame grid: $M_d = 8192$ (85.3 ms, 11.7 Hz bin spacing) for the tonal detection feature, and $M_p = 2048$ (21.3 ms, 46.9 Hz) for the broadband split and interference levels, noise estimation, denoising and resynthesis. STFT coefficients are divided by the window sum (scipy's default scaling). In the detection and interference statistics, frames whose window extends past either end of the file take the value of the nearest frame whose window lies fully inside it; noise estimation excludes such frames.

#### 1. Motion detection

*Tonal-peak feature.* Robot motion appears as narrowband tones between roughly 100 Hz and 1 kHz whose frequencies follow trapezoidal accelerate-cruise-decelerate contours, plus weaker broadband energy at 1-4 kHz. Because a moving tone occupies a changing subset of bins, each bin is whitened against its own background and the maximum is taken over bins. With $X^{d}_c$ the $M_d$-STFT and $\mathcal{F}_d$ the 77 bins with $100 \le f < 1000$ Hz:

```math
L_c(k,f) = 20\log_{10}\!\left(|X^{d}_c(k,f)| + 10^{-9}\right), \qquad
T(k) = \frac{1}{C}\sum_{c=1}^{C}\ \max_{f \in \mathcal{F}_d}\left[L_c(k,f) - B_c(k,f)\right]
```

$B_c(k,f)$ is the 40th percentile of $L_c(\cdot,f)$ within each of $\max(1, \mathrm{round}(K/(30r)))$ equal-length blocks (about 30 s), linearly interpolated in $k$ between block centres and held constant before the first and after the last centre. $T$ is median-filtered over 19 frames (101 ms) to give $v(k)$. A slow floor $F_v(k)$ is computed in three steps. First, take the 20th percentile of $v$ in consecutive 188-frame (1 s) chunks, padding the last partial chunk by repeating the final frame. Next, take the 10th percentile over a centred window of 61 chunks, extending the chunk sequence by repeating its first and last values. Finally, interpolate linearly between chunk centres, holding the value constant beyond the outermost centres. The detection statistic is $e(k) = v(k) - F_v(k)$ in dB. For contrast, the 2-9 kHz band used by the previous detector is dominated by a stationary broadband component peaking near 7.5-8.5 kHz, to which motion adds only about 1-4 dB.

*Hysteresis.* With sensitivity $s \in [0,1]$ (default 0.75), the enter threshold is $\theta_{\mathrm{on}} = 3.5 + 6(1-s)$ dB (5 dB by default) and the leave threshold is $\theta_{\mathrm{off}} = 0.6 \theta_{\mathrm{on}}$. The first 187 frames (1 s) are excluded because of a recorder start transient: $e = -\infty$ there, set after $F_v$ is computed. The motion mask is the union of the connected runs of frames with $e(k) > \theta_{\mathrm{off}}$ that contain at least one frame with $e(k) > \theta_{\mathrm{on}}$. Interior gaps shorter than 0.2 s (at most 37 frames) are then filled, and after that runs shorter than 0.3 s (at most 56 frames) are removed.

*Splitting back-to-back movements.* In dense motion sequences the tonal statistic stays above its floor during short pauses (0.2-0.6 s), but broadband 1-17 kHz energy returns to its floor. For the five bands 1-2, 2-4, 4-9, 9-12 and 12-17 kHz, let $P_{c,b}(k)$ be the band-mean power of the $M_p$-STFT in dB and $F_{c,b}(k)$ its slow floor, computed with the same operator as $F_v$. The broadband excess is

```math
D(k) = \mathrm{med}_{19}\left[\frac{1}{5C}\sum_{c}\sum_{b}\ \mathrm{clip}\left(P_{c,b}(k) - F_{c,b}(k),\ 0,\ 20\right)\right]
```

Inside every run longer than 4 s, sub-runs where $D < 2.5$ dB for at least 0.2 s are removed from the mask. The gap-filling and minimum-length rules are then applied again.

*Recorder stop and timestamps.* A final run that extends to the last or second-to-last frame and is shorter than 1 s (at most 187 frames) is dropped, because it corresponds to recorder handling. A run over frames $[a, b)$, with $b$ exclusive, is reported as $[aH/f_s,\ \min(bH/f_s, N/f_s)]$ seconds, rounded to 1 ms, in the segments CSV.

*Interference flag.* In the two recordings we measured, motion raised the 25-38 kHz band by at most 0.04 dB, whereas the broadband non-robot bursts in the 504 g recording raise it by 20-30 dB. The 25-38 kHz band-mean power of the $M_p$-STFT is taken in dB per channel, averaged over channels, and smoothed by a 47-frame (0.25 s) moving average. It is then compared with its slow floor, computed with the same operator as $F_v$. Frames more than 6 dB above the floor are flagged as broadband non-robot interference, and a segment gets `interference = 1` when more than half of its frames are flagged.

#### 2. Noise estimation

Magnitudes $|X^{p}_c(k,f)|$ of the $M_p$-STFT are stored for every 9th frame (48 ms spacing). A stored frame is eligible if it lies more than 46 frames (0.245 s) from any motion frame, is not interference-flagged, is not within the first 1 s, and its window lies fully inside the file. Frames are split into $\max(1, \mathrm{round}(K/(60r)))$ equal-length blocks (about 60 s), so the profile can follow slow changes in the background; a step change is spread over about one block. For each channel, block and bin, $\tilde N_{c,j}(f)$ is the median of the eligible magnitudes. A block with fewer than 50 eligible frames uses the median over all eligible frames in the file instead. If the file has fewer than 50 eligible frames, every block uses the 20th percentile over all stored frames, eligible or not. The noise power is

```math
\lambda_c(k,f) = \frac{1}{\ln 2}\ \mathcal{I}_k\!\left[\tilde N_{c,j}(f)^2\right]
```

where $\mathcal{I}_k$ interpolates linearly between block centres $(j + 0.5)K/n_{\mathrm{blocks}}$ and holds the first and last block values beyond the outermost centres. The factor $1/\ln 2$ converts a median of $|X|^2$ to a mean, since $|X|^2$ is exponentially distributed for circular complex Gaussian noise.

#### 3. Spectral gain

With $\bar P_c(k,f)$ the periodogram $|X^{p}_c|^2$ averaged over a centred box of 9 frames (48 ms) by 3 bins (141 Hz):

```math
\xi_c = \max\!\left(\frac{\bar P_c}{\beta\,\lambda_c} - 1,\ 0\right), \qquad
G_c = \max\!\left(\sqrt{\frac{\xi_c}{1+\xi_c}},\ G_{\min}\right) = \max\!\left(\sqrt{\max\!\left(1 - \frac{\beta\,\lambda_c}{\bar P_c},\ 0\right)},\ G_{\min}\right)
```

This is power spectral subtraction with an over-subtraction factor $\beta$ (called $\alpha$ by Berouti et al., 1979) and a gain floor $G_{\min}$ in place of Berouti's noise-proportional spectral floor. It is computed from a locally averaged periodogram instead of the instantaneous one (compare the magnitude averaging of Boll, 1979). Averaging suppresses the frame-to-frame gain fluctuations in noise-dominated regions that are heard as musical noise ("static"). After the floor, the gain is averaged over 3 frames and then set to zero for bins above 20 kHz (first zeroed bin 20.02 kHz). This removes a continuous 40 kHz tone of unknown origin present in all recordings. In the two recordings we measured, motion-related energy above 20 kHz was at most about 1 dB, at 20-25 kHz.

At the default denoise strength $d = 0.6$, $\beta = 2$ and $G_{\min} = -25$ dB. Both scale with $\rho(d) = d/0.6$ for $d \le 0.6$ and $\rho(d) = 1 + 0.25(d-0.6)/0.4$ above, as $\beta = 2\rho$ and $G_{\min} = 10^{-25\rho/20}$. $d$ is clipped to $[0, 1]$, so $\rho \le 1.25$. At $d = 0$ the gain is 1 below 20 kHz. The gain is real-valued, so the STFT phase is left unchanged.

#### 4. Gate and resynthesis

The binary motion mask $m(k)$ becomes a soft gate $g(k)$. Before a final 3-frame smoothing, $g = 1$ on motion frames. Each segment also gets a raised-cosine attack of up to 9 frames (0.05 s) before it and a raised-cosine release of up to 56 frames (0.3 s) after it:

```math
g_{\text{release}}(b+n) = \tfrac12\left(1 + \cos\frac{\pi(n+1)}{Q+1}\right), \quad n = 0,\dots,Q-1
```

Here $b$ is the first frame after the segment, i.e. the exclusive end of $[a, b)$, and $Q$ is the release length in frames. The attack is the mirror image, with length $P$ on frames $a-P, \dots, a-1$. On each side of a segment, the ramp length is scaled by $s = \mathrm{clip}((\Delta - 0.08)/0.35, 0, 1)$ and rounded to whole frames: $P = \mathrm{round}(9.375 s)$ and $Q = \mathrm{round}(56.25 s)$. $\Delta$ is the pause in seconds to the neighbouring segment on that side, with $s = 1$ if there is none. Mask pauses are at least 0.2 s long after gap filling. The gate is exactly zero for at least about 70 ms of every pause: the 80 ms margin, less frame rounding and the smoothing. Pauses longer than 0.43 s stay closed for all but about 0.36 s. Consecutive movements therefore remain separated. Ramps combine with the mask by maximum, and the gate is then smoothed with a centred 3-frame moving average. The outputs are

```math
\hat X_c(k,f) = g(k)\,G_c(k,f)\,X^{p}_c(k,f) \;\xrightarrow{\ \text{inverse STFT (weighted overlap-add)}\ }\ \mathtt{clean}_c[n], \qquad
\mathtt{rawgated}_c[n] = g(n/H)\,x_c[n]
```

where $g(n/H)$ is linearly interpolated between frame centres. Both files are written as 24-bit PCM for integer-PCM input such as ours, and as 32-bit float for floating-point input. Samples whose overlapping frames all have $g = 0$ are exactly zero in both outputs. Resynthesis runs in 20 s blocks with 21 frames of STFT context on each side, and the outputs are bit-identical for block sizes of 7, 20 and 1000 s.

#### 5. Parameters

| Stage | Parameter | Value |
|---|---|---|
| Grid | hop / processing window / detection window | 512 / 2048 / 8192 samples (5.33 / 21.3 / 85.3 ms) |
| Detection | band; bin background | 100-1000 Hz; 40th percentile per 30 s block |
| Detection | feature smoothing; slow floor | 19-frame median; 10th percentile over 61 s of 1 s 20th percentiles |
| Detection | $\theta_{\mathrm{on}}$, $\theta_{\mathrm{off}}$ | $3.5 + 6(1-s)$ dB (5 dB at $s = 0.75$), 0.6 $\theta_{\mathrm{on}}$ |
| Detection | min gap; min segment; start guard | 0.2 s; 0.3 s; 1 s |
| Detection | split: min run; dip level; dip length | 4 s; 2.5 dB; 0.2 s |
| Interference | band; threshold; segment rule | 25-38 kHz; 6 dB over floor; > 50 % of frames |
| Noise | frame decimation; motion guard; block; min frames | every 9th frame; ±0.245 s; 60 s; 50 |
| Gain | periodogram smoothing; $\beta$; $G_{\min}$; gain smoothing; low-pass | 9 frames × 3 bins; 2; -25 dB; 3 frames; 20 kHz |
| Gate | max attack; max release; pause margin before rounding and smoothing; smoothing | 0.05 s (9 frames); 0.3 s (56 frames); 0.08 s; 3 frames |

### Evaluation

**Data.** Nine 4-channel, 96 kHz, 24-bit recordings. Two are "controller interleaved" scripts (235 s and 243 s, one movement every 2-4 s). Seven are a "multi-joint" script (747-758 s): 24 cm with payloads of 257, 504 and 752 g, a 24 cm recording labelled `rot90_ccw`, a 24 cm recording from an earlier session, and 48 cm and 96 cm. The distances are as given in the file names. The multi-joint recordings replay the same script at constant offsets. Normalised cross-correlation peaks are 0.91-0.97 for the six uncontaminated recordings, and the lag is constant to within 50 ms over 750 s. The 504 g recording contains about 90-130 s of broadband hiss bursts and clipping, so it is reported separately.

**Reference labels.** No kinematic log was available, so reference segments were derived from the audio independently of the detector code. A log-frequency spectrogram in non-overlapping 50 ms frames was computed on the second and fourth channels. Per bin between 150 Hz and 20 kHz, a background was taken as the 20th percentile over 20 s blocks, interpolated between blocks. The excess over it was clipped to 0-20 dB and summarised two ways: as the mean over bins, and as the mean of the 8 highest-excess bins. Both were averaged over the two channels and smoothed over 250 ms. Each was converted to a robust z-score (baseline: 20th percentile over 30 s; scale: median absolute deviation of the quieter 60 % of values), and $z$ is the larger of the two. For the multi-joint script, the median z over six time-aligned recordings forms a consensus that is shifted into each file's time. Hysteresis (on at $z > 2.5$, off at $z < 1.25$, minimum duration and gap 0.3 s) gives tier-1 (confident) segments, and a lower threshold gives tier-2 (faint) segments. A detection matches a reference segment if their IoU exceeds 0.3 or their onsets differ by at most 0.25 s. Precision counts matches to either tier, recall and F1 use tier 1, and frame IoU uses a 10 ms raster with tier-2 regions ignored. The labels share the spectral-excess family with the detector, so they are not fully independent. The reference-free cross-recording check below addresses this.

**Detection.** Defaults ($s = 0.75$), whole files. "Previous" is `legacy_v3.py`: positive spectral flux in 2-9 kHz on one channel, a percentile/standard-deviation threshold and a 0.4 s median filter. Detector parameters were chosen using the eight labelled recordings, primarily ctrl S3, 24 cm/257 g and 96 cm. The earlier-session 24 cm recording is the hold-out. It has no labels of its own and is scored against the consensus at its measured lag of +0.124 s. It was used only to confirm one post-hoc change, the split dip length.

| Recording | Previous F1 | F1 | Precision | Recall | Frame IoU |
|---|---|---|---|---|---|
| Controller S3 | 0.513 | 0.944 | 0.922 | 0.967 | 0.793 |
| Controller S4 | 0.468 | 0.968 | 0.953 | 0.984 | 0.805 |
| Multi-joint 24 cm, 257 g | 0.274 | 0.936 | 0.889 | 0.988 | 0.800 |
| Multi-joint 24 cm, 752 g | 0.213 | 0.925 | 0.882 | 0.971 | 0.797 |
| Multi-joint 24 cm, `rot90_ccw` | 0.204 | 0.916 | 0.871 | 0.965 | 0.766 |
| Multi-joint 24 cm, earlier session (hold-out) | - | 0.942 | 0.905 | 0.983 | 0.770 |
| Multi-joint 48 cm | 0.119 | 0.978 | 0.962 | 0.994 | 0.835 |
| Multi-joint 96 cm | 0.100 | 0.910 | 0.925 | 0.896 | 0.760 |
| Multi-joint 24 cm, 504 g (contaminated) | 0.058 | 0.759 | 0.864 | 0.676 | 0.671 |

Median onset errors range from -0.17 to +0.08 s and median offset errors from -0.10 to +0.08 s. Reference boundaries themselves carry about 0.1-0.3 s of uncertainty. Reference-free check: after lag alignment, detections on one multi-joint recording scored against detections on another agree with event F1 0.938-0.969 and frame IoU 0.812-0.918 among the 24 cm and 48 cm recordings, and F1 0.836-0.887 in pairs that include 96 cm.

**Denoising and gating.** This is measured on six 75 s excerpts processed as standalone files. Tuning excerpts: ctrl S3 0-75 s, 24 cm/257 g 190-265 s, 96 cm 400-475 s and 24 cm `rot90_ccw` 380-455 s. Hold-out excerpts: ctrl S4 100-175 s and the earlier-session 24 cm recording 600-675 s. To isolate the denoiser and gate, the comparison is an ablation with the same detector and an intermediate gain rule. It uses $G = \mathrm{clip}(1 - \tilde N^2/\bar P_3, 0.2, 1)$, where $\bar P_3$ is a [0.25, 0.5, 0.25] 3-frame power average, with no median-to-mean correction, no attack or release ramps, and a 48 ms box fade. The previous pipeline is not comparable here, because its gate covered only 15-26 % of the robot energy in reference movements on these excerpts. The metrics are:

- **Static reduction:** A-weighted input/output power ratio over noise-dominated time-frequency points (smoothed input below 1.25 × local noise) inside open-gate frames.
- **Residual static:** the A-weighted noise level remaining under or around the robot, relative to the output robot level.
- **Robot attenuation:** robot-power-weighted mean power loss over points at ≥ 0 dB local SNR in reference movements.
- **Tone attenuation:** per-point loss at points ≥ 15 dB above local noise.
- **Blips:** isolated points more than 10× their per-bin median, with no neighbour in a 3 × 3 region.
- **Gain flicker:** per-bin standard deviation of the output/input dB ratio over noise-dominated points.
- **Edge step:** A-weighted level in the first and last 100 ms of open-gate runs, relative to robot level.
- **Tail coverage:** gate-weighted robot energy (100-2000 Hz) in the 1.2 s after each reference segment ends.

| Metric (mean over excerpts) | Ablation, tune | Final, tune | Ablation, hold-out | Final, hold-out |
|---|---|---|---|---|
| Static reduction (dB, A-weighted) ↑ | 6.0 | 20.2 | 6.1 | 22.6 |
| Residual static rel. robot (dB) ↓ | -6.8 | -18.8 | -7.9 | -23.1 |
| Robot attenuation (dB, A-weighted) ↓ | 1.37 | 2.47 | 0.51 | 0.92 |
| Tone attenuation, median / 90th percentile (dB) ↓ | 0.32 / 0.84 | 0.56 / 1.92 | 0.15 / 0.37 | 0.24 / 0.72 |
| Between-channel spread of robot attenuation (dB) ↓ | 0.47 | 0.99 | 0.50 | 0.89 |
| Isolated blips per second (input: 23 / 20) ↓ | 200 | 12 | 215 | 12 |
| Gain flicker std (dB) ↓ | 3.85 | 1.77 | 3.89 | 1.81 |
| Gate-edge noise step rel. robot (dB) ↓ | -4.4 | -16.1 | -5.8 | -17.5 |
| Tail coverage ↑ | 0.38 | 0.58 | n/a | n/a |

Detection metrics are identical in both columns. Tail coverage is undefined on the hold-out excerpts because less than 2 % of the robot energy falls after the reference ends.

**Limitations.**

- **Pseudo-labels:** all detection scores are against labels derived from the audio.
- **Tuning overlap:** parameters were tuned on subsets of the same recordings; the hold-out rows are the unbiased figures.
- **Distance:** recall falls with microphone distance (0.90 at 96 cm).
- **Controller boundaries:** detected controller segments cover about 78 % of the reference duration, because decaying motor tones are cut early. The 0.3 s gate release recovers part of this in the audio but not in the CSV timestamps.
- **Denoiser trade-off:** it removes about 14-16 dB more static than the ablation, at the cost of about 0.4-1.1 dB more attenuation of robot-dominated time-frequency points.
- **Channel levels:** gains are computed independently per channel. The between-channel spread of robot attenuation is about 1 dB, against 0.5 dB for the ablation. This matters for analyses based on inter-channel level differences; phase is unchanged.
- **Contamination:** clipping and broadband interference in the 504 g recording are only flagged, not repaired.

**References.** S. F. Boll, "Suppression of acoustic noise in speech using spectral subtraction," *IEEE Trans. Acoust., Speech, Signal Process.*, 27(2):113-120, 1979. M. Berouti, R. Schwartz, J. Makhoul, "Enhancement of speech corrupted by acoustic noise," *Proc. IEEE ICASSP*, pp. 208-211, 1979.

## Tests

```bash
pip install pytest
python -m pytest
```
