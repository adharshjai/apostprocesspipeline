import os
import glob
import tempfile
from collections import Counter
import numpy as np
import gradio as gr
import soundfile as sf
import scipy.signal as sps
from main import FrankaProcessorV4

AUDIO_EXT = ('.wav', '.flac', '.aif', '.aiff')
PREVIEW_S = 120
OUTPUT_SUFFIXES = ('_clean.wav', '_raw_gated.wav', '_head_muted.wav', '_preview.wav')


def write_head_muted(src, dst, seconds):
    """Copy src to dst in blocks with the first `seconds` zeroed (no full-file load)."""
    with sf.SoundFile(src) as fin, \
            sf.SoundFile(dst, 'w', fin.samplerate, fin.channels, subtype=fin.subtype, format=fin.format) as fout:
        mute, pos = int(float(seconds) * fin.samplerate), 0
        for blk in fin.blocks(blocksize=30 * fin.samplerate, dtype='float32', always_2d=True):
            if pos < mute:
                blk[:min(len(blk), mute - pos)] = 0.0
            fout.write(blk)
            pos += len(blk)


def write_preview(src, dst, seconds=PREVIEW_S, rate=48000):
    """Small browser-friendly preview: first `seconds`, mono mix, 48 kHz, 16-bit."""
    with sf.SoundFile(src) as f:
        x = f.read(min(f.frames, int(seconds * f.samplerate)), dtype='float32', always_2d=True).mean(axis=1)
        sr = f.samplerate
    if sr > rate:
        g = np.gcd(sr, rate)
        x = sps.resample_poly(x, rate // g, sr // g).astype(np.float32)
        sr = rate
    peak = np.abs(x).max()
    if peak > 0:
        x *= 0.9 / peak  # normalise so quiet robot sounds are audible
    sf.write(dst, x, sr, subtype='PCM_16')
    return dst


def collect_inputs(uploaded, paths_text):
    files = []
    for line in (paths_text or '').splitlines():
        p = os.path.expanduser(line.strip().strip('"').strip("'"))
        if not p:
            continue
        if os.path.isdir(p):
            files += sorted(f for f in glob.glob(os.path.join(p, '*'))
                            if f.lower().endswith(AUDIO_EXT) and not os.path.basename(f).endswith(OUTPUT_SUFFIXES))
        elif os.path.isfile(p):
            files.append(p)
        else:
            raise FileNotFoundError(f"Not found: {p}")
    if uploaded:
        files.append(uploaded)
    seen, unique = set(), []
    for f in files:
        key = os.path.realpath(f)
        if key in seen:
            continue
        seen.add(key)
        unique.append(f)
    clash = [b for b, c in Counter(os.path.splitext(os.path.basename(f))[0].lower() for f in unique).items() if c > 1]
    if clash:
        raise ValueError(f"Inputs share a file name ({', '.join(clash)}); their outputs would overwrite each other. "
                         "Process them in separate runs with different output folders.")
    return unique


def run_pipeline(uploaded, paths_text, outdir, sensitivity, denoise, hm_s, nfft, hop, progress=gr.Progress()):
    try:
        files = collect_inputs(uploaded, paths_text)
    except Exception as e:
        return [None] * 7 + [f"Error: {e}"]
    if not files:
        return [None] * 7 + ["Error: No file. Upload one or paste a file/folder path."]

    lines, last, last_name = [], None, None
    for n, audio_file in enumerate(files):
        name = os.path.basename(audio_file)
        try:
            proc = FrankaProcessorV4(n_fft=nfft, hop=hop)
            clean_p, raw_p, csv_p, count = proc.process(
                audio_file, outdir, sensitivity, denoise,
                progress=lambda f, d: progress((n + 0.9 * f) / len(files), desc=f"[{n + 1}/{len(files)}] {name}: {d}"))

            base = os.path.splitext(name)[0]
            hm_p = os.path.abspath(os.path.join(outdir, f"{base}_head_muted.wav"))
            write_head_muted(clean_p, hm_p, hm_s)
            prev_dir = os.path.join(outdir, 'previews')
            os.makedirs(prev_dir, exist_ok=True)
            previews = [write_preview(p, os.path.join(prev_dir, os.path.basename(p).replace('.wav', '_preview.wav')))
                        for p in (clean_p, hm_p, raw_p)]

            r = proc.report
            line = (f"**{name}**: {count} movements, {r['active_s']} s active "
                    f"({r['active_fraction'] * 100:.0f}% of {r['duration_s']} s), threshold {r['threshold_db']} dB")
            if count == 0:
                line += ". No motion found; try a higher sensitivity"
            if r['n_interference_segments']:
                line += f". Warning: {r['n_interference_segments']} segments overlap broadband interference (see CSV)"
            if any(r['clipped_samples']):
                line += f". Warning: clipped input samples per channel {r['clipped_samples']}"
            if any(r['output_clipped_samples']):
                line += f". Warning: clean output exceeded full scale (samples per channel {r['output_clipped_samples']})"
            if r['dead_channels']:
                line += f". Warning: channel(s) {r['dead_channels']} look dead; detection uses the mean of all channels"
            lines.append(line)
            last, last_name = (clean_p, hm_p, raw_p, csv_p, *previews), name
        except Exception as e:
            lines.append(f"**{name}**: Error: {e}")

    status = "\n\n".join(lines)
    out_abs = os.path.abspath(outdir)
    servable = any(os.path.commonpath([out_abs, root]) == root
                   for root in (os.path.realpath(os.getcwd()), os.getcwd(), tempfile.gettempdir(), os.path.realpath(tempfile.gettempdir())))
    if len(files) > 1 and last:
        status = f"Processed {len(files)} files into `{out_abs}`. Downloads below are for {last_name}.\n\n" + status
    if last and not servable:
        status = (f"Files were written to `{out_abs}`. Downloads and previews are only shown for output folders "
                  f"inside `{os.getcwd()}`.\n\n" + status)
        last = None
    return list(last or [None] * 7) + [status]


with gr.Blocks(title="Franka AI Lock-In") as demo:
    gr.Markdown("# Franka Robot Audio Segmenter (V4)")

    with gr.Row():
        with gr.Column():
            audio_in = gr.File(label="Upload audio (slow for large files)", file_types=['audio'], type="filepath")
            paths_in = gr.Textbox(label="Or local file/folder paths (one per line, faster)", lines=3,
                                  placeholder="/Users/you/Downloads/recordings/")
            out_dir = gr.Textbox(value="outputs", label="Output Folder")
            with gr.Accordion("Analysis Settings", open=True):
                s = gr.Slider(0.0, 1.0, value=0.75, label="Sensitivity",
                              info="Higher finds fainter motion. 0.75 (5 dB above the local floor) is recommended; above 0.9 adds short fragments. The first 1 s is ignored.")
                d = gr.Slider(0.0, 1.0, value=0.6, label="Denoise Strength",
                              info="0 = no spectral denoising (still gated), 0.6 = default (about 20 dB less background static), 1.0 = strongest. The clean file is low-passed at 20 kHz.")
                hm = gr.Slider(0, 5, value=2.0, label="Head-Mute (s)")
                nf = gr.Number(value=2048, label="N-FFT", precision=0)
                hp = gr.Number(value=512, label="Hop", precision=0)
            btn = gr.Button("START PROCESSING", variant="primary")

        with gr.Column():
            status = gr.Markdown("Status: Idle")
            gr.Markdown(f"### Downloads & Previews\nPreviews are the first {PREVIEW_S // 60} min, mono, normalised. Downloads are full 4-channel 24-bit files.")
            with gr.Row():
                f_clean = gr.File(label="Cleaned")
                p_clean = gr.Audio(label="Preview Clean")
            with gr.Row():
                f_hm = gr.File(label="Head-Mute")
                p_hm = gr.Audio(label="Preview HM")
            with gr.Row():
                f_raw = gr.File(label="Raw Gated")
                p_raw = gr.Audio(label="Preview Raw")
            f_csv = gr.File(label="Timestamps CSV (start_sec, end_sec, interference: 1 = broadband noise overlaps the segment)")

    btn.click(run_pipeline, [audio_in, paths_in, out_dir, s, d, hm, nf, hp],
              [f_clean, f_hm, f_raw, f_csv, p_clean, p_hm, p_raw, status])

if __name__ == "__main__":
    demo.launch()
