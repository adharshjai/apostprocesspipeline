# app.py
import os, tempfile
import soundfile as sf
import gradio as gr
from main import SpikeSSParams, run_spike_ss

def resolve_audio(inp):
    if inp is None: return None
    if isinstance(inp, str) and os.path.exists(inp): return inp
    if isinstance(inp, dict) and inp.get("name") and os.path.exists(inp["name"]): return inp["name"]
    if isinstance(inp, tuple) and len(inp) == 2:
        sr, data = inp
        if data.ndim == 1: data = data[:, None]
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav"); tmp.close()
        sf.write(tmp.name, data, int(sr))
        return tmp.name
    raise ValueError("Unsupported audio input")

def preview_30s(path):
    info = sf.info(path); sr = info.samplerate; dur = info.frames / sr
    a, b = 0.0, min(30.0, dur)
    y, _ = sf.read(path, start=int(a*sr), frames=int((b-a)*sr), always_2d=True, dtype="float32")
    return (sr, y.mean(axis=1)), f"{a:0.2f}s → {b:0.2f}s"

def run(audio, outdir,
        movement_channel, frame_ms, hop_ms, k_rms, min_len_ms, min_gap_ms, pad_ms,
        head_mute_s,
        low_hz, high_hz, notch_hz, nfft, hop, alpha, beta, t_smooth, f_smooth,
        knock_win_ms, knock_flux_z, knock_flat_min, knock_crest_min, knock_preserve_ms, knock_max_tail_ms, knock_fade_ms):
    try:
        p = resolve_audio(audio)
        if not p:
            return None, None, None, None, None, None, None, "No audio."
        os.makedirs(outdir, exist_ok=True)

        params = SpikeSSParams(
            movement_channel=int(movement_channel),
            frame_ms=float(frame_ms), hop_ms=float(hop_ms), k_rms=float(k_rms),
            min_len_ms=float(min_len_ms), min_gap_ms=float(min_gap_ms), pad_ms=float(pad_ms),
            low_hz=float(low_hz), high_hz=float(high_hz),
            notch_hz=(float(notch_hz) if float(notch_hz) > 0 else None),
            nfft=int(nfft), hop=int(hop),
            alpha=float(alpha), beta=float(beta),
            t_smooth=int(t_smooth), f_smooth=int(f_smooth),
            head_mute_s=float(head_mute_s),
            knock_win_ms=float(knock_win_ms),
            knock_flux_z=float(knock_flux_z),
            knock_flat_min=float(knock_flat_min),
            knock_crest_min=float(knock_crest_min),
            knock_preserve_ms=float(knock_preserve_ms),
            knock_max_tail_ms=float(knock_max_tail_ms),
            knock_fade_ms=float(knock_fade_ms),
        )

        clean_path, raw_path, prof_path, csv_path = run_spike_ss(p, outdir, params)

        clean_prev, cl = preview_30s(clean_path)
        raw_prev,   rw = preview_30s(raw_path)
        status = (f"OK. Channel: **{params.movement_channel+1}**  "
                  f"(0-indexed={params.movement_channel}).  "
                  f"Head muted: **{params.head_mute_s:.2f}s**.")
        return clean_path, raw_path, prof_path, csv_path, clean_prev, raw_prev, f"{cl} | {rw}", status
    except Exception as e:
        return None, None, None, None, None, None, None, f"Error: {e}"

with gr.Blocks() as demo:
    gr.Markdown("### Spike-on-Channel cleaner + Knock suppression (head-mute safe)\n"
                "Detect spikes on your chosen channel (default **2nd channel**),\n"
                "build a noise profile that **excludes** the muted head, spectral-subtract inside movements,\n"
                "and remove end-of-movement knocks.")

    audio = gr.Audio(type="filepath", label="Upload WAV (multichannel OK)")
    outdir = gr.Textbox(value="clean_out", label="Output directory")

    with gr.Accordion("Detection (spike) settings", open=True):
        with gr.Row():
            movement_channel = gr.Slider(0, 7, value=1, step=1, label="Movement channel (0-indexed) → 2nd channel = 1")
        with gr.Row():
            frame_ms = gr.Slider(5, 30, value=10, step=1, label="Frame (ms)")
            hop_ms   = gr.Slider(2, 20, value=5,  step=1, label="Hop (ms)")
            k_rms    = gr.Slider(1.5, 6.0, value=3.0, step=0.1, label="RMS k (median + k·MAD)")
        with gr.Row():
            min_len_ms = gr.Slider(40, 300, value=80, step=5,  label="Min spike length (ms)")
            min_gap_ms = gr.Slider(40, 400, value=120, step=5, label="Min gap to split spikes (ms)")
            pad_ms     = gr.Slider(0, 400, value=200, step=10, label="Pad around spikes (ms)")
        head_mute_s = gr.Slider(0, 5, value=0.0, step=0.1, label="Always mute start (s)")

    with gr.Accordion("Prefilter + Spectral subtraction", open=False):
        with gr.Row():
            low_hz   = gr.Number(60,   label="Band-pass low (Hz)")
            high_hz  = gr.Number(9000, label="Band-pass high (Hz)")
            notch_hz = gr.Number(60,   label="Notch (Hz, 0=off)")
        with gr.Row():
            nfft = gr.Number(2048, label="STFT n_fft")
            hop  = gr.Number(1024, label="STFT hop")
        with gr.Row():
            alpha = gr.Slider(1.0, 5.0, value=2.8, step=0.1,   label="SS α (stronger → larger)")
            beta  = gr.Slider(0.001, 0.05, value=0.01, step=0.001, label="Floor β")
            t_smooth = gr.Slider(1, 15, value=5, step=1, label="Time smooth (frames)")
            f_smooth = gr.Slider(3, 21, value=9, step=2, label="Freq smooth (bins)")

    with gr.Accordion("Knock suppression (tail)", open=True):
        with gr.Row():
            knock_win_ms    = gr.Slider(5, 60, value=20, step=1,   label="Analysis window (ms)")
            knock_flux_z    = gr.Slider(1.5, 6.0, value=3.0, step=0.1, label="Flux z threshold")
            knock_flat_min  = gr.Slider(0.10, 0.80, value=0.35, step=0.01, label="Spectral flatness ≥")
        with gr.Row():
            knock_crest_min   = gr.Slider(3.0, 12.0, value=6.0, step=0.1, label="Crest factor ≥")
            knock_preserve_ms = gr.Slider(20, 300, value=120, step=5, label="Preserve pre-knock (ms)")
            knock_max_tail_ms = gr.Slider(100, 2500, value=1200, step=50, label="Max tail to cut (ms)")
            knock_fade_ms     = gr.Slider(0, 30, value=8, step=1, label="Fade at cut (ms)")

    run_btn = gr.Button("Detect, Clean & Suppress Knocks")

    clean_file = gr.File(label="Cleaned movements (WAV)")
    raw_file   = gr.File(label="Raw movements (WAV)")
    prof_npz   = gr.File(label="Noise profile (npz)")
    seg_csv    = gr.File(label="Segments CSV")

    clean_prev = gr.Audio(label="Preview: cleaned (first 30s)", interactive=False)
    raw_prev   = gr.Audio(label="Preview: raw (first 30s)", interactive=False)
    prev_lbl   = gr.Markdown()
    status     = gr.Markdown()

    run_btn.click(
        run,
        inputs=[audio, outdir,
                movement_channel, frame_ms, hop_ms, k_rms, min_len_ms, min_gap_ms, pad_ms,
                head_mute_s,
                low_hz, high_hz, notch_hz, nfft, hop, alpha, beta, t_smooth, f_smooth,
                knock_win_ms, knock_flux_z, knock_flat_min, knock_crest_min, knock_preserve_ms, knock_max_tail_ms, knock_fade_ms],
        outputs=[clean_file, raw_file, prof_npz, seg_csv, clean_prev, raw_prev, prev_lbl, status]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", show_error=True)
