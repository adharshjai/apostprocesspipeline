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

- `<name>_clean.wav`: denoised audio, silent outside detected movements, 24-bit, all channels.
- `<name>_raw_gated.wav`: original audio, silent outside detected movements.
- `<name>_segments.csv`: `start_sec, end_sec, interference` per movement; `interference` is 1 when broadband non-robot noise overlaps the movement.

## How it works

See the docstring at the top of `main.py`. Detection uses the joint motors' 100-1000 Hz tones on all channels; denoising is a per-channel spectral gain with a slowly updated noise estimate; files are streamed so memory stays near 1-1.5 GB for 12-minute 4-channel 96 kHz recordings. `legacy_v3.py` keeps the previous processor for comparison.

## Tests

```bash
pip install pytest
python -m pytest
```
