"""Fast synthetic checks for FrankaProcessorV4. Run: python -m pytest tests"""
import csv
import warnings

import numpy as np
import pytest
import soundfile as sf

from main import FrankaProcessorV4

SR = 96000


def _motor_burst(t, f0, f1):
    """Trapezoidal glide like a joint motor tone, with two harmonics."""
    phase = 2 * np.pi * np.cumsum(np.linspace(f0, f1, len(t))) / SR
    env = np.minimum(1.0, np.minimum(t - t[0], t[-1] - t) / 0.2)
    return env * (np.sin(phase) + 0.5 * np.sin(2.3 * phase))


def _make(path, bursts, duration=20.0, channels=4, amp=0.01, noise=0.003, seed=0):
    rng = np.random.default_rng(seed)
    n = int(duration * SR)
    x = rng.normal(0, noise, (n, channels)).astype(np.float32)
    x += 0.004 * np.sin(2 * np.pi * 8000 * np.arange(n) / SR)[:, None].astype(np.float32)  # stationary HF hum
    for a, b in bursts:
        i, j = int(a * SR), int(b * SR)
        x[i:j] += (amp * _motor_burst(np.arange(i, j) / SR, 300, 700))[:, None].astype(np.float32)
    sf.write(path, x, SR, subtype='PCM_24')
    return n


def _read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ['start_sec', 'end_sec', 'interference']
    return [(float(r[0]), float(r[1]), int(r[2])) for r in rows[1:]]


def test_detects_bursts_and_preserves_length(tmp_path):
    bursts = [(3.0, 5.0), (8.0, 10.5), (14.0, 16.0)]
    n = _make(tmp_path / 'in.wav', bursts)
    proc = FrankaProcessorV4()
    clean, raw, csv_path, count = proc.process(str(tmp_path / 'in.wav'), str(tmp_path / 'out'), 0.75, 0.6)
    segs = _read_csv(csv_path)
    assert count == len(segs) == 3
    for (s, e, flag), (a, b) in zip(segs, bursts):
        assert abs(s - a) < 0.3 and abs(e - b) < 0.3 and flag == 0
    for p in (clean, raw):
        info = sf.info(p)
        assert info.frames == n and info.channels == 4 and info.subtype == 'PCM_24'
    y, _ = sf.read(clean, dtype='float32')
    assert np.all(y[int(0.5 * SR):int(2.5 * SR)] == 0)          # gated closed before the first burst
    assert np.sqrt(np.mean(y[int(3.5 * SR):int(4.5 * SR)] ** 2)) > 1e-3


def test_segments_touching_file_end_are_paired(tmp_path):
    _make(tmp_path / 'in.wav', [(4.0, 6.0), (8.5, 10.0)], duration=10.0)
    _, _, csv_path, count = FrankaProcessorV4().process(str(tmp_path / 'in.wav'), str(tmp_path / 'o'), 0.75, 0.6)
    segs = _read_csv(csv_path)
    assert count == len(segs) == 2
    assert all(e > s for s, e, _ in segs)
    assert segs[-1][1] == pytest.approx(10.0, abs=0.3)


@pytest.mark.parametrize('channels', [1, 2])
def test_fewer_channels(tmp_path, channels):
    _make(tmp_path / 'in.wav', [(3.0, 5.0)], duration=8.0, channels=channels)
    _, _, _, count = FrankaProcessorV4().process(str(tmp_path / 'in.wav'), str(tmp_path / 'o'), 0.75, 0.6)
    assert count == 1


def test_silence_is_clean_and_quiet(tmp_path):
    sf.write(tmp_path / 's.wav', np.zeros((SR * 3, 4), np.float32), SR, subtype='PCM_24')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        clean, _, _, count = FrankaProcessorV4().process(str(tmp_path / 's.wav'), str(tmp_path / 'o'), 0.75, 0.6)
    assert count == 0
    assert not np.any(sf.read(clean, dtype='float32')[0])


def test_invalid_hop_rejected():
    with pytest.raises(ValueError):
        FrankaProcessorV4(n_fft=2048, hop=2048)


def test_motion_free_noise_gives_no_segments(tmp_path):
    _make(tmp_path / 'q.wav', [], duration=30.0)
    for sens in (0.5, 0.75, 1.0):
        _, _, _, count = FrankaProcessorV4().process(str(tmp_path / 'q.wav'), str(tmp_path / f'o{sens}'), sens, 0.6)
        assert count == 0


def test_short_burst_at_file_end_is_dropped(tmp_path):
    _make(tmp_path / 'e.wav', [(3.0, 5.0), (9.5, 10.0)], duration=10.0)
    _, _, csv_path, count = FrankaProcessorV4().process(str(tmp_path / 'e.wav'), str(tmp_path / 'o'), 0.75, 0.6)
    assert count == 1 and _read_csv(csv_path)[0][1] < 6.0


def test_odd_nfft_rejected():
    with pytest.raises(ValueError):
        FrankaProcessorV4(n_fft=2047, hop=512)


def test_report_fields(tmp_path):
    _make(tmp_path / 'r.wav', [(3.0, 5.0)], duration=8.0)
    proc = FrankaProcessorV4()
    proc.process(str(tmp_path / 'r.wav'), str(tmp_path / 'o'), 0.75, 0.6)
    assert proc.report['output_clipped_samples'] == [0, 0, 0, 0]
    assert proc.report['dead_channels'] == []
