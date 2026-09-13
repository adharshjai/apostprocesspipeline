#!/usr/bin/env python3
"""
Memory-optimized test script for the enhanced noise reduction.
This script tests the new conservative settings to avoid memory issues.
"""

import os
import sys
import numpy as np
from main import SpikeSSParams, run_spike_ss

def test_memory_optimized_processing():
    """Test the memory-optimized noise reduction with conservative settings."""
    
    # Check if we have a test audio file
    test_audio = "251015_002_2.wav"
    if not os.path.exists(test_audio):
        print(f"Test audio file {test_audio} not found. Please provide a test file.")
        return False
    
    print("Testing memory-optimized noise reduction...")
    print("Using conservative settings to avoid memory issues.")
    
    # Conservative parameters to avoid memory issues
    params = SpikeSSParams(
        # Basic detection settings
        movement_channel=1,
        frame_ms=10.0,
        hop_ms=5.0,
        k_rms=3.0,
        min_len_ms=80.0,
        min_gap_ms=120.0,
        pad_ms=200.0,
        
        # Prefilter settings
        low_hz=60.0,
        high_hz=9000.0,
        notch_hz=60.0,
        
        # STFT settings
        nfft=2048,
        hop=1024,
        
        # Conservative noise reduction settings
        noise_subtract_alpha=1.8,  # Moderate increase
        noise_subtract_floor_db=-45.0,  # Conservative floor
        noise_gate_db=-12.0,  # Conservative gating
        noise_gate_slope=3.5,
        
        # Advanced settings (conservative)
        use_advanced_wiener=True,
        aggressive_noise_reduction=False,  # Conservative
        noise_percentile=10.0,  # Less aggressive
        spectral_subtract_beta=0.01,  # Less aggressive
        spectral_subtract_gamma=0.1,  # Less aggressive
        multi_stage_denoising=False,  # Disabled to save memory
        stationary_noise_boost=1.2,  # Moderate boost
        
        # Other settings
        alpha=1.5,
        beta=0.01,
        t_smooth=5,
        f_smooth=9,
        mask_gate=0.35,
        mask_soften=0.2,
        residual_mix=0.15,
        fullband_nr_strength=1.0,
        
        # Detection settings
        head_mute_s=0.0,
        initial_guard_s=2.5,
        timeline_offset_s=0.0,
        timeline_strength=0.5,
        
        # SNR settings
        snr_db_thresh=8.0,
        snr_mask_pad=2,
        snr_min_len_ms=60.0,
        
        # Knock suppression
        knock_win_ms=20.0,
        knock_flux_z=3.0,
        knock_flat_min=0.35,
        knock_crest_min=6.0,
        knock_preserve_ms=120.0,
        knock_max_tail_ms=1200.0,
        knock_fade_ms=8.0,
    )
    
    try:
        print("Running noise reduction with conservative settings...")
        clean_path, clean_hm_path, raw_path, prof_path, csv_path = run_spike_ss(
            test_audio, "test_output", params
        )
        
        print("✅ Success! Memory-optimized processing completed.")
        print(f"Output files:")
        print(f"  - Clean: {clean_path}")
        print(f"  - Clean (head-muted): {clean_hm_path}")
        print(f"  - Raw: {raw_path}")
        print(f"  - Profile: {prof_path}")
        print(f"  - Segments: {csv_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        return False

if __name__ == "__main__":
    success = test_memory_optimized_processing()
    sys.exit(0 if success else 1)
