# Waveform-layer primitives

The waveform.py module adds deterministic, unit-tested complex-baseband building blocks beyond the v0.1 chip-block channel abstraction:

- unit-energy root-raised-cosine transmit pulse shaping;
- oversampling at a configurable number of samples per symbol;
- windowed-sinc fractional sample delay;
- complex carrier-frequency offset and phase rotation;
- sparse time-invariant multipath with explicit integer sample delays;
- complex AWGN calibrated to measured average signal power.

## Important scope boundary

These primitives are an independently tested waveform layer. They are **not yet wired into the main multiuser BER path**, which remains the v0.1 equivalent chip-block model in simulator.py. Do not describe the current headline BER figures as waveform-level results.

The next integration stage should create a shared oversampled I/Q timeline, independently pulse-shape each transmitter, apply per-link fractional delay/CFO/multipath, sum signals at each receiver, then matched-filter and recover users. That integration must test inter-symbol interference, acquisition error, and residual timing/CFO—not just call these functions in isolation.

Still outside this module: antenna patterns and polarization, measured venue impulse responses, PA compression and spectral regrowth, IQ imbalance, ADC quantization, AGC, oscillator phase noise, packet/fronthaul behavior, FEC, audio coding, spectral masks and regulatory certification.
