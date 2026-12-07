# Research roadmap

## v0.1 — Shared-channel feasibility baseline (implemented)

- Multiuser DSSS abstraction with random and Walsh signatures.
- Indoor log-distance path loss, shadowing, Rayleigh/Rician fading, and multipath chip delays.
- Distributed receiver sites with centralized joint processing.
- Matched-filter, decorrelator, and linear-MMSE detectors.
- Near-far, user-loading sweeps, BER/SINR and nominal rate-budget reporting.

## v0.2 — Sampled complex-baseband burst model (implemented, limited)

- RRC pulse shaping and complex I/Q waveforms.
- Fractional sample timing, multipath, carrier-frequency offset, phase and AWGN.
- Imperfect channel templates and joint MMSE detection.
- Isolated bursts with guard intervals; no cross-burst ISI or full synchronization loops yet.

## v0.3 — Dense-capacity and access-architecture comparison (implemented)

- WMAS-style TDMA/TDD capacity with corrected per-packet guard-time accounting.
- Deterministic periodic packet-slot scheduler with per-frame airtime, slot positions, deadline misses and completion latency.
- OFDMA shared-carrier resource budget.
- Deterministic OFDMA time-frequency grid with 15 kHz/4.7 μs reference numerology, edge guards, TDD split, RB-symbol packet allocations and deadline misses.
- DSSS/CDMA equal-power processing-gain bound.
- Narrowband FDMA channel-spacing and aggregate-rate bound.
- Explicit audio bitrate, packet headers, transport overhead, FEC, PHY overhead, uplink allocation and engineering reserve.
- Reproducible 1,000-microphone / 6 MHz reference scenario and CLI tools.

## v0.4 — Waveform-level WMAS/OFDM scheduler (next)

- Map the tested deterministic TDMA frame and OFDMA resource grid onto sampled complex-baseband bursts.
- Model pilot positions, cyclic prefix, measured indoor multipath and frequency-selective fading.
- Add channel quality feedback, adaptive MCS and frequency-aware resource assignment.
- Model deterministic frame structure, TDD direction split and RF guard intervals.
- OFDM numerology, subcarrier/resource-block allocation, pilot and cyclic-prefix modelling.
- Device timing advance, CFO/sample-clock tracking and channel-aware MCS.
- Reproducible load, outage, packet error and latency curves at 32, 64, 128, 256, 500 and 1,000 devices.

## v0.5 — Audio transport and quality

- Packetization, audio codec integration, FEC encoder/decoder and interleaving.
- Jitter buffers, packet erasures, retransmissions, and end-to-end latency accounting.
- Per-channel audio quality metrics and synchronized multichannel playback analysis.

## v0.6 — Distributed radio and hardware-in-the-loop

- Multiple coordinated base stations/carriers and spatial reuse.
- AP fronthaul bandwidth, synchronization, jitter and loss model.
- Measured room impulse responses, antenna patterns, and calibration-data import.
- SDR capture/replay adapters and documented hardware experiments.
- Regulatory profile configuration; no transmitter-control feature until reviewed against applicable rules.

## Validation rule

A feature is not considered validated merely because a simulation executes. Each research claim needs an analytical reference case, a unit test, and/or a comparison with published measurements or an SDR experiment. Capacity is not validated by counting receiver sites; the aggregate RF bit budget and measured interference must be respected.
