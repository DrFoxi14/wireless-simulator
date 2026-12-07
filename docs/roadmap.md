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

## v0.4 — Frequency-selective channel and adaptive OFDMA (implemented, resource-level)

- Indoor tapped-delay channel with 4 μs event-hall reference delay, frequency-selective fading and per-resource-block CQI.
- Configurable CQI estimation error and MCS selection by user/resource block.
- Adaptive resource-grid scheduler that records useful delivery, failed CQI-driven allocations and packet deadline misses.
- Reproducible 6 MHz and 8 MHz configurations with per-user and per-resource-block CSV output.

## v0.5 — Sampled OFDM waveform and pilot receiver (implemented, limited)

- Sampled multiuser complex-baseband OFDM frame with IFFT/FFT and cyclic-prefix insertion/removal.
- Explicit pilot resource elements, LS channel estimates, linear interpolation and per-resource-block equalization.
- Raw QAM bit-error rate, EVM and channel-estimation NMSE measurement.
- Deterministic 6 MHz and 8 MHz full-scale reference experiments in CI.

## v0.6 — Multi-frame pilot-CQI feedback loop and service-age fairness (implemented, limited)

- Feed per-user/per-RB pilot-derived CQI into the next scheduling frame.
- Keep stale CQI for resource blocks not observed in the previous frame and track feedback age.
- Evolve diffuse multipath taps across frames using a correlated complex AR(1) block-fading model.
- Prioritize service age before CQI so the same high-SNR microphones do not win every frame.
- Track scheduler-complete packets separately from CRC-verified packet delivery.
- Use CRC-verified delivery for per-user service age, service counts and Jain fairness.
- Run 1,000-microphone multi-frame 6 MHz and 8 MHz reference studies in CI.
- Optional per-portable residual CFO injection and measured inter-carrier/inter-user interference in the sampled OFDM receiver.
- Multiple receive-site channels and sampled receiver chains, stable primary-site CQI association, and per-packet CRC selection diversity.
- Selection diversity is not coherent MRC, LLR combining, or spatial multiplexing; site timing, fronthaul and synchronization remain unmodeled.
- CFO estimation/correction, phase noise, Doppler, timing advance, retransmission and queueing remain next.
- Add time-varying frequency-selective fading, packet error and outage curves at 32, 64, 128, 256, 500 and 1,000 devices.

## v0.7 — Packet integrity and basic FEC (implemented, limited)

- CRC-16/CCITT-FALSE packet generation and receiver validation.
- K=7 rate-1/2 convolutional mother code with deterministic puncturing/rate matching.
- Max-log QAM LLR generation, soft-decision Viterbi decoding, and separate scheduler-completion versus CRC-verified delivery metrics.
- Multi-frame fairness based on decoded, CRC-verified packets.
- Project-defined coding mask; no claim of standardized WMAS coding or product-grade BLER.

## v0.8 — Audio transport and quality

- Audio codec integration and interleaving.
- Jitter buffers, packet erasures, retransmissions, and end-to-end latency accounting.
- Per-channel audio quality metrics and synchronized multichannel playback analysis.

## v0.9 — Coordinated radio and hardware-in-the-loop

- Multiple coordinated base stations/carriers and spatial reuse.
- AP fronthaul bandwidth, synchronization, jitter and loss model.
- Measured room impulse responses, antenna patterns, and calibration-data import.
- SDR capture/replay adapters and documented hardware experiments.
- Regulatory profile configuration; no transmitter-control feature until reviewed against applicable rules.

## Validation rule

A feature is not considered validated merely because a simulation executes. Each research claim needs an analytical reference case, a unit test, and/or a comparison with published measurements or an SDR experiment. Capacity is not validated by counting receiver sites; the aggregate RF bit budget and measured interference must be respected.
