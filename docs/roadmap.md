# Research roadmap

## v0.1 — Shared-channel feasibility baseline

- Multiuser DSSS abstraction with random and Walsh signatures.
- Indoor log-distance path loss, shadowing, Rayleigh/Rician fading, and multipath chip delays.
- Distributed receiver sites with centralized joint processing.
- Matched-filter, decorrelator, and linear-MMSE detectors.
- Near-far, user-loading sweeps, BER/SINR and nominal rate-budget reporting.

## v0.2 — Timing and synchronization realism

- Continuous chip/sample timeline with asynchronous user arrivals and inter-symbol interference.
- Explicit cyclic-prefix / guard interval alternatives.
- Carrier-frequency offset, sample-clock offset, phase noise, and pilot-based channel estimation.
- Per-AP clock distribution and synchronization error budgets.

## v0.3 — Standards and candidate PHY comparison

- Verified m-sequence / Gold / Kasami families with documented polynomial conventions.
- OFDMA/TDMA baseline and comparison against code-domain sharing.
- Joint multiuser detection, successive interference cancellation, and soft-output detectors.
- Load curves, outage probability, and confidence intervals across randomized channel realizations.

## v0.4 — Audio transport

- PCM and compressed-audio payload generators.
- Framing, packetization, FEC, interleaving, jitter buffers, packet erasures, and latency accounting.
- Per-channel audio quality metrics and synchronized multichannel playback analysis.

## v0.5 — Distributed radio and hardware-in-the-loop

- AP fronthaul bandwidth / jitter / loss model.
- More realistic antenna patterns and room impulse responses.
- SDR capture/replay adapters and calibration data import.
- Regulatory profile configuration; no transmitter-control feature until reviewed against applicable rules.

## Validation rule

A feature is not considered validated merely because a simulation executes. Each research claim needs an analytical reference case, a unit test, and/or a comparison with published measurements or an SDR experiment.
