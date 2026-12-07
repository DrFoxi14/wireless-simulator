# Simulation model and assumptions

## Scope

Version 0.1 models a **shared-band, direct-sequence spread-spectrum (DSSS) multiuser uplink**. Each microphone is a separate user with a distinct spreading signature. Multiple receiver sites observe the superposition and forward their chip-block observations to a central linear multiuser detector.

This is a research abstraction for comparing architectures and identifying bottlenecks. It is not a simulation of Wi-Fi, Bluetooth, WMAS, a specific regulatory radio profile, or any particular commercial microphone system.

## Signal model

For user `k`, receiver site `m`, and one symbol block:

`y_m = sum_k h_(m,k) * sqrt(P_(m,k)) * c_(m,k) * b_k + n_m`

where:

- `b_k` is a unit-energy BPSK or QPSK symbol;
- `c_(m,k)` is a normalized bipolar spreading signature with chip timing offset;
- `h_(m,k)` is a complex multipath fading response;
- `P_(m,k)` is the large-scale received power from path loss and log-normal shadowing;
- `n_m` is complex AWGN.

The central receiver stacks all sites into a joint observation matrix. The implementation offers matched-filter, decorrelating, and linear-MMSE detectors.

## Propagation

Large-scale loss uses a log-distance model referenced to the free-space Friis loss at 1 metre. User and receiver positions are randomized within a rectangular hall. Log-normal shadowing is applied independently per user/AP link. Small-scale fading is Rayleigh or Rician. The configured multipath taps are represented as delayed circular shifts of each user's spreading signature.

## Distributed reception

The model assumes observations from the receiver sites are transported to a central processor and aligned to a common block clock. Residual per-site phase calibration error and channel-estimation error can be added. This is **not** a full model of oscillator phase noise, carrier-frequency offset tracking, distributed clock synchronization, fronthaul jotter, packet loss, or AP handover.

## Spreading codes

- `random`: seeded random bipolar signatures. This is a generic random-code ensemble, not a standardized Gold/Kasami generator.
- `walsh`: Sylvester Walsh-Hadamard codes. They are orthogonal in the synchronous, flat-channel case; relative delays and multipath destroy that ideal orthogonality.

User chip timing can be synchronous (`asynchronous_users=false`) or assigned independent random cyclic offsets (`true`).

## Capacity sanity check

The nominal uncoded user bit rate is approximated as:

`R_user = (bandwidth / spreading_factor) * bits_per_symbol`

An estimated net rate applies configurable protocol efficiency and FEC code rate. This is a **rate-budget estimate**, not a Shannon-capacity calculation or a proof that the selected BER is achievable. The BER measurement is uncoded/pre-FEC; `fec_code_rate` only reduces the nominal data-rate estimate and no FEC encoder or decoder is implemented. The estimate does not yet include a detailed audio codec, pilots, framing, retransmissions, interleaving, or regulatory emission masks.

For context, uncompressed mono PCM at 48 kHz requires 768 kbit/s at 16 bit/sample and 1.152 Mbit/s at 24 bit/sample. A practical wireless microphone payload may use a lower-rate audio codec, which must be explicitly specified in later versions.

## Important omissions in v0.1

- no continuous-time RF waveform or pulse shaping / spectral mask;
- no PA nonlinearity, IQ imbalance, ADC quantization, AGC, or receiver blocking;
- no standard-compliant Gold/Kasami code generator;
- no pilot-based channel estimator; CSI is ideal or perturbed by a configurable error term;
- no carrier-frequency offset / Doppler estimator;
- no exact asynchronous multi-symbol inter-symbol-interference model; circular chip shifts assume a sufficient guard interval;
- no FEC decoder, audio codec, packet framing, or end-to-end latency model;
- no regulatory approval or certification analysis.

These omissions are deliberate and are listed so the simulation results are not mistaken for hardware proof.
