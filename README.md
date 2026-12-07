# Wireless Simulator

Research simulator for dense shared-band wireless audio, with a staged path from code-domain experiments to WMAS-style scheduled broadband access.

**Interactive browser lab:** https://drfoxi14.github.io/wireless-simulator/

The primary research question is how 100–1,000 active audio transmitters can share a constrained PMSE allocation. The repository compares shared-carrier access methods, receiver diversity, audio bit budgets, near-far behaviour, multipath, synchronization, and distributed reception.

> **Research warning:** this is not a standards-compliant Wi-Fi/WMAS simulator, not a regulatory-compliance tool, and not proof that 100–1,000 live microphones fit in one legal RF channel. Results are models, not radio measurements.

## What is implemented

- **v0.1 shared-channel baseline:** DSSS-style multiuser model with random bipolar or Walsh-Hadamard signatures, BPSK/QPSK, indoor path loss, shadowing, Rayleigh/Rician multipath, asynchronous chip offsets, receiver diversity, and matched-filter/decorrelator/MMSE detection.
- **v0.2 complex-baseband burst model:** RRC pulse shaping, fractional timing, complex multipath, carrier-frequency offset, imperfect channel templates, complex AWGN, and joint MMSE detection.
- **Dense-capacity planner:** compares WMAS-style TDMA/TDD, OFDMA, DSSS/CDMA, and narrowband FDMA using common audio-demand, packet-overhead, FEC, PHY-overhead, uplink-share, guard-time, and capacity-reserve inputs.
- **TDMA frame scheduler:** lays out periodic packets as actual time slots with packet airtime, guard intervals, completion times, and missed deadlines.
- **OFDMA grid scheduler:** builds a time-frequency resource grid using subcarrier spacing, cyclic prefix, edge guards, TDD switching guard, and resource-block-symbol packet allocations.
- **Frequency-selective distributed indoor channel:** models per-microphone links to multiple receive sites, selects a stable primary site by median SNR, and evolves independent tapped-delay channels per site.
- **CQI-aware adaptive OFDMA:** selects a per-user/per-block MCS from estimated SNR, greedily allocates resource units, and counts failed allocations when true SNR does not meet the selected threshold.
- **Browser preview:** editable indoor scenario, local real-valued BPSK chip-block simulation, spatial view, weakest-link table, BER distribution, and bitrate sanity check.

The adaptive OFDMA layer includes a statistical multi-site frequency-selective channel and noisy per-resource-block CQI. The sampled OFDM command implements per-site IFFT/FFT reception, cyclic prefix, explicit pilots, LS channel estimates, interpolation, equalization, QAM demodulation, per-portable residual carrier-frequency offset, a K=7 convolutional encoder, max-log QAM LLRs, soft-decision Viterbi decoding and CRC-16 packet verification. Complete packets are decoded independently at each receive site; packet-level selection prefers CRC-passing sites. This is CRC-based selection diversity, not coherent MRC or LLR combining. The multi-frame controller feeds pilot-derived CQI into the next frame and tracks service age/fairness using CRC-verified packets. These are research models, not a standards-compliant WMAS PHY or audio-codec simulation. The project-defined FEC rate-matching and its limits are documented in [docs/packet-fec.md](docs/packet-fec.md).

## Install and test

Python 3.10+ and NumPy are required. Matplotlib and pytest are optional.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plots,test]"
pytest
~~~

## Capacity and access-architecture experiments

The reference inputs use 96 kbit/s encoded audio per microphone, 16-byte packet headers every 5 ms, 5% additional transport overhead, 16-QAM abstraction (4 bits/symbol), FEC rate 3/4, 20% PHY overhead, 80% uplink share, and 20% capacity reserve. They are planning assumptions, not a claimed commercial MCS.

Run the 1,000-microphone, 6 MHz and 8 MHz comparison cases:

~~~bash
wireless-capacity --config configs/wmas_1000_6mhz.json --out results/wmas_1000_6mhz/summary.json
wireless-capacity --config configs/wmas_1000_8mhz.json --out results/wmas_1000_8mhz/summary.json
~~~

Generate the deterministic TDMA/TDD time-slot schedules:

~~~bash
wireless-tdma-frame --config configs/wmas_1000_6mhz.json --out results/wmas_1000_6mhz/tdma-frame.json
wireless-tdma-frame --config configs/wmas_1000_8mhz.json --out results/wmas_1000_8mhz/tdma-frame.json
~~~

Generate the deterministic OFDMA time-frequency grids:

~~~bash
wireless-ofdma-grid --config configs/ofdma_1000_6mhz.json --out results/ofdma_6mhz/grid.json
wireless-ofdma-grid --config configs/ofdma_1000_8mhz.json --out results/ofdma_8mhz/grid.json
~~~

Run the frequency-selective indoor channel and CQI-aware adaptive scheduler:

~~~
wireless-ofdma-adaptive --config configs/adaptive_ofdma_1000_6mhz.json --out results/adaptive-ofdma-6mhz
wireless-ofdma-adaptive --config configs/adaptive_ofdma_1000_8mhz.json --out results/adaptive-ofdma-8mhz
~~~

Run the sampled complex-baseband OFDM receiver with pilot channel estimation:

~~~bash
wireless-ofdma-waveform --config configs/adaptive_ofdma_1000_6mhz.json --out results/ofdma-waveform-6mhz
wireless-ofdma-waveform --config configs/adaptive_ofdma_1000_8mhz.json --out results/ofdma-waveform-8mhz

# Four-site receive diversity
wireless-ofdma-waveform --config configs/adaptive_ofdma_1000_6mhz_4site.json --out results/ofdma-waveform-6mhz-4site
wireless-ofdma-waveform --config configs/adaptive_ofdma_1000_8mhz_4site.json --out results/ofdma-waveform-8mhz-4site
~~~

Run the multi-frame pilot-CQI feedback and service-age fairness experiment:

~~~bash
wireless-ofdma-loop --config configs/adaptive_ofdma_1000_6mhz.json --frames 24 --temporal-correlation 0.95 --out results/ofdma-loop-6mhz
wireless-ofdma-loop --config configs/adaptive_ofdma_1000_8mhz.json --frames 18 --temporal-correlation 0.95 --out results/ofdma-loop-8mhz

# Four-site receive diversity with the same per-frame RF budget
wireless-ofdma-loop --config configs/adaptive_ofdma_1000_6mhz_4site.json --frames 24 --temporal-correlation 0.95 --out results/ofdma-loop-6mhz-4site
wireless-ofdma-loop --config configs/adaptive_ofdma_1000_8mhz_4site.json --frames 18 --temporal-correlation 0.95 --out results/ofdma-loop-8mhz-4site
~~~

The OFDMA reference numerology is configurable: 15 kHz subcarrier spacing, 4.7 μs cyclic prefix, 12 subcarriers per resource block, 10% edge guard, and a 20 μs TDD switching guard. It is an engineering assumption, not a standardized WMAS waveform.

The sampled receiver's pilot CQI is fed into subsequent frames by `wireless-ofdma-loop`. The current controller distinguishes scheduler-complete packets from packets actually delivered by the receiver: a delivery requires soft-decision Viterbi decoding from QAM LLRs followed by a passing CRC-16. Service age and Jain fairness use CRC-verified deliveries, not resource assignments. The scheduler budgets 661 bits per packet (639 audio/header/transport bits, 16 CRC bits and six convolutional termination bits), which requires 25 RB-symbol units at the reference 16-QAM 3/4 MCS: 42 scheduler-complete packets per 6 MHz frame or 56 per 8 MHz frame. These remain model outputs, not field-validated radio performance. The latest CRC/FEC implementation and its coding assumptions are described in [docs/packet-fec.md](docs/packet-fec.md). Missed 5 ms packets are dropped; retransmission and HARQ are not implemented.

See [docs/capacity-planning.md](docs/capacity-planning.md) for formulas, per-carrier limits, frame results, model boundaries, and technical references.

The former 44/58-packet sampled-waveform result and its 0.000447/0.001026 pre-FEC BER figures belong to the earlier scheduler-only build. They are retained only as historical baseline data and must not be interpreted as CRC-verified packet-delivery results for the current model. The current packet budget is 661 bits and the corresponding one-frame scheduler ceilings are 42 packets in 6 MHz and 56 in 8 MHz; CRC pass rates and post-Viterbi errors are reported separately by the current waveform CLI and CI run.


## Existing shared-channel experiments

~~~bash
wireless-sim simulate --config configs/hall_100.json --out results/hall_100 --plot
wireless-sim sweep-near-far --config configs/hall_100.json --spans-db 0,10,20,30,40 --seeds 5
wireless-sim sweep-receivers --config configs/hall_100.json --receiver-counts 1,2,4,8 --seeds 5
wireless-sim compare-detectors --config configs/hall_100.json --detectors matched_filter,decorrelator,mmse --seeds 5
wireless-sim sweep-users --config configs/hall_100.json --user-counts 8,16,32,64,100 --seeds 5
~~~

## Complex-baseband waveform experiment

Run the v0.2 sampled complex-baseband model:

~~~bash
wireless-waveform-sim --config configs/waveform_hall.json --out results/waveform_hall
~~~

This mode generates pulse-shaped BPSK chip bursts and applies per-user/per-receiver propagation, fractional sample timing, multipath, carrier-frequency offset, channel-estimation mismatch, and complex AWGN. It then builds the joint waveform channel matrix and uses an MMSE detector.

The waveform-level result is separate from the v0.1 chip-block result. It currently uses isolated bursts with a guard interval long enough for the finite pulse and configured multipath tail, so **cross-burst inter-symbol interference is not included**. It does not yet include pilot acquisition loops, a FEC decoder, an audio codec, PA/ADC effects, packet timing, or regulatory masks. See [docs/waveform-layer.md](docs/waveform-layer.md) for exact assumptions.

## Browser lab / GitHub Pages

The CI matrix validates the code on Python 3.10–3.13. On Python 3.12 it also runs the 1,000-microphone single-site 6/8 MHz waveform and multi-frame feedback studies, plus four-site 6/8 MHz waveform studies. JSON/CSV outputs are uploaded as the `wireless-audio-reference-experiments` artifact.

The static site lives in the `site` directory and is deployed by `.github/workflows/pages.yml`.

To activate Pages once:

1. Open the repository Settings → Pages.
2. Under Build and deployment → Source, select GitHub Actions.
3. Save. The workflow deploys the site on every push to `main`.

The browser preview is a real-valued BPSK chip-block demonstration. It is intentionally labelled separately from the Python complex-baseband waveform model. It does not transmit RF and is not a continuous-time I/Q radio simulator.

## Model limitations

Pre-FEC BER, post-Viterbi bit errors and CRC-verified packet delivery are reported separately. The K=7 convolutional code and deterministic puncturing profile are project-defined research assumptions, not a standardized WMAS coding profile. Multiple receive sites use independent sampled channels and noise; each site decodes independently and CRC selects a packet copy. Coherent MRC, LLR combining, fronthaul latency, site clock synchronization, interleaving, retransmission, HARQ, audio codec quality and end-to-end audio latency are not implemented. Residual CFO is configurable but is not estimated or corrected.

The waveform-level model and the capacity/channel schedulers do not establish real-world RF reliability, legality, range, coexistence, or interoperability. A credible deployment study still needs the applicable Romanian radio-interface profile, a venue-specific spectrum survey, measured indoor channel data, hardware limits, and SDR or product measurements.

See [docs/model.md](docs/model.md), [docs/waveform-layer.md](docs/waveform-layer.md), [docs/capacity-planning.md](docs/capacity-planning.md), and [docs/roadmap.md](docs/roadmap.md).
