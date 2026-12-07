# Wireless Simulator

Research simulator for dense shared-band wireless audio, with a staged path from code-domain experiments to WMAS-style scheduled broadband access.

**Interactive browser lab:** https://drfoxi14.github.io/wireless-simulator/

The primary research question is how 100–1,000 active audio transmitters can share a constrained PMSE tuning allocation. The project compares shared-carrier access methods, receiver diversity, audio bit budgets, near-far behavior, multipath, synchronization, and distributed reception.

> **Research warning:** this is not a standards-compliant Wi-Fi/WMAS simulator, not a regulatory-compliance tool, and not proof that 100–1,000 live microphones fit in one legal RF channel. Read the model boundaries before interpreting results.

## What is in the repository

- Python v0.1 Monte Carlo model: DSSS-style shared channel, random bipolar or Walsh-Hadamard signatures, BPSK/QPSK, indoor path loss, log-normal shadowing, Rayleigh/Rician multipath, asynchronous chip offsets, and receiver diversity.
- Multiuser detection: matched filter, decorrelator, and linear MMSE.
- Python v0.2 complex-baseband burst model: RRC pulse shaping, fractional timing, complex multipath, per-link carrier-frequency offset, imperfect channel templates, complex AWGN, and joint MMSE detection.
- **Analytical dense-capacity planner:** compares WMAS TDMA/TDD, OFDMA, DSSS/CDMA, and narrowband FDMA using the same encoded-audio demand, packet overhead, FEC, PHY overhead, uplink share, guard time, and capacity reserve.
- **Deterministic OFDMA grid scheduler:** builds a time-frequency resource grid from subcarrier spacing, cyclic prefix, edge guards, TDD switching guard and whole resource-block-symbol packet allocations.
- Browser preview: editable indoor scenario, local real-valued BPSK chip-block simulation, spatial view, weakest-link table, BER distribution, and bitrate sanity check.
- Outputs: JSON summaries, CSV user data, and optional diagnostic plots.

## Capacity planning for 100–1,000 microphones

The first candidate is a WMAS-like shared wideband carrier managed by a base station. Microphones do not all transmit full-band continuously: the scheduler assigns periodic time/frequency resources. The repository now includes an analytical capacity planner, a deterministic TDMA packet-frame scheduler, and a separate OFDMA time-frequency grid scheduler. These are resource models, not yet sampled OFDM/TDMA radio waveforms.

Run the 1,000-microphone reference cases (6 MHz comparison and 8 MHz European channel width):

```bash
wireless-capacity --config configs/wmas_1000_6mhz.json --out results/wmas_1000_6mhz/summary.json
wireless-capacity --config configs/wmas_1000_8mhz.json --out results/wmas_1000_8mhz/summary.json
wireless-tdma-frame --config configs/wmas_1000_8mhz.json --out results/wmas_1000_8mhz/tdma-frame.json
```

It reports the per-carrier capacity and nominal number of carriers required for:
- WMAS-style TDMA/TDD;
- OFDMA;
- DSSS/CDMA under a simplified equal-power interference bound;
- narrowband FDMA.

The scenario is deliberately explicit about bitrate, packet headers, MCS, FEC, PHY overhead, uplink time, guard intervals, and reserved capacity. Change those assumptions and rerun.

To inspect the actual TDMA/TDD slot positions and per-frame packet deadlines:

```bash
wireless-tdma-frame --config configs/wmas_1000_6mhz.json --out results/wmas_1000_6mhz/tdma-frame.json
```

See [docs/capacity-planning.md](docs/capacity-planning.md) for the architecture, equations, reference limits, and model boundaries.

## Browser lab / GitHub Pages

The static site lives in the site directory and is deployed by .github/workflows/pages.yml.

To activate Pages once:

1. Open the repository Settings → Pages.
2. Under Build and deployment → Source, select GitHub Actions.
3. Save. The workflow deploys the site on every push to main.

The browser preview is a real-valued BPSK chip-block demonstration. It is intentionally labelled separately from the Python complex-baseband waveform model. It does not transmit RF and is not a continuous-time I/Q radio simulator.

## Python quick start

Python 3.10+ and NumPy are required. Matplotlib and pytest are optional.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plots,test]"
pytest

wireless-sim simulate --config configs/hall_100.json --out results/hall_100 --plot
~~~

## Complex-baseband waveform experiment

Run the v0.2 sampled complex-baseband model:

~~~bash
wireless-waveform-sim --config configs/waveform_hall.json --out results/waveform_hall
~~~

This mode generates pulse-shaped BPSK chip bursts and applies per-user/per-receiver propagation, fractional sample timing, multipath, carrier-frequency offset, channel-estimation mismatch, and complex AWGN. It then builds the joint waveform channel matrix and uses an MMSE detector.

The waveform-level result is separate from the v0.1 chip-block result. It currently uses isolated bursts with a guard interval long enough for the finite pulse and configured multipath tail, so **cross-burst inter-symbol interference is not included**. It does not yet include pilot acquisition loops, a FEC decoder, an audio codec, PA/ADC effects, packet timing, or regulatory masks. See [docs/waveform-layer.md](docs/waveform-layer.md) for exact assumptions.

## Existing v0.1 experiments

~~~bash
wireless-sim sweep-near-far --config configs/hall_100.json --spans-db 0,10,20,30,40 --seeds 5
wireless-sim sweep-receivers --config configs/hall_100.json --receiver-counts 1,2,4,8 --seeds 5
wireless-sim compare-detectors --config configs/hall_100.json --detectors matched_filter,decorrelator,mmse --seeds 5
wireless-sim sweep-users --config configs/hall_100.json --user-counts 8,16,32,64,100 --seeds 5
~~~

## Reference scenario and limitations

configs/hall_100.json is a 100-user, 4-receiver, 20 MHz, 127-chip, QPSK experiment. It includes a 24 dB transmit-power offset range, indoor path loss, shadowing, three-path fading, random user chip offsets, residual receiver phase-calibration error, and channel-estimation error.

The nominal bitrate estimate is calculated separately from BER. In v0.1, the reported BER is uncoded/pre-FEC; the FEC code-rate parameter reduces the nominal payload-rate estimate but no FEC encoder or decoder is implemented. No audio codec is implemented. Raw mono PCM at 48 kHz requires 768 kbit/s at 16 bit/sample or 1.152 Mbit/s at 24 bit/sample.

The reference results in docs/reference-run-v0.1.md are model outputs, **not measured radio hardware results**. The waveform-level model in v0.2 is a higher-fidelity signal model, but still does not establish real-world RF reliability, legality, or interoperability.

See docs/model.md, docs/waveform-layer.md, docs/capacity-planning.md, and docs/roadmap.md.
