# Wireless Simulator

Research simulator for a shared-channel multiuser wireless-audio uplink, with distributed receiver sites and centralized multiuser detection.

**Interactive browser lab:** https://drfoxi14.github.io/wireless-simulator/

The goal is to investigate how a shared-spectrum architecture behaves with many simultaneous transmitters, power imbalance, indoor propagation, multipath, imperfect channel knowledge and distributed reception. The repository deliberately separates reproducible model results from physical hardware claims.

> **Research warning:** this is not a standards-compliant Wi-Fi/WMAS simulator, not a regulatory-compliance tool, and not proof that 100 live microphones fit in one legal RF channel. Read docs/model.md before interpreting results.

## What is in the repository

- Python Monte Carlo model: DSSS-style shared channel, random bipolar or Walsh-Hadamard signatures, BPSK/QPSK, indoor log-distance path loss, log-normal shadowing, Rayleigh/Rician multipath, cyclic chip offsets and receiver diversity.
- Multiuser detection: matched filter, decorrelator and linear MMSE.
- Experiments: near-far sweeps, user-loading sweeps, receiver-count sweeps and detector comparisons.
- Measurements: per-user uncoded BER, post-detection SINR, received power, condition number, user geometry and nominal bitrate budget.
- Outputs: JSON summaries, CSV user data and optional diagnostic plots.
- Browser preview: editable indoor scenario, local BPSK chip-block simulation, spatial view, weakest-link table, BER distribution and bitrate sanity check.
- Waveform primitives: unit-energy RRC pulse shaping, fractional sample delay, CFO/phase rotation, sparse multipath and AWGN. See docs/waveform-layer.md.

## Browser lab / GitHub Pages

The static site lives in the site directory and is deployed by .github/workflows/pages.yml.

To activate Pages once:

1. Open the repository Settings → Pages.
2. Under Build and deployment → Source, select GitHub Actions.
3. Save. The workflow deploys the site on every push to main.

The browser preview is a real-valued BPSK chip-block demonstration. It is intentionally labelled separately from the Python complex-baseband model and from the waveform primitives. It does not transmit RF and is not a continuous-time I/Q radio simulator.

## Python quick start

Python 3.10+ and NumPy are required. Matplotlib and pytest are optional.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[plots,test]"
pytest
wireless-sim simulate --config configs/hall_100.json --out results/hall_100 --plot
~~~

## Useful experiments

~~~bash
wireless-sim sweep-near-far --config configs/hall_100.json --spans-db 0,10,20,30,40 --seeds 5
wireless-sim sweep-receivers --config configs/hall_100.json --receiver-counts 1,2,4,8 --seeds 5
wireless-sim compare-detectors --config configs/hall_100.json --detectors matched_filter,decorrelator,mmse --seeds 5
wireless-sim sweep-users --config configs/hall_100.json --user-counts 8,16,32,64,100 --seeds 5
~~~

## Reference scenario

configs/hall_100.json is a 100-user, 4-receiver, 20 MHz, 127-chip, QPSK experiment. It includes a 24 dB transmit-power offset range, indoor path loss, shadowing, three-path fading, random user chip offsets, residual receiver phase-calibration error and channel-estimation error.

The nominal bitrate estimate is calculated separately from BER. In v0.1, the reported BER is uncoded/pre-FEC: the FEC code-rate parameter reduces the nominal payload-rate estimate but no FEC encoder or decoder is implemented. No audio codec is implemented. Raw mono PCM at 48 kHz requires 768 kbit/s at 16 bit/sample or 1.152 Mbit/s at 24 bit/sample. A practical wireless microphone payload would need a specified codec and full packet/latency accounting.

The reference results in docs/reference-run-v0.1.md are model outputs, **not measured radio hardware results**.

## Current model boundaries

The primary Python Monte Carlo path remains a chip-block abstraction with a circular guard-interval equivalent. It does not yet include continuous-time multicarrier/RF waveforms, a full asynchronous multi-symbol ISI model, pilot acquisition, CFO tracking, FEC decoding, audio codecs, ADC/DAC effects, PA nonlinearities, spectral regrowth, measured room impulse responses, packet/fronthaul behavior or certification analysis.

The new functions in waveform.py are tested foundations and are **not yet wired into the main multiuser BER path**. The next integration stage is to place all transmitters on one oversampled complex-I/Q timeline, apply independent pulse shaping and per-link timing/CFO/multipath, sum at each receiver, then matched-filter and detect users.

See docs/model.md, docs/waveform-layer.md and docs/roadmap.md.
