# Complex-baseband waveform simulation (v0.2)

The separate command `wireless-waveform-sim` runs the v0.2 complex-baseband burst model. Unlike the v0.1 chip-block channel matrix, it constructs actual sampled complex waveforms for each DSSS/BPSK user and passes them through a per-link propagation path before joint detection.

## Signal chain

1. Generate a random BPSK information symbol for every user and burst.
2. Spread it with a user-specific bipolar chip sequence.
3. Upsample and apply a unit-energy root-raised-cosine (RRC) pulse.
4. Normalize the resulting transmit waveform to its configured average transmit power.
5. For every user-to-receiver link, apply log-distance path loss, log-normal shadowing, Rayleigh or Rician complex multipath taps, fractional sample timing, carrier-frequency offset and phase.
6. Apply independent complex AWGN at the receiver sample rate and configured noise figure.
7. Form the joint multiuser waveform channel matrix from the true and imperfectly estimated link waveforms.
8. Detect all BPSK users jointly with linear MMSE and report uncoded BER and post-detection SINR.

Timing and CFO estimates are deliberately imperfect: the detector's channel templates are built with residual timing, CFO and complex tap-estimation errors. All receivers are sampled on a common digital sample clock in this version.

## Run it

~~~bash
python -m pip install -e ".[test]"
wireless-waveform-sim
~~~

An optional JSON configuration can override defaults:

~~~bash
wireless-waveform-sim --config configs/waveform_hall.json --out results/waveform_hall
~~~

The command writes `summary.json` and `users.csv`.

## Physical interpretation and rate budget

The complex sample rate equals the configured receiver bandwidth. Chips are transmitted at `sample_rate / samples_per_chip`; RRC roll-off occupies only part of the allocated receiver channel, leaving spectral room for the roll-off and channel filtering. Thermal noise is calculated across the full configured receiver bandwidth.

The nominal per-user payload-rate estimate includes:
- chip rate divided by spreading factor;
- pulse-shape and multipath burst-tail/guard time efficiency;
- configurable protocol efficiency;
- a nominal FEC code-rate multiplier.

It remains a rate budget, **not** a Shannon-capacity result. No FEC encoder/decoder or audio codec is implemented.

## Explicit limitations

This model is materially closer to a radio signal chain than the v0.1 chip-block abstraction, but it is still not a full hardware or standards simulator:

- It uses isolated symbol bursts separated by a guard interval long enough for the finite pulse and configured multipath tail. Cross-burst inter-symbol interference is therefore **not** included.
- Timing and CFO acquisition are represented by residual estimation errors; no receiver acquisition/tracking loop is implemented.
- The model uses a common sample rate and common block schedule. Distributed clock drift and sample-clock mismatch are not modelled.
- Antenna patterns, polarization, measured venue impulse responses, transmitter PA compression/spectral regrowth, IQ imbalance, ADC quantization/AGC, packet loss/fronthaul jitter, FEC, audio coding, spectral masks and regulatory certification are not modelled.
- The simulator runs in complex baseband, not as a real passband RF circuit or a measured SDR capture.

Every waveform-level result must be labelled as a simulated model result, not a radio measurement or proof that a given number of live microphones will work in a particular venue.
