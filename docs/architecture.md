# Software architecture

## Data flow

1. `SimulationConfig` validates a named experiment and its physical assumptions.
2. `geometry` places microphone nodes and receive sites in a hall.
3. `codes` assigns one known spreading signature to each transmitter.
4. `channel` constructs a complex channel matrix for all receiver sites, including large-scale path loss, shadowing, small-scale fading, chip timing offsets, multipath, and imperfect channel estimates.
5. `modulation` creates BPSK/QPSK user symbols from independent bit streams.
6. `simulator` superimposes all user signals at every receive site and adds receiver noise.
7. `detectors` applies a central matched-filter, decorrelator, or linear-MMSE detector to the stacked observations.
8. `metrics` calculates per-user BER, post-detection SINR, condition number, and an independent nominal rate budget.
9. `output` writes machine-readable result files and optional plots.

## Why stack the receiver sites?

For spreading factor `L` and `M` receive sites, each site contributes `L` chip observations per modeled symbol block. The joint detector sees an `M*L`-dimensional observation. This gives it additional spatial observations of the same transmissions. It does not create additional RF bandwidth and it depends on central timing alignment and sufficiently accurate channel knowledge.

## Core abstractions

- **User**: one independent audio-like source and one spreading signature.
- **Signature**: a known chip sequence; not an encryption key.
- **Receive site**: an independently faded and shadowed observation of the same shared-channel uplink.
- **Joint channel matrix**: maps all user symbols to all stacked receiver observations.
- **Detector**: estimates all user symbols jointly from the shared observation.

## Reproducibility

All stochastic stages draw from a NumPy `Generator` seeded by `SimulationConfig.seed`. Parameter sweeps use explicit seed lists. A result includes the full configuration so it can be reproduced and compared.
