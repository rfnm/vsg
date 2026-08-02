# vsg — vector signal generator for the RFNM Blue

Two things in one repo:

- **`libvsg.a`** — a signal-generation kernel library for the RFNM Blue's 4× Cortex-A53
  (aarch64/NEON only): NCO/chirp, FIR interpolation and pulse shaping, Stockham Q15
  FFT/IFFT, OFDM grid fill + CP/window assembly, multitone, Gaussian noise, phase-noise
  impairment, cubic Farrow resampling, ARB ingest (csv / cs16 / cf32 / WAV), sweep
  scheduling, and the bit/symbol layer (PN, mappers, CRC, whitening, convolutional coding,
  BLE packet assembly). Per-sample rounding is pinned to NEON-native forms and enforced
  bit-exact against an independent reference model, so results are block-size independent
  and reproducible.
- **`daemon/vsgd.cpp`** — the VSG daemon: a librfnm TX client that renders waveforms into
  seamless DDR loop rings and plays them through the fused playback kernel. Level,
  frequency offset, IQ imbalance, DC offset, spectrum invert and additive C/N are live
  playback parameters (no re-render, no stream restart); waveform changes render in the
  background and swap at a TX-buffer boundary. Output power is **dBm-calibrated** at the
  SMA using the per-board factory table distributed by `rfnm-calib-fetch`. An RX monitor
  path drives an autonomous TX QEC loop (LO-leak + image nulling) from the chip's own
  loopback measurements.

Generator modes: CW, AM/FM/PM, pulse, multitone, sweep, AWGN, digital modulation
(PSK/QAM/FSK/OQPSK/GMSK with RRC/Gaussian shaping), OFDM, BLE LE 1M advertising beacon,
and ARB file playback (SigMF-aware).

## Hardware / how it fits

Runs on the RFNM Blue (i.MX8MP + LA9310); TX requires a TX-capable daughterboard and is
gated by the board TX policy in `/rfnm/board.conf`. vsgd serves its HTTP surface on
`127.0.0.1:7682`, published by the on-board nginx as `/api/app/vsg/` (config document,
`/signal` TX render + live RX monitor view, `/constellation`, `/presets`, `/arb` upload,
`/play`, `/selftest`) — the contract lives in `webgui` `API.md`. The web GUI's VSG panel
is just a client of this API.

## Build / test

```sh
make            # aarch64 cross build: libvsg.a + test/bench binaries (static)
make test       # full suite under qemu-aarch64 (175-test suite: kernels, ref-model
                #   bit-exactness, BLE end-to-end through a proven LE 1M receiver, QEC math)
make ci         # test + golden-vector spectral regression
make bench      # per-kernel + generator throughput benches (on a board, via TARGET=<ip>)

# the daemon (needs a board rootfs as sysroot + a built librfnm):
SYSROOT=/path/to/board-rootfs LIBRFNM=/path/to/librfnm make build/vsgd
```

The easy path: [github.com/rfnm/sdk](https://github.com/rfnm/sdk) — `./rfnm-sdk build vsg`.

## Deploy / run

Copy `build/vsgd` to `/rfnm/vsg/bin/vsgd` on the board and install
`daemon/rfnm-vsg.service`. Do not enable the unit — appd owns the radio lease and starts
the VSG when it is selected (`POST /api/v1/radio {"owner":"vsg"}` or one click in the GUI).

Rule of thumb for rates: generators that don't reach the DAC rate in real time render once
into a DDR loop ring and replay it — that path covers every mode at every supported rate.

## License

MPL-2.0, see `LICENSE`.
