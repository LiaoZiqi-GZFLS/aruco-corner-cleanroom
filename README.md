# cr64: clean-room ArUco corner model

Independent Apache-2.0 corner stage for ArUco markers. Trained from scratch on
CC-BY-4.0 data; contains no AGPL code or weights.

- Input: 64x64 native crop, min-max normalized
- Output: 4-corner heatmap at 64x64 + sub-pixel offsets
- Decode: per-channel peaks, mass gate, four-peaks-or-reject, geometry check
- Target: match DeepArUco corner-stage E2E (FA .904 / G+HO 1.000 / Liu4K .835)
  at equal or lower latency.

See `docs/superpowers/specs/` for the design.
