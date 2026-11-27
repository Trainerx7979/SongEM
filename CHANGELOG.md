# Changelog

## v2 — 2026-11-15

- HTML report: sortable/filterable table, in-cell score bars,
  energy-timeline sparklines, spectrogram thumbnails, per-track
  audio playback, similarity heatmap, closest-pairs list, and a
  drag-to-reorder mix planner exporting M3U8.
- GraphML output: all scores as node attributes, all pairs above
  threshold as edges, for Tulip / Gephi / Cytoscape.
- Timbre similarity (MFCC + chroma) alongside energy-arc similarity,
  with `timbre_matches.csv` and a closest-timbre column in `song_data.csv`.
- Mix-shape columns: first/last 30 s, thirds, peak time %, slope,
  arc type, end drop, key estimate, gain offset, BPM confidence.
- Tidy outputs: `pairs.csv` (full pairwise table) and `segments.csv`
  (one row per 30 s segment), plus an Orange `.tab` and a clean
  spectrogram-only PNG.
- CLI mode: `python songem.py --cli -i ... -o ... [--threshold ...]`
- Fixes found in testing on generated tones: arc and peak position
  now use unclamped segment dB (the 0–10 scores saturate on loud
  material); energy similarity is now mean-centred cosine (raw
  cosine flagged almost everything as >0.9 similar).

## v1

- Per-song scores (energy, drive, bass, bright, noisy, move, peak,
  reflective), placement hints, energy-over-time timeline, mel
  spectrogram per song, text report, `song_data.csv` and a
  best-energy-match `energy_matches.csv`.
