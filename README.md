# SongEM — (Song Energy Meter) Ambient Mix Scanner

Scan a large batch of song generations and get back, per song, an
overview of its strengths, an energy-over-time timeline, and a
cross-similarity check — so you don't put two tracks that sound
nearly identical in the same mix.

It was built for curating generative / ambient music into 20–40
minute mixes (5–7 crossfaded tracks, hook in the first 30 seconds,
a gentle change every couple of minutes), and tested on a real
batch of 72 generated tracks. The part that changed the workflow
wasn't the numbers — it was the HTML report, with the audio player
right next to the data, so you can hear the exact moment a graph
is pointing at, then jump to the same spot in the next track and
check whether the textures actually sit together.

One file, no build step, no account, no cloud. All analysis runs
locally. MIT licensed.

## What you get

| Output | What it's for |
|---|---|
| `report_<stamp>.html` | **Start here.** Sortable / filterable table, in-cell score bars, energy-timeline sparklines, spectrogram thumbnails, audio playback per track, similarity heatmap, closest-pairs list, and a drag-to-reorder mix planner that exports an M3U8 playlist. |
| `scores_<stamp>.txt` | Plain-text report, sorted by Peak and by Reflectiveness, with per-song detail. |
| `song_data_<stamp>.csv` | One row per song: all scores, mix-shape columns, key, gain offset, closest timbre match, spectrogram paths, energy timeline as JSON. Opens in Excel / Tableau / pandas. |
| `pairs_<stamp>.csv` | Full pairwise similarity table (energy, timbre, combined, kind) for pairs above 0.60 combined. |
| `segments_<stamp>.csv` | Long-form tidy data: one row per 30-second segment. This is the Tableau / Orange shape. |
| `energy_matches_<stamp>.csv` | Best energy-arc match per song (kept for compatibility). |
| `timbre_matches_<stamp>.csv` | Best timbre match per song. |
| `song_data_<stamp>.tab` | Orange native format (3-row header). |
| `similarity_<stamp>.graphml` | One file Tulip, Gephi and Cytoscape open directly. Nodes carry every score; edges are *all* pairs above threshold, not just one best match per song. |
| `<Song>/spectrogram.png` | Mel spectrogram + energy timeline chart, per song. |
| `<Song>/spectrogram_clean.png` | Spectrogram only — no title, axes or energy strip — for Orange / KNIME image work. |
| `<Song>/energy_timeline.txt` | Energy per 30 s segment as text bars. |

Example Web Report
<img width="1828" height="928" alt="Screenshot" src="https://github.com/Trainerx7979/SongEM/blob/main/Screenshots/SongEM_Report_a.png" />
<img width="1828" height="928" alt="Screenshot" src="https://github.com/Trainerx7979/SongEM/blob/main/Screenshots/SongEM_Report_b.png" />

## Install

Python 3.10+.

```bash
pip install -r requirements.txt
```

That installs `librosa`, `numpy` and `matplotlib` (Tkinter ships
with most Python installs and is only needed for the GUI).

## Use

GUI:

```bash
python songem.py
```

Add files, choose an output folder, click Analyze.

Headless, for large batches:

```bash
python songem.py --cli -i song1.wav song2.mp3 song3.flac -o scan_output
python songem.py --cli -i *.wav -o scan_output --threshold 0.80
```

## Scores (0–10)

- **Energy** — loudness. **Drive** — beat intensity (onset density + beat punch).
  **Bass** — sub/bass weight below 150 Hz. **Bright** — spectral centroid.
  **Noisy** — spectral flatness (0 = tonal/synthy, 10 = noisy/textural).
  **Move** — how much loudness changes across the track.
- **Peak** — `0.40·Energy + 0.25·Drive + 0.15·Bass + 0.20·Move`.
  **Reflective** — `0.5·(10−Energy) + 0.3·(10−Drive) + 0.2·(10−Bright)`.
- **Placement hint** — Closer / liminal, Peak zone, Opener / warm-up,
  or Build / middle, from Peak and Reflective thresholds. A hint,
  not a verdict.

## Mix-shape columns

These are what make it a mix tool rather than a loudness meter:

- `energy_first30`, `energy_last30` — energy in the first / last 30 s.
  A strong opener needs a good first 30 s, a closer needs to wind down.
- `energy_first_third`, `energy_mid_third`, `energy_last_third`
- `peak_time_pct` — where the peak sits, as % through the track.
- `slope_per_segment` — dB per 30 s segment (unclamped dB, not the
  0–10 scores, which saturate on loud material).
- `arc` — flat / rising / falling / arch.
- `end_drop_db` — last segment vs. the mean of the rest (negative = fades out).
- `key`, `key_confidence` — Krumhansl-Schmuckler estimate from chroma.
  Treat low confidence as "unknown", especially on drones and noise.
- `gain_db` — dB to bring mean level to −14 dB, for levelling crossfades.
- `bpm`, `bpm_confidence` — `beat_track` hallucinates a tempo on
  drones and very sparse ambient. `low` means don't trust the number.

## Similarity — two different questions

- **Energy similarity** is the *shape* of the energy arc, compared
  with a mean-centred cosine on a 128-point resampled timeline.
  Centring matters: raw cosine on 0–10 scores flags almost everything
  as >0.9 similar, because every value is positive and high.
  Both-flat is 1.0; one flat and one not is 0.
- **Timbre similarity** is an MFCC-mean + chroma fingerprint.
  This is the real near-duplicate detector: two generations can
  share an arc and sound nothing alike, or sound identical with
  a different arc.
- **Combined** is the mean of the two. `near-duplicate` means
  timbre ≥ 0.97 and energy ≥ 0.90.

## Limitations

- Analysis is mono at 22,050 Hz; stereo width is not measured.
- Scores are starting points — the `scale()` ranges and the
  Peak / Reflective weights are meant to be tuned to your taste,
  ideally against your own ratings.
- Key and BPM are estimates, not ground truth, on ambient material.
- A run re-analyses every file. Per-file caching is on the roadmap.

## Contributing

Issues and pull requests are welcome. The interesting work is in
`ROADMAP.md` — the first item there is the sync-listen option,
deliberately held back until a few people have tried the tool and
said how it should fit their workflow. If you try it, tell us
what you used it for and what got in your way.

## License

MIT — see `LICENSE`. If it helps you make a mix, a link back is
appreciated but not required.
