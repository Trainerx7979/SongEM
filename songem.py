"""
SongEM — Ambient Mix Scanner
============================
Scan a folder / batch of song generations and get back, per song:
an overview of its strengths, an energy-over-time timeline, and a
cross-similarity check so you don't put two near-identical tracks
in the same mix.

What it produces
  1. HTML report — self-contained, sortable/filterable table, in-cell
     score bars + energy-timeline sparklines, spectrogram thumbnails,
     audio playback, similarity heatmap, and a drag-to-reorder mix
     planner that exports an M3U8 playlist.
  2. GraphML — one file Tulip / Gephi / Cytoscape can open directly.
     Nodes carry every score; edges are *all* pairs above threshold
     (not just one best match per song), with energy / timbre /
     combined similarity and a kind label.
  3. Timbre similarity + mix-shape features — MFCC + chroma fingerprint
     (the near-duplicate detector), key estimate, loudness gain,
     and arc/shape columns: first-30s, last-30s, thirds, peak time,
     slope, arc type, end drop.
Plus: long-form segments.csv + pairs.csv (tidy data for Tableau /
Orange / pandas), a clean spectrogram-only PNG for Orange/KNIME
image work, a text report, and the original CSVs.

Run the GUI:   python songem.py
Run headless:  python songem.py --cli -i a.wav b.mp3 -o scan_output

MIT licensed. See LICENSE and README.md.
"""
import os
import re
import csv
import json
import queue
import html
import argparse
import threading
import datetime
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import xml.etree.ElementTree as ET

import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AUDIO_EXTS = (".flac", ".mp3", ".wav", ".mp4", ".m4a", ".ogg", ".aac", ".aiff", ".aif")
SR = 22050              # analysis sample rate
HOP = 512               # frame hop for frame-level features
SEG_SEC = 30            # segment length for the energy timeline (keeps memory low for hour-long mixes)
LOW_CUTOFF_HZ = 150     # "bass" region for the Bass score
SIM_THRESHOLD = 0.85    # combined-similarity threshold for GraphML / pairs.csv
MIX_TARGET_DB = -14.0   # target mean RMS dB for the gain-offset column

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def scale(x, lo, hi):
    """Map x linearly from [lo, hi] to [0, 10], clamped."""
    return float(np.clip(10.0 * (x - lo) / (hi - lo), 0.0, 10.0))


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def safe_name(name):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name or "track"


def _cosine(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 1.0 if na <= 1e-12 and nb <= 1e-12 else 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _cosine_centered(a, b):
    """Cosine on mean-centred vectors — i.e. shape only, not level.

    Found in testing: raw cosine on 0-10 energy scores flags almost
    everything as >0.9, because every value is positive and high
    (a flat 10,10,10 track and a falling 10,9,6 track are 'similar'
    that way). Centring fixes it: rising vs. falling goes near 0,
    identical arcs stay near 1. Both-flat is 1.0; one flat, one not, is 0.
    """
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    ac, bc = a - np.mean(a), b - np.mean(b)
    na, nb = float(np.linalg.norm(ac)), float(np.linalg.norm(bc))
    if na < 0.5 or nb < 0.5:
        return 1.0 if na < 0.5 and nb < 0.5 else 0.0
    return float(np.clip(np.dot(ac, bc) / (na * nb), 0.0, 1.0))


def estimate_key(chroma_mean):
    """Best major/minor key by correlation with Krumhansl profiles."""
    if chroma_mean is None or len(chroma_mean) != 12 or np.max(chroma_mean) <= 0:
        return "?", 0.0
    best_key, best_score = "?", -2.0
    second = -2.0
    for shift in range(12):
        for profile, mode in ((MAJOR_PROFILE, ""), (MINOR_PROFILE, "m")):
            prof = np.roll(profile, shift)
            c = float(np.corrcoef(chroma_mean, prof)[0, 1]) if np.std(chroma_mean) > 1e-9 else 0.0
            if c > best_score:
                second = best_score; best_score = c
                best_key = f"{NOTE_NAMES[shift]}{mode}"
            elif c > second:
                second = c
    return best_key, float(np.clip(best_score - max(second, 0.0), 0.0, 1.0))


def classify_arc(seg_db, slope_db):
    """Flat / rising / falling / arch, from the *unclamped* segment dB.

    Uses seg_db, not the 0-10 energy scores: the scores clamp at 10, so
    a loud track that goes -13 -> -7 -> -4 dB looks flat (9.3 -> 10 -> 10)
    in score space but is clearly rising in dB space.
    slope_db is dB per 30 s segment; spread is in dB.
    """
    if len(seg_db) < 3:
        return "flat"
    e = np.asarray(seg_db, dtype=float)
    peak_i = int(np.argmax(e))
    peak_pos = peak_i / max(len(e) - 1, 1)
    spread = float(np.max(e) - np.min(e))
    if spread < 3.0:
        return "flat"
    if slope_db > 1.0 and peak_pos > 0.6:
        return "rising"
    if slope_db < -1.0 and peak_pos < 0.4:
        return "falling"
    if 0.3 <= peak_pos <= 0.7:
        return "arch"
    return "mixed"


def analyze_song(path, out_root, log):
    title = os.path.splitext(os.path.basename(path))[0]
    song_dir = os.path.join(out_root, safe_name(title))
    os.makedirs(song_dir, exist_ok=True)

    log(f"Loading: {title}")
    y, sr = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / sr
    if duration < 1:
        raise ValueError("File is too short or unreadable")

    # ---- Segment pass: frame-level features + per-segment energy (memory-safe) ----
    seg_len = SEG_SEC * sr
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    low_mask = freqs < LOW_CUTOFF_HZ

    frame_db, frame_cent, frame_flat = [], [], []
    seg_db, low_ratios = [], []

    for start in range(0, len(y), seg_len):
        seg = y[start:start + seg_len]
        if len(seg) < 2048:
            continue
        rms = librosa.feature.rms(y=seg, frame_length=2048, hop_length=HOP)[0]
        db = librosa.amplitude_to_db(rms, ref=1.0, top_db=None)
        cent = librosa.feature.spectral_centroid(y=seg, sr=sr, n_fft=2048, hop_length=HOP)[0]
        flat = librosa.feature.spectral_flatness(y=seg, n_fft=2048, hop_length=HOP)[0]

        S = np.abs(librosa.stft(seg, n_fft=2048, hop_length=HOP)) ** 2
        low_ratios.append(S[low_mask].sum() / (S.sum() + 1e-12))

        frame_db.append(db)
        frame_cent.append(cent)
        frame_flat.append(flat)
        seg_db.append(float(np.mean(db)))

    frame_db = np.concatenate(frame_db)
    frame_cent = np.concatenate(frame_cent)
    frame_flat = np.concatenate(frame_flat)
    seg_db = np.array(seg_db)
    seg_energy = [scale(d, -35, -12) for d in seg_db]

    mean_db = float(np.mean(frame_db))
    mean_cent = float(np.mean(frame_cent))
    mean_flat = float(np.mean(frame_flat))
    low_ratio = float(np.mean(low_ratios))
    movement_db = float(np.std(seg_db))  # how much loudness changes across the track

    # ---- Rhythm (whole track) ----
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr,
                                        hop_length=HOP, units="time")
    onset_density = len(onsets) / duration  # onsets per second
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=HOP)
    bpm = float(np.atleast_1d(tempo)[0])
    if len(beat_frames) > 0 and np.mean(onset_env) > 0:
        beat_punch = float(np.mean(onset_env[beat_frames]) / np.mean(onset_env))
    else:
        beat_punch = 1.0
    # beat_track hallucinates a tempo on drones / very sparse ambient.
    bpm_confidence = "low" if onset_density < 0.5 or beat_punch < 1.2 else "ok"

    # ---- Timbre fingerprint (whole track, cheap: one MFCC + chroma pass) ----
    try:
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = [float(v) for v in np.mean(mfcc, axis=1)]
    except Exception:
        mfcc_mean = [0.0] * 13
    try:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=2048)
        chroma_mean = [float(v) for v in np.mean(chroma, axis=1)]
    except Exception:
        chroma_mean = [0.0] * 12
    key, key_conf = estimate_key(np.array(chroma_mean))

    # ---- Mix-shape features (from the 30 s energy timeline) ----
    e = np.asarray(seg_energy, dtype=float)
    n_seg = len(e)
    first30 = float(e[0]) if n_seg else 0.0
    last30 = float(e[-1]) if n_seg else 0.0
    thirds = np.array_split(e, 3) if n_seg >= 3 else [e, e, e]
    e_first3 = float(np.mean(thirds[0])) if len(thirds[0]) else 0.0
    e_mid3 = float(np.mean(thirds[1])) if len(thirds[1]) else 0.0
    e_last3 = float(np.mean(thirds[2])) if len(thirds[2]) else 0.0
    # Peak position / slope from seg_db (unclamped), for the same reason
    # as classify_arc: the 0-10 scores saturate on loud material.
    db_arr = np.asarray(seg_db, dtype=float)
    peak_i = int(np.argmax(db_arr)) if n_seg else 0
    peak_time_pct = float(100.0 * peak_i / max(n_seg - 1, 1)) if n_seg > 1 else 0.0
    if n_seg >= 2:
        slope = float(np.polyfit(np.arange(n_seg), db_arr, 1)[0])  # dB per 30 s segment
    else:
        slope = 0.0
    arc = classify_arc(seg_db, slope)
    # End drop: last segment vs. the mean of everything before it (negative = fades out)
    end_drop = float(seg_db[-1] - np.mean(seg_db[:-1])) if len(seg_db) > 1 else 0.0
    gain_db = float(np.clip(MIX_TARGET_DB - mean_db, -12.0, 12.0))

    # ---- Scores (0-10). Ranges are starting points; tune them in the scale() calls ----
    energy = scale(mean_db, -35, -12)             # loudness/energy
    density_s = scale(onset_density, 0.5, 6.0)    # how busy the rhythm is
    punch_s = scale(beat_punch, 1.0, 3.5)         # how strongly beats stand out
    drive = 0.6 * density_s + 0.4 * punch_s       # beat intensity
    bass = scale(low_ratio, 0.15, 0.60)           # sub/bass weight
    bright = scale(mean_cent, 600, 4000)          # spectral brightness
    noisy = scale(mean_flat, 0.005, 0.08)         # 0 = tonal/synthy, 10 = noisy/textural
    move = scale(movement_db, 0.5, 6.0)           # internal dynamic arc
    peak = 0.40 * energy + 0.25 * drive + 0.15 * bass + 0.20 * move
    reflective = 0.5 * (10 - energy) + 0.3 * (10 - drive) + 0.2 * (10 - bright)

    if reflective >= 6.5 and energy <= 4.5:
        hint = "Closer / liminal"
    elif peak >= 6.5:
        hint = "Peak zone"
    elif energy <= 4.0:
        hint = "Opener / warm-up"
    else:
        hint = "Build / middle"

    # ---- Spectrogram + energy timeline image (as v1) ----
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=1024, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8),
                                   gridspec_kw={"height_ratios": [3, 1]})
    librosa.display.specshow(mel_db, sr=sr, hop_length=1024, x_axis="time",
                             y_axis="mel", fmax=sr / 2, ax=ax1)
    ax1.set_title(f"{title}  |  mel spectrogram")
    ax1.set_xlim(0, duration)
    times = np.arange(len(seg_energy)) * SEG_SEC + SEG_SEC / 2
    ax2.plot(times, seg_energy, linewidth=1.5)
    ax2.set_ylim(0, 10)
    ax2.set_xlim(0, duration)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Energy")
    ax2.set_title("Energy over time (30 s segments)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(song_dir, "spectrogram.png"), dpi=100)
    plt.close(fig)

    # ---- Clean spectrogram-only PNG (for Orange / KNIME image work) ----
    # No title, no axes, no energy strip: embedders should see the
    # spectrogram texture, not the chart furniture. Fixed size so every
    # track is comparable as an image.
    fig2 = plt.figure(figsize=(10, 4), dpi=100)
    ax = fig2.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(mel_db, aspect="auto", origin="lower", cmap="magma",
              extent=[0, duration, 0, sr / 2])
    fig2.savefig(os.path.join(song_dir, "spectrogram_clean.png"))
    plt.close(fig2)

    # ---- Per-song energy timeline as text ----
    tl = ["Time     | Energy | Bar"]
    for i, en in enumerate(seg_energy):
        tl.append(f"{fmt_time(i * SEG_SEC)} | {en:5.1f}  | {'#' * int(round(en))}")
    with open(os.path.join(song_dir, "energy_timeline.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(tl) + "\n")

    log(f"Done: {title}")
    return {
        "title": title, "path": path, "duration": duration, "bpm": bpm,
        "bpm_confidence": bpm_confidence,
        "energy": energy, "drive": drive, "bass": bass, "bright": bright,
        "noisy": noisy, "move": move, "peak": peak, "reflective": reflective,
        "hint": hint, "energy_timeline": [float(v) for v in seg_energy],
        "seg_db": [float(v) for v in seg_db],
        # v2: mix shape
        "energy_first30": first30, "energy_last30": last30,
        "energy_first_third": e_first3, "energy_mid_third": e_mid3,
        "energy_last_third": e_last3, "peak_time_pct": peak_time_pct,
        "slope_per_segment": slope, "arc": arc, "end_drop_db": end_drop,
        "gain_db": gain_db, "mean_db": mean_db,
        # v2: timbre / key
        "mfcc_mean": mfcc_mean, "chroma_mean": chroma_mean,
        "key": key, "key_confidence": key_conf,
        "song_dir": song_dir,
    }


def compute_pairs(results):
    """All pairwise similarities. Energy = shape of the energy arc (v1);
    timbre = MFCC-mean + chroma cosine (v2, the near-duplicate detector)."""
    profile_size = 128
    profiles, timbre_vecs = [], []
    for r in results:
        values = np.asarray(r["energy_timeline"], dtype=float)
        if values.size == 0:
            profile = np.zeros(profile_size, dtype=float)
        elif values.size == 1:
            profile = np.full(profile_size, values[0], dtype=float)
        else:
            profile = np.interp(np.linspace(0.0, 1.0, profile_size),
                                np.linspace(0.0, 1.0, values.size), values)
        profiles.append(profile)
        # MFCCs live on a different scale from chroma; normalise each part
        # separately, then concatenate so neither dominates the cosine.
        m = np.asarray(r.get("mfcc_mean", [0.0] * 13), dtype=float)
        c = np.asarray(r.get("chroma_mean", [0.0] * 12), dtype=float)
        m = m / (np.linalg.norm(m) + 1e-12)
        c = c / (np.linalg.norm(c) + 1e-12)
        timbre_vecs.append(np.concatenate([m, c]))

    pairs = []
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            e_sim = _cosine_centered(profiles[i], profiles[j])
            t_sim = _cosine(timbre_vecs[i], timbre_vecs[j])
            combined = 0.5 * e_sim + 0.5 * t_sim
            if t_sim >= 0.97 and e_sim >= 0.90:
                kind = "near-duplicate"
            elif t_sim >= 0.90 and e_sim >= 0.85:
                kind = "both"
            elif t_sim >= 0.90:
                kind = "timbre"
            elif e_sim >= 0.92:
                kind = "energy"
            else:
                kind = "similar"
            pairs.append({"source": results[i], "target": results[j],
                          "energy_sim": e_sim, "timbre_sim": t_sim,
                          "combined": combined, "kind": kind})
    pairs.sort(key=lambda p: p["combined"], reverse=True)
    # Best timbre match per song, for the song table / CSV.
    for idx, r in enumerate(results):
        best, best_score = None, -1.0
        for p in pairs:
            if p["source"] is r and p["timbre_sim"] > best_score:
                best, best_score = p["target"], p["timbre_sim"]
            elif p["target"] is r and p["timbre_sim"] > best_score:
                best, best_score = p["source"], p["timbre_sim"]
        r["timbre_best"] = best["title"] if best else ""
        r["timbre_best_score"] = float(best_score) if best else 0.0
    return pairs


def row_line(r):
    return (f"{r['title'][:32]:<33}{fmt_time(r['duration']):>9}{r['bpm']:>6.0f}"
            f"{r['energy']:>8.1f}{r['drive']:>7.1f}{r['bass']:>6.1f}{r['bright']:>8.1f}"
            f"{r['noisy']:>7.1f}{r['move']:>6.1f}{r['peak']:>6.1f}{r['reflective']:>6.1f}"
            f"  {r['hint']}")


def write_report(results, path):
    header = (f"{'Title':<33}{'Dur':>9}{'BPM':>6}{'Energy':>8}{'Drive':>7}{'Bass':>6}"
              f"{'Bright':>8}{'Noisy':>7}{'Move':>6}{'Peak':>6}{'Refl':>6}  Hint")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"Music Scan Report ({ts})",
           "All scores 0-10. Higher = more of that quality.", ""]
    out += ["SORTED BY PEAK (best peak-zone candidates first)", header]
    out += [row_line(r) for r in sorted(results, key=lambda r: r["peak"], reverse=True)]
    out.append("")
    out += ["SORTED BY REFLECTIVENESS (best closer/liminal candidates first)", header]
    out += [row_line(r) for r in sorted(results, key=lambda r: r["reflective"], reverse=True)]
    out.append("")
    out.append("PER-SONG DETAIL")
    for r in results:
        out.append("-" * 70)
        out.append(r["title"])
        out.append(f"  File:      {r['path']}")
        out.append(f"  Duration:  {fmt_time(r['duration'])}   BPM: {r['bpm']:.0f} ({r.get('bpm_confidence','')})")
        out.append(f"  Energy {r['energy']:.1f} | Drive {r['drive']:.1f} | Bass {r['bass']:.1f} | "
                   f"Bright {r['bright']:.1f} | Noisy {r['noisy']:.1f}")
        out.append(f"  Move {r['move']:.1f} | Peak {r['peak']:.1f} | Reflective {r['reflective']:.1f}")
        out.append(f"  Shape: first30 {r['energy_first30']:.1f} | last30 {r['energy_last30']:.1f} | "
                   f"peak at {r['peak_time_pct']:.0f}% | arc {r['arc']} | end drop {r['end_drop_db']:.1f} dB")
        out.append(f"  Key: {r['key']} (conf {r['key_confidence']:.2f}) | gain to {MIX_TARGET_DB:.0f} dB: "
                   f"{r['gain_db']:+.1f} dB | closest timbre: {r.get('timbre_best','')} "
                   f"({r.get('timbre_best_score',0.0):.3f})")
        out.append(f"  Placement hint: {r['hint']}")
        out.append(f"  Timeline: {safe_name(r['title'])}/energy_timeline.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


def write_csv_outputs(results, pairs, out_root, stamp, log):
    """v1 CSVs (kept) + v2 tidy CSVs + Orange .tab."""
    songs_path = os.path.join(out_root, f"song_data_{stamp}.csv")
    matches_path = os.path.join(out_root, f"energy_matches_{stamp}.csv")
    pairs_path = os.path.join(out_root, f"pairs_{stamp}.csv")
    segments_path = os.path.join(out_root, f"segments_{stamp}.csv")
    timbre_path = os.path.join(out_root, f"timbre_matches_{stamp}.csv")

    song_fields = [
        "filename", "title", "duration_seconds", "bpm", "bpm_confidence",
        "energy", "drive", "bass", "bright", "noisy", "move", "peak", "reflective", "hint",
        "energy_first30", "energy_last30", "energy_first_third", "energy_mid_third",
        "energy_last_third", "peak_time_pct", "slope_per_segment", "arc", "end_drop_db",
        "key", "key_confidence", "gain_db", "mean_db",
        "timbre_best", "timbre_best_score",
        "spectrogram", "spectrogram_clean", "energy_timeline",
    ]
    with open(songs_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=song_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({
                "filename": os.path.basename(r["path"]), "title": r["title"],
                "duration_seconds": round(r["duration"], 3), "bpm": round(r["bpm"], 3),
                "bpm_confidence": r.get("bpm_confidence", ""),
                "energy": round(r["energy"], 4), "drive": round(r["drive"], 4),
                "bass": round(r["bass"], 4), "bright": round(r["bright"], 4),
                "noisy": round(r["noisy"], 4), "move": round(r["move"], 4),
                "peak": round(r["peak"], 4), "reflective": round(r["reflective"], 4),
                "hint": r["hint"],
                "energy_first30": round(r["energy_first30"], 4),
                "energy_last30": round(r["energy_last30"], 4),
                "energy_first_third": round(r["energy_first_third"], 4),
                "energy_mid_third": round(r["energy_mid_third"], 4),
                "energy_last_third": round(r["energy_last_third"], 4),
                "peak_time_pct": round(r["peak_time_pct"], 2),
                "slope_per_segment": round(r["slope_per_segment"], 4),
                "arc": r["arc"], "end_drop_db": round(r["end_drop_db"], 3),
                "key": r["key"], "key_confidence": round(r["key_confidence"], 4),
                "gain_db": round(r["gain_db"], 3), "mean_db": round(r["mean_db"], 3),
                "timbre_best": r.get("timbre_best", ""),
                "timbre_best_score": round(r.get("timbre_best_score", 0.0), 4),
                "spectrogram": os.path.join(safe_name(r["title"]), "spectrogram.png"),
                "spectrogram_clean": os.path.join(safe_name(r["title"]), "spectrogram_clean.png"),
                "energy_timeline": json.dumps([round(v, 4) for v in r["energy_timeline"]],
                                              separators=(",", ":")),
            })

    # v1 best-energy-match file, kept for compatibility
    with open(matches_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target", "weight"])
        writer.writeheader()
        for r in results:
            best, best_score = None, -1.0
            for p in pairs:
                other = p["target"] if p["source"] is r else p["source"] if p["target"] is r else None
                if other is not None and p["energy_sim"] > best_score:
                    best, best_score = other, p["energy_sim"]
            if best is not None:
                writer.writerow({"source": os.path.basename(r["path"]),
                                 "target": os.path.basename(best["path"]),
                                 "weight": f"{best_score:.6f}"})

    # v2: full pairwise table (not just best match) — the Tableau / Orange shape
    with open(pairs_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target", "energy_sim",
                                               "timbre_sim", "combined", "kind"])
        writer.writeheader()
        for p in pairs:
            if p["combined"] >= 0.60:  # keep the file readable; lower = noise
                writer.writerow({"source": p["source"]["title"], "target": p["target"]["title"],
                                 "energy_sim": f"{p['energy_sim']:.6f}",
                                 "timbre_sim": f"{p['timbre_sim']:.6f}",
                                 "combined": f"{p['combined']:.6f}", "kind": p["kind"]})

    with open(timbre_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target", "weight"])
        writer.writeheader()
        for r in results:
            if r.get("timbre_best"):
                writer.writerow({"source": os.path.basename(r["path"]),
                                 "target": r["timbre_best"],
                                 "weight": f"{r.get('timbre_best_score', 0.0):.6f}"})

    # v2: long-form segments — one row per 30 s segment (tidy data)
    with open(segments_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["title", "filename", "segment_index",
                                               "start_sec", "end_sec", "energy_db", "energy_score"])
        writer.writeheader()
        for r in results:
            for i, (db, en) in enumerate(zip(r.get("seg_db", []), r["energy_timeline"])):
                writer.writerow({"title": r["title"], "filename": os.path.basename(r["path"]),
                                 "segment_index": i, "start_sec": i * SEG_SEC,
                                 "end_sec": min((i + 1) * SEG_SEC, round(r["duration"], 1)),
                                 "energy_db": round(db, 3), "energy_score": round(en, 4)})

    # Bonus: Orange native .tab (3 header rows: names / types / roles)
    tab_path = os.path.join(out_root, f"song_data_{stamp}.tab")
    tab_cols = [c for c in song_fields if c not in ("energy_timeline", "spectrogram", "spectrogram_clean")]
    with open(tab_path, "w", newline="", encoding="utf-8") as f:
        f.write("\t".join(tab_cols) + "\n")
        types = []
        for c in tab_cols:
            types.append("s" if c in ("filename", "title", "hint", "arc", "key", "bpm_confidence", "timbre_best") else "c")
        f.write("\t".join(types) + "\n")
        f.write("\t".join("" if c not in ("filename", "title") else "meta" for c in tab_cols) + "\n")
        with open(songs_path, newline="", encoding="utf-8-sig") as src:
            for row in csv.DictReader(src):
                f.write("\t".join(str(row.get(c, "")) for c in tab_cols) + "\n")

    for p in (songs_path, matches_path, pairs_path, segments_path, timbre_path, tab_path):
        log(f"Written: {p}")
    return songs_path, matches_path, pairs_path, segments_path


def write_graphml(results, pairs, out_root, stamp, log):
    """One GraphML file Tulip / Gephi / Cytoscape open directly.
    No networkx needed — plain ElementTree, typed <key> attributes."""
    path = os.path.join(out_root, f"similarity_{stamp}.graphml")
    NS = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", NS)
    root = ET.Element(f"{{{NS}}}graphml")
    node_keys = [("title", "string"), ("filename", "string"), ("duration_seconds", "double"),
                 ("bpm", "double"), ("energy", "double"), ("drive", "double"), ("bass", "double"),
                 ("bright", "double"), ("noisy", "double"), ("move", "double"), ("peak", "double"),
                 ("reflective", "double"), ("hint", "string"), ("arc", "string"), ("key", "string"),
                 ("energy_first30", "double"), ("energy_last30", "double"),
                 ("peak_time_pct", "double"), ("gain_db", "double"),
                 ("timbre_best_score", "double")]
    edge_keys = [("energy_sim", "double"), ("timbre_sim", "double"),
                 ("combined", "double"), ("kind", "string")]
    for i, (name, typ) in enumerate(node_keys):
        ET.SubElement(root, f"{{{NS}}}key", {"id": f"n{i}", "for": "node",
                                              "attr.name": name, "attr.type": typ})
    for i, (name, typ) in enumerate(edge_keys):
        ET.SubElement(root, f"{{{NS}}}key", {"id": f"e{i}", "for": "edge",
                                              "attr.name": name, "attr.type": typ})
    graph = ET.SubElement(root, f"{{{NS}}}graph", {"id": "songs", "edgedefault": "undirected"})
    for idx, r in enumerate(results):
        node = ET.SubElement(graph, f"{{{NS}}}node", {"id": f"n{idx}"})
        vals = {"title": r["title"], "filename": os.path.basename(r["path"]),
                "duration_seconds": round(r["duration"], 3), "bpm": round(r["bpm"], 3),
                "energy": round(r["energy"], 4), "drive": round(r["drive"], 4),
                "bass": round(r["bass"], 4), "bright": round(r["bright"], 4),
                "noisy": round(r["noisy"], 4), "move": round(r["move"], 4),
                "peak": round(r["peak"], 4), "reflective": round(r["reflective"], 4),
                "hint": r["hint"], "arc": r["arc"], "key": r["key"],
                "energy_first30": round(r["energy_first30"], 4),
                "energy_last30": round(r["energy_last30"], 4),
                "peak_time_pct": round(r["peak_time_pct"], 2),
                "gain_db": round(r["gain_db"], 3),
                "timbre_best_score": round(r.get("timbre_best_score", 0.0), 4)}
        for i, (name, _t) in enumerate(node_keys):
            d = ET.SubElement(node, f"{{{NS}}}data", {"key": f"n{i}"})
            d.text = str(vals[name])
    index = {id(r): i for i, r in enumerate(results)}
    kept = 0
    for p in pairs:
        # Keep every meaningful edge, not just the single best per song.
        if p["combined"] < SIM_THRESHOLD and p["energy_sim"] < 0.92 and p["timbre_sim"] < 0.97:
            continue
        edge = ET.SubElement(graph, f"{{{NS}}}edge",
                             {"id": f"e{kept}", "source": f"n{index[id(p['source'])]}",
                              "target": f"n{index[id(p['target'])]}"})
        for i, (name, _t) in enumerate(edge_keys):
            d = ET.SubElement(edge, f"{{{NS}}}data", {"key": f"e{i}"})
            d.text = str(round(p[name], 6)) if name != "kind" else p[name]
        kept += 1
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    log(f"GraphML written: {path} ({len(results)} nodes, {kept} edges)")
    return path


# ---------------- HTML report ----------------

def _svg_bars(values, labels):
    """Inline SVG bar chart for the 8 scores, 0-10."""
    w, h = 148, 44
    bw = w / len(values)
    parts = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
             f'aria-label="scores {", ".join(f"{l} {v:.1f}" for l, v in zip(labels, values))}">']
    for i, v in enumerate(values):
        bh = max(1.0, (v / 10.0) * (h - 12))
        x = i * bw + 1
        colour = "#e07840" if v >= 6.5 else "#5b8dbf" if v >= 4 else "#8a8a8a"
        parts.append(f'<rect x="{x:.1f}" y="{h - bh:.1f}" width="{bw - 2:.1f}" height="{bh:.1f}" fill="{colour}"><title>{labels[i]} {v:.1f}</title></rect>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_timeline(values):
    w, h = 148, 36
    if not values:
        return ""
    mx = max(values) if max(values) > 0 else 1
    pts = " ".join(f"{i * w / max(len(values) - 1, 1):.1f},{h - 3 - (v / 10.0) * (h - 6):.1f}"
                   for i, v in enumerate(values))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polyline points="{pts}" '
            f'fill="none" stroke="#e07840" stroke-width="1.5"/></svg>')


def proposed_mix_order(results):
    order = {"Opener / warm-up": 0, "Build / middle": 1, "Peak zone": 2, "Closer / liminal": 3}
    return sorted(results, key=lambda r: (order.get(r["hint"], 1),
                                          -r["peak"] if r["hint"] == "Peak zone" else -r["reflective"]))


def write_html_report(results, pairs, out_root, stamp, log):
    path = os.path.join(out_root, f"report_{stamp}.html")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    total_min = sum(r["duration"] for r in results) / 60.0
    score_labels = ["En", "Dr", "Ba", "Br", "No", "Mo", "Pk", "Rf"]
    near = [p for p in pairs if p["combined"] >= SIM_THRESHOLD or p["kind"] == "near-duplicate"][:25]
    mix = proposed_mix_order(results)

    rows = []
    for idx, r in enumerate(results):
        rel_spec = os.path.join(safe_name(r["title"]), "spectrogram.png").replace(os.sep, "/")
        try:
            rel_audio = os.path.relpath(r["path"], out_root).replace(os.sep, "/")
        except ValueError:
            rel_audio = r["path"]
        audio_src = rel_audio if not os.path.isabs(rel_audio) else "file:///" + rel_audio.replace("\\", "/").lstrip("/")
        scores = [r["energy"], r["drive"], r["bass"], r["bright"], r["noisy"], r["move"], r["peak"], r["reflective"]]
        rows.append(f"""<tr data-title="{html.escape(r['title'].lower())}" data-hint="{html.escape(r['hint'])}">
<td class="title">{html.escape(r['title'])}<br><span class="sub">{html.escape(os.path.basename(r['path']))}</span></td>
<td data-v="{r['duration']:.0f}">{fmt_time(r['duration'])}</td>
<td data-v="{r['bpm']:.0f}">{r['bpm']:.0f}<br><span class="sub">{r.get('bpm_confidence','')}</span></td>
<td data-v="{r['energy']:.2f}">{r['energy']:.1f}</td><td data-v="{r['drive']:.2f}">{r['drive']:.1f}</td>
<td data-v="{r['bass']:.2f}">{r['bass']:.1f}</td><td data-v="{r['bright']:.2f}">{r['bright']:.1f}</td>
<td data-v="{r['noisy']:.2f}">{r['noisy']:.1f}</td><td data-v="{r['move']:.2f}">{r['move']:.1f}</td>
<td data-v="{r['peak']:.2f}"><b>{r['peak']:.1f}</b></td><td data-v="{r['reflective']:.2f}">{r['reflective']:.1f}</td>
<td data-v="{r['energy_first30']:.2f}">{r['energy_first30']:.1f}</td>
<td data-v="{r['energy_last30']:.2f}">{r['energy_last30']:.1f}</td>
<td data-v="{r['peak_time_pct']:.0f}">{r['peak_time_pct']:.0f}%<br><span class="sub">{r['arc']}</span></td>
<td>{html.escape(r['key'])}<br><span class="sub">{r['key_confidence']:.2f}</span></td>
<td data-v="{r['gain_db']:.2f}">{r['gain_db']:+.1f} dB</td>
<td>{html.escape(r['hint'])}</td>
<td>{_svg_bars(scores, score_labels)}<br><span class="sub">En Dr Ba Br No Mo Pk Rf</span></td>
<td>{_svg_timeline(r['energy_timeline'])}</td>
<td><a href="{html.escape(rel_spec)}" target="_blank"><img class="thumb" loading="lazy" src="{html.escape(rel_spec)}" alt="spectrogram"></a></td>
<td><audio controls preload="none" src="{html.escape(audio_src)}"></audio><br><span class="sub">closest timbre: {html.escape(r.get('timbre_best',''))} ({r.get('timbre_best_score',0.0):.2f})</span></td>
</tr>""")

    # Similarity heatmap (combined)
    n = len(results)
    heat = ['<table class="heat"><tr><th></th>' + "".join(f"<th>{html.escape(r['title'][:10])}</th>" for r in results) + "</tr>"]
    lookup = {(id(p["source"]), id(p["target"])): p["combined"] for p in pairs}
    lookup.update({(id(p["target"]), id(p["source"])): p["combined"] for p in pairs})
    for i, a in enumerate(results):
        cells = []
        for j, b in enumerate(results):
            if i == j:
                cells.append('<td class="diag">—</td>')
            else:
                v = lookup.get((id(a), id(b)), 0.0)
                alpha = min(v, 1.0)
                bg = f"rgba(224,120,64,{alpha:.2f})" if v >= 0.85 else f"rgba(91,141,191,{alpha * 0.6:.2f})"
                cells.append(f'<td style="background:{bg}" title="{html.escape(a["title"])} vs {html.escape(b["title"])}: {v:.2f}">{v:.2f}</td>')
        heat.append(f"<tr><th>{html.escape(a['title'][:14])}</th>{''.join(cells)}</tr>")
    heat.append("</table>")

    near_rows = "".join(
        f"<tr><td>{html.escape(p['source']['title'])}</td><td>{html.escape(p['target']['title'])}</td>"
        f"<td>{p['energy_sim']:.2f}</td><td>{p['timbre_sim']:.2f}</td><td><b>{p['combined']:.2f}</b></td>"
        f"<td>{p['kind']}</td></tr>" for p in near) or "<tr><td colspan='6'>No pairs above threshold — good, nothing is crowding anything else.</td></tr>"

    mix_items = "".join(
        f'<li draggable="true" data-file="{html.escape(os.path.basename(r["path"]))}">{html.escape(r["title"])} '
        f'— {html.escape(r["hint"])} · {fmt_time(r["duration"])} · gain {r["gain_db"]:+.1f} dB · key {html.escape(r["key"])}</li>'
        for r in mix)

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Music Scan Report — {ts}</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;color:#222;background:#fafafa}}
h1{{font-size:22px}} h2{{margin-top:32px}} .sub{{color:#777;font-size:11px}}
table{{border-collapse:collapse;background:#fff}} th,td{{border:1px solid #ddd;padding:6px 8px;text-align:center;font-size:13px;vertical-align:top}}
th{{background:#f0f0f0;cursor:pointer;position:sticky;top:0}} td.title{{text-align:left;min-width:180px}}
input,select{{padding:6px;font-size:14px;margin:4px}} .thumb{{width:220px}}
#mix li{{padding:8px;border:1px solid #ccc;background:#fff;margin:4px 0;cursor:grab;list-style:none}}
.heat td{{font-size:11px}} .heat .diag{{background:#eee}}
button{{padding:8px 12px;margin:4px;cursor:pointer}}
</style></head><body>
<h1>Music Scan Report — {ts}</h1>
<p>{len(results)} songs · {total_min:.1f} minutes total · Scores 0–10 · First30 / Last30 = energy in first / last 30 s · Peak% = where the peak sits · Gain = dB to bring mean level to {MIX_TARGET_DB:.0f} dB</p>
<p><input id="q" type="search" placeholder="Filter by title…"> <select id="hint"><option value="">All placements</option><option>Opener / warm-up</option><option>Build / middle</option><option>Peak zone</option><option>Closer / liminal</option></select></p>
<table id="songs"><thead><tr>
<th data-k="0">Title</th><th data-k="1">Dur</th><th data-k="2">BPM</th><th data-k="3">Energy</th><th data-k="4">Drive</th><th data-k="5">Bass</th><th data-k="6">Bright</th><th data-k="7">Noisy</th><th data-k="8">Move</th><th data-k="9">Peak</th><th data-k="10">Refl</th><th data-k="11">First30</th><th data-k="12">Last30</th><th data-k="13">Peak%</th><th data-k="14">Key</th><th data-k="15">Gain</th><th data-k="16">Hint</th><th>Score bars</th><th>Energy over time</th><th>Spectrogram</th><th>Listen</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table>

<h2>Closest pairs — check before putting two in one mix</h2>
<table><thead><tr><th>Source</th><th>Target</th><th>Energy sim</th><th>Timbre sim</th><th>Combined</th><th>Kind</th></tr></thead><tbody>{near_rows}</tbody></table>
<p class="sub">near-duplicate = timbre ≥ 0.97 and energy ≥ 0.90. Timbre is the MFCC + chroma fingerprint; energy is the arc shape. A pair can be high on one and low on the other — that matters.</p>

<h2>Similarity heatmap (combined)</h2>{''.join(heat)}

<h2>Proposed mix order — drag to reorder, then export</h2>
<ol id="mix">{mix_items}</ol>
<button onclick="exportM3U()">Export mix as M3U8</button>
<button onclick="copyOrder()">Copy order as text</button>
<script>
const q=document.getElementById('q'), hint=document.getElementById('hint');
function filter(){{document.querySelectorAll('#songs tbody tr').forEach(tr=>{{const okQ=!q.value||tr.dataset.title.includes(q.value.toLowerCase());const okH=!hint.value||tr.dataset.hint===hint.value;tr.style.display=(okQ&&okH)?'':'none';}});}}
q.addEventListener('input',filter); hint.addEventListener('change',filter);
document.querySelectorAll('#songs th[data-k]').forEach(th=>th.addEventListener('click',()=>{{const k=+th.dataset.k, tbody=document.querySelector('#songs tbody'), rows=[...tbody.rows]; const asc=th.dataset.asc!=='1'; th.dataset.asc=asc?'1':'0'; rows.sort((a,b)=>{{const av=a.cells[k].dataset.v||a.cells[k].textContent, bv=b.cells[k].dataset.v||b.cells[k].textContent; const an=parseFloat(av), bn=parseFloat(bv); return (!isNaN(an)&&!isNaN(bn)) ? (asc?an-bn:bn-an) : (asc?av.localeCompare(bv):bv.localeCompare(av));}}); rows.forEach(r=>tbody.appendChild(r));}}));
let dragEl=null; document.querySelectorAll('#mix li').forEach(li=>{{li.addEventListener('dragstart',()=>dragEl=li); li.addEventListener('dragover',e=>e.preventDefault()); li.addEventListener('drop',e=>{{e.preventDefault(); const list=document.getElementById('mix'); list.insertBefore(dragEl, li.nextSibling);}});}});
function mixFiles(){{return [...document.querySelectorAll('#mix li')].map(li=>li.dataset.file);}}
function exportM3U(){{const blob=new Blob(['#EXTM3U\\n'+mixFiles().map(f=>'#EXTINF:-1,'+f+'\\n'+f).join('\\n')],{{type:'audio/x-mpegurl'}}); const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='mix.m3u8'; a.click();}}
function copyOrder(){{navigator.clipboard.writeText(mixFiles().join('\\n')); alert('Mix order copied.');}}
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    log(f"HTML report written: {path}")
    return path


def run_analysis(paths, out_root, log):
    results, errors = [], []
    for p in paths:
        try:
            results.append(analyze_song(p, out_root, log))
        except Exception as e:
            errors.append((p, e))
            log(f"ERROR on {os.path.basename(p)}: {e}")
            log(traceback.format_exc())
    if not results:
        return results, errors, {}
    pairs = compute_pairs(results)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(out_root, f"scores_{stamp}.txt")
    write_report(results, report_path)
    log(f"Report written: {report_path}")
    write_csv_outputs(results, pairs, out_root, stamp, log)
    graphml_path = write_graphml(results, pairs, out_root, stamp, log)
    html_path = write_html_report(results, pairs, out_root, stamp, log)
    return results, errors, {"report": report_path, "graphml": graphml_path,
                             "html": html_path, "stamp": stamp}


class ScannerApp:
    COLS = ("title", "dur", "bpm", "energy", "drive", "bass", "bright",
            "noisy", "move", "peak", "reflect", "hint")
    HEADS = ("Title", "Duration", "BPM", "Energy", "Drive", "Bass", "Bright",
             "Noisy", "Move", "Peak", "Reflect", "Placement hint")

    def __init__(self, root):
        self.root = root
        root.title("Ambient Mix Scanner — v2")
        root.geometry("1280x780")
        self.files = []
        self.q = queue.Queue()
        self.running = False
        self.out_dir = tk.StringVar(value=os.path.join(os.getcwd(), "scan_output"))
        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Add files...", command=self.add_files).pack(side="left")
        ttk.Button(top, text="Remove selected", command=self.remove_selected).pack(side="left", padx=4)
        ttk.Button(top, text="Clear list", command=self.clear_files).pack(side="left")
        ttk.Button(top, text="Output folder...", command=self.pick_out).pack(side="left", padx=(12, 4))
        self.analyze_btn = ttk.Button(top, text="Analyze", command=self.start)
        self.analyze_btn.pack(side="right")
        ttk.Label(root, textvariable=self.out_dir, foreground="gray").pack(fill="x", padx=10)
        ttk.Label(root, text="Files queued:").pack(anchor="w", padx=10, pady=(8, 0))
        self.listbox = tk.Listbox(root, height=6, selectmode="extended")
        self.listbox.pack(fill="x", padx=10)
        ttk.Label(root, text="Results (0-10 scores):").pack(anchor="w", padx=10, pady=(8, 0))
        tree_frame = ttk.Frame(root)
        tree_frame.pack(fill="both", expand=True, padx=10)
        self.tree = ttk.Treeview(tree_frame, columns=self.COLS, show="headings", height=12)
        widths = (260, 80, 60, 70, 70, 60, 70, 70, 60, 60, 70, 170)
        for col, head, w in zip(self.COLS, self.HEADS, widths):
            self.tree.heading(col, text=head)
            self.tree.column(col, width=w, anchor="w" if col in ("title", "hint") else "center")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.progress = ttk.Progressbar(root, mode="determinate")
        self.progress.pack(fill="x", padx=10, pady=(8, 4))
        self.log_box = tk.Text(root, height=8, state="disabled", wrap="word")
        self.log_box.pack(fill="both", padx=10, pady=(0, 10))
        self.root.after(100, self.poll)

    def add_files(self):
        exts = " ".join("*" + e for e in AUDIO_EXTS)
        paths = filedialog.askopenfilenames(title="Select audio/video files",
                                            filetypes=[("Audio/video", exts), ("All files", "*.*")])
        for p in paths:
            if p not in self.files:
                self.files.append(p)
                self.listbox.insert("end", os.path.basename(p))

    def remove_selected(self):
        for i in reversed(self.listbox.curselection()):
            del self.files[i]
            self.listbox.delete(i)

    def clear_files(self):
        self.files.clear()
        self.listbox.delete(0, "end")

    def pick_out(self):
        d = filedialog.askdirectory(title="Choose output folder")
        if d:
            self.out_dir.set(d)

    def start(self):
        if self.running:
            return
        if not self.files:
            messagebox.showinfo("No files", "Add some audio files first.")
            return
        out_root = self.out_dir.get()
        os.makedirs(out_root, exist_ok=True)
        self.tree.delete(*self.tree.get_children())
        self.progress["value"] = 0
        self.running = True
        self.analyze_btn.configure(state="disabled")
        self.log(f"Starting analysis of {len(self.files)} file(s) -> {out_root}")
        threading.Thread(target=self.worker, args=(list(self.files), out_root), daemon=True).start()

    def worker(self, paths, out_root):
        results = []
        n = len(paths)
        for i, p in enumerate(paths, 1):
            try:
                r = analyze_song(p, out_root, lambda m: self.q.put(("log", m)))
                results.append(r)
                self.q.put(("row", r))
            except Exception as e:
                self.q.put(("log", f"ERROR on {os.path.basename(p)}: {e}"))
                self.q.put(("log", traceback.format_exc()))
            self.q.put(("progress", i, n))
        self.q.put(("done", results, out_root))

    def poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self.log(msg[1])
                elif kind == "row":
                    self.add_row(msg[1])
                elif kind == "progress":
                    self.progress["value"] = 100 * msg[1] / msg[2]
                elif kind == "done":
                    self.finish(msg[1], msg[2])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def add_row(self, r):
        self.tree.insert("", "end", values=(
            r["title"], fmt_time(r["duration"]), f"{r['bpm']:.0f}",
            f"{r['energy']:.1f}", f"{r['drive']:.1f}", f"{r['bass']:.1f}",
            f"{r['bright']:.1f}", f"{r['noisy']:.1f}", f"{r['move']:.1f}",
            f"{r['peak']:.1f}", f"{r['reflective']:.1f}", r["hint"]))

    def finish(self, results, out_root):
        self.running = False
        self.analyze_btn.configure(state="normal")
        if results:
            pairs = compute_pairs(results)
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = os.path.join(out_root, f"scores_{stamp}.txt")
            write_report(results, report_path)
            self.log(f"Report written: {report_path}")
            write_csv_outputs(results, pairs, out_root, stamp, self.log)
            graphml_path = write_graphml(results, pairs, out_root, stamp, self.log)
            html_path = write_html_report(results, pairs, out_root, stamp, self.log)
            messagebox.showinfo(
                "Analysis complete",
                f"Analyzed {len(results)} file(s).\n\n"
                f"HTML report:\n{html_path}\n\n"
                f"GraphML (Tulip / Gephi):\n{graphml_path}\n\n"
                f"Text report:\n{report_path}")
        else:
            self.log("No files were analyzed successfully.")

    def log(self, msg):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")


def main_cli():
    global SIM_THRESHOLD
    ap = argparse.ArgumentParser(description="Ambient Mix Scanner v2 — headless mode")
    ap.add_argument("--cli", action="store_true", help="run without the GUI")
    ap.add_argument("-i", "--input", nargs="+", required=True, help="audio files to scan")
    ap.add_argument("-o", "--output", default="scan_output", help="output folder")
    ap.add_argument("--threshold", type=float, default=SIM_THRESHOLD,
                    help="combined-similarity threshold for GraphML edges")
    args = ap.parse_args()
    SIM_THRESHOLD = args.threshold
    os.makedirs(args.output, exist_ok=True)
    files = [p for p in args.input if os.path.isfile(p)]
    print(f"Analyzing {len(files)} file(s) -> {args.output}")
    results, errors, outs = run_analysis(files, args.output, print)
    print(f"Done: {len(results)} ok, {len(errors)} errors")
    for k, v in outs.items():
        print(f"  {k}: {v}")
    return 0 if results else 1


if __name__ == "__main__":
    if "--cli" in os.sys.argv:
        raise SystemExit(main_cli())
    root = tk.Tk()
    ScannerApp(root)
    root.mainloop()
