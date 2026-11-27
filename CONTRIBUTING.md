# Contributing

- One file is a feature: `songem.py` is deliberately a single file
  with no build step. Keep it that way unless there's a strong
  reason not to.
- Don't add a dependency for something the standard library +
  librosa / numpy / matplotlib already do.
- If you change a score, a similarity definition, or a threshold,
  say so in `CHANGELOG.md` and in the README section that describes it.
  The definitions are part of the tool's contract, not an
  implementation detail.
- Test on real generated batches, not just one file. The 72-track
  batch is what caught the two v2 bugs (clamped-arc, raw cosine).
- Issues that say what you were trying to make, what got in the
  way, and what you did instead are more useful than feature
  requests with no workflow behind them.
