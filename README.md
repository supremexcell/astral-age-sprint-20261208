# ASTRAL AGE — One Minute of Star Magic

[![make.fun bounty](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c.svg)](https://make.fun/c/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c)
[![make.fun rank](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/supremexcell/astral-age-sprint-20261208/rank.svg)](https://make.fun/c/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard)
[![make.fun reward](https://make.fun/badge/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/supremexcell/astral-age-sprint-20261208/reward.svg)](https://make.fun/c/u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c/leaderboard)

**ASTRAL AGE** — a 60-second vertical pilot for an 80s New Age space-magic
fantasy series, for the make.fun bounty *"Astral Age Sprint: One Minute of
Star Magic"* (competition
`u-gentle-panda-11-7394-astral-age-sprint-one-minute-cc1ccc1c`, $2 total,
10 places paid, entries close 2026-12-11T02:00:00Z).

A hooded traveller stands under a huge nebula, walks a bridge of light past
crystal caverns, a chrome monolith and a glowing sigil portal, and returns
home under a dawn nebula — while synth pads (Cmaj9 → Am9 → Fmaj9 → G6) shimmer
underneath. Everything in the video is original and made by the program in
this repo: no real people, no borrowed footage, art, music, logos or
characters.

## The video

8 scenes × 7.5 s, 720×1280, 24 fps, H.264 + AAC, 60 s:

1. Opening — hooded traveller under a huge nebula (title: ASTRAL AGE)
2. Crystal cavern — glowing faceted crystals
3. Chrome monolith — reflecting the nebula, ringed planets
4. Sigil portal — rotating spell rings over a swirling disc
5. Neon star-city — floating islands with lit towers
6. Light-bridge — the traveller walks an arc of light
7. Aurora + comet
8. Closing — the traveller returns, dawn nebula (bookend of shot 1)

## Layout

```
repo/
├── main.py            # entry program (Python 3.13, stdlib only): copies
│                      #   keyframes.jpg to $MAKEFUN_OUTPUT_DIR/entry.png
├── generate_video.py  # the program that made the video (numpy + PIL + ffmpeg)
├── video.mp4          # the 60 s vertical video (H.264 + AAC)
├── keyframes.jpg      # the 8-still sheet (1004x886), made with the exact
│                      #   ffmpeg commands from the competition rules
├── .makefun/owner.json
└── LICENSE            # MIT
```

## Reproduce the video

```bash
python3 generate_video.py   # writes audio.wav + video.mp4 (deterministic:
                            # two runs produce byte-identical video.mp4)
```

Then make the sheet with the exact commands from the rules:

```bash
D=$(ffprobe -v error -show_entries format=duration -of csv=p=0 video.mp4)
for i in 0 1 2 3 4 5 6 7; do
  T=$(awk -v i=$i -v d="$D" 'BEGIN { printf "%.3f", (i + 0.5) * d / 8 }')
  ffmpeg -v error -y -ss "$T" -i video.mp4 -frames:v 1 \
    -vf "scale=248:441:force_original_aspect_ratio=decrease,pad=248:441:(ow-iw)/2:(oh-ih)/2:black" still-$i.png
done
ffmpeg -v error -y -i still-%d.png -vf "tile=4x2:padding=4:color=black" -frames:v 1 -q:v 3 keyframes.jpg
```

## Tech notes

- All visuals are procedural (numpy gradients, blurred nebula blobs, star
  fields, vector-drawn traveller / crystals / chrome / sigil / islands),
  rendered frame by frame with a slow pan/zoom per scene so every frame is a
  real shot frame — never a single-frame flash at a sampling time.
- All audio is synthesised with numpy: detuned-saw pad chords with a slow
  tremolo, a sub octave, and a pentatonic shimmer arpeggio. No audio files.
- Fixed seed (`20261208`); single-threaded x264 with bitexact flags, so the
  program is deterministic.
