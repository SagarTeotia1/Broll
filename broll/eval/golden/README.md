# BRoll Golden Set

Hand-labelled clips for eval harness. Ground truth for all phase gates.

## Structure

```
golden/
├── manifest.json              — master clip list (GCS URIs, not binaries)
├── README.md                  — this file
└── annotations/
    ├── clip_001.json          — per-clip ground truth
    ├── clip_002.json
    └── ...
```

## Annotation Schema

See `clip_001.json` for the canonical schema. Required fields:

| Field | Type | Notes |
|---|---|---|
| `clip_id` | string | e.g. `clip_001` |
| `gcs_proxy_uri` | string | `gs://broll-golden/clips/clip_001_proxy.mp4` |
| `gcs_wav_uri` | string | `gs://broll-golden/clips/clip_001.wav` |
| `duration_seconds` | float | |
| `language` | string | `hi`, `en`, `hi-en`, `ta`, `te`, `mixed` |
| `footage_type` | string | `wedding`, `edtech`, `talking_head` |
| `ground_truth.chunk_type` | string | `BROLL`, `INTERVIEW`, `MONTAGE`, `AROLL`, `TITLE_CARD`, `UNKNOWN` |
| `ground_truth.tier` | string | `PREMIUM`, `STANDARD`, `ARCHIVAL`, `REJECT` |
| `ground_truth.tc_in` | float | seconds |
| `ground_truth.tc_out` | float | seconds |
| `ground_truth.has_speech` | bool | |
| `annotator` | string | annotator email |
| `annotated_at` | string | ISO-8601 |
| `annotation_version` | string | `1.0.0` |

## Coverage Requirements (before Phase 1)

- >= 5 BROLL
- >= 5 INTERVIEW
- >= 3 MONTAGE
- >= 3 AROLL
- >= 2 TITLE_CARD
- 12 edge cases: clips < 2s, silent, pure music, rapid cuts, low light, Hinglish speech
- >= 50 Hinglish retrieval queries in `retrieval_queries.json` (Phase 9)
- Editor's actual chosen in/out points for >= 10 clips (Phase 11)

## Video files

Video files are NEVER committed to git. Store on GCS only.
