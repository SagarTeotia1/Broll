"""ffprobe wrapper — returns structured media info without side effects."""
from __future__ import annotations
import json
import subprocess
from dataclasses import dataclass


@dataclass
class ProbeResult:
    duration: float
    fps: float
    width: int
    height: int
    codec: str
    audio_channels: int
    audio_sample_rate: int
    has_audio: bool


def _run_ffprobe(args: list[str]) -> dict:
    """Run ffprobe and return parsed JSON. Raises RuntimeError on failure."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
    ] + args
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")
        return json.loads(result.stdout)
    except FileNotFoundError:
        raise RuntimeError("ffprobe not found — install ffmpeg")


def _parse_probe(data: dict) -> ProbeResult:
    """Parse ffprobe JSON output into ProbeResult."""
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if video_stream is None:
        raise RuntimeError("No video stream found")

    # Parse FPS from avg_frame_rate "30000/1001" or "30/1"
    fps_str = video_stream.get("avg_frame_rate", "0/1")
    num, den = (int(x) for x in fps_str.split("/"))
    fps = num / den if den else 0.0

    duration = float(fmt.get("duration", video_stream.get("duration", 0)))

    return ProbeResult(
        duration=duration,
        fps=round(fps, 3),
        width=int(video_stream.get("width", 0)),
        height=int(video_stream.get("height", 0)),
        codec=video_stream.get("codec_name", "unknown"),
        audio_channels=int(audio_stream.get("channels", 0)) if audio_stream else 0,
        audio_sample_rate=int(audio_stream.get("sample_rate", 0)) if audio_stream else 0,
        has_audio=audio_stream is not None,
    )


def probe_media(path: str) -> ProbeResult:
    """Probe a local file path. Raises RuntimeError if ffprobe fails."""
    data = _run_ffprobe([path])
    return _parse_probe(data)


def probe_uri(uri: str, credentials_file: str | None = None) -> ProbeResult:
    """
    Probe a GCS/S3 URI. For gs:// URIs, pipes through gsutil cat.
    Falls back to http signed URL if available.
    """
    if uri.startswith("gs://"):
        # Use gsutil cat piped to ffprobe
        cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
               "-show_streams", "-show_format", "-"]
        gsutil_cmd = ["gsutil", "cat", uri]
        try:
            gsutil_proc = subprocess.Popen(gsutil_cmd, stdout=subprocess.PIPE)
            result = subprocess.run(cmd, stdin=gsutil_proc.stdout, capture_output=True,
                                  text=True, timeout=120)
            gsutil_proc.wait()
            if result.returncode != 0:
                raise RuntimeError(f"ffprobe on GCS URI failed: {result.stderr.strip()}")
            return _parse_probe(json.loads(result.stdout))
        except FileNotFoundError as e:
            raise RuntimeError(f"gsutil not found: {e}")
    elif uri.startswith(("http://", "https://", "s3://")):
        data = _run_ffprobe([uri])
        return _parse_probe(data)
    else:
        return probe_media(uri)
