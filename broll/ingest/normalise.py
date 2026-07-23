"""Proxy and WAV format validation and normalisation."""
from __future__ import annotations
import subprocess
from broll.ingest.probe import ProbeResult


class ValidationError(Exception):
    """Raised when proxy or WAV doesn't meet pipeline spec."""


def validate_proxy(probe: ProbeResult) -> None:
    """Validate 1080p H.264 proxy. Raises ValidationError if invalid."""
    if probe.codec not in ("h264", "libx264"):
        raise ValidationError(f"Proxy codec must be h264, got: {probe.codec}")
    if probe.height != 1080:
        raise ValidationError(f"Proxy height must be 1080, got: {probe.height}")
    if probe.width not in (1920, 1080):  # landscape or portrait 1080p
        raise ValidationError(f"Proxy width must be 1920 (or 1080 for portrait), got: {probe.width}")
    if not (23.976 <= probe.fps <= 60.001):
        raise ValidationError(f"Proxy FPS must be 23.976-60, got: {probe.fps}")


def validate_wav(probe: ProbeResult) -> None:
    """Validate 16kHz mono WAV. Raises ValidationError if invalid."""
    if not probe.has_audio:
        raise ValidationError("WAV file has no audio stream")
    if probe.audio_channels != 1:
        raise ValidationError(f"WAV must be mono (1 channel), got: {probe.audio_channels}")
    if probe.audio_sample_rate != 16000:
        raise ValidationError(f"WAV sample rate must be 16000Hz, got: {probe.audio_sample_rate}")


def normalise_proxy(input_path: str, output_path: str) -> None:
    """Convert non-conforming proxy to 1080p H.264 using ffmpeg."""
    cmd = [
        "ffmpeg", "-i", input_path,
        "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-r", "30", "-preset", "fast", "-crf", "23",
        "-an",  # strip audio — wav is separate
        "-y", output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg normalise_proxy failed: {result.stderr[-500:]}")


def normalise_wav(input_path: str, output_path: str) -> None:
    """Convert audio to 16kHz mono WAV."""
    cmd = [
        "ffmpeg", "-i", input_path,
        "-ar", "16000", "-ac", "1",
        "-c:a", "pcm_s16le",
        "-y", output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg normalise_wav failed: {result.stderr[-500:]}")
