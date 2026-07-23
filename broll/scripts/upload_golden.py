"""
upload_golden.py — Upload local proxy/wav pairs to the BRoll R2 golden bucket.

Usage:
    python scripts/upload_golden.py \\
        --local-dir /path/to/clips/ \\
        --bucket broll-golden \\
        [--dry-run]

Scans --local-dir for .mp4 / .wav pairs, uploads to r2://<bucket>/clips/,
and prints a mapping table. --dry-run prints the plan without uploading.

Authentication (env vars):
    R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from broll.infrastructure.storage import upload_file

app = typer.Typer(
    name="upload-golden",
    help="Upload local clip pairs (.mp4/.wav) to R2 golden bucket.",
    add_completion=False,
)

_CLIPS_PREFIX = "clips"


def _find_pairs(local_dir: Path) -> list[dict]:
    mp4_files = {p.stem: p for p in local_dir.glob("*.mp4")}
    wav_files = {p.stem: p for p in local_dir.glob("*.wav")}
    all_stems = sorted(set(mp4_files) | set(wav_files))
    return [{"stem": s, "mp4": mp4_files.get(s), "wav": wav_files.get(s)} for s in all_stems]


def _format_bytes(n_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes //= 1024
    return f"{n_bytes:.1f} TB"


def _print_table(rows: list[dict]) -> None:
    col_local = max(len(str(r["local"])) for r in rows) + 2
    col_uri   = max(len(r["uri"]) for r in rows) + 2
    col_size  = 12
    header = f"{'LOCAL FILE':<{col_local}} {'R2 URI':<{col_uri}} {'SIZE':>{col_size}}  STATUS"
    typer.echo(header)
    typer.echo("-" * len(header))
    for row in rows:
        typer.echo(
            f"{str(row['local']):<{col_local}} "
            f"{row['uri']:<{col_uri}} "
            f"{row['size_str']:>{col_size}}  "
            f"{row['status']}"
        )


@app.command()
def upload(
    local_dir: Path = typer.Option(..., "--local-dir", exists=True, file_okay=False, dir_okay=True, resolve_path=True),
    bucket: str = typer.Option("broll-golden", "--bucket", help="R2 bucket name"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    prefix: str = typer.Option(_CLIPS_PREFIX, "--prefix"),
) -> None:
    """Scan local_dir for .mp4/.wav pairs and upload to R2."""
    pairs = _find_pairs(local_dir)
    if not pairs:
        typer.echo(f"No .mp4 or .wav files found in {local_dir}")
        raise typer.Exit(0)

    typer.echo(
        f"\n{'DRY RUN — ' if dry_run else ''}Uploading to r2://{bucket}/{prefix}/\n"
        f"Source : {local_dir}\n"
        f"Stems  : {len(pairs)}\n"
    )

    rows: list[dict] = []
    errors: list[str] = []

    for pair in pairs:
        for ext_key in ("mp4", "wav"):
            local_path: Optional[Path] = pair[ext_key]
            if local_path is None:
                continue

            if ext_key == "mp4":
                stem = local_path.stem
                blob_name = f"{prefix}/{stem}_proxy.mp4" if not stem.endswith("_proxy") else f"{prefix}/{local_path.name}"
            else:
                blob_name = f"{prefix}/{local_path.name}"

            r2_uri = f"r2://{bucket}/{blob_name}"
            size_str = _format_bytes(local_path.stat().st_size)
            status = "SKIPPED (dry run)" if dry_run else "PENDING"

            if not dry_run:
                try:
                    content_type = "video/mp4" if ext_key == "mp4" else "audio/wav"
                    upload_file(str(local_path), blob_name, bucket=bucket, content_type=content_type)
                    status = "OK"
                except Exception as exc:
                    status = f"FAILED: {exc}"
                    errors.append(f"{local_path} -> {r2_uri}: {exc}")

            rows.append({"local": local_path, "uri": r2_uri, "size_str": size_str, "status": status})

    _print_table(rows)

    if errors:
        typer.echo(f"\n{len(errors)} upload(s) failed:", err=True)
        for e in errors:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(1)

    if not dry_run:
        ok_count = sum(1 for r in rows if r["status"] == "OK")
        typer.echo(f"\nUploaded {ok_count}/{len(rows)} files successfully.")
    else:
        typer.echo(f"\n{len(rows)} file(s) would be uploaded. Re-run without --dry-run to proceed.")


if __name__ == "__main__":
    app()
