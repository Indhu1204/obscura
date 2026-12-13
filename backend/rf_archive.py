"""Fetch the private, checksum-pinned RF V2 archive into ephemeral storage."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Callable, Mapping

from .rf_v2_adapter import EXPECTED_ARCHIVE_SHA256

EXPECTED_ARCHIVE_SIZE = 7_173_701
DEFAULT_ARCHIVE_PATH = "/tmp/obscura-rf-v2.zip"
R2_ENV = (
    "OBSCURA_R2_ACCOUNT_ID",
    "OBSCURA_R2_BUCKET",
    "OBSCURA_R2_OBJECT_KEY",
    "OBSCURA_R2_ACCESS_KEY_ID",
    "OBSCURA_R2_SECRET_ACCESS_KEY",
)


class ArchiveSetupError(RuntimeError):
    """Raised when the verified runtime archive cannot be made available."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_verified(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size == EXPECTED_ARCHIVE_SIZE and _sha256_file(path) == EXPECTED_ARCHIVE_SHA256
    except OSError:
        return False


def _r2_client(config: Mapping[str, str]):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=f"https://{config['OBSCURA_R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        region_name="auto",
        aws_access_key_id=config["OBSCURA_R2_ACCESS_KEY_ID"],
        aws_secret_access_key=config["OBSCURA_R2_SECRET_ACCESS_KEY"],
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            connect_timeout=8,
            read_timeout=30,
            retries={"max_attempts": 2},
        ),
    )


def ensure_rf_archive(
    environ: Mapping[str, str] | None = None,
    *,
    client_factory: Callable[[Mapping[str, str]], object] | None = None,
) -> Path:
    """Return a verified archive, downloading it atomically from private R2 if needed."""
    env = os.environ if environ is None else environ
    target = Path(env.get("OBSCURA_RF_V2_ARCHIVE", DEFAULT_ARCHIVE_PATH))
    if _is_verified(target):
        return target

    missing = [name for name in R2_ENV if not env.get(name, "").strip()]
    if missing:
        raise ArchiveSetupError("RF V2 archive is absent or invalid; missing Render variables: " + ", ".join(missing))
    if not re.fullmatch(r"[a-fA-F0-9]{32}", env["OBSCURA_R2_ACCOUNT_ID"].strip()):
        raise ArchiveSetupError("OBSCURA_R2_ACCOUNT_ID must be the 32-character Cloudflare account ID.")

    config = {name: env[name].strip() for name in R2_ENV}
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    body = None
    try:
        client = (client_factory or _r2_client)(config)
        response = client.get_object(Bucket=config["OBSCURA_R2_BUCKET"], Key=config["OBSCURA_R2_OBJECT_KEY"])
        body = response["Body"]
        if int(response.get("ContentLength", -1)) != EXPECTED_ARCHIVE_SIZE:
            raise ArchiveSetupError("R2 RF V2 object size does not match the verified archive.")

        digest = hashlib.sha256()
        size = 0
        with tempfile.NamedTemporaryFile(prefix=".obscura-rf-v2-", suffix=".download", dir=target.parent, delete=False) as output:
            temp_name = output.name
            while True:
                block = body.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > EXPECTED_ARCHIVE_SIZE:
                    raise ArchiveSetupError("R2 RF V2 object exceeded the verified archive size.")
                digest.update(block)
                output.write(block)
            output.flush()
            os.fsync(output.fileno())

        if size != EXPECTED_ARCHIVE_SIZE or digest.hexdigest() != EXPECTED_ARCHIVE_SHA256:
            raise ArchiveSetupError("R2 RF V2 archive failed its SHA-256 verification.")
        os.replace(temp_name, target)
        temp_name = None
        return target
    except ArchiveSetupError:
        raise
    except Exception as exc:
        raise ArchiveSetupError("Could not retrieve the RF V2 archive from private R2 storage.") from None
    finally:
        if body is not None:
            try:
                body.close()
            except Exception:
                pass
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
