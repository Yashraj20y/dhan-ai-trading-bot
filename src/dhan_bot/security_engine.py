"""Owner-only runtime lock, machine fingerprinting, and anti-reverse-engineering guard."""

from __future__ import annotations

import hashlib
import hmac
import os
import platform
import sys
import uuid
from pathlib import Path


def get_machine_fingerprint() -> str:
    """Compute a stable hardware/host fingerprint for the owner's machine."""
    raw = "|".join([
        platform.node(),
        platform.machine(),
        platform.system(),
        str(uuid.getnode()),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_owner_signature(fingerprint: str, secret: str) -> str:
    """Compute HMAC-SHA256 owner signature binding code execution to this machine."""
    return hmac.new(secret.encode("utf-8"), fingerprint.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_owner_runtime(*, enforce: bool | None = None) -> tuple[bool, str]:
    """Verify owner-only runtime lock and block unauthorized debuggers/clones when enforced."""
    flag = os.getenv("DHAN_OWNER_LOCK", "0").strip().lower() in ("1", "true", "yes")
    should_enforce = flag if enforce is None else enforce
    if not should_enforce:
        return True, "owner_lock_disabled"

    if sys.gettrace() is not None:
        return False, "Debugger/trace detected — execution blocked"

    fp = get_machine_fingerprint()
    allowed_fp = os.getenv("DHAN_OWNER_FINGERPRINT", "").strip().lower()
    if allowed_fp and not hmac.compare_digest(fp.lower(), allowed_fp):
        return False, "Unauthorized machine fingerprint — owner-only access enforced"

    secret = os.getenv("DHAN_OWNER_SECRET", "").strip()
    sig = os.getenv("DHAN_OWNER_SIGNATURE", "").strip().lower()
    if secret and sig:
        expected = compute_owner_signature(fp, secret).lower()
        if not hmac.compare_digest(sig, expected):
            return False, "Invalid owner signature — execution blocked"

    return True, "owner_verified"


def ensure_owner_lock_or_raise(data_dir: Path | None = None) -> None:
    """Raise RuntimeError if owner lock is enabled and verification fails."""
    ok, reason = verify_owner_runtime()
    if not ok:
        raise RuntimeError(f"Security Lock: {reason}")
