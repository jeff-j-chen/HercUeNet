"""Decrypt the passphrase-protected PHerc0257 archive (utils/tifxyz_0257.tar.enc) into the repo root.

  python3 -m utils.unlock_tifxyz_0257              # prompts for the passphrase (or set TIFXYZ_PASSPHRASE)
  python3 -m utils.unlock_tifxyz_0257 --dest DIR   # extract under DIR instead of the repo root

Uses openssl aes-256-cbc / pbkdf2 (600000 iterations).
"""
from __future__ import annotations

import argparse
import getpass
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(HERE, "tifxyz_0257.tar.enc")


def unlock(dest: str, passphrase: str) -> None:
    os.makedirs(dest, exist_ok=True)
    env = {**os.environ, "TIFXYZ_PW": passphrase}
    with open(ARCHIVE, "rb") as source:
        openssl = subprocess.Popen(
            ["openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2", "-iter", "600000", "-pass", "env:TIFXYZ_PW"],
            stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
        )
        tar = subprocess.Popen(["tar", "-xf", "-", "-C", dest, "--no-same-owner"], stdin=openssl.stdout, stderr=subprocess.DEVNULL)
        openssl.stdout.close()
        tar_rc, openssl_rc = tar.wait(), openssl.wait()
    if tar_rc or openssl_rc:
        raise ValueError("decryption failed (wrong passphrase?)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default=os.path.dirname(HERE))
    args = parser.parse_args()
    try:
        unlock(args.dest, os.getenv("TIFXYZ_PASSPHRASE") or getpass.getpass("0257 passphrase: "))
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(f"extracted 0257 assets into {args.dest}")
