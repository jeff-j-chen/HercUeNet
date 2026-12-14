"""Seal all PHerc0257 sheets, labels, masks, and exclusions into utils/tifxyz_0257.tar.enc.

  TIFXYZ_PASSPHRASE=... python3 -m utils.seal_tifxyz_0257 [--verify] [--list]
"""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVE = REPO / "utils" / "tifxyz_0257.tar.enc"
OPENSSL = ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "600000", "-pass", "env:TIFXYZ_PW"]


def default_paths() -> list[str]:
    paths = [
        "tifxyz/prizesheet_12_14_trfix_bot_ext_flatboi_kit",
        "tifxyz/prizesheet_12_13",
        "tifxyz/hx6_257_tiles",
        "output/hx6_257_labelled/tiles.json",
        "holdout_exclusion_257",
    ]
    for folder in ("dilated_inklabels", "train_masks", "masks"):
        for p in sorted((REPO / folder).glob("20261210*.png")):
            paths.append(str(p.relative_to(REPO)))
    for p in sorted((REPO / "dilated_inklabels").glob("r*_c*.png")):
        paths.append(str(p.relative_to(REPO)))
    for p in sorted((REPO / "masks").glob("ph257_hx6_*.png")):
        paths.append(str(p.relative_to(REPO)))
    for opt in ("dilated_inklabels/prizesheet_12_13.png", "dilated_inklabels/20261213130000.png", "train_masks/prizesheet_12_13.png"):
        if (REPO / opt).is_file():
            paths.append(opt)
    return [p for p in paths if (REPO / p).exists()]


def encrypt(rels: list[str], target: Path, pw: str) -> None:
    env = {**os.environ, "TIFXYZ_PW": pw}
    tar = subprocess.Popen(["tar", "-chf", "-", "-C", str(REPO), *rels], stdout=subprocess.PIPE)
    with open(target, "wb") as out:
        openssl = subprocess.Popen(OPENSSL, stdin=tar.stdout, stdout=out, stderr=subprocess.DEVNULL, env=env)
        tar.stdout.close()
        openssl_rc, tar_rc = openssl.wait(), tar.wait()
    if tar_rc or openssl_rc:
        raise SystemExit("encryption failed")


def decrypt(archive: Path, dest: Path, pw: str) -> None:
    env = {**os.environ, "TIFXYZ_PW": pw}
    with open(archive, "rb") as source:
        openssl = subprocess.Popen([*OPENSSL[:2], "-d", *OPENSSL[2:]], stdin=source, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        tar = subprocess.Popen(["tar", "-xf", "-", "-C", str(dest), "--no-same-owner"], stdin=openssl.stdout, stderr=subprocess.DEVNULL)
        openssl.stdout.close()
        tar_rc, openssl_rc = tar.wait(), openssl.wait()
    if tar_rc or openssl_rc:
        raise SystemExit("decryption failed (wrong passphrase?)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--pass-file")
    args = ap.parse_args()
    pw = Path(args.pass_file).read_text().rstrip("\n") if args.pass_file else os.environ.get("TIFXYZ_PASSPHRASE")
    if not pw:
        raise SystemExit("set TIFXYZ_PASSPHRASE or --pass-file")

    if args.list or args.verify:
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            work = Path(tmp)
            decrypt(ARCHIVE, work, pw)
            if args.list:
                for p in sorted(work.rglob("*")):
                    if p.is_file():
                        print(p.relative_to(work))
                return
            bad = 0
            checked = 0
            for rel in default_paths():
                src = REPO / rel
                dst = work / rel
                if src.is_file():
                    checked += 1
                    if not dst.is_file() or not filecmp.cmp(src, dst, shallow=False):
                        bad += 1
                        print("DIFFERS", rel)
                else:
                    for f in src.rglob("*"):
                        if f.is_file():
                            checked += 1
                            other = work / f.relative_to(REPO)
                            if not other.is_file() or not filecmp.cmp(f, other, shallow=False):
                                bad += 1
                                print("DIFFERS", f.relative_to(REPO))
            print(f"[verify] checked {checked} files, mismatches={bad}")
            raise SystemExit(1 if bad else 0)

    rels = default_paths()
    tmp_out = ARCHIVE.with_suffix(".enc.new")
    encrypt(rels, tmp_out, pw)
    os.replace(tmp_out, ARCHIVE)
    print(f"[seal_0257] sealed {len(rels)} path entries -> {ARCHIVE} ({ARCHIVE.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
