from __future__ import annotations

import argparse
import struct
import time
import zlib
from datetime import datetime
from pathlib import Path

from maa.controller import AdbController
from maa.toolkit import Toolkit


def _save_bgr_png(path: Path, bgr_array) -> None:
    """Save an HxWx3 uint8 BGR numpy array as PNG using only stdlib zlib/struct."""
    height, width, _ = bgr_array.shape
    rgb = bgr_array[:, :, ::-1]
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=1))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record 720p screenshots of a MaaWanXiang match.")
    parser.add_argument("--address", default="127.0.0.1:16384", help="ADB device address")
    parser.add_argument("--interval", type=float, default=1.5, help="Seconds between screenshots")
    parser.add_argument("--duration", type=int, default=900, help="Max recording duration in seconds")
    parser.add_argument("--out", default="", help="Output directory (default: debug/match_captures/<timestamp>)")
    args = parser.parse_args()

    Toolkit.init_option("./")
    devices = Toolkit.find_adb_devices()
    target = next((d for d in devices if d.address == args.address), None)
    if target is None:
        if not devices:
            raise SystemExit("No ADB devices found.")
        target = devices[0]

    out_dir = (
        Path(args.out)
        if args.out
        else Path("debug") / "match_captures" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    ctrl = AdbController(adb_path=target.adb_path, address=target.address)
    ctrl.set_screenshot_target_short_side(720)
    if not ctrl.post_connection().wait().succeeded:
        raise SystemExit(f"Failed to connect to {target.address}")

    print(f"Recording {target.name} ({target.address}) -> {out_dir.resolve()} every {args.interval}s (max {args.duration}s)")
    start = time.monotonic()
    idx = 0
    try:
        while time.monotonic() - start < args.duration:
            t0 = time.monotonic()
            img = ctrl.post_screencap().wait().get()
            if img is not None:
                idx += 1
                ts = datetime.now().strftime("%H%M%S_%f")[:-3]
                _save_bgr_png(out_dir / f"frame_{idx:04d}_{ts}.png", img)
                if idx % 20 == 0:
                    print(f"Captured {idx} frames ({int(time.monotonic() - start)}s elapsed)")
            sleep_s = args.interval - (time.monotonic() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    print(f"Done. Saved {idx} frames to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
