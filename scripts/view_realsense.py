"""Live-view the RealSense color and depth streams from the perception PC.

Start the marker-detector server with `--realsense` on the perception PC, then
run this from any machine that can reach it. Shows color and a colorized depth
map side by side; press `s` to save the current frames and `q` to quit. Pass
`--save-once DIR` instead to write one color/depth pair and exit (no display
needed).
"""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from prpl_tidybot.marker_detector.constants import REALSENSE_IMAGE_PORT
from prpl_tidybot.marker_detector.realsense_image_client import RealSenseImageClient
from prpl_tidybot.third_party.constants import SERVER_HOSTNAME

# Depth shown in the colormap spans 0 to this many meters.
MAX_DEPTH_M = 4.0


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    """Map meters to a JET image; pixels with no reading are black."""
    scaled = np.clip(depth_m / MAX_DEPTH_M * 255, 0, 255).astype(np.uint8)
    colored = cv.applyColorMap(scaled, cv.COLORMAP_JET)
    colored[depth_m == 0] = 0
    return colored


def _save(out_dir: Path, color: np.ndarray, depth_m: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv.imwrite(str(out_dir / "color.png"), color)
    cv.imwrite(str(out_dir / "depth_vis.png"), colorize_depth(depth_m))
    np.save(out_dir / "depth_m.npy", depth_m)
    print(f"Saved color.png, depth_vis.png, depth_m.npy to {out_dir}")


def main() -> None:
    """Connect to the RealSense publisher and show or save frames."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=SERVER_HOSTNAME)
    parser.add_argument("--port", type=int, default=REALSENSE_IMAGE_PORT)
    parser.add_argument(
        "--save-once",
        type=Path,
        metavar="DIR",
        help="Save one color/depth pair into DIR and exit without opening a window.",
    )
    args = parser.parse_args()

    client = RealSenseImageClient(args.host, args.port)
    try:
        while True:
            color, depth_m = client.get_frames()
            if color is None or depth_m is None:
                continue
            if args.save_once is not None:
                _save(args.save_once, color, depth_m)
                return
            cv.imshow(
                "RealSense: color | depth", np.hstack([color, colorize_depth(depth_m)])
            )
            key = cv.waitKey(1) & 0xFF
            if key == ord("s"):
                _save(Path("realsense_capture"), color, depth_m)
            elif key == ord("q"):
                return
    finally:
        client.close()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
