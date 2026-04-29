from __future__ import annotations

from pathlib import Path

import requests

from yolo_helpers import ensure_directory, project_root


SAMPLE_URL = "https://ultralytics.com/images/bus.jpg"


def main() -> None:
    assets_dir = ensure_directory(project_root() / "assets")
    output_path = assets_dir / "sample_bus.jpg"

    response = requests.get(SAMPLE_URL, timeout=30)
    response.raise_for_status()
    output_path.write_bytes(response.content)

    print(f"Sample image saved to: {output_path}")


if __name__ == "__main__":
    main()

