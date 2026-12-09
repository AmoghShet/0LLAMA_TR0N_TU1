from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config, store
from .app import AresApp


def main() -> None:
    parser = argparse.ArgumentParser(prog="ares", description="ARES: a local-model harness.")
    parser.add_argument("--workspace", default=".", help="folder ARES may work in (default: here)")
    parser.add_argument("--base-url", default=config.DEFAULT_BASE_URL, help="Ollama address")
    parser.add_argument("--model", default=None, help="module to start with")
    args = parser.parse_args()
    workspace = Path(args.workspace).expanduser().resolve(strict=True)
    try:
        app = AresApp(
            paths=store.Paths.from_environment(), base_url=args.base_url,
            workspace=workspace, model=args.model,
        )
    except store.StateError as error:
        sys.exit(f"ARES cannot start: {error}")
    app.run()


if __name__ == "__main__":
    main()
