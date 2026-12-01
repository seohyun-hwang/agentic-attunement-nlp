import logging

import uvicorn

from .config import load_settings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = load_settings()
    print(f"Frame of Mind backend is running at http://{settings.host}:{settings.port}")
    uvicorn.run("attunement.server:app", host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
