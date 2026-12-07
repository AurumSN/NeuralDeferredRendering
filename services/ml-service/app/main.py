import logging
from pathlib import Path

from .api import create_app
from .config import load_config
from .storage_client import StorageClient

cfg = load_config()

Path(cfg["log_file"]).parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(cfg["log_file"]), logging.StreamHandler()],
)

log = logging.getLogger(cfg["service_name"])

app = create_app(cfg, log, StorageClient(cfg["storage_url"]))
