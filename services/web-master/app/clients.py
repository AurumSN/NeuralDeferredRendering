import logging
import threading
import time

import httpx
from fastapi import HTTPException

from .config import load_config

log = logging.getLogger("web-master")

_cfg = load_config()
_transport = None
_clients = {}
_lock = threading.Lock()


def _client(service):
    with _lock:
        client = _clients.get(service)

        if client is None:
            http = _cfg.get("http", {})
            timeout = httpx.Timeout(
                float(http.get("read_timeout_sec", 30)),
                connect=float(http.get("connect_timeout_sec", 3)),
            )
            client = httpx.Client(base_url=_cfg["services"][service], timeout=timeout, transport=_transport)
            _clients[service] = client

    return client


def option(section, key, default):
    return _cfg.get(section, {}).get(key, default)


def detail(response):
    try:
        return str(response.json()["detail"])
    except Exception:
        return response.text[:200]


def request(service, method, path, **kwargs):
    attempts = 3 if method == "GET" else 1

    for attempt in range(1, attempts + 1):
        try:
            r = _client(service).request(method, path, **kwargs)
            break
        except httpx.TimeoutException:
            log.warning("%s %s %s: timeout", service, method, path)
            raise HTTPException(504, f"{service}: timeout")
        except httpx.HTTPError as e:
            log.warning("%s %s %s: %s (attempt %d/%d)", service, method, path, type(e).__name__, attempt, attempts)

            if attempt == attempts:
                raise HTTPException(502, f"{service}: unreachable ({type(e).__name__})")

            time.sleep(0.3 * attempt)

    if r.status_code >= 500:
        log.warning("%s %s %s -> %d", service, method, path, r.status_code)
        raise HTTPException(502, f"{service}: upstream error {r.status_code}: {detail(r)}")

    return r
