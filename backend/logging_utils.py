from __future__ import annotations

import logging
import uuid
from typing import Any, Dict


def get_logger(name: str = "mediintel") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def new_request_id() -> str:
    return uuid.uuid4().hex


def log_request(logger: logging.Logger, request_id: str, request: Any) -> None:
    try:
        method = getattr(request, "method", "")
        path = getattr(request.url, "path", "") if getattr(request, "url", None) else ""
        client_ip = getattr(getattr(request, "client", None), "host", "") if request else ""
        logger.info(f"[{request_id}] request {method} {path} ip={client_ip}")
    except Exception:
        logger.info(f"[{request_id}] request meta unavailable")


def log_response(logger: logging.Logger, request_id: str, status_code: int, extra: Dict[str, Any] | None = None) -> None:
    extra = extra or {}
    try:
        detail = " ".join([f"{k}={v}" for k, v in extra.items() if v is not None])
        if detail:
            logger.info(f"[{request_id}] response {status_code} {detail}")
        else:
            logger.info(f"[{request_id}] response {status_code}")
    except Exception:
        logger.info(f"[{request_id}] response {status_code}")
