"""
Background delivery of scan results to the web service (docs/scan-flow.md, Bagian 5).

A daemon thread takes due rows from the ``scan_outbox`` table and POSTs them as
JSON with ``Authorization: Bearer FACE_RESULTS_TOKEN``:
  2xx / 409            -> delivered
  other 4xx            -> failed permanently (logged)
  5xx, timeout, error  -> retried after 2 s, 10 s, 30 s, 2 min, 5 min, then every
                          10 min, until FACE_RESULTS_MAX_AGE_HOURS after the scan
Uses only the standard library (urllib) so no new dependency is needed.
"""

import json
import logging
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Literal, Optional

from ..config import settings
from ..db import outbox as outbox_repo

logger = logging.getLogger(__name__)

RETRY_DELAYS = (2.0, 10.0, 30.0, 120.0, 300.0)
RETRY_DELAY_MAX = 600.0
_LEASE_SECONDS = 60.0     # must exceed the HTTP timeout
_BATCH = 10
_IDLE_POLL_SECONDS = 1.0
_ERROR_BODY_CHARS = 300   # start of the web service's error body kept in last_error

Verdict = Literal["delivered", "rejected", "retry"]


@dataclass(frozen=True)
class SendResult:
    """Outcome of one HTTP attempt."""

    verdict: Verdict
    detail: str


def retry_delay(failed_attempts: int) -> float:
    """Delay before the next try after ``failed_attempts`` (>= 1) failures."""
    if failed_attempts <= len(RETRY_DELAYS):
        return RETRY_DELAYS[max(failed_attempts, 1) - 1]
    return RETRY_DELAY_MAX


def classify_status(code: int) -> Verdict:
    """Map an HTTP status of the web service to what we do with the row."""
    if 200 <= code < 300 or code == 409:
        return "delivered"
    if 400 <= code < 500:
        return "rejected"
    return "retry"


def _error_body(exc: urllib.error.HTTPError) -> str:
    """First part of an error response body on one line ('' if unreadable)."""
    try:
        raw = exc.read(_ERROR_BODY_CHARS * 4)
    except Exception:
        return ""
    text = " ".join(raw.decode("utf-8", errors="replace").split())
    return text[:_ERROR_BODY_CHARS]


def http_send(url: str, token: str, payload: Dict[str, Any], timeout: float) -> SendResult:
    """POST ``payload`` as JSON; never raises. Error details include the response body."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "methics-face",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = resp.status
    except urllib.error.HTTPError as exc:
        body = _error_body(exc)
        detail = f"HTTP {exc.code}: {body}" if body else f"HTTP {exc.code}"
        return SendResult(classify_status(exc.code), detail)
    except Exception as exc:  # timeout, DNS, connection refused, TLS ...
        return SendResult("retry", f"{type(exc).__name__}: {exc}")
    return SendResult(classify_status(code), f"HTTP {code}")


Sender = Callable[[Dict[str, Any]], SendResult]


class DeliveryWorker:
    """Daemon thread that drains the outbox. ``notify()`` wakes it up immediately."""

    def __init__(
        self,
        sender: Sender,
        outbox: Any = outbox_repo,
        max_age_hours: float = 24.0,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._sender = sender
        self._outbox = outbox
        self._max_age_seconds = max_age_hours * 3600.0
        self._now = now
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background thread."""
        self._thread = threading.Thread(target=self._run, name="scan-delivery", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Ask the thread to stop and wait for the current send to finish."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def notify(self) -> None:
        """A new row was enqueued: send it now instead of at the next poll."""
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                handled = self.process_once()
            except Exception:
                logger.exception("Scan delivery loop failed; retrying shortly")
                handled = 0
            if handled == 0:  # nothing due: sleep until notified or the next poll
                self._wake.wait(_IDLE_POLL_SECONDS)
                self._wake.clear()

    def process_once(self) -> int:
        """Send one batch of due rows. Returns how many rows were handled."""
        items = self._outbox.claim_due(_BATCH, _LEASE_SECONDS)
        for item in items:
            if self._stop.is_set():
                break
            self._handle(item)
        return len(items)

    def _handle(self, item: Any) -> None:
        age = (self._now() - item.created_at).total_seconds()
        if age > self._max_age_seconds:
            logger.warning("Scan %s not delivered within %.0f h; giving up",
                           item.scan_id, self._max_age_seconds / 3600)
            self._outbox.mark_failed(item.scan_id, "expired")
            return

        result = self._sender(item.payload)
        if result.verdict == "delivered":
            self._outbox.mark_delivered(item.scan_id)
        elif result.verdict == "rejected":
            logger.error("Web service rejected scan %s (%s); not retrying",
                         item.scan_id, result.detail)
            self._outbox.mark_failed(item.scan_id, result.detail)
        else:
            delay = retry_delay(item.attempts + 1)
            logger.warning("Sending scan %s failed (%s); retry in %.0f s",
                           item.scan_id, result.detail, delay)
            self._outbox.reschedule(item.scan_id, delay, result.detail)


_worker: Optional[DeliveryWorker] = None


def start_worker() -> Optional[DeliveryWorker]:
    """Start the process-wide worker if FACE_RESULTS_URL is set; otherwise None."""
    global _worker
    if not settings.face_results_url:
        logger.warning("FACE_RESULTS_URL is empty: scan results are stored but not sent.")
        return None
    if _worker is None:
        url, token, timeout = (settings.face_results_url, settings.face_results_token,
                               settings.face_results_timeout)
        if not token:
            logger.warning("FACE_RESULTS_TOKEN is empty: the web service will likely reject results.")
        _worker = DeliveryWorker(
            sender=lambda payload: http_send(url, token, payload, timeout),
            max_age_hours=settings.face_results_max_age_hours,
        )
        _worker.start()
        logger.info("Scan result delivery started -> %s", url)
    return _worker


def stop_worker() -> None:
    """Stop the process-wide worker (no-op if it was not started)."""
    global _worker
    if _worker is not None:
        _worker.stop()
        _worker = None


def notify_worker() -> None:
    """Wake the worker after a new result was enqueued (no-op if delivery is off)."""
    if _worker is not None:
        _worker.notify()
