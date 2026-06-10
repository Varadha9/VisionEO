"""
AWS IoT Greengrass Alert Publisher — VisionEO Edge Component.
Publishes high-severity analysis results to AWS IoT Core when internet is available.
Runs as a background thread — non-blocking, does not affect inference latency.
"""

import json
import os
import threading
import time
from datetime import datetime, timezone

from loguru import logger

ALERT_KEYWORDS = {"flood", "inundation", "drought", "fire", "deforestation", "cyclone"}


def _is_alert(answer: str) -> bool:
    return any(kw in answer.lower() for kw in ALERT_KEYWORDS)


def _has_internet() -> bool:
    try:
        import httpx
        httpx.get("https://aws.amazon.com", timeout=3.0)
        return True
    except Exception:
        return False


class GreengrassAlertPublisher:
    """
    Publishes VisionEO alert summaries to AWS IoT Core via Greengrass IPC.
    Falls back silently if Greengrass SDK is not available.
    """

    def __init__(self):
        self.device_id = os.getenv("GREENGRASS_DEVICE_ID", "visioneo-edge-001")
        self.topic = f"visioneo/alerts/{self.device_id}"
        self.enabled = os.getenv("ENABLE_CLOUD_SYNC", "false").lower() == "true"
        self._client = None
        self._queue: list[dict] = []
        self._lock = threading.Lock()

        if self.enabled:
            self._init_client()
            self._start_flush_thread()

    def _init_client(self):
        try:
            import awsiot.greengrasscoreipc as ggcoreipc
            self._client = ggcoreipc.connect()
            logger.info("Greengrass IPC client connected.")
        except Exception as e:
            logger.warning(f"Greengrass SDK unavailable: {e}. Cloud sync disabled.")
            self.enabled = False

    def _start_flush_thread(self):
        t = threading.Thread(target=self._flush_loop, daemon=True)
        t.start()

    def _flush_loop(self):
        while True:
            time.sleep(30)
            if self._queue and _has_internet():
                self._flush()

    def _flush(self):
        with self._lock:
            pending = self._queue[:]
            self._queue.clear()

        for alert in pending:
            self._publish(alert)

    def _publish(self, payload: dict):
        if not self._client:
            return
        try:
            from awsiot.greengrasscoreipc.model import (
                PublishToIoTCoreRequest,
                QOS,
            )
            request = PublishToIoTCoreRequest(
                topic_name=self.topic,
                qos=QOS.AT_LEAST_ONCE,
                payload=json.dumps(payload).encode(),
            )
            op = self._client.new_publish_to_iot_core()
            op.activate(request)
            op.get_response().result(timeout=5.0)
            logger.info(f"Alert published to {self.topic}: {payload['alert_id']}")
        except Exception as e:
            logger.warning(f"Failed to publish alert: {e}")

    def maybe_publish(self, session_id: str, image_id: str, question: str, answer: str):
        """Queue an alert if the answer contains alert-worthy content."""
        if not self.enabled or not _is_alert(answer):
            return

        payload = {
            "alert_id": f"{session_id[:8]}-{int(time.time())}",
            "device_id": self.device_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image_id": image_id,
            "question": question,
            "answer": answer,
            "alert_level": "HIGH",
        }
        with self._lock:
            self._queue.append(payload)
        logger.debug(f"Alert queued for sync: {payload['alert_id']}")


# Singleton
_publisher: GreengrassAlertPublisher | None = None


def get_publisher() -> GreengrassAlertPublisher:
    global _publisher
    if _publisher is None:
        _publisher = GreengrassAlertPublisher()
    return _publisher
