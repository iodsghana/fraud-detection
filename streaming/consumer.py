"""
Kafka consumer for application fraud/risk decisions.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

INPUT_TOPIC = "loan_applications"
OUTPUT_TOPIC = "application_decisions"
GROUP_ID = "application-fraud-risk-group"
BOOTSTRAP = "localhost:9092"


def run():
    try:
        from kafka import KafkaConsumer, KafkaProducer
    except ImportError:
        logger.error("kafka-python not installed. Run: pip install kafka-python")
        return

    from predict import predict

    consumer = KafkaConsumer(
        INPUT_TOPIC,
        bootstrap_servers=BOOTSTRAP,
        group_id=GROUP_ID,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda value: json.loads(value.decode("utf-8")),
    )
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        compression_type="gzip",
    )

    processed = 0
    try:
        for message in consumer:
            application = message.value
            app_id = application.get("application_id", "UNKNOWN")
            try:
                result = predict(application)
                output = {"application_id": app_id, **result, "kafka_offset": message.offset}
                producer.send(OUTPUT_TOPIC, output)
                processed += 1
                logger.info("[%s] %s -> %s", processed, app_id, result["decision"])
            except Exception as exc:
                logger.error("Scoring failed for %s: %s", app_id, exc)
    except KeyboardInterrupt:
        logger.info("Stopped after %s applications.", processed)
    finally:
        consumer.close()
        producer.flush()
        producer.close()


if __name__ == "__main__":
    run()
