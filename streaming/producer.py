"""
Kafka producer for sample Home Credit application payloads.
"""

from __future__ import annotations

import json
import logging
import random
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

TOPIC = "loan_applications"
BOOTSTRAP = "localhost:9092"


def sample_application() -> dict:
    return {
        "application_id": f"APP-{random.randint(100000, 999999)}",
        "AMT_INCOME_TOTAL": round(random.uniform(45_000, 300_000), 2),
        "AMT_CREDIT": round(random.uniform(100_000, 1_200_000), 2),
        "AMT_ANNUITY": round(random.uniform(8_000, 60_000), 2),
        "AMT_GOODS_PRICE": round(random.uniform(90_000, 1_100_000), 2),
        "DAYS_BIRTH": -random.randint(21 * 365, 70 * 365),
        "DAYS_EMPLOYED": -random.randint(30, 30 * 365),
        "DAYS_REGISTRATION": -random.randint(30, 30 * 365),
        "DAYS_ID_PUBLISH": -random.randint(30, 20 * 365),
        "EXT_SOURCE_2": round(random.random(), 6),
        "EXT_SOURCE_3": round(random.random(), 6),
    }


def run():
    try:
        from kafka import KafkaProducer
    except ImportError:
        logger.error("kafka-python not installed. Run: pip install kafka-python")
        return

    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda value: json.dumps(value).encode("utf-8"),
        compression_type="gzip",
    )
    sent = 0
    try:
        while True:
            payload = sample_application()
            producer.send(TOPIC, payload)
            sent += 1
            logger.info("[%s] Published %s", sent, payload["application_id"])
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Stopped after %s applications.", sent)
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    run()
