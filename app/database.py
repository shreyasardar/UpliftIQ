
import duckdb
import json
from pathlib import Path


DATABASE_PATH = Path("data/upliftiq.duckdb")


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DATABASE_PATH))


def initialize_database():
    connection = get_connection()

    try:
        # Create a sequence for unique prediction IDs
        connection.execute("""
            CREATE SEQUENCE IF NOT EXISTS prediction_id_seq
            START 1
        """)

        # Create prediction history table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id BIGINT PRIMARY KEY,
                dataset VARCHAR NOT NULL,
                model VARCHAR NOT NULL,
                customer_features JSON NOT NULL,
                predicted_uplift DOUBLE NOT NULL,
                recommendation VARCHAR NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        print("DuckDB initialized successfully!")

    finally:
        connection.close()


def save_prediction(
    dataset,
    model,
    customer_features,
    predicted_uplift,
    recommendation
):
    connection = get_connection()

    try:
        connection.execute("""
            INSERT INTO prediction_history (
                id,
                dataset,
                model,
                customer_features,
                predicted_uplift,
                recommendation
            )
            VALUES (
                nextval('prediction_id_seq'),
                ?, ?, ?, ?, ?
            )
        """, [
            dataset,
            model,
            json.dumps(customer_features),
            float(predicted_uplift),
            recommendation
        ])

    finally:
        connection.close()
