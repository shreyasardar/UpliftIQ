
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

def initialize_campaign_table():
    connection = get_connection()

    try:
        connection.execute("""
            CREATE SEQUENCE IF NOT EXISTS campaign_id_seq
            START 1
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS campaign_history (
                campaign_id BIGINT PRIMARY KEY,
                dataset VARCHAR NOT NULL,
                model VARCHAR NOT NULL,
                budget_percentage DOUBLE NOT NULL,
                total_customers INTEGER NOT NULL,
                customers_to_target INTEGER NOT NULL,
                targeted_customers JSON NOT NULL,
                expected_incremental_visits DOUBLE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        print("Campaign history table initialized!")

    finally:
        connection.close()


def save_campaign(
    dataset,
    model,
    budget_percentage,
    total_customers,
    customers_to_target,
    targeted_customers,
    expected_incremental_visits
):
    connection = get_connection()

    try:
        connection.execute("""
            INSERT INTO campaign_history (
                campaign_id,
                dataset,
                model,
                budget_percentage,
                total_customers,
                customers_to_target,
                targeted_customers,
                expected_incremental_visits
            )
            VALUES (
                nextval('campaign_id_seq'),
                ?, ?, ?, ?, ?, ?, ?
            )
        """, [
            dataset,
            model,
            budget_percentage,
            total_customers,
            customers_to_target,
            targeted_customers if isinstance(targeted_customers, str)
            else json.dumps(targeted_customers),
            float(expected_incremental_visits)
        ])

    finally:
        connection.close()
