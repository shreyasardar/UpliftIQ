
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.database import (
    get_connection,
    initialize_database,
    initialize_campaign_table,
    save_prediction,
    save_campaign
)

from app.campaign_service import optimize_campaign

from app.model_service import (
    load_criteo_models,
    predict_criteo_uplift
)

from app.hillstrom_service import (
    load_hillstrom_models,
    predict_hillstrom_uplift
)


# =====================================================
# GLOBAL MODEL BUNDLES
# =====================================================

criteo_bundle = None
hillstrom_bundle = None


# =====================================================
# APPLICATION LIFESPAN
# =====================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global criteo_bundle, hillstrom_bundle

    initialize_database()
    initialize_campaign_table()


    criteo_bundle = load_criteo_models()
    hillstrom_bundle = load_hillstrom_models()

    print("UpliftIQ backend initialized successfully!")

    yield

    criteo_bundle = None
    hillstrom_bundle = None


app = FastAPI(
    title="UpliftIQ API",
    description="Customer Treatment Effect & Campaign Optimization Platform",
    version="1.0.0",
    lifespan=lifespan
)


# =====================================================
# REQUEST SCHEMAS
# =====================================================

class CriteoCustomer(BaseModel):
    f0: float
    f1: float
    f2: float
    f3: float
    f4: float
    f5: float
    f6: float
    f7: float
    f8: float
    f9: float
    f10: float
    f11: float


class CriteoPredictionRequest(BaseModel):
    model: Literal["s_learner", "t_learner", "x_learner"]
    customers: list[CriteoCustomer]


class HillstromCustomer(BaseModel):
    recency: float
    history: float
    mens: int
    womens: int
    newbie: int
    history_segment: str
    zip_code: str
    channel: str


class HillstromPredictionRequest(BaseModel):
    model: Literal["s_learner", "t_learner", "x_learner"]
    customers: list[HillstromCustomer]


class CampaignOptimizationRequest(BaseModel):
    dataset: Literal["Criteo", "Hillstrom"]
    model: Literal["s_learner", "t_learner", "x_learner"]
    budget_percentage: float = Field(gt=0, le=100)
    customers: list[CriteoCustomer | HillstromCustomer]


# =====================================================
# ROOT AND HEALTH ENDPOINTS
# =====================================================

@app.get("/")
def root():
    return {
        "message": "Welcome to UpliftIQ API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "UpliftIQ",
        "criteo_model_loaded": criteo_bundle is not None,
        "hillstrom_model_loaded": hillstrom_bundle is not None
    }


# =====================================================
# CRITEO PREDICTION
# =====================================================

@app.post("/predict/criteo")
def predict_criteo(request: CriteoPredictionRequest):

    if criteo_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Criteo models are not loaded"
        )

    if not request.customers:
        raise HTTPException(
            status_code=400,
            detail="At least one customer is required"
        )

    try:
        customer_data = [
            customer.model_dump()
            for customer in request.customers
        ]

        predictions = predict_criteo_uplift(
            customer_data,
            request.model,
            criteo_bundle
        )

        results = []

        for index, (customer, score) in enumerate(
            zip(customer_data, predictions)
        ):
            recommendation = (
                "Target" if score > 0 else "Do not target"
            )

            save_prediction(
                dataset="Criteo",
                model=request.model,
                customer_features=customer,
                predicted_uplift=score,
                recommendation=recommendation
            )

            results.append({
                "customer_id": index + 1,
                "predicted_uplift": score,
                "recommendation": recommendation
            })

        return {
            "dataset": "Criteo",
            "model": request.model,
            "total_customers": len(results),
            "predictions": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# =====================================================
# HILLSTROM PREDICTION
# =====================================================

@app.post("/predict/hillstrom")
def predict_hillstrom(request: HillstromPredictionRequest):

    if hillstrom_bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Hillstrom models are not loaded"
        )

    if not request.customers:
        raise HTTPException(
            status_code=400,
            detail="At least one customer is required"
        )

    try:
        customer_data = [
            customer.model_dump()
            for customer in request.customers
        ]

        predictions = predict_hillstrom_uplift(
            customer_data,
            request.model,
            hillstrom_bundle
        )

        results = []

        for index, (customer, score) in enumerate(
            zip(customer_data, predictions)
        ):
            recommendation = (
                "Target" if score > 0 else "Do not target"
            )

            save_prediction(
                dataset="Hillstrom",
                model=request.model,
                customer_features=customer,
                predicted_uplift=score,
                recommendation=recommendation
            )

            results.append({
                "customer_id": index + 1,
                "predicted_uplift": score,
                "recommendation": recommendation
            })

        return {
            "dataset": "Hillstrom",
            "model": request.model,
            "total_customers": len(results),
            "predictions": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# =====================================================
# PREDICTION HISTORY
# =====================================================

@app.get("/predictions")
def get_prediction_history(
    dataset: str | None = None,
    model: str | None = None,
    limit: int = 50
):

    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 500"
        )

    connection = get_connection()

    try:
        query = """
            SELECT
                id,
                dataset,
                model,
                customer_features,
                predicted_uplift,
                recommendation,
                created_at
            FROM prediction_history
            WHERE 1 = 1
        """

        parameters = []

        if dataset:
            query += " AND LOWER(dataset) = LOWER(?)"
            parameters.append(dataset)

        if model:
            query += " AND LOWER(model) = LOWER(?)"
            parameters.append(model)

        query += " ORDER BY id DESC LIMIT ?"
        parameters.append(limit)

        rows = connection.execute(
            query,
            parameters
        ).fetchall()

        return {
            "total_returned": len(rows),
            "predictions": [
                {
                    "id": row[0],
                    "dataset": row[1],
                    "model": row[2],
                    "customer_features": (
                        json.loads(row[3])
                        if isinstance(row[3], str)
                        else row[3]
                    ),
                    "predicted_uplift": row[4],
                    "recommendation": row[5],
                    "created_at": row[6].isoformat()
                }
                for row in rows
            ]
        }

    finally:
        connection.close()


# =====================================================
# CAMPAIGN OPTIMIZATION
# =====================================================

@app.post("/campaign/optimize")
def campaign_optimization(
    request: CampaignOptimizationRequest
):

    if not request.customers:
        raise HTTPException(
            status_code=400,
            detail="At least one customer is required"
        )

    try:
        # Select the appropriate model bundle
        if request.dataset == "Criteo":
            bundle = criteo_bundle

            if bundle is None:
                raise HTTPException(
                    status_code=503,
                    detail="Criteo models are not loaded"
                )

            customer_data = [
    customer.model_dump()
    if isinstance(customer, CriteoCustomer)
    else CriteoCustomer(**customer).model_dump()
    for customer in request.customers
]

            predictions = predict_criteo_uplift(
                customer_data,
                request.model,
                bundle
            )

        else:
            bundle = hillstrom_bundle

            if bundle is None:
                raise HTTPException(
                    status_code=503,
                    detail="Hillstrom models are not loaded"
                )

            customer_data = [
    customer.model_dump()
    if isinstance(customer, HillstromCustomer)
    else HillstromCustomer(**customer).model_dump()
    for customer in request.customers
]

            predictions = predict_hillstrom_uplift(
                customer_data,
                request.model,
                bundle
            )

        # Select customers within campaign budget
        result = optimize_campaign(
            predictions,
            request.budget_percentage
        )

        # Save campaign summary to DuckDB
        save_campaign(
    dataset=request.dataset,
    model=request.model,
    budget_percentage=request.budget_percentage,
    total_customers=result["total_customers"],
    customers_to_target=result["customers_to_target"],
    targeted_customers=result["targeted_customers"],
    expected_incremental_visits=result["expected_incremental_visits"]
)

        # Save all customer predictions
        for customer, score in zip(
            customer_data,
            predictions
        ):
            recommendation = (
                "Target" if score > 0 else "Do not target"
            )

            save_prediction(
                dataset=request.dataset,
                model=request.model,
                customer_features=customer,
                predicted_uplift=score,
                recommendation=recommendation
            )

        return {
            "dataset": request.dataset,
            "model": request.model,
            "optimization": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


    
@app.get("/campaigns")
def get_campaign_history(
    dataset: str | None = None,
    model: str | None = None,
    limit: int = 50
):
    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 500"
        )

    connection = get_connection()

    try:
        query = """
            SELECT
                campaign_id,
                dataset,
                model,
                budget_percentage,
                total_customers,
                customers_to_target,
                targeted_customers,
                expected_incremental_visits,
                created_at
            FROM campaign_history
            WHERE 1 = 1
        """

        parameters = []

        if dataset:
            query += " AND LOWER(dataset) = LOWER(?)"
            parameters.append(dataset)

        if model:
            query += " AND LOWER(model) = LOWER(?)"
            parameters.append(model)

        query += " ORDER BY campaign_id DESC LIMIT ?"
        parameters.append(limit)

        rows = connection.execute(
            query, parameters
        ).fetchall()

        return {
            "total_returned": len(rows),
            "campaigns": [
                {
                    "campaign_id": row[0],
                    "dataset": row[1],
                    "model": row[2],
                    "budget_percentage": row[3],
                    "total_customers": row[4],
                    "customers_to_target": row[5],
                    "targeted_customers": json.loads(row[6]),
                    "expected_incremental_visits": row[7],
                    "created_at": row[8].isoformat()
                }
                for row in rows
            ]
        }

    finally:
        connection.close()

