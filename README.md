# UpliftIQ — Customer Treatment Effect & Campaign Optimization Platform

**UpliftIQ** is an end-to-end machine learning platform that estimates the incremental impact of marketing campaigns on individual customers and optimizes campaign targeting under budget constraints.

Instead of targeting customers based only on their likelihood of purchasing or visiting, UpliftIQ identifies customers who are predicted to change their behavior because of a marketing intervention.

The platform combines uplift modeling, campaign optimization, a FastAPI backend, a Streamlit dashboard, DuckDB persistence, Docker containerization, and automated CI/CD.

---

## Key Features

- **Customer-level uplift prediction:** Estimates the incremental treatment effect for individual customers.
- **Multiple uplift models:** Implements S-Learner, T-Learner, and X-Learner approaches.
- **Two experimental datasets:** Supports Hillstrom and Criteo.
- **Campaign optimization:** Selects customers based on predicted uplift and a specified campaign budget.
- **Model evaluation:** Uses Qini and AUUC metrics to evaluate uplift ranking performance.
- **REST API:** Provides prediction, campaign optimization, health-check, and history endpoints through FastAPI.
- **Interactive dashboard:** Provides customer predictions, campaign optimization, visualizations, and campaign history through Streamlit.
- **Persistent storage:** Stores prediction and campaign history using DuckDB.
- **Containerization:** Runs the backend and dashboard using Docker and Docker Compose.
- **CI/CD:** Uses GitHub Actions to automate backend tests and Docker image builds.

---

## Problem Statement

Traditional marketing campaigns often target customers based on their probability of purchasing or responding.

However, a customer who is likely to purchase without receiving an email may not need that marketing intervention.

Uplift modeling addresses this problem by estimating the additional impact caused by treatment.

The individual treatment effect is represented as:

\[
\tau(x) = P(Y=1 \mid T=1,X=x) -
P(Y=1 \mid T=0,X=x)
\]

Where:

- \(Y\): Customer outcome (visit or no visit).
- \(T\): Treatment indicator (1 = treatment, 0 = control).
- \(X\): Customer characteristics.
- \(\tau(x)\): Predicted incremental treatment effect.

The objective is to identify customers with high predicted positive uplift rather than simply customers with high response probabilities.

---

## System Architecture

```mermaid
flowchart TD
    A[Customer Data] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]

    C --> D[Criteo Model Service]
    C --> E[Hillstrom Model Service]

    D --> F[S / T / X Learners]
    E --> G[S / T / X Learners]

    F --> H[Uplift Predictions]
    G --> H

    H --> I[Campaign Optimization]
    I --> J[Budget-Based Customer Selection]

    C --> K[DuckDB]
    K --> L[Prediction History]
    K --> M[Campaign History]

    N[GitHub Actions] --> O[Automated Tests]
    O --> P[Docker Image Builds]
```

### Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn, LightGBM, Scikit-uplift |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy, Statsmodels |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Database | DuckDB |
| Visualization | Plotly |
| Containerization | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Version Control | Git, GitHub |

---

## Datasets

### 1. Hillstrom Dataset

The Hillstrom dataset contains randomized email marketing experiment data.

For this project, the experiment compares:

- Mens E-Mail treatment group.
- No E-Mail control group.

The Womens E-Mail group is excluded from this experiment.

**Experiment statistics:**

| Metric | Result |
|---|---:|
| Experiment customers | 42,613 |
| Treatment customers | 21,307 |
| Control customers | 21,306 |
| Treatment visit rate | 18.28% |
| Control visit rate | 10.62% |
| Average Treatment Effect | 7.66 percentage points |
| Z-statistic | 22.49 |
| P-value | 5.69 × 10⁻¹¹² |

The experiment demonstrates a statistically significant positive average treatment effect.

### 2. Criteo Uplift Dataset

The Criteo dataset provides randomized advertising treatment data.

A 10% sample was used for model development and evaluation.

**Experiment statistics:**

| Metric | Result |
|---|---:|
| Sample size | Approximately 1.398 million |
| Features | 12 |
| Treatment proportion | Approximately 85% |
| Control proportion | Approximately 15% |
| Outcome rate | 4.70% |
| Average Treatment Effect | 1.0345 percentage points |
| Z-statistic | 22.36 |
| P-value | 9.89 × 10⁻¹¹¹ |

The two datasets have different populations, treatment mechanisms, and outcome distributions. Their model metrics should not be interpreted as directly comparable.

---

## Uplift Modeling Approaches

Three meta-learning approaches are implemented.

### S-Learner

The S-Learner uses a single predictive model with treatment included as an additional input feature.

It estimates treatment and control outcomes by changing the treatment indicator.

\[
\tau(x)=\hat{Y}(x,1)-\hat{Y}(x,0)
\]

### T-Learner

The T-Learner trains two separate models:

- Treatment model: estimates outcomes for treated customers.
- Control model: estimates outcomes for untreated customers.

The difference between their predictions gives the estimated uplift.

### X-Learner

The X-Learner uses separate treatment and control outcome models, estimates treatment effects, and combines effect estimates using a treatment-proportion-based weighting scheme.

---

## Model Evaluation

Models are evaluated using Qini and Area Under the Uplift Curve (AUUC).

### Hillstrom Results

| Model | Test Qini | Test AUUC |
|---|---:|---:|
| S-Learner | 0.01618 | 0.00912 |
| T-Learner | 0.01458 | 0.00834 |
| X-Learner | 0.00099 | 0.00037 |

The S-Learner achieved the strongest test Qini and AUUC among the three models.

### Criteo Results

| Model | Test Qini | Test AUUC |
|---|---:|---:|
| S-Learner | 0.081744 | 0.032131 |
| T-Learner | 0.103956 | 0.040759 |
| X-Learner | 0.073216 | 0.028725 |

The T-Learner achieved the strongest test Qini and AUUC on the Criteo dataset.

These results are dataset-specific. Model selection should also consider validation performance and statistical uncertainty.

---

## Campaign Optimization

UpliftIQ includes a budget-aware campaign optimization module.

The optimizer:

1. Receives customer-level predicted uplift scores.
2. Ranks customers by predicted incremental treatment effect.
3. Selects the highest-uplift customers within the specified budget.
4. Calculates the expected incremental visits from selected customers.
5. Saves campaign results in DuckDB.

For a campaign budget of 20%, the system targets the top 20% of customers ranked by predicted uplift.

The expected incremental visits are calculated as:

\[
\text{Expected Incremental Visits}
=
\sum_{i \in S}\hat{\tau}(x_i)
\]

Where \(S\) is the selected target group.

These values are model-based estimates, not guaranteed actual campaign outcomes.

---

## Backend API

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome endpoint |
| GET | `/health` | Backend and model health status |
| POST | `/predict/criteo` | Predict Criteo customer uplift |
| POST | `/predict/hillstrom` | Predict Hillstrom customer uplift |
| GET | `/predictions` | Retrieve prediction history |
| POST | `/campaign/optimize` | Optimize a marketing campaign |
| GET | `/campaigns` | Retrieve campaign history |

Interactive API documentation is available through Swagger UI at `/docs`.

---

## Dashboard

The Streamlit dashboard provides three primary sections:

**1. Customer Predictions**
- Select Criteo or Hillstrom.
- Upload customer data or use sample data.
- Choose an uplift model.
- Generate customer-level predictions.
- View uplift scores and visualizations.
- Download prediction results.

**2. Campaign Optimization**
- Select dataset and uplift model.
- Set campaign budget percentage.
- Identify customers to target.
- View expected incremental visits.

**3. Campaign History**
- Review previously optimized campaigns.
- Filter campaign records by dataset.
- Inspect saved optimization results.

---

## Project Structure

```text
UpliftIQ/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── database.py
│   ├── campaign_service.py
│   ├── model_service.py
│   └── hillstrom_service.py
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── Trained model bundles (local)
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── Hillstrom analysis and modeling
│   └── Criteo analysis and modeling
│
├── tests/
│   ├── conftest.py
│   └── test_api.py
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── Dockerfile
├── Dockerfile.dashboard
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
└── README.md
```

---

## Running the Project Locally

### Prerequisites

- Python 3.11
- Docker Desktop
- Git

### 1. Clone the repository

```bash
git clone https://github.com/shreyasardar/UpliftIQ.git

cd UpliftIQ
```

### 2. Prepare model artifacts and data

Place the trained model bundles in the expected local `models/` locations and the processed customer CSV files in `data/processed/`.

The trained model artifacts and datasets are intentionally not committed to GitHub.

Ensure that all files referenced by the model-loading services and dashboard are available before starting the application.

### 3. Build and launch with Docker Compose

```bash
docker compose up --build -d
```

### 4. Access the application

| Service | URL |
|---|---|
| Streamlit Dashboard | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger API Documentation | http://localhost:8000/docs |

### 5. Run backend tests

```bash
docker compose exec api pytest tests/test_api.py -v
```

---

## CI/CD Pipeline

UpliftIQ uses GitHub Actions to automate the development workflow.

The pipeline is triggered on pushes and pull requests targeting the `main` branch.

The workflow performs:

1. Repository checkout.
2. Docker Buildx setup.
3. FastAPI Docker image build.
4. Automated backend tests.
5. Streamlit Docker image build.
6. Docker Compose configuration validation.

The current pipeline successfully completes all configured steps.

---

## Limitations and Future Improvements

- Predicted uplift is an estimate, not a guaranteed individual treatment effect.
- Individual customer counterfactual outcomes cannot both be observed in a randomized experiment.
- Positive average treatment effect does not mean every customer benefits.
- Campaign optimization currently uses predicted uplift and a percentage-based budget rather than a complete financial profitability model.
- Additional production monitoring and model drift detection can improve reliability.

Potential future enhancements:

- MLflow experiment tracking.
- Model versioning and monitoring.
- More advanced uplift modeling techniques.
- Financial ROI and campaign cost optimization.
- Authentication and role-based access control.
- Cloud deployment and production monitoring.
- Larger-scale automated integration testing.

---

## Key Takeaway

UpliftIQ demonstrates how causal machine learning concepts can be integrated into a practical software application.

It combines experimental data analysis, treatment-effect estimation, customer targeting, campaign optimization, REST API development, database persistence, interactive visualization, containerization, and CI/CD into one end-to-end project.

---

## Author

**Shreya Sardar**

B.Tech — Artificial Intelligence and Data Science  
Indian Institute of Technology Jodhpur

GitHub: https://github.com/shreyasardar

---

*UpliftIQ — Target customers based on incremental impact, not just predicted response.*
