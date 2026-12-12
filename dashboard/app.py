import os
import streamlit as st
import requests
import pandas as pd
import numpy as np

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="UpliftIQ",
    page_icon="📊",
    layout="wide"
)

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000"
)

DATA_PATHS = {
    "Criteo": "data/processed/criteo_customers.csv",
    "Hillstrom": "data/processed/hillstrom_customers.csv"
}

FEATURE_COLUMNS = {
    "Criteo": [f"f{i}" for i in range(12)],
    "Hillstrom": [
        "recency",
        "history_segment",
        "history",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel"
    ]
}

NUMERIC_COLUMNS = {
    "Criteo": [f"f{i}" for i in range(12)],
    "Hillstrom": [
        "recency",
        "history",
        "mens",
        "womens",
        "newbie"
    ]
}

MODELS = [
    "s_learner",
    "t_learner",
    "x_learner"
]

# ==================================================
# HEADER
# ==================================================

st.title("📊 UpliftIQ")

st.subheader(
    "Customer Treatment Effect & Campaign Optimization"
)

st.write(
    "Identify customers who are most likely to respond "
    "positively to marketing campaigns using uplift modelling."
)

st.divider()

# ==================================================
# BACKEND CONNECTION
# ==================================================

st.subheader("Backend Connection")

try:
    health_response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )
    health_response.raise_for_status()

    health = health_response.json()

    col1, col2, col3 = st.columns(3)

    col1.metric("API Status", health["status"])

    col2.metric(
        "Criteo Model",
        "Loaded" if health["criteo_model_loaded"] else "Not Loaded"
    )

    col3.metric(
        "Hillstrom Model",
        "Loaded" if health["hillstrom_model_loaded"] else "Not Loaded"
    )

except requests.exceptions.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Make sure the Docker container is running."
    )
    st.stop()

st.divider()

# ==================================================
# HELPER FUNCTIONS
# ==================================================

def load_customer_data(dataset, uploaded_file=None):

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv(DATA_PATHS[dataset])

    required_columns = FEATURE_COLUMNS[dataset]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    if df.empty:
        raise ValueError("Customer dataset is empty.")

    for col in NUMERIC_COLUMNS[dataset]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    if df[NUMERIC_COLUMNS[dataset]].isna().any().any():
        raise ValueError(
            "Numeric customer features contain missing or invalid values."
        )

    if not np.isfinite(
        df[NUMERIC_COLUMNS[dataset]].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Numeric customer features contain infinite values."
        )

    categorical_columns = [
        col for col in required_columns
        if col not in NUMERIC_COLUMNS[dataset]
    ]

    for col in categorical_columns:
        if df[col].isna().any():
            raise ValueError(
                f"Categorical feature '{col}' contains missing values."
            )

        df[col] = df[col].astype(str)

    return df


def display_predictions(result):

    predictions = result.get("predictions", [])

    if not predictions:
        st.warning("No predictions were returned.")
        return

    prediction_df = pd.DataFrame(predictions)

    uplift = pd.to_numeric(
        prediction_df["predicted_uplift"],
        errors="coerce"
    )

    if uplift.isna().any() or not np.isfinite(uplift).all():
        st.error("The API returned invalid uplift values.")
        return

    positive_count = int((uplift > 0).sum())

    target_count = int(
        prediction_df["recommendation"]
        .astype(str)
        .str.lower()
        .eq("target")
        .sum()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customers Evaluated",
        len(prediction_df)
    )

    col2.metric(
        "Positive Uplift",
        positive_count
    )

    col3.metric(
        "Average Predicted Uplift",
        f"{uplift.mean() * 100:.4f}%"
    )

    col4.metric(
        "Recommended to Target",
        target_count
    )

    st.write("### Customer-Level Predictions")

    display_df = prediction_df.copy()

    display_df["predicted_uplift"] = uplift * 100

    display_df = display_df.rename(
        columns={
            "customer_id": "Customer ID",
            "predicted_uplift": "Predicted Uplift (%)",
            "recommendation": "Recommendation"
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.write("### Uplift Distribution")

    chart_df = pd.DataFrame({
        "Customer ID": prediction_df["customer_id"],
        "Predicted Uplift (%)": uplift * 100
    })

    st.bar_chart(
        chart_df.set_index("Customer ID")
    )

    st.download_button(
        "Download Prediction Results",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="upliftiq_predictions.csv",
        mime="text/csv"
    )


# ==================================================
# NAVIGATION
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "Customer Predictions",
    "Campaign Optimization",
    "Campaign History"
])

# ==================================================
# TAB 1: CUSTOMER PREDICTIONS
# ==================================================

with tab1:

    st.header("Batch Customer Uplift Prediction")

    dataset = st.selectbox(
        "Select Dataset",
        ["Criteo", "Hillstrom"],
        key="prediction_dataset"
    )

    st.write(
        f"Upload a {dataset} customer CSV or use the prepared sample."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        key="prediction_upload"
    )

    try:

        customers_df = load_customer_data(
            dataset,
            uploaded_file
        )

        st.success(
            f"Dataset loaded successfully: {len(customers_df)} customers"
        )

        st.write("### Customer Dataset Preview")

        st.dataframe(
            customers_df.head(10),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Total customers: {len(customers_df)} | "
            f"Features per customer: {len(FEATURE_COLUMNS[dataset])}"
        )

        model = st.selectbox(
            "Select Uplift Model",
            MODELS,
            format_func=lambda x: x.replace(
                "_", " "
            ).title(),
            key="prediction_model"
        )

        if st.button(
            "Predict Uplift for All Customers",
            type="primary",
            use_container_width=True
        ):

            payload = {
                "model": model,
                "customers": customers_df.to_dict(
                    orient="records"
                )
            }

            endpoint = (
                "/predict/criteo"
                if dataset == "Criteo"
                else "/predict/hillstrom"
            )

            try:

                with st.spinner(
                    f"Predicting uplift for {len(customers_df)} customers..."
                ):

                    response = requests.post(
                        f"{API_URL}{endpoint}",
                        json=payload,
                        timeout=120
                    )

                response.raise_for_status()

                result = response.json()

                st.session_state["prediction_result"] = result
                st.session_state["prediction_dataset_saved"] = dataset

                st.success(
                    f"{dataset} predictions generated successfully!"
                )

            except requests.exceptions.RequestException as error:

                st.error(f"Prediction failed: {error}")

                if getattr(error, "response", None) is not None:
                    st.code(error.response.text)

    except FileNotFoundError:

        st.error(
            f"Sample file not found: {DATA_PATHS[dataset]}"
        )

    except (ValueError, pd.errors.ParserError) as error:

        st.error(f"Dataset error: {error}")

    # Display prediction results
    if "prediction_result" in st.session_state:

        st.divider()
        st.subheader("Prediction Results")

        st.caption(
            f"Dataset: {st.session_state['prediction_dataset_saved']}"
        )

        display_predictions(
            st.session_state["prediction_result"]
        )


# ==================================================
# TAB 2: CAMPAIGN OPTIMIZATION
# ==================================================

with tab2:

    st.header("Campaign Budget Optimization")

    st.write(
        "Select a dataset, uplift model and campaign budget "
        "to identify the customers with the highest predicted uplift."
    )

    campaign_dataset = st.selectbox(
        "Select Campaign Dataset",
        ["Criteo", "Hillstrom"],
        key="campaign_dataset"
    )

    campaign_model = st.selectbox(
        "Select Uplift Model",
        MODELS,
        format_func=lambda x: x.replace(
            "_", " "
        ).title(),
        key="campaign_model"
    )

    budget = st.slider(
        "Campaign Budget (% of Customers)",
        min_value=10,
        max_value=100,
        value=20,
        step=10
    )

    st.write(
        f"Selected campaign budget: **{budget}%**"
    )

    campaign_upload = st.file_uploader(
        "Upload Campaign Customer CSV (optional)",
        type=["csv"],
        key="campaign_upload"
    )

    if st.button(
        "Optimize Campaign",
        type="primary",
        use_container_width=True
    ):

        try:

            campaign_df = load_customer_data(
                campaign_dataset,
                campaign_upload
            )

            payload = {
                "dataset": campaign_dataset,
                "model": campaign_model,
                "budget_percentage": budget,
                "customers": campaign_df.to_dict(
                    orient="records"
                )
            }

            with st.spinner(
                "Predicting uplift and optimizing campaign..."
            ):

                response = requests.post(
                    f"{API_URL}/campaign/optimize",
                    json=payload,
                    timeout=120
                )

            response.raise_for_status()

            campaign_result = response.json()

            st.session_state["campaign_result"] = campaign_result

            st.success(
                "Campaign optimization completed successfully!"
            )

        except FileNotFoundError:

            st.error(
                f"Customer file not found: {DATA_PATHS[campaign_dataset]}"
            )

        except (ValueError, pd.errors.ParserError) as error:

            st.error(f"Dataset error: {error}")

        except requests.exceptions.RequestException as error:

            st.error(f"Campaign optimization failed: {error}")

            if getattr(error, "response", None) is not None:
                st.code(error.response.text)

    # Display optimization results
    if "campaign_result" in st.session_state:

        campaign_result = st.session_state["campaign_result"]

        optimization = campaign_result.get(
            "optimization",
            {}
        )

        if optimization:

            st.divider()
            st.subheader("Campaign Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Customers",
                optimization.get("total_customers", 0)
            )

            col2.metric(
                "Customers Targeted",
                optimization.get("customers_to_target", 0)
            )

            col3.metric(
                "Expected Incremental Visits",
                f"{optimization.get('expected_incremental_visits', 0):.4f}"
            )

            st.write("### Selected Customers")

            targeted_customers = optimization.get(
                "targeted_customers",
                []
            )

            if targeted_customers:

                targeted_df = pd.DataFrame(
                    targeted_customers
                )

                targeted_df["predicted_uplift"] *= 100

                targeted_df = targeted_df.rename(
                    columns={
                        "customer_id": "Customer ID",
                        "rank": "Rank",
                        "predicted_uplift": "Predicted Uplift (%)"
                    }
                )

                st.dataframe(
                    targeted_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Targeted Customers",
                    data=targeted_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="upliftiq_targeted_customers.csv",
                    mime="text/csv"
                )

            else:

                st.warning(
                    "No customers were selected."
                )


# ==================================================
# TAB 3: CAMPAIGN HISTORY
# ==================================================

with tab3:

    st.header("Campaign History")

    history_dataset = st.selectbox(
        "Filter by Dataset",
        ["All", "Criteo", "Hillstrom"],
        key="history_dataset"
    )

    if st.button(
        "Refresh Campaign History",
        use_container_width=True
    ):
        st.session_state["history_refresh"] = True

    try:

        params = {"limit": 100}

        if history_dataset != "All":
            params["dataset"] = history_dataset

        history_response = requests.get(
            f"{API_URL}/campaigns",
            params=params,
            timeout=10
        )

        history_response.raise_for_status()

        history_data = history_response.json()

        campaigns = history_data.get(
            "campaigns",
            []
        )

        st.metric(
            "Campaigns Retrieved",
            history_data.get(
                "total_returned",
                len(campaigns)
            )
        )

        if campaigns:

            history_df = pd.DataFrame(campaigns)

            st.write("### Previous Campaigns")

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "No campaign history available for this dataset."
            )

    except requests.exceptions.RequestException as error:

        st.error(
            f"Unable to retrieve campaign history: {error}"
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "UpliftIQ | Customer Treatment Effect & "
    "Campaign Optimization Platform"
)
