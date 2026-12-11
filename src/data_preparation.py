
from sklift.datasets import fetch_hillstrom


def load_hillstrom_data():
    """
    Load the Hillstrom email marketing dataset.

    Returns:
        X: Customer characteristics (features)
        y: Customer visit outcome
        treatment: Original treatment group assignment
    """

    data = fetch_hillstrom(target_col="visit")

    X = data.data
    y = data.target
    treatment = data.treatment

    return X, y, treatment



def filter_experiment_groups(X, y, treatment):
    """
    Select Mens E-Mail and No E-Mail customers.

    Treatment:
        1 = Mens E-Mail
        0 = No E-Mail

    Returns:
        X_exp, y_exp, T_exp
    """

    mask = treatment.isin(["Mens E-Mail", "No E-Mail"])

    X_exp = X.loc[mask].copy()
    y_exp = y.loc[mask].copy()
    T_exp = treatment.loc[mask].copy()

    T_exp = (T_exp == "Mens E-Mail").astype(int)

    return X_exp, y_exp, T_exp



from sklearn.model_selection import train_test_split


def split_data(X, y, T, random_state=42):
    """
    Split data into training, validation and testing sets.

    Uses stratification based on treatment assignment
    and outcome to preserve their distributions.
    """

    strata = T.astype(str) + "_" + y.astype(str)

    X_train, X_temp, y_train, y_temp, T_train, T_temp = train_test_split(
        X, y, T,
        test_size=0.40,
        random_state=random_state,
        stratify=strata
    )

    temp_strata = T_temp.astype(str) + "_" + y_temp.astype(str)

    X_val, X_test, y_val, y_test, T_val, T_test = train_test_split(
        X_temp, y_temp, T_temp,
        test_size=0.50,
        random_state=random_state,
        stratify=temp_strata
    )

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        T_train, T_val, T_test
    )





from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


def preprocess_features(X_train, X_val, X_test):
    """
    Apply One-Hot Encoding to categorical features.

    Fit the preprocessor on training data only,
    then transform validation and test data.
    """

    categorical_cols = ["history_segment", "zip_code", "channel"]
    numerical_cols = ["recency", "history", "mens", "womens", "newbie"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            ),
            ("numerical", "passthrough", numerical_cols)
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    return (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        preprocessor
    )



def prepare_hillstrom_data(random_state=42):
    """
    Complete data preparation pipeline for Hillstrom.

    Steps:
    1. Load dataset
    2. Filter treatment and control groups
    3. Split into train, validation and test sets
    4. Preprocess features

    Returns all prepared data and the fitted preprocessor.
    """

    # Step 1: Load dataset
    X, y, treatment = load_hillstrom_data()

    # Step 2: Select experiment groups
    X, y, T = filter_experiment_groups(X, y, treatment)

    # Step 3: Split data
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        T_train, T_val, T_test
    ) = split_data(X, y, T, random_state)

    # Step 4: Preprocess features
    (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        preprocessor
    ) = preprocess_features(X_train, X_val, X_test)

    return {
        "X_train": X_train_processed,
        "X_val": X_val_processed,
        "X_test": X_test_processed,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "T_train": T_train,
        "T_val": T_val,
        "T_test": T_test,
        "preprocessor": preprocessor
    }

