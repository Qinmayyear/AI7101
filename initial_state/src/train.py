"""Training, cross-validation, and evaluation helpers.

Example contents:
- MODELS dictionary defining model pipelines and grids for hyperparameter tuning.
- `train_model(...)` to run CV and return the fitted search object.
- `evaluate(...)` to compute metrics on a holdout set.
"""

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def define_SLR_model():
    param_grid = {
        "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
        "model__l1_ratio": [0.0, 0.5, 1.0],
    }
    model = ElasticNet(max_iter=1000)

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )

    return pipe, param_grid


def define_Poly_model():
    param_grid = {
        "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
        "model__l1_ratio": [0.0, 0.5, 1.0],
    }
    model = ElasticNet(max_iter=1000)

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )

    return pipe, param_grid


def define_kNN_model():
    param_grid = {
        "model__n_neighbors": [2, 5, 10, 20, 50],
        "model__p": [1, 2],
    }

    model = KNeighborsRegressor()

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )

    return pipe, param_grid


def train_model(X_train, y_train, pipe, param_grid, seed=48):
    """Run GridSearchCV to train and tune the pipeline."""
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)

    gscv = GridSearchCV(
        pipe,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )

    gscv.fit(X_train, y_train)
    return gscv


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return y_pred, rmse, mae, r2
