"""
Federal Funds Rate Forecast Model
================================

This module implements a simple Python model to forecast short‑term interest
rates (as a proxy for the federal funds rate) using macroeconomic variables.

The publicly available `statsmodels` dataset ``macrodata`` contains a
collection of quarterly U.S. macroeconomic series from 1959–2009.  It does not
include the federal funds rate directly, but it does contain the 3‑month
Treasury bill rate (``tbilrate``), inflation (``infl``), unemployment rate
(``unemp``), real gross domestic product (``realgdp``), consumption
(``realcons``), investment (``realinv``) and disposable personal income
(``realdpi``).  Short‑term Treasury yields and the federal funds rate are
highly correlated, so ``tbilrate`` serves as a reasonable proxy for the
policy rate in this toy example.

The goal of the model is to estimate the next quarter's short‑term interest
rate given current macro conditions.  We do this by shifting the target
variable one period ahead and fitting a linear regression.  In practice
production models would use a richer set of variables, incorporate more
recent data via APIs (e.g. FRED), and employ more sophisticated
time‑series techniques (e.g. vector autoregressions, state‑space models).
Nevertheless, this example illustrates the basic workflow:

1. Load and inspect the macro dataset.
2. Construct the forecast target by shifting the current interest rate
   forward by one quarter.
3. Select a set of explanatory variables.
4. Fit a linear regression model on the training portion of the data.
5. Evaluate the model on held‑out data and report an RMSE.
6. Compute a forecast for the next quarter based on the most recent
   observation.

Running the script will output model coefficients, the train/test error
statistics and a forecast for the next quarter's rate.  The forecast should
be interpreted as illustrative rather than authoritative.

Example usage::

    python federal_funds_forecast_model.py

"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor


@dataclass
class ForecastResult:
    """Container for the forecast result and model diagnostics.

    Attributes
    ----------
    coefficients : pd.Series
        Estimated coefficients for the linear regression model.  For models
        without explicit coefficients (e.g. tree‑based models), this will be
        ``None``.
    intercept : float
        Intercept of the linear regression model; ``None`` for models that do
        not include an intercept term.
    rmse_train : float
        Root mean squared error on the training split.
    rmse_test : float
        Root mean squared error on the testing split.
    forecast_next : float
        Forecast of the next period's interest rate.
    last_observation_date : pd.Period
        Date corresponding to the last observation used for prediction.
    model_name : str
        Human‑readable name of the fitted model.
    """

    coefficients: Optional[pd.Series]
    intercept: Optional[float]
    rmse_train: float
    rmse_test: float
    forecast_next: float
    last_observation_date: pd.Period
    model_name: str


def load_macro_data() -> pd.DataFrame:
    """Load the `macrodata` dataset from statsmodels and prepare a DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame with quarterly observations and macro variables.
    """
    data = sm.datasets.macrodata.load_pandas().data.copy()
    # The dataset includes year and quarter columns; combine them into a PeriodIndex.
    data['date'] = pd.PeriodIndex(year=data['year'].astype(int), quarter=data['quarter'].astype(int), freq='Q')
    data = data.set_index('date')
    # Drop the original year/quarter columns to avoid confusion
    data = data.drop(columns=['year', 'quarter'])
    return data


def prepare_features(data: pd.DataFrame, horizon: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    """Construct features and target for forecasting the interest rate.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame returned by `load_macro_data()`.
    horizon : int, default 1
        Number of periods ahead to forecast.  A value of 1 corresponds to
        one quarter ahead (approximately three months).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with explanatory variables.
    y : pd.Series
        Target vector containing the forward‑shifted interest rate.
    """
    # Use tbilrate as the proxy for the federal funds rate.
    target = data['tbilrate'].shift(-horizon)
    # Assemble a set of explanatory variables.  We include variables that
    # policymakers typically monitor: inflation, unemployment, real GDP,
    # consumption, investment and disposable income.  Additional variables can
    # be added here as needed.
    features = data[['infl', 'unemp', 'realgdp', 'realcons', 'realinv', 'realdpi']].copy()
    # Remove rows with missing target values (at the end of the sample).
    mask = target.notna()
    return features.loc[mask], target.loc[mask]


def _fit_single_model(
    X: pd.DataFrame,
    y: pd.Series,
    model,
    model_name: str,
    test_size: float = 0.2,
) -> ForecastResult:
    """Fit a regression model and compute diagnostics for a single estimator.

    The function splits the data chronologically (without shuffling) to preserve
    temporal ordering.  It computes RMSE on both training and testing
    segments, and produces a one‑step‑ahead forecast using the most recent
    observation.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    model : object
        A scikit‑learn estimator implementing ``fit`` and ``predict``.
    model_name : str
        Human‑readable name for the model.
    test_size : float, default 0.2
        Fraction of data to allocate to the test split.

    Returns
    -------
    ForecastResult
        Dataclass containing diagnostics and the forecast.
    """
    # Determine train/test split sizes
    n_total = len(X)
    n_test = int(np.ceil(test_size * n_total))
    n_train = n_total - n_test
    X_train, X_test = X.iloc[:n_train], X.iloc[n_train:]
    y_train, y_test = y.iloc[:n_train], y.iloc[n_train:]

    # Fit the model
    model.fit(X_train, y_train)

    # Predict on train and test data
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    rmse_train = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
    rmse_test = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))

    # Forecast next period using the most recent observation
    last_obs = X.iloc[[-1]]
    forecast_next = float(model.predict(last_obs)[0])

    # Determine coefficients and intercept if available
    coefficients = None
    intercept = None
    # Linear regression exposes coef_ and intercept_ attributes
    if hasattr(model, "coef_"):
        coefficients = pd.Series(model.coef_, index=X.columns)
    if hasattr(model, "intercept_"):
        try:
            intercept = float(model.intercept_)
        except Exception:
            intercept = None

    return ForecastResult(
        coefficients=coefficients,
        intercept=intercept,
        rmse_train=rmse_train,
        rmse_test=rmse_test,
        forecast_next=forecast_next,
        last_observation_date=X.index[-1],
        model_name=model_name,
    )


def fit_models(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> list[ForecastResult]:
    """Fit multiple candidate models and return a list of results.

    This helper fits both a linear regression and a random forest regressor
    to the provided data and returns their diagnostics.  Additional models
    can be added here if desired.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float, default 0.2
        Fraction of data to allocate to the test split.

    Returns
    -------
    list[ForecastResult]
        ForecastResult instances for each fitted model.
    """
    results: list[ForecastResult] = []
    # Linear Regression
    lin_reg = LinearRegression()
    results.append(
        _fit_single_model(X, y, lin_reg, model_name="Linear Regression", test_size=test_size)
    )
    # Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    results.append(
        _fit_single_model(X, y, rf, model_name="Random Forest", test_size=test_size)
    )
    # Sort results by test RMSE (ascending)
    results.sort(key=lambda r: r.rmse_test)
    return results


def main():  # pragma: no cover
    warnings.filterwarnings("ignore", category=FutureWarning)
    data = load_macro_data()
    X, y = prepare_features(data, horizon=1)
    results = fit_models(X, y)

    print("Forecast results for candidate models (sorted by test RMSE):")
    for res in results:
        print(f"\nModel: {res.model_name}")
        if res.coefficients is not None:
            print("  Coefficients:")
            for var, coef in res.coefficients.items():
                print(f"    {var}: {coef:.4f}")
            if res.intercept is not None:
                print(f"  Intercept: {res.intercept:.4f}")
        else:
            print("  Coefficients: not applicable (tree‑based model)")
        print(f"  Train RMSE: {res.rmse_train:.3f} percentage points")
        print(f"  Test  RMSE: {res.rmse_test:.3f} percentage points")
        print(
            f"  Forecast for next quarter's short‑term interest rate: "
            f"{res.forecast_next:.2f}% (using data up to {res.last_observation_date})"
        )

    best = results[0]
    print("\nBest model based on test RMSE:")
    print(
        f"  {best.model_name} with test RMSE {best.rmse_test:.3f} and "
        f"forecast {best.forecast_next:.2f}% for the next quarter."
    )


if __name__ == "__main__":
    main()