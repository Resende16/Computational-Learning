from scipy.stats import spearmanr
from sklearn.metrics import make_scorer
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from models.rankModels.rankModels import build_pipe_and_param_grid
import numpy as np

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from scipy.stats import randint, uniform
from sklearn.metrics import make_scorer
import numpy as np
from scipy.stats import spearmanr
from copy import deepcopy

# Função Spearman para usar como scorer
def spearman_scorer(y_true, y_pred):
    if len(y_true) < 2:
        return 0.0
    corr, _ = spearmanr(y_true, y_pred)
    if np.isnan(corr):
        return 0.0
    return corr

spearman_score = make_scorer(spearman_scorer, greater_is_better=True)

def global_tune_model(
    df_all_features,
    features,
    modelType="CatBoost",
    n_iter_tune=25,
    end_year=10,
    tune_n_years=3  
):
    tune_start_year = end_year - tune_n_years
    tune_end_year = end_year - 1

    df_tune = df_all_features[
        df_all_features["year"].between(tune_start_year, tune_end_year)
    ].copy()

    numerical_features = df_tune.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()
    drop_cols = ["win_pct", "year", "tmID", "confID", "rank"]
    featuresModel = [f for f in numerical_features if f not in drop_cols]

    X = df_tune[featuresModel].values
    y = df_tune["win_pct"].values

    pipe, _, param_dist = build_pipe_and_param_grid(modelType)

    tscv = TimeSeriesSplit(n_splits=tune_n_years)

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=n_iter_tune,
        scoring=spearman_score,
        cv=tscv,
        n_jobs=-1,
        random_state=42,
        verbose=0,
        refit=False, 
    )
    search.fit(X, y)

    best_params_global = search.best_params_

    return featuresModel, best_params_global

