import numpy as np
from scipy.stats import spearmanr
from pyexpat import model
import pandas as pd
import joblib
from sklearn.metrics import make_scorer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from models.rankModels.loadFeatures import load_features
from parser import get_season_with_preseason
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.svm import SVR

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform


def spearman_scorer(y_true, y_pred):
    if len(y_true) < 2:
        return 0.0
    corr, _ = spearmanr(y_true, y_pred)
    if np.isnan(corr):
        return 0.0
    return corr


spearman_score = make_scorer(spearman_scorer, greater_is_better=True)


def build_pipe_and_param_grid(model):

    # ==========================
    #  XGBoost
    # ==========================
    if model == "XGBoost":
        base_est = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective="reg:squarederror",
        )

        param_dist = {
            "model__n_estimators": randint(450, 550),      # faixa estreita
            "model__max_depth": randint(3, 5),             # perto do default 4
            "model__learning_rate": uniform(0.04, 0.02),  # faixa pequena
            "model__subsample": uniform(0.75, 0.1),       # 0.75-0.85
            "model__colsample_bytree": uniform(0.75, 0.1),  # 0.75-0.85
            "model__min_child_weight": randint(1, 3),
            "model__gamma": uniform(0.0, 0.1),
        }

    # ==========================
    # RandomForest
    # ==========================
    elif model == "RandomForest":
        base_est = RandomForestRegressor(n_estimators=500, random_state=42)
        param_dist = {
            "model__n_estimators": randint(400, 600),
            "model__max_depth": [None, 5, 7, 10],
            "model__min_samples_split": randint(2, 6),
            "model__min_samples_leaf": randint(1, 3),
            "model__max_features": ["auto", "sqrt", 0.6, 0.8],
        }

    # ==========================
    # GradientBoosting
    # ==========================
    elif model == "GradientBoosting":
        base_est = GradientBoostingRegressor(random_state=42)
        param_dist = {
            "model__n_estimators": randint(200, 400),
            "model__max_depth": randint(2, 4),
            "model__learning_rate": uniform(0.03, 0.05),
        }

    # ==========================
    # LinearRegression
    # ==========================
    elif model == "LinearRegression":
        base_est = LinearRegression()
        param_dist = None

    # ==========================
    # ElasticNet
    # ==========================
    elif model == "ElasticNet":
        base_est = ElasticNet(alpha=0.1, l1_ratio=0.7, random_state=42)
        param_dist = {
            "model__alpha": [0.05, 0.07, 0.1, 0.12],
            "model__l1_ratio": [0.5, 0.7, 0.9],
        }

    # ==========================
    # SVM
    # ==========================
    elif model == "SVM":
        base_est = SVR(kernel="rbf", C=1.0)
        param_dist = {
            "model__C": uniform(0.5, 1.5),
            "model__gamma": uniform(0.01, 0.05),
        }

    # ==========================
    # LightGBM
    # ==========================
    elif model == "LightGBM":
        base_est = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        param_dist = {
            "model__n_estimators": randint(450, 550),
            "model__learning_rate": uniform(0.04, 0.02),
            "model__num_leaves": randint(25, 40),
            "model__subsample": uniform(0.75, 0.1),
            "model__colsample_bytree": uniform(0.75, 0.1),
            "model__min_child_samples": randint(5, 15),
        }

    # ==========================
    # CatBoost
    # ==========================
    elif model == "CatBoost":
        base_est = CatBoostRegressor(
            depth=6,
            learning_rate=0.03,
            iterations=600,
            l2_leaf_reg=7,
            loss_function="RMSE",
            random_state=42,
            verbose=False,
        )
        param_dist = {
            "model__depth": randint(5, 7),
            "model__learning_rate": uniform(0.025, 0.03),
            "model__iterations": randint(500, 700),
            "model__l2_leaf_reg": uniform(5.0, 8.0),
        }

    else:
        raise ValueError(f"Modelo desconhecido: {model}")

    # pipeline
    pipe = Pipeline([("model", base_est)])

    return pipe, base_est, param_dist


def train_and_save_model(
    df,
    model=None,

):
    df = df.copy()

    numerical_features = df.select_dtypes(
        include=["int64", "float64"]).columns.tolist()
    drop_cols = ["win_pct", "year", "tmID", "confID", "rank"]
    features = [f for f in numerical_features if f not in drop_cols]

    X = df[features].values
    y = df["win_pct"].values
    pipe, _, _ = build_pipe_and_param_grid(model)

    pipe.fit(X, y)
    return pipe, features, None


def standandart_prediction(df, df_history, features):
    df_result = df.copy()

    feature_means = df_history.groupby("tmID")[features].mean()
    for f in features:
        df_result[f] = df_result["tmID"].map(feature_means[f])

    df_result[features] = df_result[features].fillna(
        df_history[features].mean())
    return df_result


def predict_ranking_by_conference_with_pipe(df_test, pipe, features):
    df_test_result = pd.DataFrame()

    for conf in df_test["confID"].unique():
        df_conf = df_test[df_test["confID"] == conf].copy()

        X_conf = df_conf[features].values
        df_conf["predicted_rating"] = pipe.predict(X_conf)

        df_conf["predicted_rank"] = df_conf["predicted_rating"].rank(
            method="first", ascending=False
        ).astype(int)

        df_test_result = pd.concat(
            [df_test_result, df_conf], ignore_index=True)

    df_test_result = df_test_result.sort_values(
        ["confID", "predicted_rank"]
    ).reset_index(drop=True)

    return df_test_result


def evaluate_exact_accuracy(df_predicted, df_actual,
                            conf_col='confID', team_col='tmID', rank_col='predicted_rank'):

    results = {}          # accuracy exata
    mae_results = {}      # MAE por conferência

    total_correct = 0
    total_teams = 0
    abs_errors = []

    for conf in df_actual[conf_col].unique():
        df_conf_actual = df_actual[df_actual[conf_col]
                                   == conf].sort_values('rank')
        real_ranks = df_conf_actual[[team_col, 'rank']].set_index(team_col)[
            'rank'].to_dict()

        df_conf_pred = df_predicted[df_predicted[conf_col] == conf].sort_values(
            rank_col)

        correct = 0
        conf_abs_errors = []

        for _, row in df_conf_pred.iterrows():
            team = row[team_col]
            pred_rank = row[rank_col]
            if team in real_ranks:
                real_rank = real_ranks[team]
                if real_rank == pred_rank:
                    correct += 1
                conf_abs_errors.append(abs(real_rank - pred_rank))
                abs_errors.append(abs(real_rank - pred_rank))

        n_teams = len(df_conf_pred)
        accuracy = correct / n_teams if n_teams > 0 else 0
        mae_conf = np.mean(conf_abs_errors) if conf_abs_errors else 0

        results[conf] = accuracy
        mae_results[conf] = mae_conf

        total_correct += correct
        total_teams += n_teams

        df_merge = (
            df_conf_actual[[team_col, conf_col, 'rank']]
            .merge(
                df_conf_pred[[team_col, conf_col, rank_col]],
                on=[team_col, conf_col],
                how='left'
            )
            .rename(columns={'rank': 'rank_real', rank_col: 'rank_previsto'})
            .sort_values('rank_real')
        )

        print(f"\nConferência {conf} - real vs previsto:")
        print(df_merge)

    overall_accuracy = total_correct / total_teams if total_teams > 0 else 0
    overall_mae = np.mean(abs_errors) if abs_errors else 0

    return results, overall_accuracy, mae_results, overall_mae


def train_pipe_with_global_params(df_train, modelType, featuresModel, best_params_global):
    pipe, _, _ = build_pipe_and_param_grid(modelType)
    if best_params_global is not None:
        pipe.set_params(**best_params_global)
    pipe.fit(df_train[featuresModel].values, df_train["win_pct"].values)
    return pipe


def evaluate_accuracy_all_years_v2(
    df_teams,
    start_year=2,
    end_year=10,
    features=None,
    modelType=None,
    curr=False,
    tune=True,
    n_iter_tune=25,
    fixed_params=None,
    pipe=None,
    featuresModel_global=None,
):
    if features is None:
        features = []

    overall_accuracy_by_year = {}
    accuracy_by_conf_by_year = {}
    mae_by_conf_by_year = {}
    overall_mae_by_year = {}
    rankcorr_by_year = {}

    for year in range(start_year, end_year + 1):

        seasonData = get_season_with_preseason(year)
        df_all = load_features(
            seasonData, features=features, testYear=year).copy()

        df_train = df_all[df_all["year"] < year].copy()
        df_test = df_all[df_all["year"] == year].copy()
        if featuresModel_global is None:
            numerical_features = df_train.select_dtypes(
                include=["int64", "float64"]).columns.tolist()
            drop_cols = ["win_pct", "year", "tmID", "confID", "rank"]
            featuresModel_train = [
                f for f in numerical_features if f not in drop_cols]
        else:
            featuresModel_train = featuresModel_global

        pipe = train_pipe_with_global_params(
            df_train, modelType, featuresModel_train, fixed_params)

        predictions = predict_ranking_by_conference_with_pipe(
            df_test, pipe, featuresModel_train
        )

        df_actual = df_teams[df_teams["year"] == year].copy()
        df_actual.loc[:, "confID"] = df_actual["confID"].map(
            {"EA": 0, "WE": 1})

        acc_conf, acc_total, mae_conf, mae_total = evaluate_exact_accuracy(
            predictions, df_actual
        )

        overall_accuracy_by_year[year] = acc_total
        accuracy_by_conf_by_year[year] = acc_conf
        mae_by_conf_by_year[year] = mae_conf
        overall_mae_by_year[year] = mae_total

        df_merge = df_actual.merge(
            predictions[["tmID", "confID", "predicted_rank"]],
            on=["tmID", "confID"],
            how="inner",
        )

        if len(df_merge) > 1:
            corr, _ = spearmanr(df_merge["rank"], df_merge["predicted_rank"])
            rankcorr_by_year[year] = corr
        else:
            rankcorr_by_year[year] = 0.0

    return (
        overall_accuracy_by_year,
        accuracy_by_conf_by_year,
        overall_mae_by_year,
        mae_by_conf_by_year,
        rankcorr_by_year,
    )
