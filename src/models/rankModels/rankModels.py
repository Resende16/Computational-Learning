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
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from models.rankModels.plots import save_rank_correlation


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


def global_tune_model(df_all_features, features, modelType="CatBoost", n_iter_tune=50,
                      tune_start_year=5, tune_end_year=9):

    df_tune = df_all_features[
        df_all_features["year"].between(tune_start_year, tune_end_year)
    ].copy()

    best_pipe, featuresModel, best_params = train_and_save_model(
        df_tune,
        model=modelType,
        tune=True,
        n_iter=n_iter_tune,
    )
    return best_params, featuresModel


def train_and_save_model(df, model=None, tune=False, n_iter=20):
    df = df.copy()
    numerical_features = df.select_dtypes(
        include=["int64", "float64"]).columns.tolist()
    drop_cols = ["win_pct", "year", "tmID", "confID", "rank"]
    features = [f for f in numerical_features if f not in drop_cols]

    X = df[features].values
    y = df["win_pct"].values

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
    elif model == "RandomForest":
        base_est = RandomForestRegressor(n_estimators=500, random_state=42)
    elif model == "GradientBoosting":
        base_est = GradientBoostingRegressor(random_state=42)
    elif model == "LinearRegression":
        base_est = LinearRegression()
    elif model == "ElasticNet":
        base_est = ElasticNet(alpha=0.1, l1_ratio=0.7, random_state=42)
    elif model == "SVM":
        base_est = SVR(kernel="rbf", C=1.0)
    elif model == "KNN":
        base_est = KNeighborsRegressor(n_neighbors=5)
    elif model == "LightGBM":
        base_est = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
    #phine tuned
    elif model == "CatBoost":
        base_est = CatBoostRegressor(
            depth=4,
            learning_rate=0.04159052145404558,
            iterations=626,
            l2_leaf_reg=9.351022210595545,
            loss_function="RMSE",
            random_state=42,
            verbose=False,
        )

    else:
        raise ValueError(f"Modelo desconhecido: {model}")

    # só vale a pena escalar para modelos lineares / SVM / KNN
    if model in ["LinearRegression", "ElasticNet", "SVM", "KNN"]:
        steps = [("scaler", StandardScaler()), ("model", base_est)]
    else:
        steps = [("model", base_est)]

    pipe = Pipeline(steps=steps)

    param_dist = None

    # XGBoost
    if tune and model == "XGBoost":
        param_dist = {
            "model__n_estimators": randint(300, 1000),
            "model__max_depth": randint(3, 8),
            "model__learning_rate": uniform(0.01, 0.15),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__min_child_weight": randint(1, 10),
            "model__gamma": uniform(0.0, 0.5),
        }

    # RandomForest
    elif tune and model == "RandomForest":
        param_dist = {
            "model__n_estimators": randint(300, 1000),
            "model__max_depth": [None, 5, 10, 15],
            "model__min_samples_split": randint(2, 10),
            "model__min_samples_leaf": randint(1, 5),
            "model__max_features": ["auto", "sqrt", 0.5, 0.8],
        }

    # ElasticNet
    elif tune and model == "ElasticNet":
        param_dist = {
            "model__alpha": uniform(0.0001, 1.0),
            "model__l1_ratio": uniform(0.0, 1.0),
        }

    # LightGBM
    elif tune and model == "LightGBM":
        param_dist = {
            "model__n_estimators": randint(300, 1000),
            "model__learning_rate": uniform(0.01, 0.15),
            "model__num_leaves": randint(15, 63),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.6, 0.4),
            "model__min_child_samples": randint(5, 30),
        }

    elif tune and model == "CatBoost":
        param_dist = {
            "model__depth": randint(4, 7),
            "model__learning_rate": uniform(0.01, 0.08),
            "model__iterations": randint(300, 800),
            "model__l2_leaf_reg": uniform(3.0, 15.0),
        }



    if tune and param_dist is not None:
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring=spearman_score,  # agora otimiza Spearman
            cv=3,
            n_jobs=-1,
            random_state=42,
            verbose=0,
        )
        search.fit(X, y)
        best_pipe = search.best_estimator_
        return best_pipe, features, search.best_params_

    else:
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
    """
    - percentagem de acertos exatos por conferência
    - média de acertos exatos geral
    - MAE de rank por conferência
    - MAE global
    """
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

        # print tabela real vs previsto se quiseres manter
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
def evaluate_accuracy_all_years_v2(
    df_teams,
    start_year=2,
    end_year=10,
    features=None,
    modelType=None,
    curr=False,
    tune=True,
    n_iter_tune=25,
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
            seasonData,
            features=features,
            testYear=year,
        ).copy()

        df_train = df_all[df_all["year"] < year].copy()
        df_test = df_all[df_all["year"] == year].copy()

        if curr and year == end_year:
            save_rank_correlation(df_train, year, prefix="", target="win_pct")

        if tune:
            df_tune = df_train[df_train["year"] < (year - 1)].copy()

            if len(df_tune) < 20:
                print("Poucos dados para tuning, modelo padrão será usado.")
                best_params, featuresModel = None, None
            else:
                best_params, featuresModel = global_tune_model(
                    df_tune,
                    features=features,
                    modelType=modelType,
                    n_iter_tune=n_iter_tune,
                    tune_start_year=df_tune["year"].min(),
                    tune_end_year=df_tune["year"].max(),
                )
        else:
            best_params, featuresModel = None, None

        pipe, featuresModel_train, _ = train_and_save_model(
            df_train,
            model=modelType,
            tune=False,
            n_iter=n_iter_tune,
        )

        if best_params is not None:
            pipe.set_params(**best_params)

        pipe.fit(df_train[featuresModel_train], df_train["win_pct"])

        predictions = predict_ranking_by_conference_with_pipe(
            df_test, pipe, featuresModel_train
        )

        df_actual = df_teams[df_teams["year"] == year].copy()
        df_actual.loc[:, "confID"] = df_actual["confID"].map({"EA": 0, "WE": 1})

        acc_conf, acc_total, mae_conf, mae_total = evaluate_exact_accuracy(
            predictions, df_actual
        )

        overall_accuracy_by_year[year] = acc_total
        accuracy_by_conf_by_year[year] = acc_conf
        mae_by_conf_by_year[year] = mae_conf
        overall_mae_by_year[year] = mae_total

        df_merge = (
            df_actual[["tmID", "confID", "rank"]]
            .merge(
                predictions[["tmID", "confID", "predicted_rank"]],
                on=["tmID", "confID"],
                how="inner",
            )
            .rename(columns={"rank": "rank_real", "predicted_rank": "rank_previsto"})
        )

        if len(df_merge) > 1:
            corr, _ = spearmanr(df_merge["rank_real"], df_merge["rank_previsto"])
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



"""
Base case 
Overall accuracy by year: {2: 0.125, 3: 0.1875, 4: 0.21428571428571427, 5: 0.23076923076923078, 6: 0.3076923076923077, 7: 0.21428571428571427, 8: 0.15384615384615385, 9: 0.21428571428571427, 10: 0.3076923076923077}
Accuracy by conference by year: {2: {'EA': 0.125, 'WE': 0.125}, 3: {'EA': 0.125, 'WE': 0.25}, 4: {'EA': 0.14285714285714285, 'WE': 0.2857142857142857}, 5: {'EA': 0.0, 'WE': 0.42857142857142855}, 6: {'EA': 0.16666666666666666, 'WE': 0.42857142857142855}, 7: {'EA': 0.14285714285714285, 'WE': 0.2857142857142857}, 8: {'EA': 0.16666666666666666, 'WE': 0.14285714285714285}, 9: {'EA': 0.2857142857142857, 'WE': 0.14285714285714285}, 10: {'EA': 0.14285714285714285, 'WE': 0.5}}
"""



