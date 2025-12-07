import pandas as pd
import joblib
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

from models.rankModels.plots import save_rank_correlation




def train_and_save_model(df, model=None):
    df = df.copy()
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    drop_cols = ["win_pct",'year', 'tmID', 'confID', 'rank']
    features = [f for f in numerical_features if f not in drop_cols]
    X = df[features]
    y = df['win_pct']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if model == 'RandomForest':
        est = RandomForestRegressor(n_estimators=500, random_state=42)
    elif model == 'GradientBoosting':
        est = GradientBoostingRegressor(random_state=42)
    elif model == 'LinearRegression':
        est = LinearRegression()
    elif model == 'ElasticNet':
        est = ElasticNet(alpha=0.1, l1_ratio=0.7, random_state=42)
    elif model == 'SVM':
        est = SVR(kernel='rbf', C=1.0)
    elif model == 'KNN':
        est = KNeighborsRegressor(n_neighbors=5)
    elif model == 'XGBoost':
        est = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective='reg:squarederror'
        )
    elif model == 'LightGBM':
        est = LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )
    elif model == 'Stacking':
        estimators = [
            ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
            ('xgb', XGBRegressor(n_estimators=100, random_state=42, objective='reg:squarederror')),
        ]
        est = StackingRegressor(estimators=estimators, final_estimator=GradientBoostingRegressor())
    else:
        raise ValueError(f"Modelo desconhecido: {model}")

    est.fit(X_scaled, y)
    return est, scaler, features


def standandart_prediction(df, df_history, features):
    df_result = df.copy()

    feature_means = df_history.groupby("tmID")[features].mean()
    for f in features:
        df_result[f] = df_result["tmID"].map(feature_means[f])

    df_result[features] = df_result[features].fillna(df_history[features].mean())
    return df_result

def predict_ranking_by_conference(df_test, model, scaler, features):
    df_test_result = pd.DataFrame()

    for conf in df_test['confID'].unique():
        df_conf = df_test[df_test['confID'] == conf].copy()

        X_conf = scaler.transform(df_conf[features])
        df_conf['predicted_rating'] = model.predict(X_conf)

        df_conf['predicted_rank'] = (
            df_conf['predicted_rating']
            .rank(method='min', ascending=False) 
            .astype(int)
        )

        df_test_result = pd.concat([df_test_result, df_conf], ignore_index=True)

    df_test_result = df_test_result.sort_values(
        ["confID", "predicted_rank"]
    ).reset_index(drop=True)

    return df_test_result


import numpy as np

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
        df_conf_actual = df_actual[df_actual[conf_col] == conf].sort_values('rank')
        real_ranks = df_conf_actual[[team_col, 'rank']].set_index(team_col)['rank'].to_dict()

        df_conf_pred = df_predicted[df_predicted[conf_col] == conf].sort_values(rank_col)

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


from scipy.stats import spearmanr

def evaluate_accuracy_all_years_v2(
    df_teams,
    start_year=2,
    end_year=10,
    features=[],
    modelType=None,
    curr=False
    ):

    overall_accuracy_by_year = {}
    accuracy_by_conf_by_year = {}
    mae_by_conf_by_year = {}
    overall_mae_by_year = {}
    rankcorr_by_year = {}  # NOVO

    feature_name = "+".join(features) if features else "no_features_"
    prefix = feature_name.replace(" ", "_") + "_"

    for year in range(start_year, end_year + 1):

        seasonData = get_season_with_preseason(year)
        df_all_features = load_features(seasonData, features=features, testYear=year)

        df_train = df_all_features[df_all_features['year'] < year].copy()
        df_test  = df_all_features[df_all_features['year'] == year].copy()
        if curr:
            if year==10:
                save_rank_correlation(df_train, year, prefix=prefix, target='win_pct')

        if year==10:
            df_test.to_csv(f"features_year_{year}_test.csv", index=False)
            df_train.to_csv(f"features_year_{year}_train.csv", index=False)

        model, scaler, featuresModel = train_and_save_model(df_train, modelType)
        predictions = predict_ranking_by_conference(df_test, model, scaler, featuresModel)

        df_actual = df_teams[df_teams['year'] == year].copy()
        conf_map = {'EA': 0, 'WE': 1}
        df_actual.loc[:, 'confID'] = df_actual['confID'].map(conf_map)

        accuracy_by_conf, overall_accuracy, mae_by_conf, overall_mae = evaluate_exact_accuracy(
            predictions, df_actual
        )

        overall_accuracy_by_year[year] = overall_accuracy
        accuracy_by_conf_by_year[year] = accuracy_by_conf
        overall_mae_by_year[year] = overall_mae

        df_merge = (
            df_actual[['tmID', 'confID', 'rank']]
            .merge(
                predictions[['tmID', 'confID', 'predicted_rank']],
                on=['tmID', 'confID'],
                how='inner'
            )
            .rename(columns={'rank': 'rank_real', 'predicted_rank': 'rank_previsto'})
        )

        if len(df_merge) > 1:
            corr, _ = spearmanr(df_merge['rank_real'], df_merge['rank_previsto'])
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