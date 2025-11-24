import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

from models.rankModels.loadFeatures import load_features
from parser import get_season_with_preseason
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
import seaborn as sns
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge, ElasticNet
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

def save_rank_correlation(df_train, year, prefix=""):
    

    num_cols = df_train.select_dtypes(include=['int64', 'float64']).columns

    if 'rank' not in num_cols:
        num_cols = list(num_cols) + ['rank']

    corr = df_train[num_cols].corr()

    corr_rank = corr[['rank']].sort_values('rank', ascending=False)

    csv_path = f"results/corr/{prefix}corr_rank_year_{year}.csv"
    corr_rank.to_csv(csv_path)

    plt.figure(figsize=(6, max(4, len(corr_rank) * 0.25)))
    sns.heatmap(corr_rank, annot=False, cmap="coolwarm", center=0)
    plt.title(f"Correlation with rank (train < year {year})")
    plt.tight_layout()
    png_path = f"results/corr/{prefix}corr_rank_year_{year}.png"
    plt.savefig(png_path)
    plt.close()


def train_and_save_model(df, model=None):
    df = df.copy()
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    drop_cols = ['year', 'tmID', 'confID', 'rank']
    features = [f for f in numerical_features if f not in drop_cols]

    X = df[features]
    y = df['rank']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if model == 'RandomForest':
        est = RandomForestRegressor(n_estimators=500, random_state=42)
    elif model == 'GradientBoosting':
        est = GradientBoostingRegressor(random_state=42)
    elif model == 'LinearRegression':
        est = LinearRegression()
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
        df_conf['predicted_rank'] = model.predict(X_conf)

        df_conf['predicted_rank'] = (
            df_conf['predicted_rank']
            .rank(method='min', ascending=True)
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
    feature_name = "+".join(features) if features else "no_features_"
    prefix = feature_name.replace(" ", "_") + "_"


    for year in range(start_year, end_year + 1):


        seasonData = get_season_with_preseason(year)

        df_all_features = load_features(seasonData, features=features, testYear=year)
        df_all_features.to_csv(f"features_year_{year}_train_test.csv", index=False)



        df_train = df_all_features[df_all_features['year'] < year].copy()
        df_test  = df_all_features[df_all_features['year'] == year].copy()
        if curr:
            save_rank_correlation(df_train, year, prefix=prefix)


        model, scaler, featuresModel = train_and_save_model(df_train,modelType)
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

       
    return overall_accuracy_by_year, accuracy_by_conf_by_year, overall_mae_by_year, mae_by_conf_by_year


def run_models_and_collect_results(df_teams, feature_sets, model_types,
                                   start_year=3, end_year=10):
    all_acc_results = {}   # {(model_type, feature_name): {year: acc}}
    all_mae_results = {}   # {(model_type, feature_name): {year: mae}}

    for feature_list in feature_sets:
        feature_name = "+".join(feature_list) if feature_list else "no_features"

        for model_type in model_types:
            print(f"\n=== FEATURES: {feature_name} | MODEL: {model_type} ===")

            overall_accuracy_by_year, _, overall_mae_by_year, _ = evaluate_accuracy_all_years_v2(
                df_teams=df_teams,
                start_year=start_year,
                end_year=end_year,
                features=feature_list,
                modelType=model_type,
            )

            key = (model_type, feature_name)
            all_acc_results[key] = overall_accuracy_by_year
            all_mae_results[key] = overall_mae_by_year

    return all_acc_results, all_mae_results


def plot_mae_over_years(all_mae_results,
                        title_prefix="MAE (rank)",
                        out_path="results/resultsRanksMae.png"):

    plt.figure(figsize=(10, 6))

    linestyles = ['-', '--', ':']
    markers = ['o', 's', '^']

    for i, ((model_type, feature_name), year_dict) in enumerate(all_mae_results.items()):
        years = sorted(year_dict.keys())
        maes = [year_dict[y] for y in years]

        label = f"{model_type} | {feature_name}"
        ls = linestyles[i % len(linestyles)]
        mk = markers[i % len(markers)]

        plt.plot(years, maes, linestyle=ls, marker=mk, label=label)

    plt.xlabel("Year")
    plt.ylabel("MAE (|rank_real - rank_previsto|)")
    plt.title(f"{title_prefix} by year")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Gráfico MAE guardado em: {out_path}")


def plot_accuracies_over_years(all_results,
                               title_prefix="Accuracy",
                               out_path="results/resultsRanks.png"):

    plt.figure(figsize=(10, 6))

    linestyles = ['-', '--', ':']
    markers = ['o', 's', '^']

    for i, ((model_type, feature_name), year_dict) in enumerate(all_results.items()):
        years = sorted(year_dict.keys())
        accs = [year_dict[y] for y in years]

        label = f"{model_type} | {feature_name}"
        ls = linestyles[i % len(linestyles)]
        mk = markers[i % len(markers)]

        plt.plot(years, accs, linestyle=ls, marker=mk, label=label)

    plt.xlabel("Year")
    plt.ylabel("Exact accuracy")
    plt.title(f"{title_prefix} by year")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Gráfico guardado em: {out_path}")


def notPlotsMain(start_year,end_year,features):
    df_teams = pd.read_csv("dataset/teams.csv")
    overall_accuracy_by_year, accuracy_by_conf_by_year, overall_mae_by_year, mae_by_conf_by_year=evaluate_accuracy_all_years_v2(df_teams, start_year, end_year,features=features, curr=True)  
    print("Overall accuracy by year:", overall_accuracy_by_year)
    print("Accuracy by conference by year:", accuracy_by_conf_by_year)

def mainRank():
    df_teams = pd.read_csv("dataset/teams.csv")
    #["toTheFuture","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach"],
        #["ToThepast","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach"],
    feature_sets = [
       
        #["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach"],
        
        ["ToThepastI","playestatsteam5","numprizeteam","coachStats","sameCoach","playoffStreak","ageplayer"],
        ["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","playoffStreak","ageplayer"],
        
    
       
    ]
    model_types = ["RandomForest","XGBoost","LightGBM"]

    all_acc_results, all_mae_results = run_models_and_collect_results(
        df_teams=df_teams,
        feature_sets=feature_sets,
        model_types=model_types,
        start_year=2,
        end_year=10
    )
    print(all_acc_results)
    plot_accuracies_over_years(
        all_acc_results,
        title_prefix="Conference rank accuracy",
        out_path="results/resultsRanks.png",
    )

    plot_mae_over_years(
    all_mae_results,
    title_prefix="Conference rank MAE",
    out_path="results/resultsRanksMae.png",
)

"""
Base case 
Overall accuracy by year: {2: 0.125, 3: 0.1875, 4: 0.21428571428571427, 5: 0.23076923076923078, 6: 0.3076923076923077, 7: 0.21428571428571427, 8: 0.15384615384615385, 9: 0.21428571428571427, 10: 0.3076923076923077}
Accuracy by conference by year: {2: {'EA': 0.125, 'WE': 0.125}, 3: {'EA': 0.125, 'WE': 0.25}, 4: {'EA': 0.14285714285714285, 'WE': 0.2857142857142857}, 5: {'EA': 0.0, 'WE': 0.42857142857142855}, 6: {'EA': 0.16666666666666666, 'WE': 0.42857142857142855}, 7: {'EA': 0.14285714285714285, 'WE': 0.2857142857142857}, 8: {'EA': 0.16666666666666666, 'WE': 0.14285714285714285}, 9: {'EA': 0.2857142857142857, 'WE': 0.14285714285714285}, 10: {'EA': 0.14285714285714285, 'WE': 0.5}}
"""