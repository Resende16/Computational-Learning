import pandas as pd

from models.rankModels.loadFeatures import load_features
from models.rankModels.plots import plot_accuracies_over_years, plot_mae_over_years, plot_rankcorr_over_years, summarize_rankcorr, summarize_rankcorr_specific_years
from models.rankModels.rankModels import evaluate_accuracy_all_years_v2, predict_ranking_by_conference, train_and_save_model
from parser import get_season_with_preseason



def run_models_and_collect_results(df_teams, feature_sets, model_types,
                                   start_year=3, end_year=10):
    all_acc_results = {}      # {(model_type, feature_name): {year: acc}}
    all_mae_results = {}      # {(model_type, feature_name): {year: mae}}
    all_rankcorr_results = {} # {(model_type, feature_name): {year: spearman}}

    for feature_list in feature_sets:
        feature_name = "+".join(feature_list) if feature_list else "no_features"

        for model_type in model_types:
            print(f"\n=== FEATURES: {feature_name} | MODEL: {model_type} ===")

            (overall_accuracy_by_year,
             _,
             overall_mae_by_year,
             _,
             rankcorr_by_year) = evaluate_accuracy_all_years_v2(
                df_teams=df_teams,
                start_year=start_year,
                end_year=end_year,
                features=feature_list,
                modelType=model_type,
                curr=True
            )

            key = (model_type, feature_name)
            all_acc_results[key] = overall_accuracy_by_year
            all_mae_results[key] = overall_mae_by_year
            all_rankcorr_results[key] = rankcorr_by_year  # NOVO

    return all_acc_results, all_mae_results, all_rankcorr_results




def notPlotsMain(start_year,end_year,features):
    df_teams = pd.read_csv("dataset/teams.csv")
    overall_accuracy_by_year, accuracy_by_conf_by_year, overall_mae_by_year, mae_by_conf_by_year=evaluate_accuracy_all_years_v2(df_teams, start_year, end_year,features=features, curr=True)  
    print("Overall accuracy by year:", overall_accuracy_by_year)
    print("Accuracy by conference by year:", accuracy_by_conf_by_year)

def mainRank():
    df_teams = pd.read_csv("dataset/teams.csv")

    feature_sets = [
        ["ToThepastI"],
        ["ToThepastI","feature_engineeringAgr","numprizeteam","coachStatsAgr"],# GOTED
        #["ToThepastI","feature_engineeringAgr","numprizeteam","coachStatsAgr","topPlayerLow"],
        #["ToThepastI","feature_engineeringAgr","numprizeteam","coachStatsAgr","topPlayerHigh"],
        ["ToThepastI","feature_engineeringAgr","numprizeteam","coachStatsAgr","topPlayerHighVery"],
        #["ToThepastI","numprizeteam","coachStatsAgr","topPlayerHighVery","momentumRank"],
 


        #["ToThepastI","momentumRank","topPlayerHighVery","feature_engineering","numprizeteam","coachStats","sameCoach","ageplayer,playoffStreak"],

        #["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","ageplayer","playoffStreak"],
    ]
    model_types = ["XGBoost"]

    all_acc_results, all_mae_results, all_rankcorr_results = run_models_and_collect_results(
        df_teams=df_teams,
        feature_sets=feature_sets,
        model_types=model_types,
        start_year=2,
        end_year=10
    )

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

    plot_rankcorr_over_years(
        all_rankcorr_results,
        title_prefix="Spearman rank corr",
        out_path="results/resultsRanksCorr.png",
    )
    summary = summarize_rankcorr(all_rankcorr_results, last_n_years=3)
    for (model_type, feat_name), vals in summary.items():
        print(model_type, feat_name, vals)
    summary_8_9_10 = summarize_rankcorr_specific_years(all_rankcorr_results, years_subset=[8, 9, 10])
    for key, vals in summary_8_9_10.items():
        print(key, vals)


    

def runYear11R():
    year=11
    features=["ToThepastI","feature_engineering","playestatsteam5","numprizeteam","coachStats","sameCoach","ageplayer"]

    modelType="XGBoost"
    
    seasonData = get_season_with_preseason(year=11)
    
   # seasonData.teams.to_csv(f"features_year_{year}_train_test.csv", index=False)


    df_all_features = load_features(seasonData, features=features, testYear=year)
    df_train = df_all_features[df_all_features['year'] < year].copy()
    df_test  = df_all_features[df_all_features['year'] == year].copy()

    model, scaler, featuresModel = train_and_save_model(df_train,modelType)
    predictions = predict_ranking_by_conference(df_test, model, scaler, featuresModel)
    cols_to_save = ["year", "tmID", "confID", "prev_rank", "predicted_rank"]
    predictions[cols_to_save].to_csv(f"predictions_year_{year}.csv", index=False)
