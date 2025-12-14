import pandas as pd

from models.rankModels.loadFeatures import load_features
from models.rankModels.plots import plot_accuracies_over_years, plot_mae_over_years, plot_rankcorr_over_years, summarize_mae_specific_years, summarize_rankcorr, summarize_rankcorr_specific_years
from models.rankModels.rankModels import evaluate_accuracy_all_years_v2, predict_ranking_by_conference_with_pipe, train_and_save_model
from parser import get_season_with_preseason
import itertools
import numpy as np
import os

from models.rankModels.modelTuning import global_tune_model


def run_models_and_collect_results(
    df_teams, feature_sets, model_types,
    start_year=3, end_year=10,
    tune=True, n_iter_tune=25
):
    all_acc_results = {}
    all_mae_results = {}
    all_rankcorr_results = {}
    all_best_params_global = {}

    for feature_list in feature_sets:
        feature_name = "+".join(feature_list) if feature_list else "no_features"

        # construir df_all_features_global uma vez por feature_set
        seasonData_global = get_season_with_preseason(end_year)
        df_all_features_global = load_features(
            seasonData_global, features=feature_list, testYear=end_year
        )

        for model_type in model_types:
            print(f"\n=== FEATURES: {feature_name} | MODEL: {model_type} ===")

            if tune:
                featuresModel, best_params_global = global_tune_model(
                df_all_features_global,
                features=feature_list,
                modelType=model_type,
                n_iter_tune=25,
                end_year=end_year,
                tune_n_years=3
            )
                all_best_params_global[(
                    model_type, feature_name)] = best_params_global
            else:
                best_params_global = None
                best_pipe_global = None
                featuresModel = None
         
            (
                overall_accuracy_by_year,
                _,
                overall_mae_by_year,
                _,
                rankcorr_by_year,
            ) = evaluate_accuracy_all_years_v2(
                df_teams=df_teams,
                start_year=start_year,
                end_year=end_year,
                features=feature_list,
                modelType=model_type,
                curr=True,
                tune=False,
                n_iter_tune=n_iter_tune,
                fixed_params=best_params_global,
                featuresModel_global=featuresModel,
                                        )

            key = (model_type, feature_name)
            all_acc_results[key] = overall_accuracy_by_year
            all_mae_results[key] = overall_mae_by_year
            all_rankcorr_results[key] = rankcorr_by_year

    return all_acc_results, all_mae_results, all_rankcorr_results, all_best_params_global


def notPlotsMain(start_year, end_year, features):
    df_teams = pd.read_csv("dataset/teams.csv")
    overall_accuracy_by_year, accuracy_by_conf_by_year, overall_mae_by_year, mae_by_conf_by_year = evaluate_accuracy_all_years_v2(
        df_teams, start_year, end_year, features=features, curr=True)
    print("Overall accuracy by year:", overall_accuracy_by_year)
    print("Accuracy by conference by year:", accuracy_by_conf_by_year)


def mainRank(tune=True):
    df_teams = pd.read_csv("dataset/teams.csv")
    feature_sets = [

     
        ["topPlayerHighVery", "feature_engineeringAgr", 
         "playestatsteam5", "sameCoach", "ageplayer",
         "add_returning_usage_feature", "weighted_win_pct"]

    ]

    model_types = ["XGBoost"]

    (
        all_acc_results,
        all_mae_results,
        all_rankcorr_results,
        all_best_params_global,
    ) = run_models_and_collect_results(
        df_teams=df_teams,
        feature_sets=feature_sets,
        model_types=model_types,
        start_year=3,
        end_year=10,
        tune=tune,
        n_iter_tune=100,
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
    summary_8_9_10 = summarize_rankcorr_specific_years(
        all_rankcorr_results, years_subset=[8, 9, 10]
    )
    summary_mae_8_9_10 = summarize_mae_specific_years(
        all_mae_results, years_subset=[8, 9, 10]
    )

    rows = []
    for (model_type, feat_name), vals in summary.items():
        row = {"model_type": model_type, "feature_set": feat_name}
        row.update(vals)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        "results/summary_rankcorr_global_last3.csv", index=False
    )

    rows = []
    for (model_type, feat_name), vals in summary_8_9_10.items():
        row = {"model_type": model_type, "feature_set": feat_name}
        row.update(vals)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        "results/summary_rankcorr_8_9_10.csv", index=False
    )

    rows = []
    for (model_type, feat_name), vals in summary_mae_8_9_10.items():
        row = {"model_type": model_type, "feature_set": feat_name}
        row.update(vals)
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        "results/summary_mae_8_9_10.csv", index=False
    )

    rows = []
    for (model_type, feat_name), params in all_best_params_global.items():
        row = {
            "model_type": model_type,
            "feature_set": feat_name,
        }
        for k, v in params.items():
            row[k] = v
        rows.append(row)

    if rows:
        df_best = pd.DataFrame(rows)
        df_best.to_csv("results/best_params_global.csv", index=False)


def runYear11R():
    year = 11
    features = ["momentumRank", "numprizeteam", "coachStatsAgr",
                "sameCoach", "ageplayer", "playestatsteam5"],

    modelType = "XGBoost"

    seasonData = get_season_with_preseason(year=11)

    df_all_features = load_features(
        seasonData, features=features, testYear=year).copy()
    df_train = df_all_features[df_all_features['year'] < year].copy()
    df_test = df_all_features[df_all_features['year'] == year].copy()
    best_params, featuresModel = None, None
    pipe, featuresModel_train, _ = train_and_save_model(
        df_train,
        model=modelType
    )
    pipe.fit(df_train[featuresModel_train], df_train["win_pct"])

    predictions = predict_ranking_by_conference_with_pipe(
        df_test, pipe, featuresModel_train
    )

    cols_to_save = ["year", "tmID", "confID", "predicted_rank"]
    predictions[cols_to_save].to_csv("predictions/predictions_year_2025.csv", index=False)  # ✅



def generate_local_neighbour_sets_remove(core, max_remove=3):
    core = list(core)
    neighbour_sets = set()

    for r_rem in range(1, max_remove + 1):
        for removed in itertools.combinations(core, r_rem):
            cand = [f for f in core if f not in removed]

            if len(cand) < 3:
                continue

            if ("coachStatsAgr" in cand) and ("numprizeteam" not in cand):
                continue
            if ("ageplayer" in cand) and ("ageplayer_tuned" in cand):
                continue
            neighbour_sets.add(tuple(cand))

    return [list(s) for s in neighbour_sets]


def generate_local_neighbour_sets(core, all_features, max_remove=2, max_add=2):
    core = list(core)
    all_features = list(all_features)
    extras = [f for f in all_features if f not in core]

    neighbour_sets = set()

    for r_rem in range(0, max_remove + 1):
        for removed in itertools.combinations(core, r_rem):
            base = [f for f in core if f not in removed]

            for r_add in range(0, max_add + 1):
                for added in itertools.combinations(extras, r_add):
                    cand = base + list(added)
                    seen = set()
                    cand_unique = [f for f in cand if not (
                        f in seen or seen.add(f))]

                    if len(cand_unique) < 3:
                        continue

                    if ("coachStatsAgr" in cand_unique) and ("numprizeteam" not in cand_unique):
                        continue

                    if ("ageplayer" in cand_unique) and ("ageplayer_tuned" in cand_unique):
                        continue

                    neighbour_sets.add(tuple(cand_unique))

    return [list(s) for s in neighbour_sets]


def run_feature_combos_single_model_last3years(
    df_teams,
    feature_sets,
    model_type,
    csv_path,
    start_year=3,
    end_year=10,
    tune=True,
    n_iter_tune=25,
):

    eval_years = [8, 9, 10]
    file_exists = os.path.isfile(csv_path)

    for feature_list in feature_sets:
        feature_name = "+".join(feature_list) if feature_list else "no_features"
        print(
            f"\n##### TESTING FEATURE COMBO: {feature_name} ({model_type}) #####")

        acc_res, mae_res, rankcorr_res, best_params = run_models_and_collect_results(
            df_teams=df_teams,
            feature_sets=[feature_list],
            model_types=[model_type],
            start_year=start_year,
            end_year=end_year,
            tune=tune,
            n_iter_tune=n_iter_tune,
        )

        key = (model_type, feature_name)
        if key not in acc_res:
            continue

        acc_by_year = acc_res[key]
        mae_by_year = mae_res[key]
        rankcorr_by_year = rankcorr_res[key]

        def _mean_last3(d, years):
            vals = [d[y] for y in years if y in d]
            return float(np.mean(vals)) if len(vals) > 0 else float("nan")

        mean_acc_last3 = _mean_last3(acc_by_year, eval_years)
        mean_mae_last3 = _mean_last3(mae_by_year, eval_years)
        mean_rankcorr_last3 = _mean_last3(rankcorr_by_year, eval_years)

        bp = best_params.get((model_type, feature_name), None)

        row = {
            "model_type": model_type,
            "feature_name": feature_name,
            "features": ",".join(feature_list),
            "mean_accuracy_last3": mean_acc_last3,
            "mean_mae_last3": mean_mae_last3,
            "mean_rankcorr_last3": mean_rankcorr_last3,
            "start_year": start_year,
            "end_year": end_year,
            "best_params": str(bp) if bp is not None else "",
        }

        df_row = pd.DataFrame([row])
        df_row.to_csv(
            csv_path,
            index=False,
            mode="a" if file_exists else "w",
            header=not file_exists,
        )
        file_exists = True

    results_df = pd.read_csv(csv_path)
    return results_df
