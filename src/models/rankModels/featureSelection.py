import pandas as pd
from models.rankModels.run import  run_feature_combos_single_model_last3years, run_feature_combos_single_model_last3yearsz
import itertools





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


def test1():

   ALL_FEATURE_KEYS = [
        "momentumRank",
        "ageplayer",
        "topPlayerHighVery",
        "feature_engineeringAgr",
        "playestatsteam5",
        "playestatsteam7",
        "playestatsteam15",
        "numprizeteam",
        "coachStatsAgr",
        "sameCoach",
        "momentomRank_tuned",
        "ageplayer_tuned",
        "year_preseason_rating",
        "newPlayersRatio",
        "add_returning_usage_feature",
    ]

   CORE_FEATURE_SET = [
        "momentumRank",
        "numprizeteam",
        "coachStatsAgr",
        "sameCoach",
        "ageplayer",
        "playestatsteam5",
    ]

   model_type = "XGBoost"
   df_teams = pd.read_csv("dataset/teams.csv")

   neighbour_sets = generate_local_neighbour_sets(
      core=CORE_FEATURE_SET,
      all_features=ALL_FEATURE_KEYS,
      max_remove=2,
      max_add=2,
   )

   results_df = run_feature_combos_single_model_last3years(
        df_teams=df_teams,
        feature_sets=neighbour_sets,
        model_type=model_type,
        csv_path="feature_combo_results_last4_xgb.csv",
        start_year=3,
        end_year=10,
        tune=False,
        n_iter_tune=25,
    )

   return results_df


def test2():
   model_type = "XGBoost"
   df_teams = pd.read_csv("dataset/teams.csv")

   CORE_FEATURE_SET = [
      "momentumRank","topPlayerHighVery", 
      "feature_engineeringAgr",
      "playestatsteam5", "playestatsteam15",
      "numprizeteam",
      "sameCoach", "ageplayer_tuned",
      "ageplayer", "newPlayersRatio", 
      "add_returning_usage_feature", 
      "weighted_win_pct"
]

   neighbour_sets = generate_local_neighbour_sets_remove(
        core=CORE_FEATURE_SET,
        max_remove=5,
    )

   results_df = run_feature_combos_single_model_last3years(
        df_teams=df_teams,
        feature_sets=neighbour_sets,
        model_type=model_type,
        csv_path="feature_combo_results_last3_xgb.csv",
        start_year=8,
        end_year=10,
        tune=False,
        n_iter_tune=25,
    )

   return results_df
