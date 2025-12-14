# awardsp.py
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    accuracy_score
)

from processData.processCoaches import (
    cleanCoach,
    get_past_coach_stats,
    add_coach_total_experience_prev,
    getCoachAwards,
    add_coach_playoff_progress_prev
)

from parser import get_historical_data, get_season_with_preseason
from processData.processAward import cleanAwards
from processData.processDataPlayer_team import (
    get_past_player_stats,
    getNumAwardsPlayer,
    applyAge
)
from processData.processDataTeams import cleanTeams


# Data Class para testar com o Dataset de Teste

import os
from dataclasses import dataclass

@dataclass
class HistoricalDataSimple:
    players_teams: pd.DataFrame
    players: pd.DataFrame
    teams: pd.DataFrame
    coaches: pd.DataFrame
    awards: pd.DataFrame

def load_professor_season11() -> HistoricalDataSimple:
    here = os.path.dirname(os.path.abspath(__file__))
    base_path = os.path.join(here, "..", "dataset", "season_11")

    players_teams_11 = pd.read_csv(os.path.join(base_path, "players_teams.csv"))
    teams_11 = pd.read_csv(os.path.join(base_path, "teams.csv"))
    coaches_11 = pd.read_csv(os.path.join(base_path, "coaches.csv"))

    hist = get_historical_data(10)

    players_teams = pd.concat([hist.players_teams, players_teams_11], ignore_index=True)
    teams = pd.concat([hist.teams, teams_11], ignore_index=True)
    coaches = pd.concat([hist.coaches, coaches_11], ignore_index=True)

    return HistoricalDataSimple(
        players_teams=players_teams,
        players=hist.players,
        teams=teams,
        coaches=coaches,
        awards=hist.awards,
    )



class AwardsPersonalizedModel:

    # mapa de features específicas por prémio
    FEATURE_MAP = {
        "Most Valuable Player": [
            "points_per_game_z", "efficiency_z", "assists_per_game_z",
            "rebounds_per_game_z", "wins_z", "minutes_per_game_z",
            "fg_pct_z", "true_shooting_z", "num_award_last_z"
        ],
        "Defensive Player of the Year": [
            "blocks_per_game_z", "steals_per_game_z", "dRebounds_per_game_z",
            "def_rating_z", "PF_z", "minutes_per_game_z", "num_award_last_z"
        ],
        "Sixth Woman of the Year": [
            "points_per_game_z", "bench_ratio_z", "efficiency_z",
            "minutes_per_game_z", "GS_per_GP_z", "wins_z"
        ],
        "Most Improved Player": [
            "points_per_game_delta_z", "efficiency_delta_z",
            "minutes_per_game_delta_z", "rebounds_per_game_delta_z",
            "assists_per_game_delta_z", "wins_delta_z",
            "points_per_game_z", "minutes_per_game_z"
        ],
        "WNBA Finals Most Valuable Player": [
            "points_per_game_z", "efficiency_z", "minutes_per_game_z",
            "assists_per_game_z", "rebounds_per_game_z", "wins_z",
            "num_award_last_z"
        ],
        "All-Star Game Most Valuable Player": [
            "points_per_game_z", "efficiency_z", "minutes_per_game_z",
            "wins_z", "true_shooting_z", "num_award_last_z"
        ],
        "Kim Perrot Sportsmanship Award": [
            "PF_z", "turnovers_z", "assists_per_game_z",
            "minutes_per_game_z", "years_in_league_z",
            "turnovers_per_minute_z", "assist_to_turnover_z"
        ],
        "Rookie of the Year": [
            "points_per_game_z", "efficiency_z", "age_z", "minutes_per_game_z"
        ],
        "WNBA All-Decade Team": [
            "GP_career_z", "points_per_game_career_z",
            "efficiency_career_z", "num_awards_career_z"
        ],
        "WNBA All Decade Team Honorable Mention": [
            "GP_career_z", "points_per_game_career_z",
            "efficiency_career_z", "num_awards_career_z"
        ],
        "Coach of the Year": [
            "team_win_pct_z",
            "team_win_delta_z",
            "coach_total_games_prev",
            "team_playoff_progress_z"
        ],
    }

    AWARDS = list(FEATURE_MAP.keys())

    MODEL_CANDIDATES = {
        "lr": lambda: LogisticRegression(
            max_iter=500,
            C=0.5,
            class_weight="balanced",
            solver="lbfgs"
        ),
        "rf": lambda: RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42
        ),
        "gb": lambda: GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            random_state=42
        ),
        "histgb": lambda: HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=10,
            random_state=42
        ),
        "svm": lambda: LinearSVC(
            C=0.5,
            class_weight="balanced",
            max_iter=5000
        ),
    }

    def __init__(self, historical_data=None, max_year: int = 11):
        if historical_data is None:
            historical_data = get_historical_data(max_year)
        self.historical_data = historical_data
        self.df: pd.DataFrame | None = None
        self.awards: pd.DataFrame | None = None
        self.teams_df: pd.DataFrame | None = None

        # aqui será guardado o melhor modelo por prémio depois de avaliar
        self.best_model_type_by_award: dict[str, str] = {}

    def _identify_rookies_for_year(self, year: int) -> set:
        # Jogadores que jogaram até o ano anterior
        players_before = set(
            self.df[self.df["year"] < year]["playerID"].unique()
        )
        
        # Jogadores que jogam no ano atual
        players_current = set(
            self.df[self.df["year"] == year]["playerID"].unique()
        )
        
        # Rookies = jogadores no ano atual que NÃO jogaram antes
        rookies = players_current - players_before
        
        return rookies


    def load_and_engineer(self):
        hist = self.historical_data

        awards = cleanAwards(hist.awards.copy())
        teams_df = cleanTeams(hist.teams.copy())
        players_teams = hist.players_teams.copy()
        players_raw = hist.players.copy()
        coaches = hist.coaches.copy()

        coaches = cleanCoach(coaches)
        coaches = get_past_coach_stats(coaches)
        coaches = add_coach_total_experience_prev(coaches)
        coaches = getCoachAwards(coaches, awards)
        coaches = add_coach_playoff_progress_prev(coaches, teams_df)

        players_teams = get_past_player_stats(players_teams, players_raw)
        players_teams = applyAge(players_teams, players_raw)
        players_teams = getNumAwardsPlayer(players_teams, awards)

        df = players_teams.copy()

        # stats por jogo
        df["points_per_game"] = np.where(df["GP"] > 0, df["points"] / df["GP"], 0.0)
        df["rebounds_per_game"] = np.where(df["GP"] > 0, df["rebounds"] / df["GP"], 0.0)
        df["assists_per_game"] = np.where(df["GP"] > 0, df["assists"] / df["GP"], 0.0)
        df["steals_per_game"] = np.where(df["GP"] > 0, df["steals"] / df["GP"], 0.0)
        df["blocks_per_game"] = np.where(df["GP"] > 0, df["blocks"] / df["GP"], 0.0)
        df["dRebounds_per_game"] = np.where(df["GP"] > 0, df["dRebounds"] / df["GP"], 0.0)
        df["minutes_per_game"] = np.where(df["GP"] > 0, df["minutes"] / df["GP"], 0.0)

        df["bench_ratio"] = 1 - np.where(df["GS"] > 0, df["GS"] / df["GP"], 0.0)
        df["GS_per_GP"] = np.where(df["GP"] > 0, df["GS"] / df["GP"], 0.0)

        df["fg_pct"] = np.where(
            df["fgAttempted"] > 0, df["fgMade"] / df["fgAttempted"], 0.0
        )
        df["true_shooting"] = np.where(
            (df["fgAttempted"] + 0.44 * df["ftAttempted"]) > 0,
            df["points"] / (2 * (df["fgAttempted"] + 0.44 * df["ftAttempted"])),
            0.0,
        )

        # info de equipas (wins, def_rating)
        teams_basic = teams_df[["year", "tmID", "won", "GP"]].rename(
            columns={"won": "team_won", "GP": "team_GP"}
        )
        df = df.merge(teams_basic, on=["year", "tmID"], how="left")
        df["wins"] = df["team_won"].fillna(0.0)

        if "def_rating" in teams_df.columns:
            teamdef = teams_df[["year", "tmID", "def_rating"]]
            df = df.merge(teamdef, on=["year", "tmID"], how="left")
        else:
            df["def_rating"] = 0.0

        # eficiência “box-score”
        df["efficiency"] = (
            df["points"]
            + df["rebounds"]
            + df["assists"]
            + df["steals"]
            + df["blocks"]
            - df["turnovers"]
        ) / (df["GP"] + 1e-8)

        # deltas ano-a-ano (MIP)
        for base in [
            "points_per_game",
            "efficiency",
            "minutes_per_game",
            "rebounds_per_game",
            "assists_per_game",
        ]:
            df[f"{base}_delta"] = (
                df.groupby("playerID")[base].diff().fillna(0.0)
            )

        # delta de wins da equipa (para MIP/COY)
        df["wins_delta"] = df.groupby("tmID")["wins"].diff().fillna(0.0)

        # z-scores por ano
        z_cols = [
            "points_per_game",
            "efficiency",
            "assists_per_game",
            "rebounds_per_game",
            "blocks_per_game",
            "steals_per_game",
            "minutes_per_game",
            "dRebounds_per_game",
            "fg_pct",
            "true_shooting",
            "points_per_game_delta",
            "efficiency_delta",
            "minutes_per_game_delta",
            "rebounds_per_game_delta",
            "assists_per_game_delta",
            "bench_ratio",
            "GS_per_GP",
            "wins",
            "wins_delta",
            "def_rating",
        ]

        coach_z_cols = [
            "coach_career_win_pct",
            "coach_prev_year_win_pct",
            "coach_years_exp",
            "coach_total_games_prev"
        ]

        for col in z_cols:
            df[f"{col}_z"] = df.groupby("year")[col].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )

        for col in coach_z_cols:
            if col in coaches.columns:
                coaches[f"{col}_z"] = coaches.groupby("year")[col].transform(
                    lambda x: (x - x.mean()) / (x.std() + 1e-8)
                )

        teams_df["team_win_pct"] = np.where(
            teams_df["GP"] > 0,
            teams_df["won"] / teams_df["GP"],
            0.0
        )

        teams_df["team_win_pct_z"] = teams_df.groupby("year")["team_win_pct"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        teams_df["team_win_delta"] = teams_df.groupby("tmID")["team_win_pct"].diff().fillna(0)

        teams_df["team_win_delta_z"] = teams_df.groupby("year")["team_win_delta"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        teams_df["team_playoff_progress_z"] = teams_df.groupby("year")["playoff_progress"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )


        # experiência / idade / disciplina
        min_yr = df.groupby("playerID")["year"].transform("min")
        df["years_in_league"] = df["year"] - min_yr + 1
        df["years_in_league_z"] = df.groupby("year")["years_in_league"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        df["age_z"] = df.groupby("year")["age"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        df["PF_z"] = df.groupby("year")["PF"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        df["turnovers_z"] = df.groupby("year")["turnovers"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        # métricas de comportamento (Sportsmanship)
        df["turnovers_per_minute"] = df["turnovers"] / (df["minutes"] + 1e-8)
        df["turnovers_per_minute_z"] = df.groupby("year")[
            "turnovers_per_minute"
        ].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))

        df["assist_to_turnover"] = df["assists"] / (df["turnovers"] + 1e-8)
        df["assist_to_turnover_z"] = df.groupby("year")[
            "assist_to_turnover"
        ].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))

        # histórico de prémios recentes
        if "num_award_last" in df.columns:
            df["num_award_last_z"] = df.groupby("year")["num_award_last"].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
        else:
            df["num_award_last_z"] = 0.0

        # agregados de carreira (All-Decade, HM)
        career_agg = df.groupby("playerID").agg(
            GP_career=("GP", "sum"),
            points_per_game_career=("points_per_game", "mean"),
            efficiency_career=("efficiency", "mean"),
            num_awards_career=("num_awards", "sum")
            if "num_awards" in df.columns
            else ("GP", "sum"),
        ).reset_index()

        df = df.merge(career_agg, on="playerID", how="left")

        # normalizar também estes
        for col in [
            "GP_career",
            "points_per_game_career",
            "efficiency_career",
            "num_awards_career",
        ]:
            df[f"{col}_z"] = (df[col] - df[col].mean()) / (df[col].std() + 1e-8)

        coaches_model_df = coaches.merge(
            teams_df[
                [
                    "tmID", "year",
                    "team_win_pct_z",
                    "team_win_delta_z",
                    "team_playoff_progress_z"
                ]
            ],
            on=["tmID", "year"],
            how="left"
        )

        # guardar
        self.df = df
        self.df_coaches = coaches_model_df
        self.awards = awards
        self.teams_df = teams_df


    def _label_award_for_df(self, award: str, df_year: pd.DataFrame) -> pd.Series:
        winners = self.awards[
            (self.awards["award"] == award)
            & (self.awards["year"] == df_year["year"].iloc[0])
        ]["playerID"].unique()
        return df_year["playerID"].isin(winners).astype(int)
    

    def _label_coach_award(self, df_year):
        if df_year.empty:
            return pd.Series([], dtype=int)

        year_val = df_year["year"].iloc[0]
        winners = self.awards[
            (self.awards["award"] == "Coach of the Year")
            & (self.awards["year"] == year_val)
        ]["playerID"].unique()

        return df_year["coachID"].isin(winners).astype(int)


    def _apply_award_specific_filters(self, award: str, df_year: pd.DataFrame) -> pd.DataFrame:
        """Aplica filtros lógicos por prémio (rookie, bench, etc.)."""

        if award == "WNBA Finals Most Valuable Player":
            max_wins = df_year["wins"].max()
            teams_sorted = (
                df_year[["tmID", "wins"]]
                .drop_duplicates()
                .sort_values("wins", ascending=False)
            )
            top_teams = teams_sorted["tmID"].head(2).tolist()
            df_year = df_year[df_year["tmID"].isin(top_teams)]

        if award == "Sixth Woman of the Year":
            df_year = df_year[df_year["bench_ratio"] > 0.5]

        if award == "All-Star Game Most Valuable Player":
            df_year = df_year[df_year["minutes_per_game"] > 10]
            top_k = 30
            df_year = df_year.sort_values("points_per_game_z", ascending=False).head(top_k)

        if award == "Most Improved Player":
            df_year = df_year[df_year["years_in_league"] >= 2]
            med_prev_pts = df_year.groupby("playerID")["points_per_game"].shift(1).median()
            df_year = df_year[df_year["points_per_game_z"] < df_year["points_per_game_z"].quantile(0.9)]

        if award == "Kim Perrot Sportsmanship Award":
            pf_q75 = df_year["PF"].quantile(0.75)
            tov_q75 = df_year["turnovers"].quantile(0.75)
            df_year = df_year[(df_year["PF"] <= pf_q75) & (df_year["turnovers"] <= tov_q75)]

        if award == "Rookie of the Year":
            if df_year.empty:
                return df_year
                
            year_val = df_year["year"].iloc[0]
            true_rookies = self._identify_rookies_for_year(year_val)
            
            df_year = df_year[df_year["playerID"].isin(true_rookies)]

        if award in ["WNBA All-Decade Team", "WNBA All Decade Team Honorable Mention"]:
            med_gp_career = df_year["GP_career"].median()
            df_year = df_year[df_year["GP_career"] >= med_gp_career]
            med_awards = df_year["num_awards_career"].median()
            df_year = df_year[df_year["num_awards_career"] >= med_awards]

        return df_year


    def _build_model(self, model_type: str):
        return self.MODEL_CANDIDATES[model_type]()

    def _train_test_one_split(
        self,
        award: str,
        model_type: str,
        train_years: list[int],
        test_year: int,
    ):
        feats = self.FEATURE_MAP[award]

        train = self.df[self.df["year"].isin(train_years)].copy()
        test = self.df[self.df["year"] == test_year].copy()

        train = self._apply_award_specific_filters(award, train)
        test = self._apply_award_specific_filters(award, test)

        if train.empty or test.empty:
            return None

        y_train = self.awards[
            (self.awards["award"] == award) & (self.awards["year"].isin(train_years))
        ]
        train["is_winner"] = train.apply(
            lambda row: int(
                (row["playerID"] in y_train[y_train["year"] == row["year"]]["playerID"].values)
            ),
            axis=1,
        )

        y_test = self._label_award_for_df(award, test)

        if train["is_winner"].sum() == 0 or len(train["is_winner"].unique()) < 2:
            return None
        if len(y_test) == 0:
            return None

        avail_feats = [f for f in feats if f in train.columns and f in test.columns]
        if not avail_feats:
            return None

        X_train = train[avail_feats].fillna(0.0).values
        y_train_arr = train["is_winner"].values
        X_test = test[avail_feats].fillna(0.0).values
        y_test_arr = y_test.values

        model = self._build_model(model_type)
        model.fit(X_train, y_train_arr)

        try:
            probs = model.predict_proba(X_test)[:, 1]
        except Exception:
            scores_raw = model.decision_function(X_test).astype(float)
            denom = np.ptp(scores_raw)  
            if denom == 0:
                probs = np.full_like(scores_raw, 0.5, dtype=float)
            else:
                probs = (scores_raw - scores_raw.min()) / (denom + 1e-8)

        preds_bin = (probs >= 0.5).astype(int)

        precision = precision_score(y_test_arr, preds_bin, zero_division=0)
        recall = recall_score(y_test_arr, preds_bin, zero_division=0)
        f1 = f1_score(y_test_arr, preds_bin, zero_division=0)
        try:
            if len(np.unique(y_test_arr)) < 2:
                roc = 0.5   # baseline neutro
            else:
                roc = roc_auc_score(y_test_arr, probs)
        except Exception:
            roc = 0.5

        idx_max = int(np.argmax(probs))
        top1_player = test.iloc[idx_max]["playerID"]
        true_winners = self.awards[
            (self.awards["award"] == award) & (self.awards["year"] == test_year)
        ]["playerID"].values
        acc_winner = 1.0 if len(true_winners) > 0 and top1_player in true_winners else 0.0

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc": roc,
            "acc_winner": acc_winner,
        }


    def _train_test_coach_award(self, model_type, train_years, test_year):
        feats = self.FEATURE_MAP["Coach of the Year"]
        train = self.df_coaches[self.df_coaches["year"].isin(train_years)].copy()
        test = self.df_coaches[self.df_coaches["year"] == test_year].copy()

        if train.empty or test.empty:
            return None

        train["is_winner"] = self._label_coach_award(train)
        y_test = self._label_coach_award(test)

        avail_feats = [f for f in feats if f in train.columns and f in test.columns]
        if not avail_feats:
            return None

        X_train = train[avail_feats].fillna(0).values
        y_train = train["is_winner"].values
        X_test = test[avail_feats].fillna(0).values
        y_test_arr = y_test.values

        if X_test.shape[0] == 0 or X_train.shape[0] == 0:
            return None

        model = self._build_model(model_type)
        model.fit(X_train, y_train)

        try:
            probs = model.predict_proba(X_test)[:, 1]
        except Exception:
            scores_raw = model.decision_function(X_test)
            if scores_raw.size == 0:
                return None           
            denom = np.ptp(scores_raw)
            if denom == 0:
                probs = np.full_like(scores_raw, 0.5, dtype=float)
            else:
                probs = (scores_raw - scores_raw.min()) / (denom + 1e-8)

        preds_bin = (probs >= 0.5).astype(int)

        precision = precision_score(y_test_arr, preds_bin, zero_division=0)
        recall = recall_score(y_test_arr, preds_bin, zero_division=0)
        f1 = f1_score(y_test_arr, preds_bin, zero_division=0)
        roc = roc_auc_score(y_test_arr, probs)

        idx_max = int(np.argmax(probs))
        top1_coach = test.iloc[idx_max]["coachID"]

        return precision, recall, f1, roc, top1_coach



    def select_best_models(self):
        
        best = {}

        for award in self.AWARDS:
            if "All-Decade" in award or "All Decade" in award:
                continue
            print(f"\n[Seleção de modelo] {award}")
            model_scores = {mt: [] for mt in self.MODEL_CANDIDATES.keys()}

            for test_year in range(2, 11): 
                train_years = list(range(1, test_year))
                for mt in self.MODEL_CANDIDATES.keys():
                    if award == "Coach of the Year":
                        res = self._train_test_coach_award(mt, train_years, test_year)
                        if res is None:
                            continue
                        score_composto = (
                            0.35 * res[2] +   
                            0.25 * res[3]     
                        )
                        model_scores[mt].append(score_composto)
                    else:
                        res = self._train_test_one_split(award, mt, train_years, test_year)
                        if res is None:
                            continue
                        score_composto = (
                            0.35 * res["f1"] +
                            0.25 * res["roc"] +
                            0.40 * res["acc_winner"]
                        )
                        model_scores[mt].append(score_composto)


            best_type = None
            best_val = -1.0
            for mt, vals in model_scores.items():
                if not vals:
                    continue
                mean_val = float(np.mean(vals))
                print(f"  {mt}: score composto médio = {mean_val:.3f}")
                if mean_val > best_val:
                    best_val = mean_val
                    best_type = mt

            if best_type is None:
                best_type = "lr"
            print(f"  -> melhor modelo para {award}: {best_type}")
            best[award] = best_type

        self.best_model_type_by_award = best


    def evaluate_awards(self):
        
        if not self.best_model_type_by_award:
            self.select_best_models()

        for award in self.AWARDS:
            if "All-Decade" in award or "All Decade" in award:
                continue
            mtype = self.best_model_type_by_award.get(award, "lr")
            print(f"\n=== {award} (modelo: {mtype}) ===")
            metrics_years = []

            for test_year in range(2, 11):
                train_years = list(range(1, test_year))

                if award == "Coach of the Year":
                    res = self._train_test_coach_award(mtype, train_years, test_year)
                    if res is None:
                        continue

                    precision, recall, f1, roc, _ = res

                    print(
                        f"Ano {test_year}: "
                        f"P={precision:.3f} R={recall:.3f} "
                        f"F1={f1:.3f} ROC={roc:.3f}"
                    )

                else:
                    res = self._train_test_one_split(award, mtype, train_years, test_year)
                    if res is None:
                        continue

                    print(
                        f"Ano {test_year}: "
                        f"P={res['precision']:.3f} R={res['recall']:.3f} "
                        f"F1={res['f1']:.3f} ROC={res['roc']:.3f} "
                        f"AccWinner={res['acc_winner']:.3f}"
                    )

            if metrics_years:
                avg = {
                    k: float(np.mean([d[k] for d in metrics_years]))
                    for k in metrics_years[0].keys()
                }
                print(
                    f"Médias: P={avg['precision']:.3f} R={avg['recall']:.3f} "
                    f"F1={avg['f1']:.3f} ROC={avg['roc']:.3f} "
                    f"AccWinner={avg['acc_winner']:.3f}"
                )
            else:
                print("Sem dados suficientes.")

    def evaluate_all_decade(self):
        
        df = self.df.copy()
        awards = self.awards.copy()

        df_past = df[df["year"] <= 7].copy()

        agg = df_past.groupby("playerID").agg(
            GP_career=("GP_career", "max"),
            points_per_game_career=("points_per_game_career", "max"),
            efficiency_career=("efficiency_career", "max"),
            num_awards_career=("num_awards_career", "max"),
        ).reset_index()

        for col in [
            "GP_career",
            "points_per_game_career",
            "efficiency_career",
            "num_awards_career",
        ]:
            agg[f"{col}_z"] = (agg[col] - agg[col].mean()) / (agg[col].std() + 1e-8)

        med_gp = agg["GP_career"].median()
        cand = agg[agg["GP_career"] >= med_gp].copy()

        feat_cols = [
            "GP_career_z",
            "points_per_game_career_z",
            "efficiency_career_z",
            "num_awards_career_z",
        ]
        X = cand[feat_cols].fillna(0.0).values

        true_all_decade = awards[
            (awards["award"] == "WNBA All-Decade Team") & (awards["year"] == 7)
        ]["playerID"].unique()
        true_all_decade_hm = awards[
            (awards["award"] == "WNBA All Decade Team Honorable Mention") & (awards["year"] == 7)
        ]["playerID"].unique()

        y_team = cand["playerID"].isin(true_all_decade).astype(int).values
        y_hm = cand["playerID"].isin(true_all_decade_hm).astype(int).values

        model_team = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=5,
            random_state=42,
        )
        model_hm = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.05,
            max_iter=300,
            min_samples_leaf=5,
            random_state=42,
        )

        model_team.fit(X, y_team)
        model_hm.fit(X, y_hm)

        probs_team = model_team.predict_proba(X)[:, 1]
        probs_hm = model_hm.predict_proba(X)[:, 1]

        preds_team = (probs_team >= 0.5).astype(int)
        preds_hm = (probs_hm >= 0.5).astype(int)

        def safe_roc(y_true, p):
            if len(np.unique(y_true)) < 2:
                return 0.5
            return roc_auc_score(y_true, p)

        print("\n=== WNBA All-Decade Team (10 jogadoras) ===")
        print(f"Precision: {precision_score(y_team, preds_team, zero_division=0):.3f}")
        print(f"Recall:    {recall_score(y_team, preds_team, zero_division=0):.3f}")
        print(f"F1-score:  {f1_score(y_team, preds_team, zero_division=0):.3f}")
        print(f"ROC AUC:   {safe_roc(y_team, probs_team):.3f}")

        print("\n=== WNBA All-Decade Honorable Mention (5 jogadoras) ===")
        print(f"Precision: {precision_score(y_hm, preds_hm, zero_division=0):.3f}")
        print(f"Recall:    {recall_score(y_hm, preds_hm, zero_division=0):.3f}")
        print(f"F1-score:  {f1_score(y_hm, preds_hm, zero_division=0):.3f}")
        print(f"ROC AUC:   {safe_roc(y_hm, probs_hm):.3f}")

        # avaliação em modo top-k
        cand_team = cand.copy()
        cand_team["prob_team"] = probs_team
        cand_hm = cand.copy()
        cand_hm["prob_hm"] = probs_hm

        top10_pred = cand_team.sort_values("prob_team", ascending=False).head(10)
        top5_pred = cand_hm.sort_values("prob_hm", ascending=False).head(5)

        pred_team_ids = set(top10_pred["playerID"])
        pred_hm_ids = set(top5_pred["playerID"])

        true_team_ids = set(true_all_decade)
        true_hm_ids = set(true_all_decade_hm)

        inter_team = len(pred_team_ids & true_team_ids)
        inter_hm = len(pred_hm_ids & true_hm_ids)

        print(f"\nTop-10 previstos vs reais (All-Decade Team): {inter_team}/10 corretos")
        print(f"Jogadoras previstas (Team): {sorted(list(pred_team_ids))}")
        print(f"Jogadoras reais (Team):    {sorted(list(true_team_ids))}")

        print(f"\nTop-5 previstos vs reais (Honorable Mention): {inter_hm}/5 corretos")
        print(f"Jogadoras previstas (HM): {sorted(list(pred_hm_ids))}")
        print(f"Jogadoras reais (HM):    {sorted(list(true_hm_ids))}")

        # guardar listas para outros métodos (plots e CSV)
        self._all_decade_candidates = cand
        self._all_decade_probs_team = probs_team
        self._all_decade_probs_hm = probs_hm
        self._all_decade_true_team = true_team_ids
        self._all_decade_true_hm = true_hm_ids




    def predict_year_11(self, output_csv: str = "awards_year11.csv"):
        if not self.best_model_type_by_award:
            self.select_best_models()

        rows = []

        print("\nPREVISÕES PARA ANO 11 (Precision in k):")
        test_year = self.df["year"].max()
        train_years = list(range(1, test_year))

        for award in self.AWARDS:
            if "All-Decade" in award or "All Decade" in award:
                continue

            if award == "Coach of the Year":
                mtype = self.best_model_type_by_award.get(award, "lr")

                train = self.df_coaches[self.df_coaches["year"].isin(train_years)].copy()
                test = self.df_coaches[self.df_coaches["year"] == test_year].copy()

                train["is_winner"] = self._label_coach_award(train)

                if train["is_winner"].sum() == 0:
                    print("Coach of the Year: não foi possível treinar (sem positivos).")
                    continue

                feats = self.FEATURE_MAP["Coach of the Year"]
                avail_feats = [f for f in feats if f in train.columns and f in test.columns]

                if not avail_feats:
                    print("Coach of the Year: sem features disponíveis.")
                    continue

                X_train = train[avail_feats].fillna(0).values
                y_train = train["is_winner"].values
                X_test = test[avail_feats].fillna(0).values


                model = self._build_model(mtype)
                model.fit(X_train, y_train)

                try:
                    probs = model.predict_proba(X_test)[:, 1]
                except Exception:
                    scores_raw = model.decision_function(X_test)
                    denom = np.ptp(scores_raw)
                    if denom == 0:
                        probs = np.full_like(scores_raw, 0.5, dtype=float)
                    else:
                        probs = (scores_raw - scores_raw.min()) / (denom + 1e-8)

                top_idx = np.argsort(probs)[::-1][:3]
                top_coaches = test.iloc[top_idx]["coachID"].tolist()

                print("\nCoach of the Year:")
                for c in top_coaches:
                    print(c)

                winner_coach = top_coaches[0]
                rows.append({"award": award, "playerID": winner_coach})
                continue

            mtype = self.best_model_type_by_award.get(award, "lr")

            feats = self.FEATURE_MAP[award]
            train = self.df[self.df["year"].isin(train_years)].copy()
            test = self.df[self.df["year"] == test_year].copy()

            train = self._apply_award_specific_filters(award, train)
            test = self._apply_award_specific_filters(award, test)

            if train.empty or test.empty:
                print(f"{award}: sem dados.")
                continue

            winners_train = self.awards[
                (self.awards["award"] == award)
                & (self.awards["year"].isin(train_years))
            ]
            train["is_winner"] = train.apply(
                lambda row: int(
                    row["playerID"]
                    in winners_train[winners_train["year"] == row["year"]]["playerID"].values
                ),
                axis=1,
            )

            if train["is_winner"].sum() == 0 or len(train["is_winner"].unique()) < 2:
                print(f"{award}: não foi possível treinar (sem positivos).")
                continue

            avail_feats = [f for f in feats if f in train.columns and f in test.columns]
            if not avail_feats:
                print(f"{award}: sem features disponíveis.")
                continue

            X_train = train[avail_feats].fillna(0.0).values
            y_train_arr = train["is_winner"].values
            X_test = test[avail_feats].fillna(0.0).values

            model = self._build_model(mtype)
            model.fit(X_train, y_train_arr)

            try:
                probs = model.predict_proba(X_test)[:, 1]
            except Exception:
                scores_raw = model.decision_function(X_test)
                probs = (scores_raw - scores_raw.min()) / (scores_raw.ptp() + 1e-8)

            top_idx = np.argsort(probs)[::-1][:3]
            top_players = test.iloc[top_idx]["playerID"].tolist()

            print(f"\n{award}:")
            for p in top_players:
                print(p)

            winner_player = top_players[0]
            rows.append({"award": award, "playerID": winner_player})

        self.evaluate_all_decade()  
        cand = self._all_decade_candidates.copy()
        cand["prob_team"] = self._all_decade_probs_team
        cand["prob_hm"] = self._all_decade_probs_hm

        top10_team = cand.sort_values("prob_team", ascending=False).head(10)
        for pid in top10_team["playerID"]:
            rows.append({"award": "WNBA All-Decade Team", "playerID": pid})

        top5_hm = cand.sort_values("prob_hm", ascending=False).head(5)
        for pid in top5_hm["playerID"]:
            rows.append({"award": "WNBA All Decade Team Honorable Mention", "playerID": pid})

        if rows:
            pred_df = pd.DataFrame(rows)
            pred_df.to_csv(output_csv, index=False)
            print(f"\nCSV de previsões gravado em {output_csv}")



    def plot_metrics_by_award(self, award: str, save_prefix: str = "metrics"):
        
        if not self.best_model_type_by_award:
            self.select_best_models()
        
        if "All-Decade" in award or "All Decade" in award:
            return
        
        if award == "Coach of the Year":
            model_type = self.best_model_type_by_award.get(award, "lr")

            seasons, precisions, recalls, f1s, rocs = [], [], [], [], []

            for test_year in range(2, 11):
                train_years = list(range(1, test_year))
                res = self._train_test_coach_award(model_type, train_years, test_year)
                if res is None:
                    continue

                precision, recall, f1, roc, _ = res
                seasons.append(test_year)
                precisions.append(precision)
                recalls.append(recall)
                f1s.append(f1)
                rocs.append(roc)

            if not seasons:
                print("Sem dados para plotar Coach of the Year.")
                return

            fig, axs = plt.subplots(2, 2, figsize=(10, 8))
            fig.suptitle("Métricas por temporada — Coach of the Year")

            axs[0,0].plot(seasons, precisions, marker="o")
            axs[0,0].set_title("Precision")

            axs[0,1].plot(seasons, recalls, marker="o")
            axs[0,1].set_title("Recall")

            axs[1,0].plot(seasons, f1s, marker="o")
            axs[1,0].set_title("F1")

            axs[1,1].plot(seasons, rocs, marker="o")
            axs[1,1].set_title("ROC AUC")

            plt.tight_layout()
            plt.savefig("metrics_Coach_of_the_Year.png")
            plt.close()
            print("Gráfico salvo: metrics_Coach_of_the_Year.png")
            return


        model_type = self.best_model_type_by_award.get(award, "lr")
        seasons = []
        precisions = []
        recalls = []
        f1s = []
        rocs = []

        for test_year in range(2, 11):
            train_years = list(range(1, test_year))
            res = self._train_test_one_split(award, model_type, train_years, test_year)
            if res is None:
                continue
            seasons.append(test_year)
            precisions.append(res["precision"])
            recalls.append(res["recall"])
            f1s.append(res["f1"])
            rocs.append(res["roc"])

        if not seasons:
            print(f"Sem dados para plotar {award}.")
            return

        fig, axs = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(f"Métricas por temporada — {award}", fontsize=16)

        # Precision
        axs[0, 0].plot(seasons, precisions, marker="o", label=model_type)
        axs[0, 0].set_title("Precision")
        axs[0, 0].set_xlabel("Temporada")
        axs[0, 0].set_ylabel("Score")
        axs[0, 0].grid(True)

        # Recall
        axs[0, 1].plot(seasons, recalls, marker="o", label=model_type)
        axs[0, 1].set_title("Recall")
        axs[0, 1].set_xlabel("Temporada")
        axs[0, 1].set_ylabel("Score")
        axs[0, 1].grid(True)

        # F1
        axs[1, 0].plot(seasons, f1s, marker="o", label=model_type)
        axs[1, 0].set_title("F1-Score")
        axs[1, 0].set_xlabel("Temporada")
        axs[1, 0].set_ylabel("Score")
        axs[1, 0].grid(True)

        # ROC AUC
        axs[1, 1].plot(seasons, rocs, marker="o", label=model_type)
        axs[1, 1].set_title("ROC AUC")
        axs[1, 1].set_xlabel("Temporada")
        axs[1, 1].set_ylabel("Score")
        axs[1, 1].grid(True)

        for ax in axs.flatten():
            ax.legend()

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        safe_name = award.replace(" ", "_").replace("/", "_")
        fname = f"{save_prefix}_{safe_name}.png"
        plt.savefig(fname)
        plt.close()
        print(f"Gráfico salvo: {fname}")


    def plot_all_decade_metrics(self):
        if not hasattr(self, "_all_decade_candidates"):
            print("Corre primeiro evaluate_all_decade().")
            return

        cand = self._all_decade_candidates.copy()
        cand["prob_team"] = self._all_decade_probs_team
        cand["is_true_team"] = cand["playerID"].isin(self._all_decade_true_team).astype(int)

        top10 = cand.sort_values("prob_team", ascending=False).head(10)

        plt.figure(figsize=(10, 4))
        plt.bar(range(1, 11), top10["prob_team"], color=["green" if t == 1 else "gray"
                                                        for t in top10["is_true_team"]])
        plt.xticks(range(1, 11), top10["playerID"], rotation=45, ha="right")
        plt.ylabel("Probabilidade prevista")
        plt.title("WNBA All-Decade Team — Top-10")
        plt.tight_layout()
        plt.savefig("metrics_WNBA_All-Decade_Team_static.png")
        plt.close()

        # HM
        cand_hm = self._all_decade_candidates.copy()
        cand_hm["prob_hm"] = self._all_decade_probs_hm
        cand_hm["is_true_hm"] = cand_hm["playerID"].isin(self._all_decade_true_hm).astype(int)
        top5 = cand_hm.sort_values("prob_hm", ascending=False).head(5)

        plt.figure(figsize=(8, 4))
        plt.bar(range(1, 6), top5["prob_hm"], color=["green" if t == 1 else "gray"
                                                    for t in top5["is_true_hm"]])
        plt.xticks(range(1, 6), top5["playerID"], rotation=45, ha="right")
        plt.ylabel("Probabilidade prevista")
        plt.title("WNBA All-Decade Honorable Mention — Top-5")
        plt.tight_layout()
        plt.savefig("metrics_WNBA_All_Decade_Team_Honorable_Mention_static.png")
        plt.close()


def run_evaluate_all():
    hist = get_historical_data(11)
    model = AwardsPersonalizedModel(historical_data=hist)
    model.load_and_engineer()
    model.select_best_models()
    model.evaluate_awards()
    model.predict_year_11()
    for award in model.AWARDS:
        if "All-Decade" in award:
            continue
        model.plot_metrics_by_award(award)
    model.plot_all_decade_metrics()

def runYear11A():
    hist = get_season_with_preseason(10)
    model = AwardsPersonalizedModel(historical_data=hist)
    model.load_and_engineer()
    model.select_best_models()
    model.predict_year_11()


def run_train_full():
    hist = get_historical_data(11)         
    model = AwardsPersonalizedModel(historical_data=hist)
    model.load_and_engineer()
    model.select_best_models()


def predict_year11_on_test_candidates(output_csv: str = "awards_year11_test.csv"):
    
    hist = get_historical_data(11)
    model = AwardsPersonalizedModel(historical_data=hist)
    model.load_and_engineer()
    model.select_best_models()

    here = os.path.dirname(os.path.abspath(__file__))
    base_path = os.path.join(here, "..", "dataset", "season_11")
    cand_players = pd.read_csv(os.path.join(base_path, "players_teams.csv"))
    cand_coaches = pd.read_csv(os.path.join(base_path, "coaches.csv"))

    players_set = set(cand_players["playerID"].unique())
    coaches_set = set(cand_coaches["coachID"].unique())
    
    players_before_11 = set(model.df[model.df["year"] <= 10]["playerID"].unique())
    true_rookies_11 = players_set - players_before_11
    
    print(f"\nRookies identificados para ano 11:")
    print(f"   {sorted(list(true_rookies_11)[:5])}...")  

    rows = []
    print("\nPREVISÕES PARA ANO 11 (Test Predictions):")
    test_year = model.df["year"].max()
    train_years = list(range(1, test_year))

    for award in model.AWARDS:
        if "All-Decade" in award or "All Decade" in award:
            continue

        if award == "Coach of the Year":
            mtype = model.best_model_type_by_award.get(award, "lr")
            train = model.df_coaches[model.df_coaches["year"].isin(train_years)].copy()
            test = model.df_coaches[model.df_coaches["year"] == test_year].copy()

            test = test[test["coachID"].isin(coaches_set)]
            if train.empty or test.empty:
                print("Coach of the Year: sem dados após filtro de candidatos.")
                continue

            train["is_winner"] = model._label_coach_award(train)
            if train["is_winner"].sum() == 0:
                print("Coach of the Year: não foi possível treinar (sem positivos).")
                continue

            feats = model.FEATURE_MAP["Coach of the Year"]
            avail_feats = [f for f in feats if f in train.columns and f in test.columns]
            if not avail_feats:
                print("Coach of the Year: sem features disponíveis.")
                continue

            X_train = train[avail_feats].fillna(0).values
            y_train = train["is_winner"].values
            X_test = test[avail_feats].fillna(0).values

            model_clf = model._build_model(mtype)
            model_clf.fit(X_train, y_train)

            try:
                probs = model_clf.predict_proba(X_test)[:, 1]
            except Exception:
                scores_raw = model_clf.decision_function(X_test)
                denom = np.ptp(scores_raw)
                if denom == 0:
                    probs = np.full_like(scores_raw, 0.5, dtype=float)
                else:
                    probs = (scores_raw - scores_raw.min()) / (denom + 1e-8)

            top_idx = np.argsort(probs)[::-1][:3]
            top_coaches = test.iloc[top_idx]["coachID"].tolist()
            print("\nCoach of the Year (Test Predictions):")
            for c in top_coaches:
                print(c)
            rows.append({"award": award, "playerID": top_coaches[0]})
            continue

        mtype = model.best_model_type_by_award.get(award, "lr")
        feats = model.FEATURE_MAP[award]

        train = model.df[model.df["year"].isin(train_years)].copy()
        test = model.df[model.df["year"] == test_year].copy()

        train = model._apply_award_specific_filters(award, train)
        test = model._apply_award_specific_filters(award, test)

        test = test[test["playerID"].isin(players_set)]
        
        if award == "Rookie of the Year":
            test = test[test["playerID"].isin(true_rookies_11)]
            print(f"\nRookie of the Year: {len(test)} candidatos após filtro de rookies verdadeiros")

        if train.empty or test.empty:
            print(f"{award}: sem dados após filtro de candidatos.")
            continue

        winners_train = model.awards[
            (model.awards["award"] == award) & (model.awards["year"].isin(train_years))
        ]

        train["is_winner"] = train.apply(
            lambda row: int(
                row["playerID"] in winners_train[winners_train["year"] == row["year"]]["playerID"].values
            ),
            axis=1,
        )

        if train["is_winner"].sum() == 0 or len(train["is_winner"].unique()) < 2:
            print(f"{award}: não foi possível treinar (sem positivos).")
            continue

        avail_feats = [f for f in feats if f in train.columns and f in test.columns]
        if not avail_feats:
            print(f"{award}: sem features disponíveis.")
            continue

        X_train = train[avail_feats].fillna(0.0).values
        y_train_arr = train["is_winner"].values
        X_test = test[avail_feats].fillna(0.0).values

        model_clf = model._build_model(mtype)
        model_clf.fit(X_train, y_train_arr)

        try:
            probs = model_clf.predict_proba(X_test)[:, 1]
        except Exception:
            scores_raw = model_clf.decision_function(X_test)
            probs = (scores_raw - scores_raw.min()) / (scores_raw.ptp() + 1e-8)

        top_idx = np.argsort(probs)[::-1][:3]
        top_players = test.iloc[top_idx]["playerID"].tolist()

        print(f"\n{award} Test Predictions:")
        for p in top_players:
            print(p)

        rows.append({"award": award, "playerID": top_players[0]})

    model.evaluate_all_decade()
    cand = model._all_decade_candidates.copy()
    cand["prob_team"] = model._all_decade_probs_team
    cand["prob_hm"] = model._all_decade_probs_hm

    top10_team = cand.sort_values("prob_team", ascending=False).head(10)
    for pid in top10_team["playerID"]:
        rows.append({"award": "WNBA All-Decade Team", "playerID": pid})

    top5_hm = cand.sort_values("prob_hm", ascending=False).head(5)
    for pid in top5_hm["playerID"]:
        rows.append({"award": "WNBA All Decade Team Honorable Mention", "playerID": pid})

    if rows:
        pd.DataFrame(rows).to_csv(output_csv, index=False)
        print(f"\nCSV de previsões gravado em {output_csv}")


if __name__ == "__main__":
    run_evaluate_all()
    predict_year11_on_test_candidates()



