import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

from parser import get_historical_data, get_season_with_preseason
from processData.processAward import cleanAwards
from processData.processDataPlayer_team import get_past_player_stats, getNumAwardsPlayer, applyAge
from processData.processDataTeams import cleanTeams

import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


class AwardModelOptimal:

    FEATURE_MAP = {
        'Most Valuable Player': [
            'points_per_game_z', 'efficiency_z', 'assists_per_game_z', 'rebounds_per_game_z',
            'wins_z', 'minutes_per_game_z', 'fg_pct_z', 'true_shooting_z'
        ],

        # Baseado essencialemnte no efficiency (impacto total dos pontos + assists + ressaltos - perdas (turnovers),
        # fg (eficacia a lançar) e minutes_per_game (jogador que jogue bastante tempo é mais importante para a equipa)
        # além de todos os atributos base.

        'Defensive Player of the Year': [
            'blocks_per_game_z', 'steals_per_game_z', 'dRebounds_per_game_z', 'def_rating_z',
            'PF_z', 'minutes_per_game_z', 'num_award_last_z'
        ],

        # Aqui temos em conta os blocks, steals, rebounds, def_rating (que avalia a prestação defensiva da equipa),
        # O numero de faltas (que é um fator penalizador), minutos jogados (a tal importancia para a equipa)
        # E por fim se ja ganhou alguma award anteriormente (num_award_last_z)

        'Sixth Woman of the Year': [
            'points_per_game_z', 'bench_ratio', 'efficiency_z', 'minutes_per_game_z', 'GS_per_GP_z'
        ],

        # bench_ratio garante que a jogadora vem do banco e depois é avaliado tal como MVP

        'Most Improved Player': [
            'points_per_game_delta_z', 'efficiency_delta_z', 'minutes_per_game_delta_z',
            'rebounds_per_game_delta_z', 'assists_per_game_delta_z'
        ],

        # Aqui demos uso das features com deltas, para avaliar evoluções entre as diferentes temporadas

        'WNBA Finals Most Valuable Player': [
            'points_per_game_z', 'efficiency_z', 'minutes_per_game_z',
            'assists_per_game_z', 'rebounds_per_game_z'
        ],



        'All-Star Game Most Valuable Player': [
            'points_per_game_z', 'efficiency_z', 'minutes_per_game_z',
            'wins_z', 'num_award_last_z', 'true_shooting_z'
        ],



        'Kim Perrot Sportsmanship Award': [
            'PF_z', 'turnovers_z', 'assists_per_game_z',
            'minutes_per_game_z', 'years_in_league_z', 'games_played_career_z',
            'turnovers_per_minute_z', 'assist_to_turnover_z'
        ],

        # Aqui avaliamos a disciplina das jogadoras (menos faltas - < PF_z), o altruismo (numero de assistencias),
        # Alem do baixo numero de turnovers

        'Rookie of the Year': [
            'points_per_game_z', 'efficiency_z', 'age_z'
        ],

        # Aqui utilizamos a age_z para filtrar apenas os rookies e depois mais uma vez usamos as metricas do MVP

        'WNBA All-Decade Team': [
            'games_played_career_z', 'efficiency_career_z', 'points_per_game_career_z'
        ],

        

        'WNBA All Decade Team Honorable Mention': [
            'games_played_career_z', 'efficiency_career_z', 'points_per_game_career_z'
        ],
    }

    AWARDS = list(FEATURE_MAP.keys())

    def __init__(self, historical_data=None, max_year: int = 11):
        if historical_data is None:
            historical_data = get_historical_data(max_year)

        self.historical_data = historical_data
        self.df: pd.DataFrame | None = None
        self.awards: pd.DataFrame | None = None
        self.teams_df: pd.DataFrame | None = None


    def load_and_engineer(self):
        hist = self.historical_data

        awards = cleanAwards(hist.awards.copy())
        teams_df = cleanTeams(hist.teams.copy())

        players_teams = hist.players_teams.copy()
        players_raw = hist.players.copy()

        players_teams = get_past_player_stats(players_teams, players_raw)

        #players_for_age = players_raw.rename(columns={'bioID': 'playerID'})
        players_teams = applyAge(players_teams, players_raw)

        players_teams = getNumAwardsPlayer(players_teams, awards)

        df = players_teams.copy()

        
        df['points_per_game']   = np.where(df['GP'] > 0, df['points']   / df['GP'], 0)
        df['rebounds_per_game'] = np.where(df['GP'] > 0, df['rebounds'] / df['GP'], 0)
        df['assists_per_game']  = np.where(df['GP'] > 0, df['assists']  / df['GP'], 0)
        df['steals_per_game']   = np.where(df['GP'] > 0, df['steals']   / df['GP'], 0)
        df['blocks_per_game']   = np.where(df['GP'] > 0, df['blocks']   / df['GP'], 0)
        df['dRebounds_per_game']= np.where(df['GP'] > 0, df['dRebounds']/ df['GP'], 0)
        df['minutes_per_game']  = np.where(df['GP'] > 0, df['minutes']  / df['GP'], 0)

        df['bench_ratio'] = 1 - np.where(df['GS'] > 0, df['GS'] / df['GP'], 0)
        df['GS_per_GP']   = np.where(df['GP'] > 0, df['GS'] / df['GP'], 0)

        df['fg_pct'] = np.where(df['fgAttempted'] > 0,
                                df['fgMade'] / df['fgAttempted'], 0)
        df['true_shooting'] = np.where(
            (df['fgAttempted'] + 0.44 * df['ftAttempted']) > 0,
            df['points'] / (2 * (df['fgAttempted'] + 0.44 * df['ftAttempted'])),
            0
        )

        teams_basic = teams_df[['year', 'tmID', 'won', 'GP']].rename(
            columns={'won': 'team_won', 'GP': 'team_GP'}
        )
        df = df.merge(teams_basic, on=['year', 'tmID'], how='left')

        df['wins'] = df['team_won']
        df['wins_z'] = df.groupby('year')['wins'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )

        if 'def_rating' in teams_df.columns:
            teamdef = teams_df[['year', 'tmID', 'def_rating']]
            df = df.merge(teamdef, on=['year', 'tmID'], how='left')
            df['def_rating_z'] = df.groupby('year')['def_rating'].transform(
                lambda x: (x - x.mean())/(x.std() + 1e-8)
            )
        else:
            df['def_rating_z'] = 0.0

        df['efficiency'] = (
            df['points'] + df['rebounds'] + df['assists'] +
            df['steals'] + df['blocks'] - df['turnovers']
        ) / (df['GP'] + 1e-8)

        for base in ['points_per_game', 'efficiency',
                     'minutes_per_game', 'rebounds_per_game',
                     'assists_per_game']:
            df[f'{base}_delta'] = df.groupby('playerID')[base].diff().fillna(0)

        z_cols = [
            'points_per_game','efficiency','assists_per_game',
            'rebounds_per_game','blocks_per_game','steals_per_game',
            'minutes_per_game','dRebounds_per_game','fg_pct','true_shooting',
            'points_per_game_delta','efficiency_delta',
            'minutes_per_game_delta','rebounds_per_game_delta',
            'assists_per_game_delta','bench_ratio','GS_per_GP'
        ]
        for col in z_cols:
            df[f'{col}_z'] = df.groupby('year')[col].transform(
                lambda x: (x - x.mean())/(x.std() + 1e-8)
            )


        min_year_per_player = df.groupby('playerID')['year'].transform('min')
        df['years_in_league'] = df['year'] - min_year_per_player + 1
        df['years_in_league_z'] = df.groupby('year')['years_in_league'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )

        df['age_z'] = df.groupby('year')['age'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )

        df['PF_z'] = df.groupby('year')['PF'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )
        df['turnovers_z'] = df.groupby('year')['turnovers'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )

        df['turnovers_per_minute'] = df['turnovers'] / (df['minutes'] + 1e-8)
        df['turnovers_per_minute_z'] = df.groupby('year')['turnovers_per_minute'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )
        df['assist_to_turnover'] = df['assists'] / (df['turnovers'] + 1e-8)
        df['assist_to_turnover_z'] = df.groupby('year')['assist_to_turnover'].transform(
            lambda x: (x - x.mean())/(x.std() + 1e-8)
        )

        if 'num_award_last' in df.columns:
            df['num_award_last_z'] = df.groupby('year')['num_award_last'].transform(
                lambda x: (x - x.mean())/(x.std() + 1e-8)
            )
        else:
            df['num_award_last_z'] = 0.0

        career_agg = df.groupby('playerID').agg(
            GP_career=('GP', 'sum'),
            points_per_game_career=('points_per_game', 'mean'),
            efficiency_career=('efficiency', 'mean')
        ).reset_index()

        df = df.merge(career_agg, on='playerID', how='left')

        df['games_played_career_z'] = (df['GP_career'] - df['GP_career'].mean())/(df['GP_career'].std() + 1e-8)
        df['points_per_game_career_z'] = (df['points_per_game_career'] - df['points_per_game_career'].mean())/(df['points_per_game_career'].std() + 1e-8)
        df['efficiency_career_z'] = (df['efficiency_career'] - df['efficiency_career'].mean())/(df['efficiency_career'].std() + 1e-8)

        self.df = df
        self.awards = awards
        self.teams_df = teams_df


    def feature_selection(self, award_name: str):
        return self.FEATURE_MAP.get(
            award_name,
            ['points_per_game_z', 'efficiency_z']
        )

    def filter_finals_mvp(self, test_df: pd.DataFrame, year: int):

        if self.teams_df is None or 'playoff_progress' not in self.teams_df.columns:
            return test_df

        teams_year = self.teams_df[self.teams_df['year'] == year]
        if teams_year.empty:
            return test_df

        max_prog = teams_year['playoff_progress'].max()
        finals_teams = teams_year[teams_year['playoff_progress'] >= max_prog - 1]['tmID'].tolist()
        if not finals_teams:
            return test_df

        return test_df[test_df['tmID'].isin(finals_teams)]


    def get_training_data(self, award: str, train_years: list[int]):
        df = self.df
        awards = self.awards

        X = df[df['year'].isin(train_years)].copy()
        winners = awards[awards['award'] == award]

        if award == 'All-Star Game Most Valuable Player':
            X = X[X['minutes_per_game_z'] > 0.0]

        elif award == 'Kim Perrot Sportsmanship Award':
            med_pf = X.groupby('year')['PF'].transform('median')
            med_tov = X.groupby('year')['turnovers'].transform('median')
            X = X[(X['PF'] < med_pf) & (X['turnovers'] < med_tov)]

        elif award == 'Rookie of the Year':
            X = X[X['years_in_league'] == 1]

        elif 'All-Decade' in award:
            X = X[X['GP_career'] > X['GP_career'].median()]

        elif award == 'Sixth Woman of the Year':
            X = X[X['bench_ratio'] > 0.3]

        # Label
        X['is_winner'] = X['playerID'].isin(
            winners[winners['year'].isin(train_years)]['playerID']
        ).astype(int)

        return X

    def build_model(self, model_type: str):
    
        if model_type == "rf":
            return RandomForestClassifier(
                n_estimators=300, 
                max_depth=7,
                random_state=42
            )

        if model_type == "lr":
            return LogisticRegression(
                max_iter=2000,
                solver='lbfgs'
            )

        if model_type == "gb":
            return GradientBoostingClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=3
            )

        raise ValueError("Modelo inválido: usar 'rf', 'lr' ou 'gb'.")


    def train_and_predict_one(self, award: str, train_years: list[int], test_year: int, model_type="rf"):
        features = self.feature_selection(award)
        train = self.get_training_data(award, train_years)
        test = self.df[self.df['year'] == test_year].copy()

        if award == 'WNBA Finals Most Valuable Player':
            test = self.filter_finals_mvp(test, test_year)
        if award == 'Sixth Woman of the Year':
            test = test[test['bench_ratio'] > 0.5]
        if award == 'All-Star Game Most Valuable Player':
            test = test[test['minutes_per_game_z'] > 0.0]
        if award == 'Kim Perrot Sportsmanship Award':
            med_pf = test['PF'].median()
            med_tov = test['turnovers'].median()
            test = test[(test['PF'] < med_pf) & (test['turnovers'] < med_tov)]
        if award == 'Rookie of the Year':
            test = test[test['years_in_league'] == 1]
        if 'All-Decade' in award:
            test = test[test['GP_career'] > test['GP_career'].median()]

        if train.empty or test.empty:
            return None, None, 0.0

        avail_feats = [f for f in features if f in train.columns and f in test.columns]
        if not avail_feats:
            return None, None, 0.0

        X_train = train[avail_feats].fillna(0.0).values
        y_train = train['is_winner'].values

        if y_train.sum() == 0 or len(np.unique(y_train)) < 2:
            return None, None, 0.0

        X_test = test[avail_feats].fillna(0.0).values
        ids_test = test['playerID'].tolist()

        model = self.build_model(model_type)
        model.fit(X_train, y_train)

        try:
            probs = model.predict_proba(X_test)[:, 1]
        except:
            scores = model.decision_function(X_test)
            probs = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

        best_idx = int(np.argmax(probs))
        predicted = ids_test[best_idx]

        real_row = self.awards[(self.awards['award'] == award) & (self.awards['year'] == test_year)]
        real = real_row['playerID'].iloc[0] if not real_row.empty else None

        return predicted, real, 1.0 if predicted == real else 0.0



    def train_and_predict_top3(self, award: str, train_years: list[int], test_year: int, model_type="rf"):
        features = self.feature_selection(award)
        train = self.get_training_data(award, train_years)
        test = self.df[self.df['year'] == test_year].copy()

        if award == 'WNBA Finals Most Valuable Player':
            test = self.filter_finals_mvp(test, test_year)
        if award == 'Sixth Woman of the Year':
            test = test[test['bench_ratio'] > 0.5]
        if award == 'All-Star Game Most Valuable Player':
            test = test[test['minutes_per_game_z'] > 0.0]
        if award == 'Kim Perrot Sportsmanship Award':
            med_pf = test['PF'].median()
            med_tov = test['turnovers'].median()
            test = test[(test['PF'] < med_pf) & (test['turnovers'] < med_tov)]
        if award == 'Rookie of the Year':
            test = test[test['years_in_league'] == 1]
        if 'All-Decade' in award:
            test = test[test['GP_career'] > test['GP_career'].median()]

        if train.empty or test.empty:
            return None, None, []

        avail_feats = [f for f in features if f in train.columns and f in test.columns]
        if not avail_feats:
            return None, None, []

        X_train = train[avail_feats].fillna(0.0).values
        y_train = train['is_winner'].values
        X_test = test[avail_feats].fillna(0.0).values
        ids_test = test['playerID'].to_numpy()

        if y_train.sum() == 0 or len(np.unique(y_train)) < 2:
            return None, None, []

        model = self.build_model(model_type)
        model.fit(X_train, y_train)

        try:
            probs = model.predict_proba(X_test)[:, 1]
        except:
            scores = model.decision_function(X_test)
            probs = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = ids_test[top3_idx].tolist()

        real_row = self.awards[(self.awards['award'] == award) & (self.awards['year'] == test_year)]
        real = real_row['playerID'].iloc[0] if not real_row.empty else None

        return top3, real, real in top3


    def evaluate_all_models(self):
        modelos = {
            "Random Forest": "rf",
            "Logistic Regression": "lr",
            "Gradient Boosting": "gb",
        }

        for nome, tipo in modelos.items():
            print(f" AVALIAR MODELO: {nome}")

            total_tests_1 = total_correct_1 = 0
            total_tests_3 = total_correct_3 = 0

            for award in self.AWARDS:
                print(f"\n--- {award} ---")
                acc1 = acc3 = 0
                N1 = N3 = 0

                for y in range(2, 11):
                    train_years = list(range(1, y))

                    _, real, ok1 = self.train_and_predict_one(award, train_years, y, tipo)
                    if real is not None:
                        acc1 += ok1
                        N1 += 1

                    _, real, ok3 = self.train_and_predict_top3(award, train_years, y, tipo)
                    if real is not None:
                        acc3 += int(ok3)
                        N3 += 1

                total_tests_1 += N1
                total_correct_1 += acc1
                total_tests_3 += N3
                total_correct_3 += acc3

                if N1 > 0:
                    print(f"Top-1: {acc1}/{N1}  →  {100*acc1/N1:.1f}%")
                else:
                    print("Top-1: sem dados suficientes")

                if N3 > 0:
                    print(f"Top-3: {acc3}/{N3}  →  {100*acc3/N3:.1f}%")
                else:
                    print("Top-3: sem dados suficientes")

            print("\n=== RESULTADOS GLOBAIS ===")
            if total_tests_1 > 0:
                print(f"Top-1 Global: {100*total_correct_1/total_tests_1:.1f}%")
            else:
                print("Top-1 Global: sem dados suficientes")

            if total_tests_3 > 0:
                print(f"Top-3 Global: {100*total_correct_3/total_tests_3:.1f}%")
            else:
                print("Top-3 Global: sem dados suficientes")


    def plot_model_metrics(self):
        """
        Gera gráficos de precisão, recall, f1score e roc auc para cada prémio,
        comparando Random Forest, Logistic Regression e Gradient Boosting
        ao longo das temporadas.
        """

        modelos = {
            "Random Forest": "rf",
            "Logistic Regression": "lr",
            "Gradient Boosting": "gb",
        }

        # Temporadas consideradas
        seasons = list(range(2, 11))

        # Para cada prémio
        for award in self.AWARDS:
            print(f"Gerando gráficos para: {award}")

            # Preparar estrutura dos scores
            scores = {
                "Random Forest": {"precision": [], "recall": [], "f1": [], "roc": []},
                "Logistic Regression": {"precision": [], "recall": [], "f1": [], "roc": []},
                "Gradient Boosting": {"precision": [], "recall": [], "f1": [], "roc": []},
            }

            # Para cada modelo
            for nome_modelo, tipo_modelo in modelos.items():

                # Medir métricas por temporada
                for test_year in seasons:
                    train_years = list(range(1, test_year))

                    # Preparar conjuntos treino/teste
                    features = self.feature_selection(award)
                    train = self.get_training_data(award, train_years)
                    test = self.df[self.df['year'] == test_year].copy()

                    # Aplicar filtros especiais
                    if award == 'WNBA Finals Most Valuable Player':
                        test = self.filter_finals_mvp(test, test_year)
                    if award == 'Sixth Woman of the Year':
                        test = test[test['bench_ratio'] > 0.5]
                    if award == 'All-Star Game Most Valuable Player':
                        test = test[test['minutes_per_game_z'] > 0.0]
                    if award == 'Kim Perrot Sportsmanship Award':
                        med_pf = test['PF'].median()
                        med_tov = test['turnovers'].median()
                        test = test[(test['PF'] < med_pf) & (test['turnovers'] < med_tov)]
                    if award == 'Rookie of the Year':
                        test = test[test['years_in_league'] == 1]
                    if 'All-Decade' in award:
                        test = test[test['GP_career'] > test['GP_career'].median()]

                    # Validar dados
                    if train.empty or test.empty:
                        for m in ["precision", "recall", "f1", "roc"]:
                            scores[nome_modelo][m].append(0.0)
                        continue

                    avail_feats = [f for f in features if f in train.columns and f in test.columns]
                    if not avail_feats:
                        continue

                    X_train = train[avail_feats].fillna(0.0).values
                    y_train = train['is_winner'].values
                    X_test = test[avail_feats].fillna(0.0).values
                    y_test = test['playerID'].isin(
                        self.awards[(self.awards['award'] == award) &
                                    (self.awards['year'] == test_year)]['playerID']
                    ).astype(int).values

                    if y_train.sum() == 0 or len(set(y_train)) < 2:
                        for m in ["precision", "recall", "f1", "roc"]:
                            scores[nome_modelo][m].append(0.0)
                        continue

                    # Treinar modelo
                    model = self.build_model(tipo_modelo)
                    model.fit(X_train, y_train)

                    # Probabilidades
                    try:
                        probs = model.predict_proba(X_test)[:, 1]
                    except:
                        scores_raw = model.decision_function(X_test)
                        probs = (scores_raw - scores_raw.min()) / (scores_raw.ptp() + 1e-8)

                    preds = (probs >= 0.5).astype(int)

                    # Calcular métricas
                    precision = precision_score(y_test, preds, zero_division=0)
                    recall = recall_score(y_test, preds, zero_division=0)
                    f1 = f1_score(y_test, preds, zero_division=0)

                    try:
                        roc = roc_auc_score(y_test, probs)
                    except:
                        roc = 0.0

                    # Guardar
                    scores[nome_modelo]["precision"].append(precision)
                    scores[nome_modelo]["recall"].append(recall)
                    scores[nome_modelo]["f1"].append(f1)
                    scores[nome_modelo]["roc"].append(roc)

            # Criar figura
            fig, axs = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f"Métricas por temporada — {award}", fontsize=16)

            metric_names = ["precision", "recall", "f1", "roc"]
            metric_titles = ["Precision", "Recall", "F1-Score", "ROC AUC"]

            for ax, metric, title in zip(axs.flatten(), metric_names, metric_titles):
                for nome_modelo in modelos.keys():
                    ax.plot(seasons, scores[nome_modelo][metric], marker="o", label=nome_modelo)
                ax.set_title(title)
                ax.set_xlabel("Temporada")
                ax.set_ylabel("Score")
                ax.grid(True)
                ax.legend()

            # Guardar PNG
            safe_name = award.replace(" ", "_").replace("/", "_")
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.savefig(f"metrics_{safe_name}.png")
            plt.close()

            print(f"Gráfico salvo: metrics_{safe_name}.png")


    def evaluate(self):
        total_tests = 0
        total_correct = 0

        for award in self.AWARDS:
            print(f"\n--- {award} ---")
            acc = 0
            N = 0
            for y in range(2, 11):  
                train_years = list(range(1, y))
                pred, real, ok = self.train_and_predict_one(award, train_years, y)
                if pred is not None and real is not None:
                    print(f"Ano {y}: Previsto: {pred} | Real: {real} | {'CORRETO' if ok == 1.0 else 'ERRADO'}")
                    acc += ok
                    N += 1

            total_tests += N
            total_correct += acc
            if N > 0:
                print(f"Taxa de acerto: {(100*acc/N):.1f}%")
            else:
                print("Sem dados")

        if total_tests > 0:
            print(f"\nTAXA GLOBAL: {(100*total_correct/total_tests):.1f}%")
        else:
            print("Sem dados suficientes.")


    def evaluate_top3(self):
        print(" AVALIAÇÃO EM TOP-3 (Precision em k com K=3) ")

        total_tests = 0
        total_correct = 0

        for award in self.AWARDS:
            print(f"\n--- {award} ---")
            acc = 0
            N = 0

            for y in range(2, 11):
                train_years = list(range(1, y))
                top3, real, ok = self.train_and_predict_top3(award, train_years, y)

                if real is not None and top3:
                    print(f"Ano {y}: Top-3 Previsto: {top3} | Real: {real} | {'CORRETO' if ok else 'ERRADO'}")
                    acc += int(ok)
                    N += 1
            
            total_tests += N
            total_correct += acc

            if N > 0:
                print(f"Taxa de acerto TOP-3: {(100*acc/N):.1f}%")
            else:
                print("Sem dados")

        if total_tests > 0:
            print(f"\nTAXA GLOBAL TOP-3: {(100*total_correct/total_tests):.1f}%")
        else:
            print("Sem dados suficientes.")



    def predict_year_11(self):
        print("\nPREVISÃO PARA ANO 11:")
        for award in self.AWARDS:
            pred, _, _ = self.train_and_predict_one(award, list(range(1, 11)), 10)
            print(f"{award}: Previsto para Ano 11: {pred}")


def runYear11A():
    hist = get_season_with_preseason(10)
    model = AwardModelOptimal(historical_data=hist)
    model.load_and_engineer()
    model.predict_year_11()





if __name__ == '__main__':
    hist = get_historical_data(11)
    model = AwardModelOptimal(historical_data=hist)
    model.load_and_engineer()
    model.evaluate_all_models()
    model.plot_model_metrics()
    model.evaluate()
    model.evaluate_top3() 
    model.predict_year_11()