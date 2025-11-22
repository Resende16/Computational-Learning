import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")


class AwardModelOptimal:
    FEATURE_MAP = {
        'Most Valuable Player': [
            'points_per_game_z', 'efficiency_z', 'assists_per_game_z', 'rebounds_per_game_z',
            'wins_z', 'minutes_per_game_z', 'fg_pct_z', 'true_shooting_z', 
            'usage_rate_z', 'win_shares_z'
        ],

        'Defensive Player of the Year': [
            'blocks_per_game_z', 'steals_per_game_z', 'dRebounds_per_game_z', 'def_rating_z',
            'PF_z', 'minutes_per_game_z', 'num_award_last_z', 'defensive_efficiency_z',
            'stocks_z'
        ],

        'Sixth Woman of the Year': [
            'points_per_game_z', 'bench_ratio', 'efficiency_z', 'minutes_per_game_z', 
            'GS_per_GP_z', 'scoring_efficiency_z'
        ],
        
        'Most Improved Player': [
            'points_per_game_delta_z', 'efficiency_delta_z', 'minutes_per_game_delta_z',
            'rebounds_per_game_delta_z', 'assists_per_game_delta_z', 
            'points_per_game_z', 'minutes_per_game_z'
        ],
        
        'Finals MVP': [
            'points_per_game_z', 'efficiency_z', 'minutes_per_game_z',
            'assists_per_game_z', 'rebounds_per_game_z', 'true_shooting_z'
        ],

        'All-Star Game Most Valuable Player': [
            'points_per_game_z', 'efficiency_z', 'minutes_per_game_z',
            'wins_z', 'num_award_last_z', 'popularity_score_z'
        ],

        'Kim Perrot Sportsmanship Award': [
            'PF_z', 'turnovers_z', 'assists_per_game_z',
            'minutes_per_game_z', 'years_in_league_z', 'games_played_career_z',
            'assist_to_turnover_z'
        ],

        'Rookie of the Year': [
            'points_per_game_z', 'efficiency_z', 'age_z', 'minutes_per_game_z',
            'rookie_impact_z'
        ],
        
        'WNBA All-Decade Team': [
            'games_played_career_z', 'efficiency_career_z', 'points_per_game_career_z',
            'awards_total_z', 'career_win_shares_z'
        ],
        
        'WNBA All Decade Team Honorable Mention': [
            'games_played_career_z', 'efficiency_career_z', 'points_per_game_career_z',
            'awards_total_z', 'career_win_shares_z'
        ],
    }

    MODEL_MAP = {
        'Most Valuable Player': 'gradient_boosting',
        'Defensive Player of the Year': 'random_forest',
        'Sixth Woman of the Year': 'gradient_boosting',
        'Most Improved Player': 'gradient_boosting',
        'Finals MVP': 'random_forest',
        'All-Star Game Most Valuable Player': 'logistic',
        'Kim Perrot Sportsmanship Award': 'logistic',
        'Rookie of the Year': 'gradient_boosting',
        'WNBA All-Decade Team': 'random_forest',
        'WNBA All Decade Team Honorable Mention': 'random_forest',
    }

    AWARDS = list(FEATURE_MAP.keys())

    def __init__(self,
                 teams_path='processDataSet/output_player_teams.csv',
                 awards_path='dataset/awards_players.csv',
                 teams_data='processDataSet/output_teams.csv'):
        self.teams_path = teams_path
        self.awards_path = awards_path
        self.teams_data = teams_data
        self.df = None
        self.awards = None
        self.teams_df = None

    def load_and_engineer(self):
        df = pd.read_csv(self.teams_path)
        teams_df = pd.read_csv(self.teams_data)
        awards = pd.read_csv(self.awards_path)

        df['points_per_game']   = df['points']   / df['GP']
        df['rebounds_per_game'] = df['rebounds'] / df['GP']
        df['assists_per_game']  = df['assists']  / df['GP']
        df['steals_per_game']   = df['steals']   / df['GP']
        df['blocks_per_game']   = df['blocks']   / df['GP']
        df['dRebounds_per_game']= df['dRebounds']/ df['GP']
        df['minutes_per_game']  = df['minutes']  / df['GP']
        df['bench_ratio']       = 1 - np.where(df['GS'] > 0, df['GS'] / df['GP'], 0)
        df['GS_per_GP']         = df['GS'] / df['GP']

        df['fg_pct'] = np.where(df['fgAttempted'] > 0,
                                df['fgMade'] / df['fgAttempted'], 0)
        df['true_shooting'] = np.where(
            (df['fgAttempted'] + 0.44 * df['ftAttempted']) > 0,
            df['points'] / (2 * (df['fgAttempted'] + 0.44 * df['ftAttempted'])),
            0
        )

        teams_gp = teams_df[['year', 'tmID', 'won', 'GP']].rename(
            columns={'GP': 'team_GP', 'won': 'team_won'}
        )
        df = pd.merge(df, teams_gp, how='left', on=['year', 'tmID'])
        df['wins'] = df['team_won']
        df['wins_z'] = df.groupby('year')['wins'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        if 'def_rating' in teams_df.columns:
            teamdef = teams_df[['year', 'tmID', 'def_rating']].copy()
            df = pd.merge(df, teamdef, how='left', on=['year', 'tmID'])
            df['def_rating_z'] = df.groupby('year')['def_rating'].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
        else:
            df['def_rating_z'] = 0

        df['efficiency'] = (
            df['points'] + df['rebounds'] + df['assists'] +
            df['steals'] + df['blocks'] - df['turnovers']
        ) / (df['GP'] + 1e-8)

        
        df['usage_rate'] = np.where(
            df['minutes'] > 0,
            (df['fgAttempted'] + 0.44 * df['ftAttempted'] + df['turnovers']) / df['minutes'],
            0
        )
        
        df['win_shares'] = (
            df['points'] * 0.032 + 
            df['rebounds'] * 0.024 + 
            df['assists'] * 0.028 +
            df['steals'] * 0.052 + 
            df['blocks'] * 0.044 -
            df['turnovers'] * 0.04
        ) / 100
        
        df['stocks'] = df['steals_per_game'] + df['blocks_per_game']
        
        # Defensive efficiency
        df['defensive_efficiency'] = df['steals_per_game'] + df['blocks_per_game'] + df['dRebounds_per_game']
        
        # Scoring efficiency
        df['scoring_efficiency'] = df['points_per_game'] * df['true_shooting']
        
        # Assist to Turnover Ratio
        df['assist_to_turnover'] = np.where(
            df['turnovers'] > 0,
            df['assists'] / df['turnovers'],
            df['assists']
        )
        
        df['popularity_score'] = df.get('num_award_last', 0)
        
        df['rookie_impact'] = df['points_per_game'] + df['efficiency']

        # Deltas para Most Improved
        for base in ['points_per_game', 'efficiency',
                     'minutes_per_game', 'rebounds_per_game',
                     'assists_per_game']:
            df[f'{base}_delta'] = df.groupby('playerID')[base].diff().fillna(0)

        # Z-scores
        z_cols = [
            'points_per_game', 'efficiency', 'assists_per_game',
            'rebounds_per_game', 'blocks_per_game', 'steals_per_game',
            'minutes_per_game', 'dRebounds_per_game', 'fg_pct', 'true_shooting',
            'points_per_game_delta', 'efficiency_delta',
            'minutes_per_game_delta', 'rebounds_per_game_delta',
            'assists_per_game_delta', 'bench_ratio', 'GS_per_GP',
            'usage_rate', 'win_shares', 'stocks', 'defensive_efficiency',
            'scoring_efficiency', 'assist_to_turnover', 'popularity_score',
            'rookie_impact'
        ]
        for col in z_cols:
            if col in df.columns:
                df[f"{col}_z"] = df.groupby('year')[col].transform(
                    lambda x: (x - x.mean()) / (x.std() + 1e-8)
                )

        df['years_in_league'] = df['year'] - df['firstseason'] + 1
        df['years_in_league_z'] = df.groupby('year')['years_in_league'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        df['age_z'] = df.groupby('year')['age'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        df['PF_z'] = df.groupby('year')['PF'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        df['turnovers_z'] = df.groupby('year')['turnovers'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        if 'num_award_last' in df.columns:
            df['num_award_last_z'] = df.groupby('year')['num_award_last'].transform(
                lambda x: (x - x.mean()) / (x.std() + 1e-8)
            )
        else:
            df['num_award_last_z'] = 0

        # Career stats
        career_agg = df.groupby('playerID').agg(
            GP_career=('GP', 'sum'),
            points_per_game_career=('points_per_game', 'mean'),
            efficiency_career=('efficiency', 'mean'),
            win_shares_career=('win_shares', 'sum')
        ).reset_index()

        df = pd.merge(df, career_agg, on='playerID', how='left')

        df['games_played_career_z'] = (
            df['GP_career'] - df['GP_career'].mean()
        ) / (df['GP_career'].std() + 1e-8)

        df['points_per_game_career_z'] = (
            df['points_per_game_career'] - df['points_per_game_career'].mean()
        ) / (df['points_per_game_career'].std() + 1e-8)

        df['efficiency_career_z'] = (
            df['efficiency_career'] - df['efficiency_career'].mean()
        ) / (df['efficiency_career'].std() + 1e-8)
        
        df['career_win_shares_z'] = (
            df['win_shares_career'] - df['win_shares_career'].mean()
        ) / (df['win_shares_career'].std() + 1e-8)

        # Total de prêmios (para All-Decade)
        award_counts = awards.groupby('playerID').size().reset_index(name='awards_total')
        df = pd.merge(df, award_counts, on='playerID', how='left')
        df['awards_total'] = df['awards_total'].fillna(0)
        df['awards_total_z'] = (
            df['awards_total'] - df['awards_total'].mean()
        ) / (df['awards_total'].std() + 1e-8)

        self.df = df
        self.awards = awards
        self.teams_df = teams_df

    def feature_selection(self, award_name):
        return self.FEATURE_MAP.get(
            award_name,
            ['points_per_game_z', 'efficiency_z']
        )

    def get_model(self, award_name):
        """Retorna o modelo adequado para cada prêmio"""
        model_type = self.MODEL_MAP.get(award_name, 'random_forest')
        
        if model_type == 'gradient_boosting':
            return GradientBoostingClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        elif model_type == 'logistic':
            return LogisticRegression(
                C=0.5,
                max_iter=1000,
                random_state=42
            )
        else:  # random_forest
            return RandomForestClassifier(
                n_estimators=500,
                max_depth=7,
                min_samples_split=5,
                random_state=42
            )

    def filter_finals_mvp(self, test_df, year):
        team_row = self.teams_df[self.teams_df['year'] == year]
        if team_row.empty:
            return test_df  

        max_progress = team_row['playoff_progress'].max()
        finals_teams = team_row[
            team_row['playoff_progress'] >= (max_progress - 1)
        ]['tmID'].tolist()

        if not finals_teams:
            finals_teams = team_row.sort_values('playoff_progress', ascending=False) \
                                   .head(2)['tmID'].tolist()
        if not finals_teams:
            return test_df

        return test_df[test_df['tmID'].isin(finals_teams)]

    def get_training_data(self, award, train_years):
        mask = self.df['year'].isin(train_years)
        X = self.df[mask].copy()
        winners = self.awards[self.awards['award'] == award]

        # Filtros específicos por prêmio
        if award == 'All-Star Game Most Valuable Player':
            X = X[X['minutes_per_game_z'] > 0.3]  # Menos restritivo

        elif award == 'Kim Perrot Sportsmanship Award':
            # Jogadoras com poucos fouls E alto assist/turnover
            med_pf = X.groupby('year')['PF'].transform('median')
            X = X[(X['PF'] < med_pf) | (X['assist_to_turnover'] > 1.5)]

        elif award == 'Rookie of the Year':
            X = X[X['years_in_league'] == 1]

        elif 'All-Decade' in award:
            X = X[X['GP_career'] > X['GP_career'].quantile(0.6)]

        elif award == 'Sixth Woman of the Year':
            # Garantir que são jogadoras que saem do banco
            X = X[X['bench_ratio'] > 0.3]

        elif award == 'Most Improved Player':
            # Apenas jogadoras com melhoria significativa
            X = X[X['points_per_game_delta'] > -5]

        X['is_winner'] = X['playerID'].isin(
            winners[winners['year'].isin(train_years)]['playerID']
        ).astype(int)

        return X

    def train_and_predict_one(self, award, train_years, test_year):
        features = self.feature_selection(award)
        train = self.get_training_data(award, train_years)

        test = self.df[self.df['year'] == test_year].copy()

        # Aplicar filtros no test set
        if award == 'Finals MVP':
            test = self.filter_finals_mvp(test, test_year)

        if award == 'Sixth Woman of the Year':
            test = test[test['bench_ratio'] > 0.4]

        if award == 'All-Star Game Most Valuable Player':
            test = test[test['minutes_per_game_z'] > 0.3]

        if award == 'Kim Perrot Sportsmanship Award':
            med_pf_test = test['PF'].median()
            test = test[(test['PF'] < med_pf_test) | (test['assist_to_turnover'] > 1.5)]

        if award == 'Rookie of the Year':
            test = test[test['years_in_league'] == 1]

        if 'All-Decade' in award:
            test = test[test['GP_career'] > test['GP_career'].quantile(0.6)]

        if award == 'Most Improved Player':
            test = test[test['points_per_game_delta'] > -5]

        if train.empty or test.empty:
            return None, None, 0.0

        # Garantir que features existem
        available_features = [f for f in features if f in train.columns and f in test.columns]
        
        X_train = train[available_features].fillna(0).values
        y_train = train['is_winner']
        X_test = test[available_features].fillna(0).values
        test_player_ids = test['playerID'].tolist()

        if len(np.unique(y_train)) < 2:
            return None, None, 0.0
        
        if y_train.sum() == 0:
            return None, None, 0.0

        model = self.get_model(award)
        model.fit(X_train, y_train)

        if len(model.classes_) < 2:
            y_probs = np.zeros(X_test.shape[0])
        else:
            y_probs = model.predict_proba(X_test)[:, 1]

        if award == 'Most Improved Player':
            delta_boost = test['points_per_game_delta'].values
            delta_boost = (delta_boost - delta_boost.min()) / (delta_boost.max() - delta_boost.min() + 1e-8)
            y_probs = 0.7 * y_probs + 0.3 * delta_boost

        pred_idx = int(np.argmax(y_probs))
        predicted = test_player_ids[pred_idx] if len(test_player_ids) > 0 else None

        winner_row = self.awards[
            (self.awards['award'] == award) &
            (self.awards['year'] == test_year)
        ]
        real = winner_row['playerID'].iloc[0] if not winner_row.empty else None

        return predicted, real, 1.0 if predicted == real else 0.0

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
                if pred and real:
                    print(
                        f"Ano {y}: Previsto: {pred} | Real: {real} | "
                        f"{'CORRETO' if ok == 1.0 else 'ERRADO'}"
                    )
                    acc += ok
                    N += 1
            total_tests += N
            total_correct += acc
            print(f"Taxa de acerto: {(100 * acc / N):.1f}%"
                  if N else "Sem dados")
        if total_tests:
            print(f"\nTAXA GLOBAL: {(100 * total_correct / total_tests):.1f}%")
        else:
            print("Sem dados suficientes.")

    def predict_year_11(self):
        print("\nPREVISÃO PARA ANO 11:")
        for award in self.AWARDS:
            pred, _, _ = self.train_and_predict_one(
                award, list(range(1, 11)), 11
            )
            print(f"{award}: Previsto para Ano 11: {pred}")


if __name__ == "__main__":
    model = AwardModelOptimal()
    model.load_and_engineer()
    model.evaluate()
    model.predict_year_11()