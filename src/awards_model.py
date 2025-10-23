import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class WNBAAwardPredictor:
    def __init__(self):
        self.teams_df = None
        self.player_teams_df = None
        self.players_df = None
        self.awards_df = None
        self.player_teams_engineered = None
        self.feature_columns = []
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        
    def load_data(self):
        try:
            
            self.teams_df = pd.read_csv('output_teams.csv')
            self.player_teams_df = pd.read_csv('output_player_teams.csv')
            self.players_df = pd.read_csv('output_players.csv')
            self.awards_df = pd.read_csv('dataset/awards_players.csv')
            
            print(" Dados carregados com sucesso!")
            print(f" Estatísticas dos dados:")
            print(f"   - Player Teams: {len(self.player_teams_df)} registos")
            print(f"   - Awards: {len(self.awards_df)} prêmios")
            print(f"   - Players: {len(self.players_df)} jogadores")
            
        except Exception as e:
            print(f" Erro ao carregar dados: {e}")
            return False
        return True
    
    def preprocess_data(self):
        self.awards_df = self.awards_df[self.awards_df['lgID'] == 'WNBA']
        
        relevant_awards = [
            'Most Valuable Player',
            'Rookie of the Year', 
            'All-Star Game Most Valuable Player',
            'Sixth Woman of the Year',
            'Most Improved Player',
            'WNBA Finals Most Valuable Player',
            'Defensive Player of the Year',
            'Coach of the Year',
            'Kim Perrot Sportsmanship Award'
        ]
        
        self.awards_df = self.awards_df[self.awards_df['award'].isin(relevant_awards)]
        
        print(f" Prêmios: {len(self.awards_df)}")
        
        self._engineer_features()
        
        return True
    
    def _engineer_features(self):
        
        df = self.player_teams_df.copy()
        
        df['points_per_game'] = df['points'] / df['GP']
        df['rebounds_per_game'] = df['rebounds'] / df['GP']
        df['assists_per_game'] = df['assists'] / df['GP']
        df['steals_per_game'] = df['steals'] / df['GP']
        df['blocks_per_game'] = df['blocks'] / df['GP']
        df['turnovers_per_game'] = df['turnovers'] / df['GP']
        df['PF_per_game'] = df['PF'] / df['GP']
        
        df['fg_pct'] = np.where(df['fgAttempted'] > 0, df['fgMade'] / df['fgAttempted'], 0)
        df['ft_pct'] = np.where(df['ftAttempted'] > 0, df['ftMade'] / df['ftAttempted'], 0)
        df['three_pct'] = np.where(df['threeAttempted'] > 0, df['threeMade'] / df['threeAttempted'], 0)
        
        df['minutes_per_game'] = df['minutes'] / df['GP']
        df['field_goal_attempts_per_game'] = df['fgAttempted'] / df['GP']
        df['free_throw_attempts_per_game'] = df['ftAttempted'] / df['GP']
        df['three_point_attempts_per_game'] = df['threeAttempted'] / df['GP']
        
        df['effective_fg_pct'] = (df['fgMade'] + 0.5 * df['threeMade']) / np.where(df['fgAttempted'] > 0, df['fgAttempted'], 1)
        df['true_shooting_attempts'] = df['fgAttempted'] + 0.44 * df['ftAttempted']
        df['true_shooting_pct'] = np.where(df['true_shooting_attempts'] > 0, df['points'] / (2 * df['true_shooting_attempts']), 0)
        
        df['efficiency'] = (df['points'] + df['rebounds'] + df['assists'] + df['steals'] + df['blocks'] - 
                           df['turnovers'] - df['fgAttempted'] - df['fgMade']) / df['GP']
        
        df['double_double_potential'] = ((df['points_per_game'] >= 10).astype(int) + 
                                        (df['rebounds_per_game'] >= 10).astype(int) + 
                                        (df['assists_per_game'] >= 10).astype(int))
        
        self.player_teams_engineered = df
        
        self.feature_columns = [
            'GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds',
            'assists', 'steals', 'blocks', 'turnovers', 'PF', 'fgAttempted', 'fgMade',
            'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade',
            'points_per_game', 'rebounds_per_game', 'assists_per_game',
            'steals_per_game', 'blocks_per_game', 'turnovers_per_game', 'PF_per_game',
            'fg_pct', 'ft_pct', 'three_pct', 'minutes_per_game',
            'field_goal_attempts_per_game', 'free_throw_attempts_per_game',
            'three_point_attempts_per_game', 'effective_fg_pct', 'true_shooting_pct',
            'efficiency', 'double_double_potential'
        ]
        
    
    def prepare_award_data(self, award_name, year):
        actual_winner = self.awards_df[
            (self.awards_df['award'] == award_name) & 
            (self.awards_df['year'] == year)
        ]
        
        if actual_winner.empty:
            return None, None, None, None
        
        actual_winner_id = actual_winner['playerID'].iloc[0]
        
        year_data = self.player_teams_engineered[self.player_teams_engineered['year'] == year]
        
        if year_data.empty:
            return None, None, None, None
        
        year_data = year_data.copy()
        year_data['is_winner'] = (year_data['playerID'] == actual_winner_id).astype(int)
        
        return year_data, actual_winner_id, year_data['playerID'].tolist(), year_data['is_winner'].tolist()
    
    def train_and_predict_award(self, train_years, test_year, award_name):
        print(f"     Treino para {award_name} - Ano {test_year}")
        
        train_data_list = []
        
        for train_year in train_years:
            year_data, _, _, _ = self.prepare_award_data(award_name, train_year)
            if year_data is not None:
                train_data_list.append(year_data)
        
        if not train_data_list:
            print(f"      Sem dados de treino para {award_name}")
            return "N/A", "N/A", 0.0
        
        # Combinar dados de treino
        train_data = pd.concat(train_data_list, ignore_index=True)
        
        # Preparar os dados de teste
        test_data, actual_winner, test_players, test_targets = self.prepare_award_data(award_name, test_year)
        
        if test_data is None or actual_winner is None:
            print(f"      Sem dados de teste ou vencedor real para {award_name} no ano {test_year}")
            return "N/A", "N/A", 0.0
        
        X_train = train_data[self.feature_columns].fillna(0)
        y_train = train_data['is_winner']
        
        X_test = test_data[self.feature_columns].fillna(0)
        
        # Verificar se há vencedores nos dados de treino
        if y_train.sum() == 0:
            print(f"      Sem vencedores nos dados de treino para {award_name}")
            return "N/A", actual_winner, 0.0
        
        # Treinar modelo
        try:
            model = RandomForestClassifier(
                n_estimators=100, 
                random_state=42,
                max_depth=10,
                min_samples_split=5
            )
            
            model.fit(X_train, y_train)
            
            # previsões
            predictions = model.predict_proba(X_test)[:, 1]  # Probabilidade de ser vencedor
            
            best_idx = np.argmax(predictions)
            predicted_winner = test_players[best_idx]
            
            # Calcular acurancy
            accuracy = 1.0 if predicted_winner == actual_winner else 0.0
            
            return predicted_winner, actual_winner, accuracy
            
        except Exception as e:
            print(f"     Erro no treino/prediction: {e}")
            return "N/A", actual_winner, 0.0
    
    def run_sequential_predictions(self):
        print("\n PREVISÕES")
        print("=" * 80)
        
        relevant_awards = self.awards_df['award'].unique()
        all_results = {}
        total_correct = 0
        total_predictions = 0
        
        for award_name in relevant_awards:
            print(f"\n Processing: {award_name}")
            print("-" * 50)
            
            award_results = {}
            award_correct = 0
            award_total = 0
            
            for test_year in range(2, 11):  # Temporadas 2 a 10
                train_years = list(range(1, test_year))  # Dados até ano anterior
                
                predicted, actual, accuracy = self.train_and_predict_award(train_years, test_year, award_name)
                
                if predicted != "N/A" and actual != "N/A":
                    award_total += 1
                    total_predictions += 1
                    if accuracy == 1.0:
                        award_correct += 1
                        total_correct += 1
                
                award_results[test_year] = {
                    'predicted': predicted,
                    'actual': actual, 
                    'correct': accuracy == 1.0
                }
                
                if predicted != "N/A" and actual != "N/A":
                    status = " CORRETO" if accuracy == 1.0 else " ERRADO"
                    print(f"   Temporada {test_year}: {status}")
                    print(f"      Previsão: {predicted}")
                    print(f"      Real: {actual}")
            
            all_results[award_name] = award_results
            
            if award_total > 0:
                award_accuracy = (award_correct / award_total) * 100
                print(f" Accurancy para {award_name}: {award_accuracy:.1f}%")
        
        # Estatísticas finais
        if total_predictions > 0:
            overall_accuracy = (total_correct / total_predictions) * 100
            print(f"\n Accurancy Final: {overall_accuracy:.1f}%")
            print(f" Total de previsões: {total_predictions}")
            print(f" Previsões corretas: {total_correct}")
        
        return all_results
    
    def predict_season_11(self):
        print("\n" + "=" * 60)
        print(" PREVISÃO PARA A TEMPORADA 11")
        print("=" * 60)
        
        relevant_awards = self.awards_df['award'].unique()
        predictions = {}
        
        for award_name in relevant_awards:
            print(f"\n Processando: {award_name}")
            
            # Usar todas as temporadas 1-10 para treino
            train_years = list(range(1, 11))
            
            # Para prever temporada 11, precisamos simular dados
            # Vamos usar o último ano disponível como base
            latest_year = 10
            latest_data = self.player_teams_engineered[self.player_teams_engineered['year'] == latest_year]
            
            if latest_data.empty:
                predictions[award_name] = "N/A"
                continue
            
            train_data_list = []
            for train_year in train_years:
                year_data, _, _, _ = self.prepare_award_data(award_name, train_year)
                if year_data is not None:
                    train_data_list.append(year_data)
            
            if not train_data_list:
                predictions[award_name] = "N/A"
                continue
            
            train_data = pd.concat(train_data_list, ignore_index=True)
            X_train = train_data[self.feature_columns].fillna(0)
            y_train = train_data['is_winner']
            
            if y_train.sum() == 0:
                predictions[award_name] = "N/A"
                continue
            
            # Usar dados do último ano como "teste" para prever temporada 11
            X_test = latest_data[self.feature_columns].fillna(0)
            test_players = latest_data['playerID'].tolist()
            
            try:
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                
                test_predictions = model.predict_proba(X_test)[:, 1]
                best_idx = np.argmax(test_predictions)
                predicted_winner = test_players[best_idx]
                
                predictions[award_name] = predicted_winner
                print(f"Previsão: {predicted_winner}")
                
            except Exception as e:
                predictions[award_name] = "N/A"
                print(f" Erro: {e}")
        
        # Mostrar resultados finais
        print("\n" + "=" * 60)
        print("PREVISÕES FINAIS - TEMPORADA 11")
        print("=" * 60)
        
        for award, winner in predictions.items():
            print(f" {award}:")
            print(f" {winner}")
            print()
        
        return predictions
    
    def display_detailed_results(self, all_results):
        print("\n" + "=" * 100)
        print("TABELA DETALHADA DE RESULTADOS")
        print("=" * 100)
        print(f"{'Prêmio':<35} {'Temp':<6} {'Previsão':<20} {'Real':<20} {'Status':<10}")
        print("-" * 100)
        
        for award_name, results in all_results.items():
            for year, data in results.items():
                if data['predicted'] != "N/A" and data['actual'] != "N/A":
                    status = "Yes" if data['correct'] else "No"
                    print(f"{award_name:<35} {year:<6} {data['predicted']:<20} {data['actual']:<20} {status:<10}")
        
        print("=" * 100)

def main():
    predictor = WNBAAwardPredictor()
    
    if not predictor.load_data():
        return
    
    predictor.preprocess_data()
    
    results = predictor.run_sequential_predictions()
    
    predictor.display_detailed_results(results)
    
    predictor.predict_season_11()
    

if __name__ == "__main__":
    main()