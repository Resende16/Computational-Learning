import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from parser import generate_preseason_data, load_historical_data
from scipy.stats import spearmanr


def train_and_save_model(df, save_path="final_rank_model.pkl"):
    df = df.copy()
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    drop_cols = ['year', 'tmID', 'confID', 'rank', 'playoff', 'W', 'L']
    features = [f for f in numerical_features if f not in drop_cols]

    X = df[features]
    y = df['rank']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestRegressor(n_estimators=500, random_state=42)
    model.fit(X_scaled, y)

    joblib.dump({
        "model": model,
        "scaler": scaler,
        "features": features
    }, save_path)

    print(f"Modelo treinado e guardado em '{save_path}'")
    return model, scaler, features


def standandart_prediction(df, df_history, features):
    df_result = df.copy()

    feature_means = df_history.groupby("tmID")[features].mean()
    for f in features:
        df_result[f] = df_result["tmID"].map(feature_means[f])

    df_result[features] = df_result[features].fillna(df_history[features].mean())
    return df_result


def predict_ranking_by_conference(df_test, df_history, model_path="final_rank_model.pkl"):
    bundle = joblib.load(model_path)
    model = bundle["model"]
    scaler = bundle["scaler"]
    features = bundle["features"]

    df_test_result = pd.DataFrame()

    for conf in df_test['confID'].unique():
        df_conf = df_test[df_test['confID'] == conf].copy()
        
        df_conf = standandart_prediction(df_conf, df_history, features)
        
        X_conf = scaler.transform(df_conf[features])
        df_conf['predicted_rank'] = model.predict(X_conf)
        
        df_conf['predicted_rank'] = df_conf['predicted_rank'].rank(method='min', ascending=True)
        
        df_test_result = pd.concat([df_test_result, df_conf], ignore_index=True)

    df_test_result = df_test_result.sort_values(["confID", "predicted_rank"]).reset_index(drop=True)
    return df_test_result

def evaluate_exact_accuracy(df_predicted, df_actual, conf_col='confID', team_col='tmID', rank_col='predicted_rank'):
    """
    Compara os rankings previstos com os rankings reais por conferência e retorna:
    - percentagem de acertos exatos por conferência
    - média de acertos exatos geral
    """
    results = {}
    total_correct = 0
    total_teams = 0
    
    for conf in df_actual[conf_col].unique():
        # Ranking real
        df_conf_actual = df_actual[df_actual[conf_col] == conf].sort_values('rank')
        real_ranks = df_conf_actual[[team_col, 'rank']].set_index(team_col)['rank'].to_dict()
        
        # Ranking previsto
        df_conf_pred = df_predicted[df_predicted[conf_col] == conf].sort_values(rank_col)
        
        # Contar acertos exatos
        correct = 0
        for _, row in df_conf_pred.iterrows():
            team = row[team_col]
            pred_rank = row[rank_col]
            if team in real_ranks and real_ranks[team] == pred_rank:
                correct += 1
        
        n_teams = len(df_conf_pred)
        accuracy = correct / n_teams if n_teams > 0 else 0
        results[conf] = accuracy
        
        total_correct += correct
        total_teams += n_teams
    
    overall_accuracy = total_correct / total_teams if total_teams > 0 else 0
    return results, overall_accuracy



def evaluate_accuracy_all_years(df_teams, df_history, start_year=2, end_year=10, model_path="final_rank_model.pkl"):
   
    overall_accuracy_by_year = {}
    accuracy_by_conf_by_year = {}

    for year in range(start_year, end_year + 1):
        print(f"\nAvaliação para o ano {year}:")

        df_history_year = df_history[df_history['year'] < year]
        
        # Treinar modelo com histórico até ano-1
        train_and_save_model(df_history_year, save_path=model_path)

        # Gerar dados de pré-temporada para o ano atual
        coaches_preseason, players_preseason, teams_preseason = generate_preseason_data(
            df_coaches, df_players, df_teams, year=year
        )

        # Previsão
        predictions = predict_ranking_by_conference(teams_preseason, df_history_year, model_path=model_path)

        # Dados reais do ano
        df_actual = df_teams[df_teams['year'] == year]

        # Avaliar acurácia
        accuracy_by_conf, overall_accuracy = evaluate_exact_accuracy(predictions, df_actual)
        overall_accuracy_by_year[year] = overall_accuracy
        accuracy_by_conf_by_year[year] = accuracy_by_conf

        print(f"Acurácia geral: {overall_accuracy:.2f}")
        print(f"Acurácia por conferência: {accuracy_by_conf}")

    return overall_accuracy_by_year, accuracy_by_conf_by_year



df_coaches = pd.read_csv("dataset/coaches.csv")
df_players = pd.read_csv("dataset/players_teams.csv")
df_teams = pd.read_csv("dataset/teams.csv")


coaches_preseason, players_preseason, teams_preseason = generate_preseason_data(
    df_coaches, df_players, df_teams, year=10
)
df_series_post_hist,df_players_teams_hist,df_coaches_hist,df_awards_players_hist,df_teams_post_hist= load_historical_data(10)

# Dataset histórico para treino
df_history = pd.read_csv("./processDataSet/output_teams.csv")
train_and_save_model(df_history)


predictions = predict_ranking_by_conference(teams_preseason, df_history)
df_actual = df_teams[df_teams['year'] == 10]  # exemplo

accuracy_by_conf, overall_accuracy = evaluate_exact_accuracy(predictions, df_actual)
print(accuracy_by_conf, overall_accuracy)
print(predictions[['tmID', 'name', 'predicted_rank', 'confID']])
