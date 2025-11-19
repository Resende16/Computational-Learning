import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from parser import generate_preseason_data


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


df_coaches = pd.read_csv("dataset/coaches.csv")
df_players = pd.read_csv("dataset/players_teams.csv")
df_teams = pd.read_csv("dataset/teams.csv")

# Função do teu parser que cria features pré-season
coaches_preseason, players_preseason, teams_preseason = generate_preseason_data(
    df_coaches, df_players, df_teams, year=10
)

# Dataset histórico para treino
df_history = pd.read_csv("./processDataSet/output_teams.csv")
train_and_save_model(df_history)

predictions = predict_ranking_by_conference(teams_preseason, df_history)

print(predictions[['tmID', 'name', 'predicted_rank', 'confID']])
