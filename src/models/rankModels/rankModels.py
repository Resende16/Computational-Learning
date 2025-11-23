import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

from models.rankModels.loadFeatures import load_features
from parser import get_season_with_preseason




def train_and_save_model(df):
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



    return model, scaler, features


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


def evaluate_accuracy_all_years_v2(
    df_teams,
    start_year=2,
    end_year=10,
    features=[]
    ):
    overall_accuracy_by_year = {}
    accuracy_by_conf_by_year = {}

    for year in range(start_year, end_year + 1):


        seasonData = get_season_with_preseason(year)

        df_all_features = load_features(seasonData, features=features)

        df_train = df_all_features[df_all_features['year'] < year].copy()
        df_test  = df_all_features[df_all_features['year'] == year].copy()

        df_train.to_csv(f"features_year_{year}_train.csv", index=False)
        df_test.to_csv(f"features_year_{year}_test.csv", index=False)
        
        
        
        model, scaler, featuresModel = train_and_save_model(df_train)
        predictions = predict_ranking_by_conference(df_test, model, scaler, featuresModel)
        
        df_actual = df_teams[df_teams['year'] == year]
        conf_map = {'EA': 0, 'WE': 1}
        df_actual['confID'] = df_actual['confID'].map(conf_map)


        """   print(
        df_actual
            .sort_values('rank')
            .loc[:, ['tmID', 'confID', 'rank']])

        print(
            predictions
                .sort_values('predicted_rank')
                .loc[:, ['tmID', 'confID', 'predicted_rank']] )
                
        """


        accuracy_by_conf, overall_accuracy = evaluate_exact_accuracy(predictions, df_actual)

        overall_accuracy_by_year[year] = overall_accuracy
        accuracy_by_conf_by_year[year] = accuracy_by_conf

       
    return overall_accuracy_by_year, accuracy_by_conf_by_year

"""
Base case 
Overall accuracy by year: {2: 0.125, 3: 0.1875, 4: 0.21428571428571427, 5: 0.23076923076923078, 6: 0.3076923076923077, 7: 0.21428571428571427, 8: 0.15384615384615385, 9: 0.21428571428571427, 10: 0.3076923076923077}
Accuracy by conference by year: {2: {'EA': 0.125, 'WE': 0.125}, 3: {'EA': 0.125, 'WE': 0.25}, 4: {'EA': 0.14285714285714285, 'WE': 0.2857142857142857}, 5: {'EA': 0.0, 'WE': 0.42857142857142855}, 6: {'EA': 0.16666666666666666, 'WE': 0.42857142857142855}, 7: {'EA': 0.14285714285714285, 'WE': 0.2857142857142857}, 8: {'EA': 0.16666666666666666, 'WE': 0.14285714285714285}, 9: {'EA': 0.2857142857142857, 'WE': 0.14285714285714285}, 10: {'EA': 0.14285714285714285, 'WE': 0.5}}
"""