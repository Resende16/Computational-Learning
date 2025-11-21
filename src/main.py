

import pandas as pd
from models.rankModels import evaluate_exact_accuracy, train_and_save_model, predict_ranking_by_conference
from parser import generate_preseason_data, load_historical_data
from predictions.rankPrections import predtionsHeuristic
from processData.loadFeatures_team_ranking import load_features

    
if __name__ == "__main__":

    df_coaches = pd.read_csv("dataset/coaches.csv")
    df_players = pd.read_csv("dataset/players_teams.csv")
    df_teams = pd.read_csv("dataset/teams.csv")


    coaches_preseason, players_preseason, teams_preseason = generate_preseason_data(
        df_coaches, df_players, df_teams, year=10
    )
    historicalData = load_historical_data(10)
    print("data loaded")
    # Dataset histórico para treino
    df_teamsTrain=load_features(historicalData,features=["playestatsteam","numprizeteam"])
    print("features loaded")
    train_and_save_model(df_teamsTrain, save_path="final_rank_model.pkl")
    print("trained")
    historicalData={}

    teamsTest=predtionsHeuristic(coaches_preseason, players_preseason, teams_preseason,df_players)
    predictions = predict_ranking_by_conference(teamsTest, df_teams)

    df_actual = df_teams[df_teams['year'] == 10]  # exemplo

    accuracy_by_conf, overall_accuracy = evaluate_exact_accuracy(predictions, df_actual)
    print(accuracy_by_conf, overall_accuracy)
    print(predictions[['tmID', 'name', 'predicted_rank', 'confID']])
