

import pandas as pd

from models.rankModels.loadFeatures import load_features_historical
from models.rankModels.rankModels import evaluate_exact_accuracy, predict_ranking_by_conference, train_and_save_model
from parser import generate_preseason_data, load_historical_data
from predictions.rankPrections import load_features_preseasonData


    
if __name__ == "__main__":

    df_coaches = pd.read_csv("dataset/coaches.csv")
    df_playersTeams = pd.read_csv("dataset/players_teams.csv")
    df_teams = pd.read_csv("dataset/teams.csv")


    preseasonData = generate_preseason_data(df_coaches, df_playersTeams, df_teams, year=10)
    historicalData = load_historical_data(10)
    print("data loaded")
    # Dataset histórico para treino
    df_teamsTrain=load_features_historical(historicalData,features=["playestatsteam","numprizeteam"])
    print("features loaded")
    train_and_save_model(df_teamsTrain, save_path="final_rank_model.pkl")
    print("trained")
    historicalData={}

    teamsTest=load_features_preseasonData(preseasonData, historicalData, features=["playestatsteam","numprizeteam"])
    predictions = predict_ranking_by_conference(teamsTest, df_teams)

    df_actual = df_teams[df_teams['year'] == 10]  # exemplo

    accuracy_by_conf, overall_accuracy = evaluate_exact_accuracy(predictions, df_actual)
    print(accuracy_by_conf, overall_accuracy)
    print(predictions[['tmID', 'name', 'predicted_rank', 'confID']])
