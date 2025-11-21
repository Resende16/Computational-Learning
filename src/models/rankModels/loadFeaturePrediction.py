
from data import HistoricalData, PreseasonData
from processData.processDataPlayer_team import getPreseason_past_player_stats, getPreseason_num_awards_player
from processData.processDataTeams import  get_last_year_engineered_features, get_pass_stats, getPreseasonPlayerStatsByTeam, num_prizes_by_team, num_prizes_by_team_preseason

def team_prediction_features(preseasonData:PreseasonData,historicalData:HistoricalData):
    preseasonData=get_pass_stats(preseasonData, historicalData)
    return preseasonData

def  feature_engineering_teams_prediction(preseasonData:PreseasonData,historicalData:HistoricalData):
    preseasonData=get_last_year_engineered_features(preseasonData)
    return preseasonData
    

def playerStatTeamPrediction(preseasonData:PreseasonData,historicalData:HistoricalData):
    preseasonData=getPreseason_past_player_stats(preseasonData, historicalData)
    preseasonData = getPreseasonPlayerStatsByTeam(preseasonData)
    
    return preseasonData

def num_prizes_by_team_prediction(preseasonData:PreseasonData,historicalData:HistoricalData):
    preseasonData=getPreseason_num_awards_player(preseasonData, historicalData)
    preseasonData=num_prizes_by_team_preseason(preseasonData)
    return preseasonData


    
def load_features_preseasonData(preseasonData:PreseasonData,historicalData:HistoricalData,features):
    preseasonData=team_prediction_features(preseasonData, historicalData)
    for feature in features:
        if feature=="feature_engineering":
            preseasonData=feature_engineering_teams_prediction(preseasonData, historicalData)
        if feature=="playestatsteam":
            preseasonData=playerStatTeamPrediction(preseasonData, historicalData)
        if feature=="numprizeteam":
            preseasonData=num_prizes_by_team_prediction(preseasonData, historicalData)


    return preseasonData 
    



    # Here i just have acess to 
    # coaches.csv: coachID, year, tmID, lgID, stint
    # players_teams.csv: playerID, year, tmID, lgID, stint
    # teams.csv: year, tmID, franchID, lgID, confID, name, arena
    pass