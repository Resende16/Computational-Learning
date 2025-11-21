
from data import HistoricalData, PreseasonData
from processData.processDataPlayer_team import getPreseason_past_player_stats, getPreseason_num_awards_player
from processData.processDataTeams import getPreseasonPlayerStatsByTeam, num_prizes_by_team, num_prizes_by_team_preseason


def playerStatTeamPrediction(preseasonData:PreseasonData,historicalData:HistoricalData):
    preseasonData=getPreseason_past_player_stats(preseasonData, historicalData)
    preseasonData = getPreseasonPlayerStatsByTeam(preseasonData)
    
    return preseasonData

def num_prizes_by_team_prediction(preseasonData:PreseasonData,historicalData:HistoricalData):
    preseasonData=getPreseason_num_awards_player(preseasonData, historicalData)
    preseasonData=num_prizes_by_team_preseason(preseasonData)
    return preseasonData


    
def load_features_preseasonData(preseasonData:PreseasonData,historicalData:HistoricalData,features):
    for feature in features:
        if feature=="playestatsteam":
            preseasonData=playerStatTeamPrediction(preseasonData, historicalData)
            print("playestatsteam done")
        if feature=="numprizeteam":
            preseasonData=num_prizes_by_team_prediction(preseasonData, historicalData)
            print("numprizeteam done")


    return preseasonData 
    



    # Here i just have acess to 
    # coaches.csv: coachID, year, tmID, lgID, stint
    # players_teams.csv: playerID, year, tmID, lgID, stint
    # teams.csv: year, tmID, franchID, lgID, confID, name, arena
    pass