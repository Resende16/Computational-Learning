
from data import HistoricalData, PreseasonData
from processData.loadFeatures_team_ranking import playerStatTeam
from processData.processDataTeams import num_prizes_by_team


def playerStatTeamPrediction(preseasonData:PreseasonData,historicalData:HistoricalData):
    pass 

def predtionsHeuristic(preseasonData:PreseasonData,historicalData:HistoricalData):
    teams=playerStatTeam(preseasonData.teams, preseasonData.players_teams, preseasonData.players,True)
    teams=num_prizes_by_team(teams, preseasonData.players_teams)
    return teams
    



    # Here i just have acess to 
    # coaches.csv: coachID, year, tmID, lgID, stint
    # players_teams.csv: playerID, year, tmID, lgID, stint
    # teams.csv: year, tmID, franchID, lgID, confID, name, arena
    pass