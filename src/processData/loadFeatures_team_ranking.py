
from processData.processAward import cleanAwards
from processData.processCoaches import cleanCoach, get_past_coach_stats, getCoachAwards
from processData.processDataPlayer_team import applyAge, get_past_player_stats, getNumAwardsPlayer
from processData.processDataTeams import cleanTeams, getPlayerStatsByTeam, num_prizes_by_team


def clean_feature(awardsDf, coachesDf, playersDf, teamsDf,playerTeams, seriesPostDf, teamsPostDf):
    coachesDf= cleanCoach(coachesDf)
    teamsDf= cleanTeams(teamsDf)
    awardsDf= cleanAwards(awardsDf)
    
    
def playerStatTeam(teamsDf, playersTeamsDf):
    playersTeamsDf=get_past_player_stats(playersTeamsDf)
    teamsDf=getPlayerStatsByTeam(teamsDf, playersTeamsDf)
    return teamsDf

def coachPrizeFeature(coachesDf, awardsDf):
    coachesDf=getCoachAwards(coachesDf, awardsDf)
    # need to add number of prizes to teams
    return coachesDf

def get_past_coach_stats_feature(coachesDf):
    coachesDf=get_past_coach_stats(coachesDf)
    # need to add number of prizes to teams
    return coachesDf

    
def num_prize_team(teamsDf, playersTeamsDf,awardsDf):
    playersTeamsDf=getNumAwardsPlayer(playersTeamsDf, awardsDf)
    teamsDf=num_prizes_by_team(teamsDf, playersTeamsDf)
    return teamsDf
    
def age_feature(playersTeamsDf, playersDf):
    players_teams=applyAge(playersTeamsDf, playersDf)
    return players_teams
   

def load_features(awardsDf, coachesDf, playersDf, teamsDf, seriesPostDf, teamsPostDf,features):
    pass 
   
    