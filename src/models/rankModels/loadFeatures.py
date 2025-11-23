from turtle import pd
from data import  SeasonData
from processData.processAward import cleanAwards
from processData.processCoaches import cleanCoach, get_past_coach_stats, getCoachAwards
from processData.processDataPlayer_team import applyAge, get_past_player_stats, getNumAwardsPlayer
from processData.processDataTeams import cleanTeams, feature_engineering_teams, getPlayerStatsByTeam, num_prizes_by_team


def clean_feature(historicalData:SeasonData):
    historicalData.coaches= cleanCoach(historicalData.coaches)
    historicalData.teams= cleanTeams(historicalData.teams)
    historicalData.awards= cleanAwards(historicalData.awards)
    return historicalData


def feature_engineering(teamsDf):
    teamsDf=feature_engineering_teams(teamsDf)

    return teamsDf

    
def playerStatTeam(teamsDf, playersTeamsDf,playersDf,test=False):
   
    playersTeamsDf = get_past_player_stats(playersTeamsDf,playersDf)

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
   
def toThepast(historicalData: SeasonData):
    df = historicalData.teams.copy()

    id_cols = ['tmID']
    target_cols = ['rank']       

    df_sorted = df.sort_values(id_cols + ['year']).copy()

    if 'rank' in df_sorted.columns:
        df_sorted['rank_prev'] = (
            df_sorted
            .groupby(id_cols)['rank']
            .shift(1)
            .fillna(0)
        )

    feature_cols = [
        col for col in df.columns
        if col not in id_cols + ['year'] + target_cols
    ]

    df_sorted[feature_cols] = (
        df_sorted
        .groupby(id_cols)[feature_cols]
        .shift(1)
        .fillna(0)
    )

    return df_sorted


#Feature list["playestatsteam","coachprize","pastcoachstats","numprizeteam","ageplayer"]
def load_features(historicalData:SeasonData,features):
    historicalData.teams=toThepast(historicalData)
    historicalData=clean_feature(historicalData)


    teamsDf=historicalData.teams
    
    for feature in features:
        if feature=="feature_engineering":
            teamsDf=feature_engineering(teamsDf)
        if feature=="playestatsteam":
            teamsDf=playerStatTeam(teamsDf, historicalData.players_teams, historicalData.players)
        if feature=="numprizeteam":
            teamsDf=num_prize_team(teamsDf, historicalData.players_teams, historicalData.awards)
       

    return teamsDf 
    