import pandas as pd
from data import  SeasonData
from processData.processAward import cleanAwards
from processData.processCoaches import add_coach_playoff_progress_prev, add_coach_total_experience_prev, cleanCoach, get_past_coach_stats, getCoachAwards
from processData.processDataPlayer_team import  build_prev_player_features_df, get_past_player_stats,  getNumAwardsPlayer
from processData.processDataTeams import add_coach_past_stats_to_teams, add_same_coach_feature, add_team_avg_age, cleanTeams, feature_engineering_teams, getPlayerFeatureStatsByTeam, getPlayerStatsByTeam, getPlayerStatsByTeamX, num_prizes_by_team, playoff_streak
from processData.processDataPlayers import clean_players_df

def clean_feature(historicalData:SeasonData):
    historicalData.coaches= cleanCoach(historicalData.coaches)
    historicalData.teams= cleanTeams(historicalData.teams)
    historicalData.awards= cleanAwards(historicalData.awards)
    historicalData.players=clean_players_df(historicalData.players)
    return historicalData


def feature_engineering(teamsDf):
    teamsDf=feature_engineering_teams(teamsDf)

    return teamsDf

    
def playerStatTeam(teamsDf, playersTeamsDf,playersDf,test=False):
   
    playersTeamsDf = get_past_player_stats(playersTeamsDf,playersDf)

    teamsDf=getPlayerStatsByTeam(teamsDf, playersTeamsDf)
    
    return teamsDf


def playerStatTeamXEngeener(teamsDf, playersTeamsDf,playersDf,n_top=7):
    
    dfPlayerTeam = build_prev_player_features_df(playersTeamsDf)
    teamsDf = getPlayerFeatureStatsByTeam(teamsDf, dfPlayerTeam, top_n=n_top)
    return teamsDf

def playerStatTeamX(teamsDf, playersTeamsDf,playersDf,test=False,n_top=7):
   
    playersTeamsDf = get_past_player_stats(playersTeamsDf,playersDf)

    teamsDf=getPlayerStatsByTeamX(teamsDf, playersTeamsDf,n_top)
    
    return teamsDf

def get_past_coach_stats_feature1(teamsDf, coachesDf, awardsDf):
    coachesDf = get_past_coach_stats(coachesDf)
    coachesDf = getCoachAwards(coachesDf, awardsDf)
    coachesDf = add_coach_playoff_progress_prev(coachesDf, teamsDf)
    #teamsDf  = add_coach_past_stats_to_teams(teamsDf, coachesDf)
    return teamsDf




def get_past_coach_stats_feature(teamsDf, coachesDf, awardsDf):
    coachesDf = get_past_coach_stats(coachesDf)
    coachesDf = getCoachAwards(coachesDf, awardsDf)
    coachesDf = add_coach_playoff_progress_prev(coachesDf, teamsDf)
    coachesDf = add_coach_total_experience_prev(coachesDf)
    teamsDf  = add_coach_past_stats_to_teams(teamsDf, coachesDf)
    return teamsDf

    
def num_prize_team(teamsDf, playersTeamsDf,awardsDf):
    playersTeamsDf=getNumAwardsPlayer(playersTeamsDf, awardsDf)
    teamsDf=num_prizes_by_team(teamsDf, playersTeamsDf)
    return teamsDf
    
def age_feature(teamsDf, playersTeamsDf, playersDf):
   teamsDf=add_team_avg_age(teamsDf, playersTeamsDf, playersDf)
   return teamsDf


def sameCoachFeature(teamsDf, coachesDf):
    teamsDf=add_same_coach_feature(teamsDf, coachesDf)
    return teamsDf

def add_playoff_streak_feature(teamsDf):
    teamsDf=playoff_streak(teamsDf)
    return teamsDf
    


def toThepastI(historicalData: SeasonData):
    df = historicalData.teams.copy()

    id_cols = ['tmID', 'confID',]
    target_cols = ['rank']

    df_sorted = df.sort_values(id_cols + ['year']).copy()

    df_sorted['no_past_data'] = (
        df_sorted
        .groupby(id_cols)['year']
        .shift(1)
        .isna()
        .astype(int)
    )

    if 'rank' in df_sorted.columns:
        df_sorted['prev_rank'] = (
            df_sorted
            .groupby(id_cols)['rank']
            .shift(1)
        )

    feature_cols = [
        col for col in df.columns
        if col not in id_cols + ['year'] + target_cols
    ]

    df_sorted[feature_cols] = (
        df_sorted
        .groupby(id_cols)[feature_cols]
        .shift(1)
    )

    # só colunas numéricas vamos preencher com média/0
    cols_to_fill = feature_cols + ['prev_rank']
    numeric_cols_to_fill = [
        c for c in cols_to_fill
        if pd.api.types.is_numeric_dtype(df_sorted[c])
    ]

    # 1) equipas com passado: NaN -> 0
    mask_has_past = df_sorted['no_past_data'] == 0
    df_sorted.loc[mask_has_past, numeric_cols_to_fill] = (
        df_sorted.loc[mask_has_past, numeric_cols_to_fill].fillna(0)
    )

    # 2) equipas sem passado: usar média por (year, confID)
    mask_no_past = df_sorted['no_past_data'] == 1
    df_tmp = df_sorted.copy()

    df_tmp[numeric_cols_to_fill] = (
        df_tmp
        .groupby(['year', 'confID'])[numeric_cols_to_fill]
        .transform(lambda x: x.fillna(x.mean()))
    )

    df_sorted.loc[mask_no_past, numeric_cols_to_fill] = df_tmp.loc[mask_no_past, numeric_cols_to_fill]

    return df_sorted



def toThepast(historicalData: SeasonData):
    df = historicalData.teams.copy()

    id_cols = ['tmID', 'confID',]
    target_cols = ['rank']

    df_sorted = df.sort_values(id_cols + ['year']).copy()

    df_sorted['no_past_data'] = (
        df_sorted
        .groupby(id_cols)['year']
        .shift(1)
        .isna()
        .astype(int)
    )


    feature_cols = [
        col for col in df.columns
        if col not in id_cols + ['year'] + target_cols
    ]

    df_sorted[feature_cols] = (
        df_sorted
        .groupby(id_cols)[feature_cols]
        .shift(1)
    )

    # só colunas numéricas vamos preencher com média/0
    cols_to_fill = feature_cols 
    numeric_cols_to_fill = [
        c for c in cols_to_fill
        if pd.api.types.is_numeric_dtype(df_sorted[c])
    ]

    # 1) equipas com passado: NaN -> 0
    mask_has_past = df_sorted['no_past_data'] == 0
    df_sorted.loc[mask_has_past, numeric_cols_to_fill] = (
        df_sorted.loc[mask_has_past, numeric_cols_to_fill].fillna(0)
    )

    # 2) equipas sem passado: usar média por (year, confID)
    mask_no_past = df_sorted['no_past_data'] == 1
    df_tmp = df_sorted.copy()

    df_tmp[numeric_cols_to_fill] = (
        df_tmp
        .groupby(['year', 'confID'])[numeric_cols_to_fill]
        .transform(lambda x: x.fillna(x.mean()))
    )

    df_sorted.loc[mask_no_past, numeric_cols_to_fill] = df_tmp.loc[mask_no_past, numeric_cols_to_fill]

    return df_sorted

def apply_toThepast_only_test_year(historicalData: SeasonData, testYear: int):
    # 1) separar train e test
    df_all = historicalData.teams.copy()
    df_test = df_all[df_all['year'] == testYear].copy()
    df_train = df_all[df_all['year'] != testYear].copy()

    # 2) aplicar toThepast só ao ano de teste
    #    (usa uma cópia de SeasonData com apenas esse ano)
    temp = SeasonData(
        teams=df_test,
        players=historicalData.players,
        players_teams=historicalData.players_teams,
        coaches=historicalData.coaches,
        awards=historicalData.awards,
        series_post=historicalData.series_post,
        teams_post=historicalData.teams_post,
    )
    df_test_past = toThepast(temp)

    # 3) voltar a juntar, substituindo o ano de teste
    df_merged = pd.concat([df_train, df_test_past], ignore_index=True)
    df_merged = df_merged.sort_values(['year', 'tmID']).reset_index(drop=True)
    return df_merged

#Feature list["playestatsteam","coachprize","pastcoachstats","numprizeteam","ageplayer"]
def load_features(historicalData:SeasonData,features,testYear):
    historicalData=clean_feature(historicalData)

    teamsDf=historicalData.teams
    
    for feature in features:
        if feature == "toTheFuture":
            if testYear is None:
                raise ValueError("Precisas de passar testYear para usar toTheFuture")
            teamsDf = apply_toThepast_only_test_year(historicalData, testYear)
        if feature=="ToThepastI":#Acesso ao rank antrior 
            teamsDf=toThepastI(historicalData)
        if feature=="ToThepast":#Não acesso ao rank anterior
            teamsDf=toThepast(historicalData)
        if feature=="ageplayer":
            teamsDf=age_feature(teamsDf, historicalData.players_teams, historicalData.players)
        if feature=="playoffStreak":
            teamsDf=add_playoff_streak_feature(teamsDf)
        if feature=="feature_engineering":
            teamsDf=feature_engineering(teamsDf)
        if feature=="playerStatTeamXEngeener":
            teamsDf=playerStatTeamXEngeener(teamsDf, historicalData.players_teams, historicalData.players,n_top=5)
        if feature=="playestatsteam5":
            teamsDf=playerStatTeamX(teamsDf, historicalData.players_teams, historicalData.players, n_top=5)
        if feature=="playestatsteam":
            teamsDf=playerStatTeam(teamsDf, historicalData.players_teams, historicalData.players)
        if feature=="numprizeteam":
            teamsDf=num_prize_team(teamsDf, historicalData.players_teams, historicalData.awards)
        if feature=="coachStats":
            teamsDf=get_past_coach_stats_feature(teamsDf, historicalData.coaches,awardsDf=historicalData.awards)
        if feature=="sameCoach":
            teamsDf=sameCoachFeature(teamsDf, historicalData.coaches)
       
    teamsDf=teamsDf.fillna(0)
    return teamsDf 
    

    

