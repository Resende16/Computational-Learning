import pandas as pd
from data import  SeasonData
from processData.processAward import cleanAwards
from processData.processCoaches import add_coach_playoff_progress_prev, add_coach_tenure_years, add_coach_total_experience_prev, cleanCoach, get_past_coach_stats, getCoachAwards
from processData.processDataPlayer_team import   build_prev_player_features_df, engineer_player_features, get_past_player_stats, get_top_players_by_year,  getNumAwardsPlayer, merge_awards_into_player_feats
from processData.processDataTeams import add_coach_past_stats_to_teams, add_rank_momentum_feature, add_same_coach_feature, add_team_avg_age, add_top_player_counts_to_teams, cleanTeams, feature_engineering_teams, getPlayerFeatureStatsByTeam, getPlayerStatsByTeam, getPlayerStatsByTeamX, num_prizes_by_team, playoff_streak
from processData.processDataPlayers import clean_players_df
from data_imputation.teams_imputation import impute_with_model

def clean_feature(historicalData:SeasonData):
    historicalData.coaches = cleanCoach(historicalData.coaches)
    historicalData.teams   = cleanTeams(historicalData.teams)
    historicalData.awards  = cleanAwards(historicalData.awards)
    historicalData.players = clean_players_df(historicalData.players)
    historicalData.teams   = feature_engineering_teams(historicalData.teams)
    return historicalData


def feature_engineeringX(teamsDf):
    teamsDf=feature_engineering_teams(teamsDf)

    return teamsDf

def add_team_strength_index(df):
    df = df.copy()
    df['team_strength_index'] = (
        0.4 * df['net_rating'] +
        0.3 * df['point_diff'] +
        0.4 * df['win_pct'] +
        0.2 * df['away_win_pct'] +
        0.2 * df['conf_win_pct'] +
        0.1 * df['reb_margin'] +
        0.2 * df['playoff_progress']     )
    
    return df




def add_coach_award_index(df):
    df = df.copy()
    df['coach_award_index'] = (
        0.3 * df['coach_playoff_progress_prev_year'] +
        0.3 * df['coach_post_wins_prev_year'] -
        0.2 * df['coach_post_losses_prev_year'] +
        0.2 * df['coach_won_prev_year'] +
        0.2 * df['team_num_awards_last']     )
    return df

    

def feature_engineering(teamsDf):
    teamsDf=feature_engineering_teams(teamsDf)

    return teamsDf

    
def playerStatTeam(teamsDf, playersTeamsDf,playersDf,test=False):
   
    playersTeamsDf = get_past_player_stats(playersTeamsDf,playersDf)

    teamsDf=getPlayerStatsByTeam(teamsDf, playersTeamsDf)
    
    return teamsDf
def playerTopX(teamsDf, playersTeamsDf,playersDf,awardsDf,n_top=7):
    player_feats = build_prev_player_features_df(playersTeamsDf)
    player_feats = merge_awards_into_player_feats(player_feats, awardsDf)

    top_off = get_top_players_by_year(player_feats, top_x=n_top, metric='offensive',
                                    alpha_stats=1.0, beta_awards=1.0)
    top_def = get_top_players_by_year(player_feats, top_x=n_top, metric='defensive',
                                    alpha_stats=1.0, beta_awards=1.0)

    top_players = pd.concat([top_off, top_def], ignore_index=True)

    teamsDf = add_top_player_counts_to_teams(teamsDf, playersTeamsDf, top_players)
    return teamsDf

def playerStatTeamXEngeener(teamsDf, playersTeamsDf,playersDf,n_top=7):
    
    dfPlayerTeam = build_prev_player_features_df(playersTeamsDf)
    teamsDf = getPlayerFeatureStatsByTeam(teamsDf, dfPlayerTeam, top_n=n_top)
    return teamsDf

def playerStatTeamX(teamsDf, playersTeamsDf,playersDf,test=False,n_top=7):
   
    playersTeamsDf = get_past_player_stats(playersTeamsDf,playersDf)

    teamsDf=getPlayerStatsByTeamX(teamsDf, playersTeamsDf,n_top)
    
    return teamsDf



def add_ranking_momentum_feature(teamsDf):
    teamsDf=add_rank_momentum_feature(teamsDf)
    return teamsDf

def dropTeamStats(teamsDf: pd.DataFrame) -> pd.DataFrame:
   
    teamsDf = teamsDf.copy()

    team_stat_cols = [
        'won', 'lost', 'homeW', 'homeL', 'awayW', 'awayL', 'confW', 'confL',
        'home_win_pct', 'away_win_pct', 'conf_win_pct',

        'point_diff', 'net_rating', 'off_rating', 'def_rating',

        'fg_pct', 'ft_pct', 'three_pct',
        'opp_fg_pct', 'opp_ft_pct', 'opp_three_pct',
        'true_shooting_pct', 'effective_fg_pct',

        'assist_to_to', 'turnover_pct',

        'reb_margin', 'off_reb_pct', 'def_reb_pct',

        'pf_per_game', 'opp_pf_per_game',
        'pts_per_game', 'reb_per_game', 'ast_per_game',
        'blk_per_game', 'stl_per_game',

        'possessions_total', 'possessions',

        'o_fgm', 'o_fga', 'o_ftm', 'o_fta', 'o_3pm', 'o_3pa',
        'o_oreb', 'o_dreb', 'o_reb', 'o_asts', 'o_pf', 'o_stl', 'o_to', 'o_blk', 'o_pts',
        'd_fgm', 'd_fga', 'd_ftm', 'd_fta', 'd_3pm', 'd_3pa',
        'd_oreb', 'd_dreb', 'd_reb', 'd_asts', 'd_pf', 'd_stl', 'd_to', 'd_blk', 'd_pts','GP',
    ]

    cols_to_drop = [c for c in team_stat_cols if c in teamsDf.columns]
    teamsDf = teamsDf.drop(columns=cols_to_drop)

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
    target_cols = ['rank', "win_pct"]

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



def get_past_coach_stats_feature2(teamsDf, coachesDf, awardsDf):
    coachesDf = get_past_coach_stats(coachesDf)
    coachesDf = getCoachAwards(coachesDf, awardsDf)
    coachesDf = add_coach_playoff_progress_prev(coachesDf, teamsDf)
    coachesDf = add_coach_total_experience_prev(coachesDf)
    coachesDf = add_coach_tenure_years(coachesDf)  
    teamsDf = add_coach_past_stats_to_teams(teamsDf, coachesDf)
    return teamsDf




def toThepastImputa(historicalData: SeasonData):
    df = historicalData.teams.copy()

    id_cols = ['tmID', 'confID']
    target_cols = ['rank']

    df_sorted = df.sort_values(id_cols + ['year']).copy()

    # flag: não há passado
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

    cols_to_fill = feature_cols + ['prev_rank']
    numeric_cols_to_fill = [
        c for c in cols_to_fill
        if pd.api.types.is_numeric_dtype(df_sorted[c])
    ]

    mask_has_past = df_sorted['no_past_data'] == 0
    df_sorted.loc[mask_has_past, numeric_cols_to_fill] = (
        df_sorted.loc[mask_has_past, numeric_cols_to_fill].fillna(0)
    )

    df_sorted = impute_with_model(
        df_sorted=df_sorted,
        numeric_cols_to_fill=numeric_cols_to_fill,
        team_player=historicalData.players_teams,
    )

    return df_sorted


#Feature list["playestatsteam","coachprize","pastcoachstats","numprizeteam","ageplayer"]
def load_features(historicalData:SeasonData,features,testYear):
    historicalData=clean_feature(historicalData)

    teamsDf=historicalData.teams
    teams_stats=False
    for feature in features:
        if feature=="toThepastImputa":
            teams_stats=True
            teamsDf=toThepastImputa(historicalData)
        if feature=="ToThepastI":#Acesso ao rank antrior 
            teams_stats=True
            teamsDf=toThepastI(historicalData)
        if feature=="momentumRank":
            teamsDf=add_ranking_momentum_feature(teamsDf)
        if feature=="ageplayer":
            teamsDf=age_feature(teamsDf, historicalData.players_teams, historicalData.players)
        if feature=="topPlayerLow":
            teamsDf=playerTopX(teamsDf, historicalData.players_teams, historicalData.players,historicalData.awards,n_top=10)
        if feature=="topPlayerHigh":
            teamsDf=playerTopX(teamsDf, historicalData.players_teams, historicalData.players,historicalData.awards,n_top=25)
        if feature=="topPlayerHighVery":
            teamsDf=playerTopX(teamsDf, historicalData.players_teams, historicalData.players,historicalData.awards,n_top=50)
        if feature=="feature_engineeringAgr":
            teamsDf=add_team_strength_index(teamsDf)
        if feature=="playerStatTeamXEngeener":
            teamsDf=playerStatTeamXEngeener(teamsDf, historicalData.players_teams, historicalData.players,n_top=5)
        if feature=="playestatsteam5":
            teamsDf=playerStatTeamX(teamsDf, historicalData.players_teams, historicalData.players, n_top=5)
        if feature=="playestatsteam":
            teamsDf=playerStatTeam(teamsDf, historicalData.players_teams, historicalData.players)
        if feature=="numprizeteam":
            teamsDf=num_prize_team(teamsDf, historicalData.players_teams, historicalData.awards)
        if feature=="coachStatsAgr":
            teamsDf=get_past_coach_stats_feature(teamsDf, historicalData.coaches,awardsDf=historicalData.awards)
            teamsDf=add_coach_award_index(teamsDf)
        if feature=="sameCoach":
            teamsDf=sameCoachFeature(teamsDf, historicalData.coaches)
    
    if not teams_stats:
        teamsDf=dropTeamStats(teamsDf)
    teamsDf=teamsDf.fillna(0)
    return teamsDf 
    

    

