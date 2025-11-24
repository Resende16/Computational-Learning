import pandas as pd

import numpy as np

from processData.processDataPlayer_team import applyAge





def feature_engineering_teams(df: pd.DataFrame) -> pd.DataFrame:

    # value get from basket statistics formulas  
    
    df['possessions_total'] = 0.5 * (
        (df['o_fga'] + 0.4 * df['o_fta'] - 1.07 * (df['o_oreb'] / (df['o_oreb'] + df['d_dreb'])) * (df['o_fga'] - df['o_fgm']) + df['o_to'])
    + (df['d_fga'] + 0.4 * df['d_fta'] - 1.07 * (df['d_oreb'] / (df['d_oreb'] + df['o_dreb'])) * (df['d_fga'] - df['d_fgm']) + df['d_to'])
    )

    # possessions por jogo (o valor que “devia” estar perto de 90–110)
    df['possessions'] = df['possessions_total'] / df['GP']

    df['off_rating'] = (df['o_pts'] / df['possessions'])        # pontos por posse
    df['def_rating'] = (df['d_pts'] / df['possessions'])
    df['net_rating'] = df['off_rating'] - df['def_rating']
        

    df['point_diff'] = df['o_pts'] - df['d_pts']

    # Shooting percentages
    df['fg_pct'] = np.where(df['o_fga'] > 0, df['o_fgm'] / df['o_fga'], 0)
    df['ft_pct'] = np.where(df['o_fta'] > 0, df['o_ftm'] / df['o_fta'], 0)
    df['three_pct'] = np.where(df['o_3pa'] > 0, df['o_3pm'] / df['o_3pa'], 0)
    df['opp_fg_pct'] = np.where(df['d_fga'] > 0, df['d_fgm'] / df['d_fga'], 0)
    df['opp_ft_pct'] = np.where(df['d_fta'] > 0, df['d_ftm'] / df['d_fta'], 0)
    df['opp_three_pct'] = np.where(df['d_3pa'] > 0, df['d_3pm'] / df['d_3pa'], 0)

    # Ratings
   
    # Ratios
    df['assist_to_to'] = np.where(df['o_to'] > 0, df['o_asts'] / df['o_to'], 0)
    df['turnover_pct'] = np.where(
        (df['o_fga'] + 0.44 * df['o_fta'] + df['o_to']) > 0,
        df['o_to'] / (df['o_fga'] + 0.44 * df['o_fta'] + df['o_to']),
        0
    )

    # Rebounds
    df['reb_margin'] = df['o_reb'] - df['d_reb']
    df['off_reb_pct'] = np.where(
        (df['o_oreb'] + df['d_dreb']) > 0,
        df['o_oreb'] / (df['o_oreb'] + df['d_dreb']),
        0
    )
    df['def_reb_pct'] = np.where(
        (df['o_dreb'] + df['d_oreb']) > 0,
        df['o_dreb'] / (df['o_dreb'] + df['d_oreb']),
        0
    )

    # Advanced shooting
    df['true_shooting_pct'] = np.where(
        (df['o_fga'] + 0.44 * df['o_fta']) > 0,
        df['o_pts'] / (2 * (df['o_fga'] + 0.44 * df['o_fta'])),
        0
    )
    df['effective_fg_pct'] = np.where(df['o_fga'] > 0, (df['o_fgm'] + 0.5 * df['o_3pm']) / df['o_fga'], 0)

    # Fouls and per-game stats
    df['pf_per_game'] = df['o_pf'] / df['GP']
    df['opp_pf_per_game'] = df['d_pf'] / df['GP']

    # Basic per-game stats
    df['pts_per_game'] = df['o_pts'] / df['GP']
    df['reb_per_game'] = df['o_reb'] / df['GP']
    df['ast_per_game'] = df['o_asts'] / df['GP']
    df['blk_per_game'] = df['o_blk'] / df['GP']
    df['stl_per_game'] = df['o_stl'] / df['GP']

    # Win rates
    df['win_pct'] = np.where(df['GP'] > 0, df['won'] / df['GP'], 0)
    df['home_win_pct'] = np.where((df['homeW'] + df['homeL']) > 0, df['homeW'] / (df['homeW'] + df['homeL']), 0)
    df['away_win_pct'] = np.where((df['awayW'] + df['awayL']) > 0, df['awayW'] / (df['awayW'] + df['awayL']), 0)
    df['conf_win_pct'] = np.where((df['confW'] + df['confL']) > 0, df['confW'] / (df['confW'] + df['confL']), 0)


    df = df.sort_values(['tmID', 'year'])

    df['win_pct_prev2'] = df.groupby('tmID')['win_pct'].shift(1)
    df['net_rating_prev2'] = df.groupby('tmID')['net_rating'].shift(1)

    df['win_pct_trend_2y'] = df['win_pct'] - df['win_pct_prev2']
    df['net_rating_trend_2y'] = df['net_rating'] - df['net_rating_prev2']

    for col in ['win_pct_prev2', 'net_rating_prev2', 'win_pct_trend_2y', 'net_rating_trend_2y']:
        df[col] = df[col].fillna(0)

    # --- Remove redundant raw attributes ---
    redundant_cols = [
        # Offensive
        'o_fgm', 'o_fga', 'o_ftm', 'o_fta', 'o_3pm', 'o_3pa',
        'o_oreb', 'o_dreb', 'o_reb', 'o_asts', 'o_pf', 'o_stl', 'o_to', 'o_blk', 'o_pts',
        # Defensive
        'd_fgm', 'd_fga', 'd_ftm', 'd_fta', 'd_3pm', 'd_3pa',
        'd_oreb', 'd_dreb', 'd_reb', 'd_asts', 'd_pf', 'd_stl', 'd_to', 'd_blk', 'd_pts'
    ]
    df = df.drop(columns=[col for col in redundant_cols if col in df.columns])

    return df
""" 
def get_last_year_engineered_features(preseasonData: PreseasonData):
    teams_augmented=feature_engineering_teams(preseasonData.teams)
    
    preseasonData_augmented = PreseasonData(
        coaches=preseasonData.coaches,
        player_teams=preseasonData.player_teams,  
        teams=teams_augmented
    )
    return preseasonData_augmented
 """

""" 

def get_pass_stats(preseasonData: PreseasonData, historicalData: HistoricalData):

    year = preseasonData.teams['year'].iloc[0]
    teams_preseason = preseasonData.teams.copy()
    teams_hist = historicalData.teams[historicalData.teams['year'] < year].copy()

    last_season_per_team = teams_hist.groupby('tmID')['year'].max().reset_index()
    last_stats = teams_hist.merge(last_season_per_team, on=['tmID', 'year'], how='inner')

    cols_to_add = [col for col in last_stats.columns if col not in ['year', 'lgID', 'tmID', 'franchID', 'confID', 'name', 'arena']]
    last_stats = last_stats[['tmID', 'year'] + cols_to_add]
    last_stats = last_stats.rename(columns={'year': 'prev_year'})


    teams_augmented = pd.merge(
        teams_preseason,
        last_stats,
        how='left',
        on='tmID'
    )
    


    preseasonData_augmented = PreseasonData(
        coaches=preseasonData.coaches,
        player_teams=preseasonData.player_teams,  
        teams=teams_augmented
    )

    return preseasonData_augmented

 """

    
def encode_confID(df: pd.DataFrame) -> pd.DataFrame:
    df['confID'] = df['confID'].replace({'EA': 0, 'WE': 1})
    df['confID'] = df['confID'].infer_objects(copy=False)

    return df

def progress(row):
        if pd.isna(row['firstRound']):
            return 0  # Did not make playoffs
        elif row['firstRound'] == 'L' or pd.isna(row['semis'] ):
            return 1  # Eliminated in first round
        elif row['semis'] == 'L' or pd.isna(row['finals']):
            return 2  # Eliminated in semifinals
        elif row['finals']=='L'  :
            return 3  # No finals info → eliminated in semis
        else:
            return 4 # Reached finals or won championship
    


def encode_playoff_progress(df: pd.DataFrame) -> pd.DataFrame:
    for col in ['firstRound', 'semis', 'finals']:
        if col not in df.columns:
            df[col] = pd.NA
    
   
    df['playoff_progress'] = df.apply(progress, axis=1)
    df = df.drop(columns=['firstRound', 'semis', 'finals'])
    return df


def getPreviusPlayof(teams):
    teams['playoff_progress_past']=teams.groupby('tmID')['playoff_progress'].shift(1)
    return teams
""" 
def num_prizes_by_team_preseason(preseasonData: PreseasonData):

    teams = preseasonData.teams.copy()
    players = preseasonData.player_teams.copy()

    playerTeams = players.merge(teams, on=['tmID', 'year'], how='left')

    team_prizes = (
        playerTeams.groupby(['tmID', 'year'])['num_award_last']
        .sum()
        .reset_index()
        .rename(columns={'num_award_last': 'team_num_awards_last'})
    )

    # Junta ao DataFrame das equipas e preenche com zero onde não houver dados
    teams_augmented = teams.merge(team_prizes, on=["tmID", "year"], how="left")
    teams_augmented['team_num_awards_last'] = teams_augmented['team_num_awards_last'].fillna(0)

    # Atualiza o PreseasonData
    preseasonData_augmented = PreseasonData(
        coaches=preseasonData.coaches,
        player_teams=preseasonData.player_teams,
        teams=teams_augmented
    )

    return preseasonData_augmented
 """

def num_prizes_by_team(teams, team_player):
   
    teams.sort_values(by=["tmID", "year"], inplace=True)
    
    playerTeams = team_player.merge(teams, on=['tmID','year'], how='left')
    
    team_prizes = (
        playerTeams.groupby(['tmID', 'year'])['num_award_last']
        .sum()
        .reset_index()
        .rename(columns={'num_award_last': 'team_num_awards_last'})
    )
    
    teams = teams.merge(team_prizes, on=["tmID", "year"], how="left")
    
    teams['team_num_awards_last'] = teams['team_num_awards_last'].fillna(0)
    
    return teams


def add_team_avg_age(teams, players_teams, players):
    players_teams = applyAge(players_teams, players)

    team_avg_age = (
        players_teams
        .groupby(["tmID", "year"])["age"]
        .mean()
        .reset_index()
        .rename(columns={"age": "team_avg_age"})
    )

    teams = teams.merge(team_avg_age, on=["tmID", "year"], how="left")

    return teams


# nota players negativos acabam por afetar negativamente uma equipoa
""" 
def getPreseasonPlayerStatsByTeam(preseasonData: PreseasonData):

    sum_columns = ['GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds',
                   'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'PF',
                   'fgAttempted', 'fgMade', 'ftAttempted', 'ftMade',
                   'threeAttempted', 'threeMade', 'dq']
    sum_past_columns = [f'prev_{col}' for col in sum_columns]

    summed_past_columns = preseasonData.player_teams.groupby(['tmID', 'year'])[sum_past_columns].sum().reset_index()
    summed_past_columns.columns = ['tmID', 'year'] + ['sum_' + col for col in sum_past_columns]

    teams_updated = pd.merge(preseasonData.teams, summed_past_columns, how='left', on=['tmID', 'year'])

    preseasonData_augmented = PreseasonData(
        coaches=preseasonData.coaches,
        player_teams=preseasonData.player_teams,
        teams=teams_updated
    )

    return preseasonData_augmented """


def getPlayerStatsByTeam(teams, team_player):
    sum_columns = ['GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers', 'PF', 'fgAttempted', 'fgMade', 'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade', 'dq']
    sum_past_columns = [f'prev_{col}' for col in sum_columns]
    summed_past_columns = team_player.groupby(['tmID', 'year'])[sum_past_columns].sum().reset_index()
    summed_past_columns.columns = ['tmID', 'year'] + ['sum_' + col for col in sum_past_columns]
    teams = pd.merge(teams, summed_past_columns, how='left', on=['tmID', 'year'])
    return teams


def getPlayerFeatureStatsByTeam(teams, team_player, top_n=7):
    feature_cols = [
        'minutes_per_game', 'points_per_game', 'oRebounds_per_game', 'dRebounds_per_game',
        'rebounds_per_game', 'assists_per_game', 'steals_per_game', 'blocks_per_game',
        'turnovers_per_game', 'PF_per_game', 'fg_percent', 'ft_percent', 'three_percent'
    ]
    sum_prev_cols = [f'prev_{col}' for col in feature_cols if f'prev_{col}' in team_player.columns]

    sort_col = 'prev_minutes_per_game' if 'prev_minutes_per_game' in team_player.columns else 'minutes_per_game'

    tp_sorted = (
        team_player
        .sort_values(['tmID', 'year', sort_col], ascending=[True, True, False])
    )

    tp_sorted['rank_in_team'] = tp_sorted.groupby(['tmID', 'year']).cumcount() + 1
    tp_top = tp_sorted[tp_sorted['rank_in_team'] <= top_n].copy()

    features_to_sum = sum_prev_cols if sum_prev_cols else feature_cols
    summed_features = (
        tp_top
        .groupby(['tmID', 'year'])[features_to_sum]
        .sum()
        .reset_index()
    )

    summed_features.columns = ['tmID', 'year'] + [f'sum_{col}' for col in features_to_sum]

    teams = pd.merge(teams, summed_features, how='left', on=['tmID', 'year'])

    return teams



def getPlayerStatsByTeamX(teams, team_player, top_n=7):
    sum_columns = [
        'GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds',
        'assists', 'steals', 'blocks', 'turnovers', 'PF',
        'fgAttempted', 'fgMade', 'ftAttempted', 'ftMade',
        'threeAttempted', 'threeMade', 'dq'
    ]
    sum_past_columns = [f'prev_{col}' for col in sum_columns]

    sort_col = 'prev_minutes'
    if sort_col not in team_player.columns:
        sort_col = 'minutes' 

    tp_sorted = (
        team_player
        .sort_values(['tmID', 'year', sort_col], ascending=[True, True, False])
    )

    tp_sorted['rank_in_team'] = tp_sorted.groupby(['tmID', 'year']).cumcount() + 1
    tp_top = tp_sorted[tp_sorted['rank_in_team'] <= top_n].copy()

    summed_past_columns = (
        tp_top
        .groupby(['tmID', 'year'])[sum_past_columns]
        .sum()
        .reset_index()
    )

    summed_past_columns.columns = ['tmID', 'year'] + ['sum_' + col for col in sum_past_columns]

    teams = pd.merge(teams, summed_past_columns, how='left', on=['tmID', 'year'])

    return teams

def add_coach_past_stats_to_teams(teamsDf, coachesDf):
    coach_stats_cols = [
        'coach_won_prev_year',
        'coach_lost_prev_year',
        'coach_post_wins_prev_year',
        'coach_post_losses_prev_year',
        'num_prizes',  
        'coach_playoff_progress_prev_year',
        'coach_total_games_prev', 'coach_total_playoff_games_prev'
    ]

    coach_stats_cols = [c for c in coach_stats_cols if c in coachesDf.columns]

    coaches_sorted = coachesDf.sort_values(['year', 'tmID', 'stint'])

    coach_team_year = (
        coaches_sorted
        .drop_duplicates(subset=['year', 'tmID'], keep='first')
        [['year', 'tmID'] + coach_stats_cols]
    )

    teams_with_coach = teamsDf.merge(
        coach_team_year,
        on=['year', 'tmID'],
        how='left'
    )

    return teams_with_coach



def cleanTeams(csv_teams):
    csv_teams = csv_teams.drop(columns=['lgID','divID','seeded','tmTRB','tmDRB','tmORB','opptmORB','opptmDRB','opptmTRB','attend','arena','name','franchID'])
    csv_teams = encode_confID(csv_teams)
    csv_teams = encode_playoff_progress(csv_teams)
    return csv_teams

def add_same_coach_feature(teamsDf, coachesDf):
    coaches_first = (
        coachesDf
        .sort_values(['year', 'tmID', 'stint'])
        .drop_duplicates(subset=['year', 'tmID'], keep='first')
        [['year', 'tmID', 'coachID']]
        .rename(columns={'coachID': 'coachID_first'})
    )

    teams = teamsDf.merge(
        coaches_first,
        on=['year', 'tmID'],
        how='left'
    )

    coaches_last_prev = (
        coachesDf
        .sort_values(['year', 'tmID', 'stint'])
        .drop_duplicates(subset=['year', 'tmID'], keep='last')
        [['year', 'tmID', 'coachID']]
        .rename(columns={'coachID': 'coachID_last_prev'})
    )

    coaches_last_prev['year'] = coaches_last_prev['year'] + 1

    teams = teams.merge(
        coaches_last_prev,
        on=['year', 'tmID'],
        how='left'
    )

 
    same = (
        teams['coachID_last_prev'].isna() |
        (teams['coachID_first'] == teams['coachID_last_prev'])
    )

    teams['same_coach_prev_year'] = same.astype(int)

    return teams

def playoff_streak(teamsDf):
   
    df = teamsDf.sort_values(['tmID', 'year']).copy()

    streaks = []

    for tm, g in df.groupby('tmID', sort=False):
        prev_streak = 0
        prev_made_playoff = 0

        for idx, row in g.iterrows():
            streaks.append((idx, prev_streak))

            made_playoff = int(row['playoff_progress'] > 0)

            if made_playoff:
                if prev_made_playoff:
                    prev_streak += 1
                else:
                    prev_streak = 1
            else:
                prev_streak = 0

            prev_made_playoff = made_playoff

    idx_list, streak_values = zip(*streaks)
    df.loc[list(idx_list), 'playoff_streak'] = streak_values

    return df



def setupTeams(csv_teams,csv_teamsPost,csv_player_teams):

    # data cleaning
    csv_teams = cleanTeams(csv_teams)

    csv_teams =csv_teams.sort_values(by=["tmID", "year"])
    csv_teams=getPreviusPlayof(csv_teams)
    
    # the values that are null are the teams that didnt play in the last season 
    csv_teams['playoff_progress_past'] = csv_teams['playoff_progress_past'].fillna(-1)
    csv_teams=num_prizes_by_team(csv_teams,csv_player_teams)

    csv_teams=getPlayerStatsByTeam(csv_teams,csv_player_teams)

    
    csv_teams =feature_engineering_teams(csv_teams)

    csv_teamsPost = csv_teamsPost.drop(columns=['lgID'])
    csv_merge = pd.merge(csv_teams,csv_teamsPost, on=['tmID','year'], how='left')
    csv_merge['W'] = csv_merge['W'].fillna(0)
    csv_merge['L'] = csv_merge['L'].fillna(0)

    attributes_accumulative = ['W','L','won','lost'] # value that be accumalated over the years
    attributes_mean = [
    'off_rating', 'def_rating', 'net_rating', 'point_diff',
    'fg_pct', 'ft_pct', 'three_pct', 'true_shooting_pct', 'effective_fg_pct',
    'assist_to_to', 'turnover_pct',
    'reb_margin', 'off_reb_pct', 'def_reb_pct', 'possessions',
    'pts_per_game', 'reb_per_game', 'ast_per_game', 'blk_per_game', 'stl_per_game',
    'win_pct', 'home_win_pct', 'away_win_pct', 'conf_win_pct'
    ] # value that be the mean over the years



  


    csv_merge.to_csv("processDataSet/output_teams.csv", index=False)
if __name__ == "__main__":
    csv_teams = pd.read_csv("./dataset/teams.csv")
    csv_player_teams = pd.read_csv("./processDataSet/output_player_teams.csv")
    csv_teamspost = pd.read_csv("./dataset/teams_post.csv")
    print(csv_teamspost)
    setupTeams(csv_teams,csv_teamspost,csv_player_teams)



