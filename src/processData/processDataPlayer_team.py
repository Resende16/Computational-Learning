import pandas as pd
import numpy as np

from processData.processAward import build_prev_award_score



def engineer_player_features(df):

    df['minutes_per_game']     = df['minutes']     / df['GP']
    df['points_per_game']      = df['points']      / df['GP']
    df['oRebounds_per_game']   = df['oRebounds']   / df['GP']
    df['dRebounds_per_game']   = df['dRebounds']   / df['GP']
    df['rebounds_per_game']    = df['rebounds']    / df['GP']
    df['assists_per_game']     = df['assists']     / df['GP']
    df['steals_per_game']      = df['steals']      / df['GP']
    df['blocks_per_game']      = df['blocks']      / df['GP']
    df['turnovers_per_game']   = df['turnovers']   / df['GP']
    df['PF_per_game']          = df['PF']          / df['GP']

    df['PostMinutes_per_game']   = df['PostMinutes']   / df['PostGP']
    df['PostPoints_per_game']    = df['PostPoints']    / df['PostGP']
    df['PostoRebounds_per_game'] = df['PostoRebounds'] / df['PostGP']
    df['PostdRebounds_per_game'] = df['PostdRebounds'] / df['PostGP']
    df['PostRebounds_per_game']  = df['PostRebounds']  / df['PostGP']
    df['PostAssists_per_game']   = df['PostAssists']   / df['PostGP']
    df['PostSteals_per_game']    = df['PostSteals']    / df['PostGP']
    df['PostBlocks_per_game']    = df['PostBlocks']    / df['PostGP']
    df['PostTurnovers_per_game'] = df['PostTurnovers'] / df['PostGP']
    df['PostPF_per_game']        = df['PostPF']        / df['PostGP']

    df['fg_percent']      = np.where(df['fgAttempted']      > 0, df['fgMade']      / df['fgAttempted'],      0)
    df['ft_percent']      = np.where(df['ftAttempted']      > 0, df['ftMade']      / df['ftAttempted'],      0)
    df['three_percent']   = np.where(df['threeAttempted']   > 0, df['threeMade']   / df['threeAttempted'],   0)

    df['Post_fg_percent']    = np.where(df['PostfgAttempted']    > 0, df['PostfgMade']    / df['PostfgAttempted'],    0)
    df['Post_ft_percent']    = np.where(df['PostftAttempted']    > 0, df['PostftMade']    / df['PostftAttempted'],    0)
    df['Post_three_percent'] = np.where(df['PostthreeAttempted'] > 0, df['PostthreeMade'] / df['PostthreeAttempted'], 0)

    remove_cols = [
        'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds', 'assists',
        'steals', 'blocks', 'turnovers', 'PF',
        'PostMinutes', 'PostPoints', 'PostoRebounds', 'PostdRebounds', 'PostRebounds',
        'PostAssists', 'PostSteals', 'PostBlocks', 'PostTurnovers', 'PostPF',
        'fgAttempted', 'fgMade', 'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade',
        'PostfgAttempted', 'PostfgMade', 'PostftAttempted', 'PostftMade', 'PostthreeAttempted', 'PostthreeMade'
    ]
    df = df.drop(columns=[c for c in remove_cols if c in df.columns])

    return df

def build_prev_player_features_df(team_player):
    raw_cols = [
        'playerID', 'year', 'GP', 'minutes', 'points', 'oRebounds', 
        'dRebounds', 'rebounds', 'assists', 'steals', 'blocks', 'turnovers','PF',
        'fgAttempted', 'fgMade', 'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade',
        'PostGP','PostMinutes','PostPoints','PostoRebounds','PostdRebounds','PostRebounds',
        'PostAssists','PostSteals','PostBlocks','PostTurnovers','PostPF',
        'PostfgAttempted','PostfgMade','PostftAttempted','PostftMade',
        'PostthreeAttempted','PostthreeMade'
    ]
    all_features = []
    for year in sorted(team_player['year'].unique()):
        prev_year = year - 1
        past_stats = team_player[team_player['year'] == prev_year][raw_cols].copy()
        agg_stats = past_stats.groupby('playerID').sum().reset_index()
        if agg_stats.empty:
            continue
        engineered = engineer_player_features(agg_stats)
        engineered['year'] = year
        all_features.append(engineered)
    player_feats = pd.concat(all_features, ignore_index=True)
    roster_new_year = team_player[['playerID', 'year', 'tmID']].drop_duplicates()
    dfPlayerTeam = roster_new_year.merge(player_feats, on=['playerID', 'year'], how='left')
    return dfPlayerTeam




def get_past_player_stats(players_teams,playersDf):
    
    tmID_orig = players_teams[['playerID', 'year', 'tmID']]
   
    players_teams = players_teams.drop(columns=[
                'lgID', 'PostGP','PostGS','PostMinutes','PostPoints','PostoRebounds',
                'PostdRebounds','PostRebounds','PostAssists','PostSteals','PostBlocks',
                'PostTurnovers','PostPF','PostfgAttempted','PostfgMade','PostftAttempted',
                'PostftMade','PostthreeAttempted','PostthreeMade','PostDQ'
    ], axis=1)

    players_teams.sort_values(by=["playerID", "year", "stint"], inplace=True)

    playersDf = playersDf.rename(columns={'bioID': 'playerID'})


    previous_columns = [
        'GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds', 
        'assists', 'steals', 'blocks', 'turnovers', 'PF', 'fgAttempted', 'fgMade', 
        'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade', 'dq'
    ]
    
    result_set = pd.DataFrame()

    for year in sorted(players_teams['year'].unique()):
        current_players = players_teams[players_teams['year'] == year][['playerID']].drop_duplicates()
        current_players['year'] = year

        past_stats = players_teams[players_teams['year'] < year]

        # last season per player
        last_season_per_player = past_stats.groupby('playerID')['year'].max().reset_index()
        last_season_stats = players_teams.merge(
            last_season_per_player,
            on=['playerID','year'],
            how='right'
        )

        # sum stats of last season form different teams
        last_year_sum = last_season_stats.groupby('playerID')[previous_columns].sum().reset_index()

        last_year_sum[previous_columns] = last_year_sum[previous_columns].fillna(0)

        last_year_sum = last_year_sum.rename(columns={col: f'prev_{col}' for col in previous_columns})
        last_year_sum['year'] = year

        year_stats = current_players.merge(last_year_sum, on=['playerID','year'], how='left')
        year_stats = year_stats.fillna(0)

        result_set = pd.concat([result_set, year_stats], ignore_index=True)

    dataset = players_teams.merge(playersDf, on='playerID', how='left')
    playersTeamsDf = dataset.merge(result_set, on=['playerID','year'], how='left')
    

    return playersTeamsDf

def getAge(row):
    birth_date = row['birthDate']
    # Check if birth_date is not NaN «
    if not pd.isnull(birth_date):
        birth_year = int(str(birth_date)[:4])
        age = 2000 + row['year'] - birth_year
        return age
    else:
        return None 


def applyAge(players_teams, playerDf):
    birthdate_map = playerDf.set_index("bioID")["birthDate"]

    players_teams["birthDate"] = players_teams["playerID"].map(birthdate_map)
    players_teams["age"] = players_teams.apply(getAge, axis=1)
    return players_teams




def getNumAwardsPlayer(playersTeamsDf, awardData):

    # Count awards per player per year
    awards_count = awardData.groupby(['playerID', 'year']).size().reset_index(name='num_award_last')
    
    # Merge with dataset
    merged_data = playersTeamsDf.merge(awards_count, on=['playerID', 'year'], how='left')
    
    # Fill NaN with 0 (players with no awards that year)
    merged_data['num_award_last'] = merged_data['num_award_last'].fillna(0)
    
    # Shift by 1 year to get previous year's awards
    merged_data['num_award_last'] = merged_data.groupby('playerID')['num_award_last'].shift(1)
    
    # Fill NaN for rookies or first year
    merged_data['num_award_last'] = merged_data['num_award_last'].fillna(0)
    
    return merged_data


def merge_awards_into_player_feats(player_feats_df, awards_df):
    award_scores = build_prev_award_score(awards_df)
    df = player_feats_df.merge(award_scores, on=['playerID', 'year'], how='left')
    df['award_score_prev'] = df['award_score_prev'].fillna(0)
    return df


def get_top_players_by_year(player_feats_df, top_x=5, metric='offensive',
                            alpha_stats=1.0, beta_awards=1.0):
    all_top = []
    for year in sorted(player_feats_df['year'].unique()):
        data = player_feats_df[player_feats_df['year'] == year].copy()
        if data.empty:
            continue

        if metric == 'offensive':
            stat_score = data['points_per_game'] * data['minutes_per_game']
        elif metric == 'defensive':
            stat_score = (data['steals_per_game'] +
                          data['blocks_per_game'] +
                          data['dRebounds_per_game']) * data['minutes_per_game']
        else:
            raise ValueError("metric must be 'offensive' or 'defensive'")

        data['score'] = alpha_stats * stat_score + beta_awards * data['award_score_prev']

        top_x_players = (data.nlargest(top_x, 'score')[['playerID']]
                         .reset_index(drop=True))
        top_x_players['year'] = year
        top_x_players['rank_type'] = metric
        all_top.append(top_x_players)

    return pd.concat(all_top, ignore_index=True)


   

   