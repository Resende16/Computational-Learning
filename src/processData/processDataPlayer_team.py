import pandas as pd
import numpy as np



""" # Function to get past player statistics are zero if the player did not play in the previous season
def getPreseason_past_player_stats(preseasonData: PreseasonData, historicalData: HistoricalData):


    previous_columns = [
        'GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds',
        'assists', 'steals', 'blocks', 'turnovers', 'PF', 'fgAttempted', 'fgMade',
        'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade', 'dq'
    ]

    year = preseasonData.player_teams['year'].iloc[0]

    players_preseason = preseasonData.player_teams.copy()  # tem ['playerID', 'year', 'tmID', 'lgID', 'stint']

    past_stats = historicalData.players_teams[historicalData.players_teams['year'] < year].copy()

    last_season_per_player = past_stats.groupby('playerID')['year'].max().reset_index()
    last_season_stats = past_stats.merge(last_season_per_player, on=['playerID', 'year'], how='right')
    last_year_sum = last_season_stats.groupby('playerID')[previous_columns].sum().reset_index()
    last_year_sum[previous_columns] = last_year_sum[previous_columns].fillna(0)
    last_year_sum = last_year_sum.rename(columns={col: f'prev_{col}' for col in previous_columns})

    last_year_sum['year'] = year
    players_stats_augmented = players_preseason.merge(last_year_sum, on=['playerID', 'year'], how='left')
    players_stats_augmented = players_stats_augmented.fillna(0)

    preseasonData_augmented = PreseasonData(
        coaches=preseasonData.coaches,
        player_teams=players_stats_augmented,
        teams=preseasonData.teams
    )

    return preseasonData_augmented

 """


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
        print(f"Birth date is NaN for playerID: {row['playerID']}, year: {row['year']}")
        return None 


def applyAge(players_teams, playerDf):
    birthdate_map = playerDf.set_index("bioID")["birthDate"]

    players_teams["birthDate"] = players_teams["playerID"].map(birthdate_map)
    players_teams["age"] = players_teams.apply(getAge, axis=1)
    return players_teams


""" def getPreseason_num_awards_player(preseasonData: PreseasonData, historicalData: HistoricalData):

    players_preseason = preseasonData.player_teams.copy()
    year = players_preseason['year'].iloc[0]

    awards_hist = historicalData.awards[historicalData.awards['year'] < year].copy()
    awards_count = awards_hist.groupby(['playerID', 'year']).size().reset_index(name='num_award_last')

    last_award_year = awards_count.groupby('playerID')['year'].max().reset_index()
    last_award_count = awards_count.merge(last_award_year, on=['playerID', 'year'], how='inner')
    last_award_count = last_award_count[['playerID', 'num_award_last']]

    players_with_awards = players_preseason.merge(last_award_count, on='playerID', how='left')

    players_with_awards['num_award_last'] = players_with_awards['num_award_last'].fillna(0)

    preseasonData_augmented = PreseasonData(
        coaches=preseasonData.coaches,
        player_teams=players_with_awards,
        teams=preseasonData.teams
    )

    return preseasonData_augmented """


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

def getNumAwardsCoach(coachDataset,teamDataset):
    pass


