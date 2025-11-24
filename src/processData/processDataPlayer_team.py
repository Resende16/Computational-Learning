import pandas as pd
import numpy as np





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


