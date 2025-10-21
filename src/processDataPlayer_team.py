import pandas as pd
import numpy as np


def setupPlayerTeams(players_teams, players):
    # Guardar tmID original
    tmID_orig = players_teams[['playerID', 'year', 'tmID']]

    # Limpar colunas
    players_teams = players_teams.drop(columns=['lgID', 'PostGP','PostGS','PostMinutes','PostPoints','PostoRebounds','PostdRebounds','PostRebounds','PostAssists','PostSteals','PostBlocks','PostTurnovers','PostPF','PostfgAttempted','PostfgMade','PostftAttempted','PostftMade','PostthreeAttempted','PostthreeMade','PostDQ'], axis=1)
    players_teams.sort_values(by=["playerID", "year", "stint"], inplace=True)

    previous_columns = ['GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds', 
                        'assists', 'steals', 'blocks', 'turnovers', 'PF', 'fgAttempted', 'fgMade', 
                        'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade', 'dq']
    players = players.rename(columns={'bioID': 'playerID'})

    testing_set_with_stats = pd.DataFrame()

    for year in range(2, 12):
        current_players = players_teams[players_teams['year'] == year]
        player_ids = current_players['playerID'].unique()

        past_stats = players_teams[
            (players_teams['playerID'].isin(player_ids)) & 
            (players_teams['year'] < year)
        ]

        last_season_per_player = past_stats.groupby('playerID')['year'].max().reset_index()
        last_season_stats = players_teams.merge(last_season_per_player, on=['playerID','year'], how='right')

        last_year_sum = last_season_stats.groupby('playerID')[previous_columns].sum().reset_index()

        testing_set_for_year = last_year_sum.merge(players, on='playerID', how='left')
        testing_set_for_year['year'] = year

        testing_set_with_stats = pd.concat([testing_set_with_stats, testing_set_for_year], ignore_index=True)

    # Faz merge com tmID apenas **uma vez, no final**
    testing_set_with_stats = testing_set_with_stats.drop(columns=['tmID'], errors='ignore')  # remove coluna antiga se existir
    testing_set_with_stats = testing_set_with_stats.merge(tmID_orig, on=['playerID','year'], how='left')

    testing_set_with_stats.to_csv("output_player_teams.csv", index=False)
    return testing_set_with_stats

csv_teams = pd.read_csv("./dataset/players_teams.csv")
csv_player = pd.read_csv("./dataset/players.csv")
setupPlayerTeams(csv_teams,csv_player)