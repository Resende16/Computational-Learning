import pandas as pd
import numpy as np


def feature_engineering_players(df: pd.DataFrame) -> pd.DataFrame:
 
    df['points_per_game'] = np.where(df['GP'] > 0, df['points'] / df['GP'], 0)
    df['rebounds_per_game'] = np.where(df['GP'] > 0, df['rebounds'] / df['GP'], 0)
    df['assists_per_game'] = np.where(df['GP'] > 0, df['assists'] / df['GP'], 0)
    df['steals_per_game'] = np.where(df['GP'] > 0, df['steals'] / df['GP'], 0)
    df['blocks_per_game'] = np.where(df['GP'] > 0, df['blocks'] / df['GP'], 0)
    df['turnovers_per_game'] = np.where(df['GP'] > 0, df['turnovers'] / df['GP'], 0)
    df['pf_per_game'] = np.where(df['GP'] > 0, df['PF'] / df['GP'], 0)
    
    df['fg_pct'] = np.where(df['fgAttempted'] > 0, df['fgMade'] / df['fgAttempted'], 0)
    df['ft_pct'] = np.where(df['ftAttempted'] > 0, df['ftMade'] / df['ftAttempted'], 0)
    df['three_pct'] = np.where(df['threeAttempted'] > 0, df['threeMade'] / df['threeAttempted'], 0)

    df['efficiency'] = (
        df['points'] + df['rebounds'] + df['assists'] + df['steals'] + df['blocks']
        - (df['fgAttempted'] - df['fgMade'])
        - (df['ftAttempted'] - df['ftMade'])
        - df['turnovers']
    )

    return df


def setupPlayers(csv_players, csv_playersTeams, csv_awardsPlayers):

    df_merge = pd.merge(csv_playersTeams, csv_players, left_on='playerID', right_on='bioID', how='left')
    
    awards_count = csv_awardsPlayers.groupby('playerID').size().reset_index(name='num_awards')
    df_merge = pd.merge(df_merge, awards_count, on='playerID', how='left')
    df_merge['num_awards'] = df_merge['num_awards'].fillna(0)

    df_merge = feature_engineering_players(df_merge)

    keep_cols = [
        'playerID', 'bioID', 'pos', 'firstseason', 'lastseason', 'height', 'weight', 'college',
        'birthDate', 'deathDate', 'tmID', 'year', 'GP', 'GS', 'minutes',
        'points_per_game', 'rebounds_per_game', 'assists_per_game', 'steals_per_game', 'blocks_per_game',
        'turnovers_per_game', 'pf_per_game', 'fg_pct', 'ft_pct', 'three_pct',
        'efficiency', 'num_awards'
    ]
    df_merge = df_merge[keep_cols]

    df_merge = df_merge.fillna("null")

    df_merge.to_csv("output_players.csv", index=False)


csv_players = pd.read_csv("./dataset/players.csv")
csv_playersTeams = pd.read_csv("./dataset/players_teams.csv")
csv_awardsPlayers = pd.read_csv("./dataset/awards_players.csv")

setupPlayers(csv_players, csv_playersTeams, csv_awardsPlayers)

