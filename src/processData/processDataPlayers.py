import pandas as pd
import numpy as np

import pandas as pd
import numpy as np
from datetime import datetime

def drop_useless_columns(df):
    print(df.columns)
    return df.drop(['firstseason', 'lastseason'], axis=1, errors='ignore')

def normalize_pos(pos):
    pos_map = {'C-F': 'C-F', 'F-C': 'C-F', 'F-G': 'F-G', 'G-F': 'F-G', 'C': 'C', 'F': 'F', 'G': 'G'}
    if pd.isna(pos) or pos == '':
        return 'None'
    if pos in pos_map:
        return pos_map[pos]
    return 'None'

def one_hot_position(df, col='pos_norm'):
    df['C'] = df[col].apply(lambda x: int('C' in x))
    df['F'] = df[col].apply(lambda x: int('F' in x))
    df['G'] = df[col].apply(lambda x: int('G' in x))
    return df

def impute_by_pos_mean(df, col, min_val, max_val, pos_col='pos'):
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df.loc[(df[col] < min_val) | (df[col] > max_val), col] = np.nan
    pos_means = df.groupby(pos_col)[col].mean()
    def fill_val(row):
        if pd.isna(row[col]):
            return pos_means.get(row[pos_col], np.nan)
        return row[col]
    
    df[col] = df.apply(fill_val, axis=1)
    return df


def bool_deathdate(deathdate):
    return False if pd.isna(deathdate) or deathdate in ['0000-00-00', ''] else True

def impute_numeric(df, col, minimum, maximum):
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df.loc[(df[col] < minimum) | (df[col] > maximum), col] = np.nan
    df[col] = df[col].fillna(df[col].median())
    return df


def clean_players_df(df, current_year=None):
    if current_year is None:
        current_year = datetime.today().year

    df = drop_useless_columns(df)

    df['pos'] = df['pos'].apply(normalize_pos)

    df['died'] = df['deathDate'].apply(bool_deathdate)

    df = impute_by_pos_mean(df, 'height', 64, 80)
    df = impute_by_pos_mean(df, 'weight', 100, 250)

    df['college'] = df['college'].replace('', np.nan).fillna('Unknown')

    return df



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
        - df['turnovers']
    )

    return df


def setupPlayers(csv_players, csv_playersTeams, csv_awardsPlayers):
    
    csv_players = clean_players_df(csv_players)

    df_merge = pd.merge(csv_playersTeams, csv_players, left_on='playerID', right_on='bioID', how='left')
    
    awards_count = csv_awardsPlayers.groupby('playerID').size().reset_index(name='num_awards')
    df_merge = pd.merge(df_merge, awards_count, on='playerID', how='left')
    df_merge['num_awards'] = df_merge['num_awards'].fillna(0)

    df_merge = feature_engineering_players(df_merge)

    keep_cols = [
        'playerID', 'pos','height', 'weight', 'college',
        'birthDate', 'deathDate', 'tmID', 'year', 'GP', 'GS', 'minutes',
        'points_per_game', 'rebounds_per_game', 'assists_per_game', 'steals_per_game', 'blocks_per_game',
        'turnovers_per_game', 'pf_per_game', 'fg_pct', 'ft_pct', 'three_pct',
        'efficiency', 'num_awards','died'
    ]
    df_merge = df_merge[keep_cols]

    df_merge = df_merge.fillna("null")

    df_merge.to_csv("output_players.csv", index=False)


csv_players = pd.read_csv("./dataset/players.csv")
csv_playersTeams = pd.read_csv("./dataset/players_teams.csv")
csv_awardsPlayers = pd.read_csv("./dataset/awards_players.csv")

setupPlayers(csv_players, csv_playersTeams, csv_awardsPlayers)

