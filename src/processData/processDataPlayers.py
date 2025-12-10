import pandas as pd
import numpy as np

import pandas as pd
import numpy as np
from datetime import datetime

from data_imputation.player_imputation import fit_height_weight_models, impute_height_weight_with_models


def drop_useless_columns(df):
    return df.drop(['firstseason', 'lastseason'], axis=1, errors='ignore')


def normalize_pos(pos):
    pos_map = {'C-F': 'C-F', 'F-C': 'C-F', 'F-G': 'F-G',
               'G-F': 'F-G', 'C': 'C', 'F': 'F', 'G': 'G'}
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


def mark_outliers_as_nan(df, col, min_val, max_val):
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df.loc[(df[col] < min_val) | (df[col] > max_val), col] = np.nan
    return df


def clean_players_df(df, current_year=None):
    if current_year is None:
        current_year = datetime.today().year

    df = drop_useless_columns(df)

    df['pos'] = df['pos'].apply(normalize_pos)

    df['died'] = df['deathDate'].apply(bool_deathdate)

    df = mark_outliers_as_nan(df, 'height', 64, 80)
    df = mark_outliers_as_nan(df, 'weight', 100, 250)

    models = fit_height_weight_models(df, pos_col='pos')

    df = impute_height_weight_with_models(df, models, pos_col='pos')

    df['height'] = df.groupby('pos')['height'].transform(
        lambda x: x.fillna(x.median())
    )
    df['weight'] = df.groupby('pos')['weight'].transform(
        lambda x: x.fillna(x.median())
    )

    df['college'] = df['college'].replace('', np.nan).fillna('Unknown')

    return df


def feature_engineering_players(df: pd.DataFrame) -> pd.DataFrame:

    df['points_per_game'] = np.where(df['GP'] > 0, df['points'] / df['GP'], 0)
    df['rebounds_per_game'] = np.where(
        df['GP'] > 0, df['rebounds'] / df['GP'], 0)
    df['assists_per_game'] = np.where(
        df['GP'] > 0, df['assists'] / df['GP'], 0)
    df['steals_per_game'] = np.where(df['GP'] > 0, df['steals'] / df['GP'], 0)
    df['blocks_per_game'] = np.where(df['GP'] > 0, df['blocks'] / df['GP'], 0)
    df['turnovers_per_game'] = np.where(
        df['GP'] > 0, df['turnovers'] / df['GP'], 0)
    df['pf_per_game'] = np.where(df['GP'] > 0, df['PF'] / df['GP'], 0)

    df['fg_pct'] = np.where(df['fgAttempted'] > 0,
                            df['fgMade'] / df['fgAttempted'], 0)
    df['ft_pct'] = np.where(df['ftAttempted'] > 0,
                            df['ftMade'] / df['ftAttempted'], 0)
    df['three_pct'] = np.where(
        df['threeAttempted'] > 0, df['threeMade'] / df['threeAttempted'], 0)

    df['efficiency'] = (
        df['points'] + df['rebounds'] +
        df['assists'] + df['steals'] + df['blocks']
        - (df['fgAttempted'] - df['fgMade'])
        - df['turnovers']
    )

    return df


def compute_player_usage(playersTeamsDf: pd.DataFrame) -> pd.DataFrame:

    df = playersTeamsDf.copy()

    df['poss_used'] = (
        df['fgAttempted'].fillna(0)
        + 0.44 * df['ftAttempted'].fillna(0)
        + df['turnovers'].fillna(0)
    )

    usage = (
        df.groupby(['tmID', 'year', 'playerID'], as_index=False)
        .agg(
            poss_used=('poss_used', 'sum'),
            minutes=('minutes', 'sum')
        )
    )

    return usage


def add_is_new_player_flag(players_df):

    df = players_df.sort_values(['playerID', 'tmID', 'year']).copy()

    first_year_in_team = (
        df.groupby(['playerID', 'tmID'])['year']
          .transform('min')
    )

    df['is_new_player'] = (df['year'] == first_year_in_team).astype(int)

    return df


def compute_new_players_count(players_df_with_flag):
    """
    Recebe o df com is_new_player e devolve um df com
    tmID, year, new_players_count.
    """
    new_counts = (
        players_df_with_flag
        .groupby(['tmID', 'year'])['is_new_player']
        .sum()
        .rename('new_players_count')
        .reset_index()
    )
    return new_counts


def compute_new_players_and_roster(playersTeamsDf):
    df = playersTeamsDf.copy()

    if 'is_new_player' not in df.columns:
        df = add_is_new_player_flag(df)

    df_unique = df.drop_duplicates(subset=['playerID', 'tmID', 'year'])

    agg = (
        df_unique
        .groupby(['tmID', 'year'])
        .agg(
            newPlayersCount=('is_new_player', 'sum'),
            roster_size=('playerID', 'nunique')
        )
        .reset_index()
    )

    return agg
