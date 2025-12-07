from sklearn.experimental import enable_iterative_imputer 
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
import numpy as np
import pandas as pd

from processData.processDataPlayer_team import build_prev_player_features_df
from processData.processCoaches import get_past_coach_stats



def build_team_roster_features(team_player: pd.DataFrame,
                               top_n: int = 15) -> pd.DataFrame:
    """
    Usa build_prev_player_features_df + engineer_player_features para criar
    features agregadas de roster por (tmID, year) com base nos top N jogadores
    (ordenados por minutes_per_game) do ano anterior.
    """
    dfPlayerTeam = build_prev_player_features_df(team_player)

    if 'minutes_per_game' not in dfPlayerTeam.columns:
        raise ValueError("minutes_per_game não existe em dfPlayerTeam; "
                         "garante que engineer_player_features o cria.")

    dfPlayerTeam_sorted = (
        dfPlayerTeam
        .sort_values(['tmID', 'year', 'minutes_per_game'], ascending=[True, True, False])
    )

    dfPlayerTeam_sorted['rank_in_team'] = (
        dfPlayerTeam_sorted
        .groupby(['tmID', 'year'])
        .cumcount()
    )
    top_players = dfPlayerTeam_sorted[dfPlayerTeam_sorted['rank_in_team'] < top_n]

    num_cols = [
        c for c in top_players.columns
        if c not in ['playerID', 'tmID', 'year', 'rank_in_team']
           and pd.api.types.is_numeric_dtype(top_players[c])
    ]

    team_roster = (
        top_players
        .groupby(['tmID', 'year'])[num_cols]
        .mean()
        .reset_index()
    )

    roster_cols = [
        c for c in team_roster.columns
        if c not in ['tmID', 'year']
    ]
    team_roster = team_roster.rename(
        columns={c: f'roster_{c}' for c in roster_cols}
    )
    team_roster = team_roster.fillna(0)
    return team_roster


def impute_with_model(df_sorted: pd.DataFrame,
                      numeric_cols_to_fill: list[str],
                      team_player: pd.DataFrame) -> pd.DataFrame:
    """
    1) Constrói features de roster (top N players) via build_team_roster_features.
    2) Faz merge temporário com df_sorted.
    3) Usa IterativeImputer (BayesianRidge) para imputar colunas de passado
       nas linhas no_past_data == 1.
    4) Remove colunas roster_* antes de devolver.
    """
    team_roster = build_team_roster_features(team_player, top_n=30)
    df_tmp = df_sorted.merge(
        team_roster,
        on=['tmID', 'year'],
        how='left'
    )

    roster_cols = [c for c in df_tmp.columns if c.startswith('roster_')]

    impute_cols = numeric_cols_to_fill + roster_cols
    impute_cols = [
        c for c in impute_cols
        if c in df_tmp.columns and pd.api.types.is_numeric_dtype(df_tmp[c])
    ]

    X = df_tmp[impute_cols].copy()

    # 1) linhas com passado E sem NaN nas colunas de passado
    mask_full_past = (
        (df_tmp['no_past_data'] == 0) &
        (~df_tmp[numeric_cols_to_fill].isna().any(axis=1))
    )

    imputer = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=10,
        random_state=42,
        sample_posterior=False
    )
    imputer.fit(X.loc[mask_full_past])

    X_imputed = imputer.transform(X)
    X_imputed = pd.DataFrame(
        X_imputed,
        columns=impute_cols,
        index=df_tmp.index
    )

    # 2) só escrever nas linhas sem passado
    mask_missing_past_vals = df_tmp['no_past_data'] == 1
    df_tmp.loc[mask_missing_past_vals, numeric_cols_to_fill] = \
        X_imputed.loc[mask_missing_past_vals, numeric_cols_to_fill]

    # 3) remover colunas roster_*
    df_tmp = df_tmp.drop(columns=roster_cols)

    return df_tmp

