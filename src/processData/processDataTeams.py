import pandas as pd

import numpy as np

from processData.processDataPlayer_team import applyAge, get_past_player_stats
from processData.processAward import build_prev_award_score
from data_imputation.teams_imputation import impute_with_model
from processData.processDataPlayers import compute_player_usage


def add_award_score_team_feature(teams_df, roster_df, awards_df):
    prev_award_score = build_prev_award_score(awards_df)

    roster = roster_df.merge(prev_award_score,
                             on=['playerID', 'year'],
                             how='left')
    roster['award_score_prev'] = roster['award_score_prev'].fillna(0)

    team_awards = (roster
                   .groupby(['tmID', 'year'])['award_score_prev']
                   .sum()
                   .reset_index()
                   .rename(columns={'award_score_prev': 'team_award_score_prev'}))

    teams_df = teams_df.merge(team_awards, on=['tmID', 'year'], how='left')
    teams_df['team_award_score_prev'] = teams_df['team_award_score_prev'].fillna(
        0)
    return teams_df


def weighted_win_pct(df, team_player, w1=0.6, w2=0.4, w3=0.3):

    df = df.sort_values(['tmID', 'year']).copy()

    df['win_pct_1'] = df.groupby('tmID')['win_pct'].shift(1)
    df['win_pct_2'] = df.groupby('tmID')['win_pct'].shift(2)
    df['win_pct_3'] = df.groupby('tmID')['win_pct'].shift(3)

    df['no_past_data'] = (
        df[['win_pct_1', 'win_pct_2', 'win_pct_3']]
        .isna()
        .all(axis=1)
    ).astype(int)

    df[['win_pct_1', 'win_pct_2', 'win_pct_3']] = \
        df[['win_pct_1', 'win_pct_2', 'win_pct_3']].fillna(0)

    df['weighted_win_pct'] = (
        w1 * df['win_pct_1'] +
        w2 * df['win_pct_2'] +
        w3 * df['win_pct_3']
    )

    df = impute_with_model(
        df_sorted=df,
        numeric_cols_to_fill=['weighted_win_pct'],
        team_player=team_player
    )
    return df


def prev_team_strength_index(df, team_player):
    df = df.copy()

    df['team_strength_index_tmp'] = (
        0.4 * df['net_rating'] +
        0.3 * df['point_diff'] +
        0.4 * df['win_pct'] +
        0.2 * df['away_win_pct'] +
        0.2 * df['conf_win_pct'] +
        0.1 * df['reb_margin'] +
        0.2 * df['playoff_progress']
    )

    df = df.sort_values(['tmID', 'year']).copy()
    df['no_past_data'] = (
        df.groupby('tmID')['year']
          .shift(1)
          .isna()
          .astype(int)
    )

    df['prev_team_strength_index'] = (
        df.groupby('tmID')['team_strength_index_tmp'].shift(1)
    )

    mask_has_past = df['no_past_data'] == 0
    df.loc[mask_has_past, 'prev_team_strength_index'] = (
        df.loc[mask_has_past, 'prev_team_strength_index'].fillna(0)
    )

    numeric_cols_to_fill = ['prev_team_strength_index']

    df = impute_with_model(
        df_sorted=df,
        numeric_cols_to_fill=numeric_cols_to_fill,
        team_player=team_player
    )

    df = df.drop(columns=['team_strength_index_tmp'])
    return df


def returning_usage_feature(teamsDf, playersTeamsDf, playersDf):
    playersTeamsDf = get_past_player_stats(playersTeamsDf, playersDf)

    usage = compute_player_usage(playersTeamsDf)

    prev_usage = usage[['tmID', 'year', 'playerID', 'poss_used']].copy()
    prev_usage['year'] = prev_usage['year'] + 1
    prev_usage = prev_usage.rename(columns={'poss_used': 'poss_used_prev'})

    merged = usage.merge(
        prev_usage,
        on=['tmID', 'year', 'playerID'],
        how='left'
    )

    merged['poss_used_prev'] = merged['poss_used_prev'].fillna(0)
    merged['returning_poss'] = np.minimum(
        merged['poss_used'],
        merged['poss_used_prev']
    )

    team_usage = (
        merged.groupby(['tmID', 'year'], as_index=False)
              .agg(
                  returning_poss=('returning_poss', 'sum'),
                  total_poss_prev=('poss_used_prev', 'sum')
        )
    )

    team_usage['returning_usage'] = team_usage.apply(
        lambda row: row['returning_poss'] / row['total_poss_prev']
        if row['total_poss_prev'] > 0 else 0.0,
        axis=1
    )

    teamsDf = teamsDf.merge(
        team_usage[['tmID', 'year', 'returning_usage']],
        on=['tmID', 'year'],
        how='left'
    )

    teamsDf['returning_usage'] = teamsDf['returning_usage'].fillna(0.0)
    return teamsDf


def feature_engineering_teams(df: pd.DataFrame) -> pd.DataFrame:

    df['possessions_total'] = 0.5 * (
        (df['o_fga'] + 0.4 * df['o_fta'] - 1.07 * (df['o_oreb'] /
         (df['o_oreb'] + df['d_dreb'])) * (df['o_fga'] - df['o_fgm']) + df['o_to'])
        + (df['d_fga'] + 0.4 * df['d_fta'] - 1.07 * (df['d_oreb'] /
           (df['d_oreb'] + df['o_dreb'])) * (df['d_fga'] - df['d_fgm']) + df['d_to'])
    )

    df['possessions'] = df['possessions_total'] / df['GP']

    df['off_rating'] = (df['o_pts'] / df['possessions'])
    df['def_rating'] = (df['d_pts'] / df['possessions'])
    df['net_rating'] = df['off_rating'] - df['def_rating']

    df['point_diff'] = df['o_pts'] - df['d_pts']

    df['fg_pct'] = np.where(df['o_fga'] > 0, df['o_fgm'] / df['o_fga'], 0)
    df['ft_pct'] = np.where(df['o_fta'] > 0, df['o_ftm'] / df['o_fta'], 0)
    df['three_pct'] = np.where(df['o_3pa'] > 0, df['o_3pm'] / df['o_3pa'], 0)
    df['opp_fg_pct'] = np.where(df['d_fga'] > 0, df['d_fgm'] / df['d_fga'], 0)
    df['opp_ft_pct'] = np.where(df['d_fta'] > 0, df['d_ftm'] / df['d_fta'], 0)
    df['opp_three_pct'] = np.where(
        df['d_3pa'] > 0, df['d_3pm'] / df['d_3pa'], 0)

    df['assist_to_to'] = np.where(df['o_to'] > 0, df['o_asts'] / df['o_to'], 0)
    df['turnover_pct'] = np.where(
        (df['o_fga'] + 0.44 * df['o_fta'] + df['o_to']) > 0,
        df['o_to'] / (df['o_fga'] + 0.44 * df['o_fta'] + df['o_to']),
        0
    )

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

    df['true_shooting_pct'] = np.where(
        (df['o_fga'] + 0.44 * df['o_fta']) > 0,
        df['o_pts'] / (2 * (df['o_fga'] + 0.44 * df['o_fta'])),
        0
    )
    df['effective_fg_pct'] = np.where(
        df['o_fga'] > 0, (df['o_fgm'] + 0.5 * df['o_3pm']) / df['o_fga'], 0)

    df['pf_per_game'] = df['o_pf'] / df['GP']
    df['opp_pf_per_game'] = df['d_pf'] / df['GP']

    df['pts_per_game'] = df['o_pts'] / df['GP']
    df['reb_per_game'] = df['o_reb'] / df['GP']
    df['ast_per_game'] = df['o_asts'] / df['GP']
    df['blk_per_game'] = df['o_blk'] / df['GP']
    df['stl_per_game'] = df['o_stl'] / df['GP']

    df['win_pct'] = np.where(df['GP'] > 0, df['won'] / df['GP'], 0)
    df['home_win_pct'] = np.where(
        (df['homeW'] + df['homeL']) > 0, df['homeW'] / (df['homeW'] + df['homeL']), 0)
    df['away_win_pct'] = np.where(
        (df['awayW'] + df['awayL']) > 0, df['awayW'] / (df['awayW'] + df['awayL']), 0)
    df['conf_win_pct'] = np.where(
        (df['confW'] + df['confL']) > 0, df['confW'] / (df['confW'] + df['confL']), 0)

    df = df.sort_values(['tmID', 'year'])

    df['win_pct_prev2'] = df.groupby('tmID')['win_pct'].shift(1)
    df['net_rating_prev2'] = df.groupby('tmID')['net_rating'].shift(1)

    df['win_pct_trend_2y'] = df['win_pct'] - df['win_pct_prev2']
    df['net_rating_trend_2y'] = df['net_rating'] - df['net_rating_prev2']

    for col in ['win_pct_prev2', 'net_rating_prev2', 'win_pct_trend_2y', 'net_rating_trend_2y']:
        df[col] = df[col].fillna(0)

    redundant_cols = [
        'o_fgm', 'o_fga', 'o_ftm', 'o_fta', 'o_3pm', 'o_3pa',
        'o_oreb', 'o_dreb', 'o_reb', 'o_asts', 'o_pf', 'o_stl', 'o_to', 'o_blk', 'o_pts',
        'd_fgm', 'd_fga', 'd_ftm', 'd_fta', 'd_3pm', 'd_3pa',
        'd_oreb', 'd_dreb', 'd_reb', 'd_asts', 'd_pf', 'd_stl', 'd_to', 'd_blk', 'd_pts'
    ]
    df = df.drop(columns=[col for col in redundant_cols if col in df.columns])

    return df


def add_rank_momentum_feature(teams_df):
    df = teams_df.sort_values(['tmID', 'year']).copy()

    momentum_values = []

    for tmID, group in df.groupby('tmID'):
        group = group.sort_values('year')
        prev_rank = None
        streak = 0
        for idx, row in group.iterrows():
            cur_rank = row['rank']

            if prev_rank is None:
                streak = 0
            else:

                if cur_rank < prev_rank:
                    streak += 1
                else:
                    streak = 0

            momentum_values.append((idx, streak))
            prev_rank = cur_rank

    momentum_series = pd.Series(
        data=[s for _, s in momentum_values],
        index=[i for i, _ in momentum_values],
        name='rank_momentum_streak'
    )

    df['rank_momentum_streak'] = momentum_series

    return df


def add_rank_momentum_featureTuned(teams_df):
    df = teams_df.sort_values(['tmID', 'year']).copy()

    momentum_values = []

    for tmID, group in df.groupby('tmID'):
        group = group.sort_values('year')
        prev_rank = None
        streak = 0
        for idx, row in group.iterrows():
            cur_rank = row['rank']

            if prev_rank is None:
                streak = 0
            else:

                if cur_rank < prev_rank:
                    streak += 1
                else:
                    streak = 0

            momentum_values.append((idx, streak))
            prev_rank = cur_rank

    momentum_series = pd.Series(
        data=[s for _, s in momentum_values],
        index=[i for i, _ in momentum_values],
        name='rank_momentum_streak'
    )

    df['rank_momentum_streak'] = momentum_series

    return df


def encode_confID(df: pd.DataFrame) -> pd.DataFrame:
    df['confID'] = df['confID'].replace({'EA': 0, 'WE': 1})
    df['confID'] = df['confID'].infer_objects(copy=False)

    return df


def progress(row):
    if pd.isna(row['firstRound']):
        return 0  # Did not make playoffs
    elif row['firstRound'] == 'L' or pd.isna(row['semis']):
        return 1  # Eliminated in first round
    elif row['semis'] == 'L' or pd.isna(row['finals']):
        return 2  # Eliminated in semifinals
    elif row['finals'] == 'L':
        return 3  # No finals info → eliminated in semis
    else:
        return 4  # Reached finals or won championship


def encode_playoff_progress(df: pd.DataFrame) -> pd.DataFrame:
    for col in ['firstRound', 'semis', 'finals']:
        if col not in df.columns:
            df[col] = pd.NA

    df['playoff_progress'] = df.apply(progress, axis=1)
    df = df.drop(columns=['firstRound', 'semis', 'finals'])
    return df


def getPreviusPlayof(teams):
    teams['playoff_progress_past'] = teams.groupby(
        'tmID')['playoff_progress'].shift(1)
    return teams


def num_prizes_by_team(teams, team_player):

    teams.sort_values(by=["tmID", "year"], inplace=True)

    playerTeams = team_player.merge(teams, on=['tmID', 'year'], how='left')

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


def add_team_age_features(teams, players_teams, players):
    players_teams = applyAge(players_teams, players)

    agg = (
        players_teams
        .groupby(["tmID", "year"])["age"]
        .agg(team_avg_age="mean", team_age_std="std")
        .reset_index()
    )

    teams = teams.merge(agg, on=["tmID", "year"], how="left")
    teams["team_age_std"] = teams["team_age_std"].fillna(0)

    return teams


# nota players negativos acabam por afetar negativamente uma equipoa


def getPlayerStatsByTeam(teams, team_player):
    sum_columns = ['GP', 'GS', 'minutes', 'points', 'oRebounds', 'dRebounds', 'rebounds', 'assists', 'steals', 'blocks',
                   'turnovers', 'PF', 'fgAttempted', 'fgMade', 'ftAttempted', 'ftMade', 'threeAttempted', 'threeMade', 'dq']
    sum_past_columns = [f'prev_{col}' for col in sum_columns]
    summed_past_columns = team_player.groupby(
        ['tmID', 'year'])[sum_past_columns].sum().reset_index()
    summed_past_columns.columns = ['tmID', 'year'] + \
        ['sum_' + col for col in sum_past_columns]
    teams = pd.merge(teams, summed_past_columns,
                     how='left', on=['tmID', 'year'])
    return teams


def getPlayerFeatureStatsByTeam(teams, team_player, top_n=7):
    feature_cols = [
        'minutes_per_game', 'points_per_game', 'oRebounds_per_game', 'dRebounds_per_game',
        'rebounds_per_game', 'assists_per_game', 'steals_per_game', 'blocks_per_game',
        'turnovers_per_game', 'PF_per_game', 'fg_percent', 'ft_percent', 'three_percent'
    ]
    sum_prev_cols = [
        f'prev_{col}' for col in feature_cols if f'prev_{col}' in team_player.columns]

    sort_col = 'prev_minutes_per_game' if 'prev_minutes_per_game' in team_player.columns else 'minutes_per_game'

    tp_sorted = (
        team_player
        .sort_values(['tmID', 'year', sort_col], ascending=[True, True, False])
    )

    tp_sorted['rank_in_team'] = tp_sorted.groupby(
        ['tmID', 'year']).cumcount() + 1
    tp_top = tp_sorted[tp_sorted['rank_in_team'] <= top_n].copy()

    features_to_sum = sum_prev_cols if sum_prev_cols else feature_cols
    summed_features = (
        tp_top
        .groupby(['tmID', 'year'])[features_to_sum]
        .sum()
        .reset_index()
    )

    summed_features.columns = ['tmID', 'year'] + \
        [f'sum_{col}' for col in features_to_sum]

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

    tp_sorted['rank_in_team'] = tp_sorted.groupby(
        ['tmID', 'year']).cumcount() + 1
    tp_top = tp_sorted[tp_sorted['rank_in_team'] <= top_n].copy()

    summed_past_columns = (
        tp_top
        .groupby(['tmID', 'year'])[sum_past_columns]
        .sum()
        .reset_index()
    )

    summed_past_columns.columns = ['tmID', 'year'] + \
        ['sum_' + col for col in sum_past_columns]

    teams = pd.merge(teams, summed_past_columns,
                     how='left', on=['tmID', 'year'])

    return teams


def add_coach_past_stats_to_teams(teamsDf, coachesDf):
    coach_stats_cols = [
        'coach_won_prev_year',
        'coach_lost_prev_year',
        'coach_post_wins_prev_year',
        'coach_post_losses_prev_year',
        'num_prizes',
        'coach_playoff_progress_prev_year',
        'coach_total_games_prev', 'coach_total_playoff_games_prev']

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
    csv_teams = csv_teams.drop(columns=['lgID', 'divID', 'seeded', 'tmTRB', 'tmDRB',
                               'tmORB', 'opptmORB', 'opptmDRB', 'opptmTRB', 'attend', 'arena', 'name', 'franchID'])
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
            made_playoff = int(row['playoff_progress'] > 0)

            if made_playoff:
                if prev_made_playoff:
                    prev_streak += 1
                else:
                    prev_streak = 1
            else:
                prev_streak = 0

            prev_made_playoff = made_playoff

            streaks.append((idx, prev_streak))

    idx_list, streak_values = zip(*streaks)
    df.loc[list(idx_list), 'playoff_streak'] = streak_values

    return df


def add_top_player_counts_to_teams(teams_df, player_team_df, top_players_df):

    roster = player_team_df[['playerID', 'year', 'tmID']].drop_duplicates()

    merged = roster.merge(top_players_df[['playerID', 'year', 'rank_type']],
                          on=['playerID', 'year'],
                          how='left')

    merged['is_top_offensive'] = (
        merged['rank_type'] == 'offensive').astype(int)
    merged['is_top_defensive'] = (
        merged['rank_type'] == 'defensive').astype(int)

    team_counts = (merged
                   .groupby(['tmID', 'year'])
                   .agg(
                       num_top_off_players=('is_top_offensive', 'sum'),
                       num_top_def_players=('is_top_defensive', 'sum'),
                   )
                   .reset_index())

    team_counts = team_counts.rename(columns={
        'num_top_off_players': f'num_top_off_players_prev',
        'num_top_def_players': f'num_top_def_players_prev',
    })

    teams_df = teams_df.merge(team_counts, on=['tmID', 'year'], how='left')

    teams_df[[f'num_top_off_players_prev',
              f'num_top_def_players_prev']] = teams_df[[
                  f'num_top_off_players_prev',
                  f'num_top_def_players_prev',
              ]].fillna(0)

    return teams_df
