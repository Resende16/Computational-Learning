import pandas as pd
from data import SeasonData
from processData.processAward import cleanAwards
from processData.processCoaches import add_coach_playoff_progress_prev, add_coach_tenure_years, add_coach_total_experience_prev, cleanCoach, get_past_coach_stats, getCoachAwards
from processData.processDataPlayer_team import  build_prev_player_features_df, get_past_player_stats, get_top_players_by_year,  getNumAwardsPlayer, merge_awards_into_player_feats
from processData.processDataTeams import add_coach_past_stats_to_teams, add_rank_momentum_feature, add_rank_momentum_featureTuned, add_same_coach_feature, add_team_age_features, add_team_avg_age, add_top_player_counts_to_teams, cleanTeams, feature_engineering_teams, getPlayerFeatureStatsByTeam, getPlayerStatsByTeam, getPlayerStatsByTeamX, num_prizes_by_team, prev_team_strength_index, returning_usage_feature, weighted_win_pct
from processData.processDataPlayers import clean_players_df, compute_new_players_and_roster
import numpy as np


def clean_feature(historicalData: SeasonData):
    historicalData.coaches = cleanCoach(historicalData.coaches)
    historicalData.teams = cleanTeams(historicalData.teams)
    historicalData.awards = cleanAwards(historicalData.awards)
    historicalData.players = clean_players_df(historicalData.players)
    historicalData.teams = feature_engineering_teams(historicalData.teams)
    return historicalData


def feature_engineeringX(teamsDf):
    teamsDf = feature_engineering_teams(teamsDf)

    return teamsDf


def add_weighted_win_pct(df: pd.DataFrame,
                         team_player: pd.DataFrame,
                         w1=0.60, w2=0.30, w3=0.10) -> pd.DataFrame:
    return weighted_win_pct(df, team_player, w1=w1, w2=w2, w3=w3)


def add_prev_team_strength_index(df, team_player):
    return prev_team_strength_index(df, team_player)


def build_single_season_strength_index(teamsDf: pd.DataFrame) -> pd.DataFrame:
    df = teamsDf.copy()
    df['season_strength_index'] = (
        0.4 * df['net_rating'] +
        0.3 * df['point_diff'] +
        0.4 * df['win_pct'] +
        0.2 * df['away_win_pct'] +
        0.2 * df['conf_win_pct'] +
        0.1 * df['reb_margin'] +
        0.2 * df['playoff_progress']
    )
    return df



def add_returning_usage_feature(
    teamsDf: pd.DataFrame,
    playersTeamsDf: pd.DataFrame,
    playersDf: pd.DataFrame
) -> pd.DataFrame:
    teamsDf = returning_usage_feature(teamsDf, playersTeamsDf, playersDf)
    return teamsDf


def add_coach_award_index(df):
    df = df.copy()
    df['coach_award_index'] = (
        0.3 * df['coach_playoff_progress_prev_year'] +
        0.3 * df['coach_post_wins_prev_year'] -
        0.2 * df['coach_post_losses_prev_year'] +
        0.2 * df['coach_won_prev_year'] +
        0.2 * df['team_num_awards_last'])
    return df


def feature_engineering(teamsDf):
    teamsDf = feature_engineering_teams(teamsDf)

    return teamsDf


def playerStatTeam(teamsDf, playersTeamsDf, playersDf, test=False):

    playersTeamsDf = get_past_player_stats(playersTeamsDf, playersDf)

    teamsDf = getPlayerStatsByTeam(teamsDf, playersTeamsDf)

    return teamsDf


def playerTopX(teamsDf, playersTeamsDf, playersDf, awardsDf, n_top=7):
    player_feats = build_prev_player_features_df(playersTeamsDf)
    player_feats = merge_awards_into_player_feats(player_feats, awardsDf)

    top_off = get_top_players_by_year(player_feats, top_x=n_top, metric='offensive',
                                      alpha_stats=1.0, beta_awards=1.0)
    top_def = get_top_players_by_year(player_feats, top_x=n_top, metric='defensive',
                                      alpha_stats=1.0, beta_awards=1.0)

    top_players = pd.concat([top_off, top_def], ignore_index=True)

    teamsDf = add_top_player_counts_to_teams(
        teamsDf, playersTeamsDf, top_players)
    return teamsDf


def add_new_players_ratio(teamsDf, playersTeamsDf):

    agg = compute_new_players_and_roster(playersTeamsDf)

    teams = teamsDf.merge(agg, on=['tmID', 'year'], how='left')

    teams['newPlayersCount'] = teams['newPlayersCount'].fillna(0).astype(int)
    teams['roster_size'] = teams['roster_size'].fillna(0).astype(int)

    teams['newPlayersRatio'] = teams.apply(
        lambda row: row['newPlayersCount'] / row['roster_size']
        if row['roster_size'] > 0 else 0,
        axis=1
    )

    return teams


def playerStatTeamXEngeener(teamsDf, playersTeamsDf, playersDf, n_top=7):

    dfPlayerTeam = build_prev_player_features_df(playersTeamsDf)
    teamsDf = getPlayerFeatureStatsByTeam(teamsDf, dfPlayerTeam, top_n=n_top)
    return teamsDf


def playerStatTeamX(teamsDf, playersTeamsDf, playersDf, test=False, n_top=7):

    playersTeamsDf = get_past_player_stats(playersTeamsDf, playersDf)

    teamsDf = getPlayerStatsByTeamX(teamsDf, playersTeamsDf, n_top)

    return teamsDf


def add_ranking_momentum_feature(teamsDf):
    teamsDf = add_rank_momentum_feature(teamsDf)
    return teamsDf


def dropTeamStats(teamsDf: pd.DataFrame) -> pd.DataFrame:

    teamsDf = teamsDf.copy()

    team_stat_cols = [
        'won', 'lost', 'homeW', 'homeL', 'awayW', 'awayL', 'confW', 'confL',
        'home_win_pct', 'away_win_pct', 'conf_win_pct',

        'point_diff', 'net_rating', 'off_rating', 'def_rating',

        'fg_pct', 'ft_pct', 'three_pct',
        'opp_fg_pct', 'opp_ft_pct', 'opp_three_pct',
        'true_shooting_pct', 'effective_fg_pct',

        'assist_to_to', 'turnover_pct',

        'reb_margin', 'off_reb_pct', 'def_reb_pct',

        'pf_per_game', 'opp_pf_per_game',
        'pts_per_game', 'reb_per_game', 'ast_per_game',
        'blk_per_game', 'stl_per_game',

        'possessions_total', 'possessions',

        'o_fgm', 'o_fga', 'o_ftm', 'o_fta', 'o_3pm', 'o_3pa',
        'o_oreb', 'o_dreb', 'o_reb', 'o_asts', 'o_pf', 'o_stl', 'o_to', 'o_blk', 'o_pts',
        'd_fgm', 'd_fga', 'd_ftm', 'd_fta', 'd_3pm', 'd_3pa',
        'd_oreb', 'd_dreb', 'd_reb', 'd_asts', 'd_pf', 'd_stl', 'd_to', 'd_blk', 'd_pts', 'GP',
    ]

    cols_to_drop = [c for c in team_stat_cols if c in teamsDf.columns]
    teamsDf = teamsDf.drop(columns=cols_to_drop)

    return teamsDf


def get_past_coach_stats_feature(teamsDf, coachesDf, awardsDf):
    coachesDf = get_past_coach_stats(coachesDf)
    coachesDf = getCoachAwards(coachesDf, awardsDf)
    coachesDf = add_coach_playoff_progress_prev(coachesDf, teamsDf)
    coachesDf = add_coach_total_experience_prev(coachesDf)
    teamsDf = add_coach_past_stats_to_teams(teamsDf, coachesDf)
    return teamsDf


def num_prize_team(teamsDf, playersTeamsDf, awardsDf):
    playersTeamsDf = getNumAwardsPlayer(playersTeamsDf, awardsDf)
    teamsDf = num_prizes_by_team(teamsDf, playersTeamsDf)
    return teamsDf


def age_feature(teamsDf, playersTeamsDf, playersDf):
    teamsDf = add_team_avg_age(teamsDf, playersTeamsDf, playersDf)
    return teamsDf


def age_feature_tuned(teamsDf, playersTeamsDf, playersDf):
    teamsDf = add_team_age_features(teamsDf, playersTeamsDf, playersDf)
    teamsDf = add_team_avg_age(teamsDf, playersTeamsDf, playersDf)

    return teamsDf


def sameCoachFeature(teamsDf, coachesDf):
    teamsDf = add_same_coach_feature(teamsDf, coachesDf)
    return teamsDf


def get_past_coach_stats_feature2(teamsDf, coachesDf, awardsDf):
    coachesDf = get_past_coach_stats(coachesDf)
    coachesDf = getCoachAwards(coachesDf, awardsDf)
    coachesDf = add_coach_playoff_progress_prev(coachesDf, teamsDf)
    coachesDf = add_coach_total_experience_prev(coachesDf)
    coachesDf = add_coach_tenure_years(coachesDf)
    teamsDf = add_coach_past_stats_to_teams(teamsDf, coachesDf)
    return teamsDf


def load_features(historicalData: SeasonData, features, testYear):
    historicalData = clean_feature(historicalData)

    teamsDf = historicalData.teams
    teams_stats = False
    for feature in features:

        if feature == "momentumRank":
            teamsDf = add_ranking_momentum_feature(teamsDf)
        if feature == "ageplayer":
            teamsDf = age_feature(
                teamsDf, historicalData.players_teams, historicalData.players)
        if feature == "topPlayerHighVery":
            teamsDf = playerTopX(teamsDf, historicalData.players_teams,
                                 historicalData.players, historicalData.awards, n_top=50)
        if feature == "feature_engineeringAgr":
            teamsDf = add_prev_team_strength_index(
                teamsDf, team_player=historicalData.players_teams)
        if feature == "playestatsteam5":
            teamsDf = playerStatTeamX(
                teamsDf, historicalData.players_teams, historicalData.players, n_top=5)
        if feature == "playestatsteam7":
            teamsDf = playerStatTeamX(
                teamsDf, historicalData.players_teams, historicalData.players, n_top=7)
        if feature == "playestatsteam15":
            teamsDf = playerStatTeamX(
                teamsDf, historicalData.players_teams, historicalData.players, n_top=15)
        if feature == "numprizeteam":
            teamsDf = num_prize_team(
                teamsDf, historicalData.players_teams, historicalData.awards)
        if feature == "coachStatsAgr":
            teamsDf = get_past_coach_stats_feature(
                teamsDf, historicalData.coaches, awardsDf=historicalData.awards)
            teamsDf = add_coach_award_index(teamsDf)
        if feature == "sameCoach":
            teamsDf = sameCoachFeature(teamsDf, historicalData.coaches)
        if feature == "momentomRank_tuned":
            teamsDf = add_rank_momentum_featureTuned(teamsDf)
        if feature == "ageplayer_tuned":
            teamsDf = age_feature_tuned(
                teamsDf, historicalData.players_teams, historicalData.players)
      
        if feature == "newPlayersRatio":
            teamsDf = add_new_players_ratio(
                teamsDf, historicalData.players_teams)
        if feature == "add_returning_usage_feature":
            teamsDf = add_returning_usage_feature(
                teamsDf, historicalData.players_teams, historicalData.players)
        if feature == "weighted_win_pct":
            teamsDf = add_weighted_win_pct(
                teamsDf, historicalData.players_teams)
    if not teams_stats:
        teamsDf = dropTeamStats(teamsDf)
    teamsDf = teamsDf.fillna(0)
    return teamsDf
