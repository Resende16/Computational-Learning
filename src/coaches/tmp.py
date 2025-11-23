import pandas as pd

#--------- --------- ---------
# engineer_features: 12 features
# coach_years_exp, coach_career_win_pct, coach_times_fired, coach_prev_year_win_pct,
# coach_playoff_appearances, coach_playoff_win_pct, team_avg_win_pct, team_playoff_appearances,
# team_recent_win_pct, team_coaching_changes, coach_tenure_with_team, coach_team_win_pct
#--------- --------- ---------

def engineer_features(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
        coach_with_team = team_coaches[team_coaches['coachID'] == coach_id]

        # Coach features
        total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
        feat['coach_years_exp'] = len(coach_hist)
        feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
        feat['coach_times_fired'] = (coach_hist['stint'] > 0).sum()
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_prev_year_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
            playoff_games = coach_hist['post_wins'].sum() + coach_hist['post_losses'].sum()
            feat['coach_playoff_win_pct'] = coach_hist['post_wins'].sum() / playoff_games if playoff_games > 0 else 0
        else:
            feat.update({'coach_prev_year_win_pct': 0.5, 'coach_playoff_appearances': 0, 'coach_playoff_win_pct': 0})

        # Team features
        team_total = team_hist['won'].sum() + team_hist['lost'].sum()
        feat['team_avg_win_pct'] = team_hist['won'].sum() / team_total if team_total > 0 else 0.5
        feat['team_playoff_appearances'] = (team_hist['playoff'] == 'Y').sum()
        if len(team_hist) > 0:
            recent_team = team_hist.sort_values('year', ascending=False).head(2)
            recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
            feat['team_coaching_changes'] = (team_coaches['stint'] > 0).sum()
        else:
            feat.update({'team_recent_win_pct': 0.5, 'team_coaching_changes': 0})

        # Coach-team fit
        feat['coach_tenure_with_team'] = len(coach_with_team)
        ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
        feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5

        features.append(feat)
    return pd.DataFrame(features)

#--------- --------- ---------
# engineer_features_instability: 6 features
# changed_coach_last_year, total_coaching_changes, coaching_changes_last_3y,
# num_coaches_last_3y, coach_tenure_years, team_recent_win_pct
#--------- --------- ---------

def engineer_features_instability(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
        coach_with_team = team_coaches[team_coaches['coachID'] == coach_id]
        last_year = team_coaches['year'].max() if len(team_coaches) > 0 else None

        if last_year is not None:
            last_year_coaches = team_coaches[team_coaches['year'] == last_year]
            feat['changed_coach_last_year'] = int((last_year_coaches['stint'] > 0).any())
            feat['total_coaching_changes'] = int((team_coaches['stint'] > 0).sum())
            recent_3y = team_coaches[team_coaches['year'] >= last_year - 2]
            feat['coaching_changes_last_3y'] = int((recent_3y['stint'] > 0).sum())
            feat['num_coaches_last_3y'] = recent_3y['coachID'].nunique()
            feat['coach_tenure_years'] = len(coach_with_team)
            recent_team = historical_data.teams[(historical_data.teams['tmID'] == team_id) & (historical_data.teams['year'] >= last_year - 1)]
            rt_games = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / rt_games if rt_games > 0 else 0.5
        else:
            feat.update({
                'changed_coach_last_year': 0, 'total_coaching_changes': 0,
                'coaching_changes_last_3y': 0, 'num_coaches_last_3y': 0,
                'coach_tenure_years': 0, 'team_recent_win_pct': 0.5
            })
        features.append(feat)
    return pd.DataFrame(features)

#--------- --------- ---------
# engineer_features_coach_risk: 10 features
# coach_career_win_pct, coach_last_season_win_pct, coach_previously_fired,
# coach_years_exp, coach_playoff_rate, team_last_season_win_pct,
# team_made_playoffs_last_year, team_playoff_rate, coach_tenure_with_team,
# coach_win_pct_with_team
#--------- --------- ---------

def engineer_features_coach_risk(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        coach_with_team = coach_hist[coach_hist['tmID'] == team_id]

        # Coach
        total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
        feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
        feat['coach_previously_fired'] = int((coach_hist['stint'] > 0).any())
        feat['coach_years_exp'] = len(coach_hist)
        feat['coach_playoff_rate'] = (coach_hist['post_wins'] > 0).sum() / len(coach_hist) if len(coach_hist) > 0 else 0
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            r_games = recent['won'] + recent['lost']
            feat['coach_last_season_win_pct'] = recent['won'] / r_games if r_games > 0 else 0.5
        else:
            feat['coach_last_season_win_pct'] = 0.5

        # Team
        if len(team_hist) > 0:
            last = team_hist.sort_values('year', ascending=False).iloc[0]
            l_games = last['won'] + last['lost']
            feat['team_last_season_win_pct'] = last['won'] / l_games if l_games > 0 else 0.5
            feat['team_made_playoffs_last_year'] = int(last['playoff'] == 'Y')
            feat['team_playoff_rate'] = (team_hist['playoff'] == 'Y').sum() / len(team_hist)
        else:
            feat.update({'team_last_season_win_pct': 0.5, 'team_made_playoffs_last_year': 0, 'team_playoff_rate': 0})

        # Coach-team fit
        feat['coach_tenure_with_team'] = len(coach_with_team)
        ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
        feat['coach_win_pct_with_team'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5

        features.append(feat)
    return pd.DataFrame(features)

#--------- --------- ---------
# engineer_features_hybrid: 16 features
# coach_last_season_win_pct, coach_career_win_pct, coach_performance_decline,
# coach_playoff_appearances, coach_total_playoff_wins, coach_fired_before,
# team_last_season_win_pct, team_missed_playoffs_last_year, team_playoff_expectations,
# team_underperformed, team_fired_coach_last_year, num_coaches_last_2y,
# coach_tenure_with_team, is_new_coach, coach_team_win_pct, coach_team_underperformance
#--------- --------- ---------

def engineer_features_hybrid(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
        coach_with_team = team_coaches[team_coaches['coachID'] == coach_id]

        # Coach
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            r_games = recent['won'] + recent['lost']
            feat['coach_last_season_win_pct'] = recent['won'] / r_games if r_games > 0 else 0.5
            total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
            ccwp = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
            feat['coach_career_win_pct'] = ccwp
            feat['coach_performance_decline'] = max(0, ccwp - feat['coach_last_season_win_pct'])
            feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
            feat['coach_total_playoff_wins'] = coach_hist['post_wins'].sum()
            feat['coach_fired_before'] = int((coach_hist['stint'] > 0).any())
        else:
            feat.update({
                'coach_last_season_win_pct': 0.5, 'coach_career_win_pct': 0.5,
                'coach_performance_decline': 0, 'coach_playoff_appearances': 0,
                'coach_total_playoff_wins': 0, 'coach_fired_before': 0
            })

        # Team
        if len(team_hist) > 0:
            last = team_hist.sort_values('year', ascending=False).iloc[0]
            l_games = last['won'] + last['lost']
            feat['team_last_season_win_pct'] = last['won'] / l_games if l_games > 0 else 0.5
            feat['team_missed_playoffs_last_year'] = int(last['playoff'] != 'Y')
            tpr = (team_hist['playoff'] == 'Y').sum() / len(team_hist)
            feat['team_playoff_expectations'] = tpr
            feat['team_underperformed'] = tpr * feat['team_missed_playoffs_last_year']
        else:
            feat.update({
                'team_last_season_win_pct': 0.5, 'team_missed_playoffs_last_year': 0,
                'team_playoff_expectations': 0, 'team_underperformed': 0
            })

        if len(team_coaches) > 0:
            last_year = team_coaches['year'].max()
            feat['team_fired_coach_last_year'] = int(team_coaches[team_coaches['year'] == last_year]['stint'].max() > 0)
            feat['num_coaches_last_2y'] = team_coaches[team_coaches['year'] >= last_year - 1]['coachID'].nunique()
        else:
            feat.update({'team_fired_coach_last_year': 0, 'num_coaches_last_2y': 1})

        feat['coach_tenure_with_team'] = len(coach_with_team)
        feat['is_new_coach'] = int(len(coach_with_team) == 0)
        ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
        feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5
        feat['coach_team_underperformance'] = max(0, feat['coach_career_win_pct'] - feat['coach_team_win_pct'])

        features.append(feat)
    return pd.DataFrame(features)

#--------- --------- ---------
# engineer_features_minimal: 5 features
# coach_last_win_pct, coach_made_playoffs, team_last_win_pct, team_made_playoffs, tenure
#--------- --------- ---------

def engineer_features_minimal(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        coach_with_team = coach_hist[coach_hist['tmID'] == team_id]
        recent_win = 0.5
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            games = recent['won'] + recent['lost']
            recent_win = recent['won'] / games if games > 0 else 0.5
            feat['coach_made_playoffs'] = int(recent['post_wins'] > 0)
        else:
            feat['coach_made_playoffs'] = 0
        feat['coach_last_win_pct'] = recent_win
        if len(team_hist) > 0:
            last = team_hist.sort_values('year', ascending=False).iloc[0]
            games = last['won'] + last['lost']
            feat['team_last_win_pct'] = last['won'] / games if games > 0 else 0.5
            feat['team_made_playoffs'] = int(last['playoff'] == 'Y')
        else:
            feat.update({'team_last_win_pct': 0.5, 'team_made_playoffs': 0})
        feat['tenure'] = len(coach_with_team)
        features.append(feat)
    return pd.DataFrame(features)

#--------- --------- ---------
# engineer_features_stable_hybrid: 13 features
# coach_career_win_pct, coach_years_exp, coach_playoff_appearances,
# coach_playoff_win_pct, coach_last_win_pct, coach_made_playoffs_last_year,
# coach_times_fired, team_avg_win_pct, team_playoff_appearances,
# team_recent_win_pct, team_made_playoffs_last_year, coach_tenure_with_team,
# coach_team_win_pct
#--------- --------- ---------

def engineer_features_stable_hybrid(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        coach_with_team = coach_hist[coach_hist['tmID'] == team_id]

        total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
        feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
        feat['coach_years_exp'] = len(coach_hist)
        feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
        playoff_games = coach_hist['post_wins'].sum() + coach_hist['post_losses'].sum()
        feat['coach_playoff_win_pct'] = coach_hist['post_wins'].sum() / playoff_games if playoff_games > 0 else 0
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            games = recent['won'] + recent['lost']
            feat['coach_last_win_pct'] = recent['won'] / games if games > 0 else 0.5
            feat['coach_made_playoffs_last_year'] = int(recent['post_wins'] > 0)
            feat['coach_times_fired'] = (coach_hist['stint'] > 0).sum()
        else:
            feat.update({'coach_last_win_pct': 0.5, 'coach_made_playoffs_last_year': 0, 'coach_times_fired': 0})

        team_total = team_hist['won'].sum() + team_hist['lost'].sum()
        feat['team_avg_win_pct'] = team_hist['won'].sum() / team_total if team_total > 0 else 0.5
        feat['team_playoff_appearances'] = (team_hist['playoff'] == 'Y').sum()
        if len(team_hist) > 0:
            recent_team = team_hist.sort_values('year', ascending=False).head(2)
            recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
            last = team_hist.sort_values('year', ascending=False).iloc[0]
            feat['team_made_playoffs_last_year'] = int(last['playoff'] == 'Y')
        else:
            feat.update({'team_recent_win_pct': 0.5, 'team_made_playoffs_last_year': 0})

        feat['coach_tenure_with_team'] = len(coach_with_team)
        ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
        feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5

        features.append(feat)
    return pd.DataFrame(features)

#--------- --------- ---------
# engineer_features_refined: 10 features
# coach_years_exp, coach_career_win_pct, coach_prev_year_win_pct,
# coach_playoff_appearances, coach_playoff_win_pct, team_avg_win_pct,
# team_playoff_appearances, team_recent_win_pct, coach_tenure_with_team,
# coach_team_win_pct
#--------- --------- ---------

def engineer_features_refined(preseason_data, historical_data):
    features = []
    for _, row in preseason_data.coaches.iterrows():
        coach_id, team_id = row['coachID'], row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        coach_with_team = coach_hist[coach_hist['tmID'] == team_id]

        total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
        feat['coach_years_exp'] = len(coach_hist)
        feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            games = recent['won'] + recent['lost']
            feat['coach_prev_year_win_pct'] = recent['won'] / games if games > 0 else 0.5
            feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
            playoff_games = coach_hist['post_wins'].sum() + coach_hist['post_losses'].sum()
            feat['coach_playoff_win_pct'] = coach_hist['post_wins'].sum() / playoff_games if playoff_games > 0 else 0
        else:
            feat.update({'coach_prev_year_win_pct': 0.5, 'coach_playoff_appearances': 0, 'coach_playoff_win_pct': 0})

        team_total = team_hist['won'].sum() + team_hist['lost'].sum()
        feat['team_avg_win_pct'] = team_hist['won'].sum() / team_total if team_total > 0 else 0.5
        feat['team_playoff_appearances'] = (team_hist['playoff'] == 'Y').sum()
        if len(team_hist) > 0:
            recent_team = team_hist.sort_values('year', ascending=False).head(2)
            recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
        else:
            feat['team_recent_win_pct'] = 0.5

        feat['coach_tenure_with_team'] = len(coach_with_team)
        ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
        feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5

        features.append(feat)
    return pd.DataFrame(features)
