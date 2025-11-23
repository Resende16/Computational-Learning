import pandas as pd

#--------- --------- ---------
# Engineer features to be used by the model
# All DFs must start with tmID, coachID, ...
#--------- --------- ---------

#--------- --------- ---------
# engineer_features
# 12 features:
# coach_years_exp, coach_career_win_pct, coach_times_fired,
# coach_prev_year_win_pct, coach_playoff_appearances, coach_playoff_win_pct,
# team_avg_win_pct, team_playoff_appearances, team_recent_win_pct,
# team_coaching_changes, coach_tenure_with_team, coach_team_win_pct
#--------- --------- ---------

def engineer_features(preseason_data, historical_data):

    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # Coach historical performance
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        
        if len(coach_hist) > 0:
            total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
            feat['coach_years_exp'] = len(coach_hist)
            feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
            feat['coach_times_fired'] = (coach_hist['stint'] > 0).sum()
            
            # Most recent season
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_prev_year_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            
            # Playoff success
            feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
            playoff_games = coach_hist['post_wins'].sum() + coach_hist['post_losses'].sum()
            feat['coach_playoff_win_pct'] = coach_hist['post_wins'].sum() / playoff_games if playoff_games > 0 else 0
        else:
            feat['coach_years_exp'] = 0
            feat['coach_career_win_pct'] = 0.5
            feat['coach_times_fired'] = 0
            feat['coach_prev_year_win_pct'] = 0.5
            feat['coach_playoff_appearances'] = 0
            feat['coach_playoff_win_pct'] = 0
        
        # Team historical performance
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        
        if len(team_hist) > 0:
            team_total = team_hist['won'].sum() + team_hist['lost'].sum()
            feat['team_avg_win_pct'] = team_hist['won'].sum() / team_total if team_total > 0 else 0.5
            feat['team_playoff_appearances'] = (team_hist['playoff'] == 'Y').sum()
            
            # Recent team performance (last 2 years)
            recent_team = team_hist.sort_values('year', ascending=False).head(2)
            recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
            
            # Team coaching changes
            team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
            feat['team_coaching_changes'] = (team_coaches['stint'] > 0).sum()
        else:
            feat['team_avg_win_pct'] = 0.5
            feat['team_playoff_appearances'] = 0
            feat['team_recent_win_pct'] = 0.5
            feat['team_coaching_changes'] = 0
        
        # Coach-team fit
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        feat['coach_tenure_with_team'] = len(coach_with_team)
        
        if len(coach_with_team) > 0:
            ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
            feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5
        else:
            feat['coach_team_win_pct'] = 0.5
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

#--------- --------- ---------
# engineer_features_instability
# 6 features:
# changed_coach_last_year, total_coaching_changes, coaching_changes_last_3y,
# num_coaches_last_3y, coach_tenure_years, team_recent_win_pct
#--------- --------- ---------

def engineer_features_instability(preseason_data, historical_data):
    """
    Create features focused on team coaching instability.
    Returns df with tmID, coachID, and engineered features.
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # Get team's coaching history
        team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
        
        if len(team_coaches) > 0:
            # INSTABILITY FEATURES
            # Did team change coach last year (mid-season)?
            last_year = team_coaches['year'].max()
            last_year_coaches = team_coaches[team_coaches['year'] == last_year]
            feat['changed_coach_last_year'] = int((last_year_coaches['stint'] > 0).any())
            
            # Total mid-season coaching changes in team history
            feat['total_coaching_changes'] = int((team_coaches['stint'] > 0).sum())
            
            # Coaching changes in last 3 years
            recent_3y = team_coaches[team_coaches['year'] >= last_year - 2]
            feat['coaching_changes_last_3y'] = int((recent_3y['stint'] > 0).sum())
            
            # How many different coaches in last 3 years
            feat['num_coaches_last_3y'] = recent_3y['coachID'].nunique()
            
            # Current coach tenure with team
            coach_with_team = team_coaches[team_coaches['coachID'] == coach_id]
            feat['coach_tenure_years'] = len(coach_with_team)
            
            # Team's recent performance (last 2 years) - poor performance = instability
            recent_team = historical_data.teams[
                (historical_data.teams['tmID'] == team_id) & 
                (historical_data.teams['year'] >= last_year - 1)
            ]
            if len(recent_team) > 0:
                recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
                feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
            else:
                feat['team_recent_win_pct'] = 0.5
            
        else:
            # New team - defaults
            feat['changed_coach_last_year'] = 0
            feat['total_coaching_changes'] = 0
            feat['coaching_changes_last_3y'] = 0
            feat['num_coaches_last_3y'] = 0
            feat['coach_tenure_years'] = 0
            feat['team_recent_win_pct'] = 0.5
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

import pandas as pd

#--------- --------- ---------
# engineer_features_coach_risk
# 10 features:
# coach_career_win_pct, coach_last_season_win_pct, coach_previously_fired,
# coach_years_exp, coach_playoff_rate, team_last_season_win_pct,
# team_made_playoffs_last_year, team_playoff_rate, coach_tenure_with_team,
# coach_win_pct_with_team
#--------- --------- ---------

def engineer_features_coach_risk(preseason_data, historical_data):
    """
    Create features focused on coach job security risk.
    Returns df with tmID, coachID, and engineered features.
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # COACH PERFORMANCE FEATURES
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        
        if len(coach_hist) > 0:
            # Career win percentage
            total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
            feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
            
            # Most recent season performance
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_last_season_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            
            # Was fired before? (stint > 0)
            feat['coach_previously_fired'] = int((coach_hist['stint'] > 0).any())
            
            # Years of experience
            feat['coach_years_exp'] = len(coach_hist)
            
            # Playoff success rate
            seasons_with_data = len(coach_hist)
            playoff_seasons = (coach_hist['post_wins'] > 0).sum()
            feat['coach_playoff_rate'] = playoff_seasons / seasons_with_data if seasons_with_data > 0 else 0
            
        else:
            # New coach - higher risk
            feat['coach_career_win_pct'] = 0.5
            feat['coach_last_season_win_pct'] = 0.5
            feat['coach_previously_fired'] = 0
            feat['coach_years_exp'] = 0
            feat['coach_playoff_rate'] = 0
        
        # TEAM CONTEXT FEATURES
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        
        if len(team_hist) > 0:
            # Team's recent performance (last season only - most relevant)
            last_season = team_hist.sort_values('year', ascending=False).iloc[0]
            last_season_games = last_season['won'] + last_season['lost']
            feat['team_last_season_win_pct'] = last_season['won'] / last_season_games if last_season_games > 0 else 0.5
            
            # Did team make playoffs last year?
            feat['team_made_playoffs_last_year'] = int(last_season['playoff'] == 'Y')
            
            # Team's historical playoff success rate
            feat['team_playoff_rate'] = (team_hist['playoff'] == 'Y').sum() / len(team_hist)
            
        else:
            feat['team_last_season_win_pct'] = 0.5
            feat['team_made_playoffs_last_year'] = 0
            feat['team_playoff_rate'] = 0
        
        # COACH-TEAM FIT
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        
        # Tenure (shorter = higher risk)
        feat['coach_tenure_with_team'] = len(coach_with_team)
        
        # Performance with THIS team
        if len(coach_with_team) > 0:
            ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
            feat['coach_win_pct_with_team'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5
        else:
            feat['coach_win_pct_with_team'] = 0.5
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

#--------- --------- ---------
# engineer_features_hybrid
# 16 features:
# coach_last_season_win_pct, coach_career_win_pct, coach_performance_decline,
# coach_playoff_appearances, coach_total_playoff_wins, coach_fired_before,
# team_last_season_win_pct, team_missed_playoffs_last_year, team_playoff_expectations,
# team_underperformed, team_fired_coach_last_year, num_coaches_last_2y,
# coach_tenure_with_team, is_new_coach, coach_team_win_pct, coach_team_underperformance
#--------- --------- ---------

def engineer_features_hybrid(preseason_data, historical_data):
    """
    Hybrid approach: Coach performance + key instability signals.
    Returns df with tmID, coachID, and engineered features.
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # ===== COACH PERFORMANCE =====
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        
        if len(coach_hist) > 0:
            # Last season performance (most critical)
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_last_season_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            
            # Career performance
            total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
            feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
            
            # Trend: is coach declining? (last season vs career average)
            feat['coach_performance_decline'] = max(0, feat['coach_career_win_pct'] - feat['coach_last_season_win_pct'])
            
            # Playoff track record
            playoff_seasons = (coach_hist['post_wins'] > 0).sum()
            feat['coach_playoff_appearances'] = playoff_seasons
            
            # Total playoff wins (success measure)
            feat['coach_total_playoff_wins'] = coach_hist['post_wins'].sum()
            
            # Was fired before?
            feat['coach_fired_before'] = int((coach_hist['stint'] > 0).any())
            
        else:
            # Rookie coach - higher risk
            feat['coach_last_season_win_pct'] = 0.5
            feat['coach_career_win_pct'] = 0.5
            feat['coach_performance_decline'] = 0
            feat['coach_playoff_appearances'] = 0
            feat['coach_total_playoff_wins'] = 0
            feat['coach_fired_before'] = 0
        
        # ===== TEAM CONTEXT =====
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        
        if len(team_hist) > 0:
            # Last season team performance
            last_season = team_hist.sort_values('year', ascending=False).iloc[0]
            last_season_games = last_season['won'] + last_season['lost']
            feat['team_last_season_win_pct'] = last_season['won'] / last_season_games if last_season_games > 0 else 0.5
            
            # Playoff status last year
            feat['team_missed_playoffs_last_year'] = int(last_season['playoff'] != 'Y')
            
            # Team expectations (historical playoff rate)
            feat['team_playoff_expectations'] = (team_hist['playoff'] == 'Y').sum() / len(team_hist)
            
            # Underperformance: high expectations but missed playoffs
            feat['team_underperformed'] = feat['team_playoff_expectations'] * feat['team_missed_playoffs_last_year']
            
        else:
            feat['team_last_season_win_pct'] = 0.5
            feat['team_missed_playoffs_last_year'] = 0
            feat['team_playoff_expectations'] = 0
            feat['team_underperformed'] = 0
        
        # ===== KEY INSTABILITY SIGNALS =====
        team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
        
        if len(team_coaches) > 0:
            # Did team fire coach last year? (STRONGEST signal)
            last_year = team_coaches['year'].max()
            last_year_changes = team_coaches[team_coaches['year'] == last_year]['stint'].max()
            feat['team_fired_coach_last_year'] = int(last_year_changes > 0)
            
            # How many coaches in last 2 years (instability)
            recent_coaches = team_coaches[team_coaches['year'] >= last_year - 1]
            feat['num_coaches_last_2y'] = recent_coaches['coachID'].nunique()
            
        else:
            feat['team_fired_coach_last_year'] = 0
            feat['num_coaches_last_2y'] = 1
        
        # ===== COACH-TEAM FIT =====
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        
        # Short tenure = higher risk
        feat['coach_tenure_with_team'] = len(coach_with_team)
        feat['is_new_coach'] = int(len(coach_with_team) == 0)
        
        # Performance together
        if len(coach_with_team) > 0:
            ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
            feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5
            
            # Mismatch: coach doing worse with this team than career average
            feat['coach_team_underperformance'] = max(0, feat['coach_career_win_pct'] - feat['coach_team_win_pct'])
        else:
            feat['coach_team_win_pct'] = 0.5
            feat['coach_team_underperformance'] = 0
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

#--------- --------- ---------
# engineer_features_minimal
# 5 features:
# coach_last_win_pct, coach_made_playoffs, team_last_win_pct,
# team_made_playoffs, tenure
#--------- --------- ---------

def engineer_features_minimal(preseason_data, historical_data):
    """
    Minimal feature set - only the strongest predictors.
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # COACH: Last season performance (critical!)
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        if len(coach_hist) > 0:
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_last_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            feat['coach_made_playoffs'] = int(recent['post_wins'] > 0)
        else:
            feat['coach_last_win_pct'] = 0.5
            feat['coach_made_playoffs'] = 0
        
        # TEAM: Last season performance
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        if len(team_hist) > 0:
            last_season = team_hist.sort_values('year', ascending=False).iloc[0]
            last_games = last_season['won'] + last_season['lost']
            feat['team_last_win_pct'] = last_season['won'] / last_games if last_games > 0 else 0.5
            feat['team_made_playoffs'] = int(last_season['playoff'] == 'Y')
        else:
            feat['team_last_win_pct'] = 0.5
            feat['team_made_playoffs'] = 0
        
        # TENURE: Shorter = higher risk
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        feat['tenure'] = len(coach_with_team)
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

#--------- --------- ---------
# engineer_features_stable_hybrid
# 13 features:
# coach_career_win_pct, coach_years_exp, coach_playoff_appearances,
# coach_playoff_win_pct, coach_last_win_pct, coach_made_playoffs_last_year,
# coach_times_fired, team_avg_win_pct, team_playoff_appearances,
# team_recent_win_pct, team_made_playoffs_last_year, coach_tenure_with_team,
# coach_team_win_pct
#--------- --------- ---------

def engineer_features_stable_hybrid(preseason_data, historical_data):
    """
    Stable hybrid: Combines original's consistency with minimal's strong signals.
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # ===== COACH FEATURES =====
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        
        if len(coach_hist) > 0:
            # STABILITY: Career aggregates (from original)
            total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
            feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
            feat['coach_years_exp'] = len(coach_hist)
            
            # STABILITY: Total playoff success (aggregated)
            feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
            playoff_games = coach_hist['post_wins'].sum() + coach_hist['post_losses'].sum()
            feat['coach_playoff_win_pct'] = coach_hist['post_wins'].sum() / playoff_games if playoff_games > 0 else 0
            
            # POWER: Recent season performance (from minimal)
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_last_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            feat['coach_made_playoffs_last_year'] = int(recent['post_wins'] > 0)
            
            # STABILITY: Risk indicator (from original)
            feat['coach_times_fired'] = (coach_hist['stint'] > 0).sum()
            
        else:
            # New coach defaults
            feat['coach_career_win_pct'] = 0.5
            feat['coach_years_exp'] = 0
            feat['coach_playoff_appearances'] = 0
            feat['coach_playoff_win_pct'] = 0
            feat['coach_last_win_pct'] = 0.5
            feat['coach_made_playoffs_last_year'] = 0
            feat['coach_times_fired'] = 0
        
        # ===== TEAM FEATURES =====
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        
        if len(team_hist) > 0:
            # STABILITY: Historical average (from original)
            team_total = team_hist['won'].sum() + team_hist['lost'].sum()
            feat['team_avg_win_pct'] = team_hist['won'].sum() / team_total if team_total > 0 else 0.5
            
            # STABILITY: Total playoff count
            feat['team_playoff_appearances'] = (team_hist['playoff'] == 'Y').sum()
            
            # STABILITY: Recent window (2 years from original)
            recent_team = team_hist.sort_values('year', ascending=False).head(2)
            recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
            
            # POWER: Most recent season binary (from minimal)
            last_season = team_hist.sort_values('year', ascending=False).iloc[0]
            feat['team_made_playoffs_last_year'] = int(last_season['playoff'] == 'Y')
            
        else:
            feat['team_avg_win_pct'] = 0.5
            feat['team_playoff_appearances'] = 0
            feat['team_recent_win_pct'] = 0.5
            feat['team_made_playoffs_last_year'] = 0
        
        # ===== COACH-TEAM FIT =====
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        
        # STABILITY: Tenure (both had this)
        feat['coach_tenure_with_team'] = len(coach_with_team)
        
        # STABILITY: Performance together (from original)
        if len(coach_with_team) > 0:
            ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
            feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5
        else:
            feat['coach_team_win_pct'] = 0.5
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)

#--------- --------- ---------
# engineer_features_refined
# 10 features:
# coach_years_exp, coach_career_win_pct, coach_prev_year_win_pct,
# coach_playoff_appearances, coach_playoff_win_pct, team_avg_win_pct,
# team_playoff_appearances, team_recent_win_pct, coach_tenure_with_team,
# coach_team_win_pct
#--------- --------- ---------

def engineer_features_refined(preseason_data, historical_data):
    """
    Refined original: Remove potentially noisy features for more stability.
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        feat = {'tmID': team_id, 'coachID': coach_id}
        
        # ===== COACH FEATURES =====
        coach_hist = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        
        if len(coach_hist) > 0:
            # Core coach metrics
            total_games = coach_hist['won'].sum() + coach_hist['lost'].sum()
            feat['coach_years_exp'] = len(coach_hist)
            feat['coach_career_win_pct'] = coach_hist['won'].sum() / total_games if total_games > 0 else 0.5
            
            # Most recent season performance
            recent = coach_hist.sort_values('year', ascending=False).iloc[0]
            recent_games = recent['won'] + recent['lost']
            feat['coach_prev_year_win_pct'] = recent['won'] / recent_games if recent_games > 0 else 0.5
            
            # Playoff success - KEEP as aggregated counts (stable)
            feat['coach_playoff_appearances'] = (coach_hist['post_wins'] > 0).sum()
            playoff_games = coach_hist['post_wins'].sum() + coach_hist['post_losses'].sum()
            feat['coach_playoff_win_pct'] = coach_hist['post_wins'].sum() / playoff_games if playoff_games > 0 else 0
            
            # REMOVED: coach_times_fired (might be too sparse/noisy)
            
        else:
            feat['coach_years_exp'] = 0
            feat['coach_career_win_pct'] = 0.5
            feat['coach_prev_year_win_pct'] = 0.5
            feat['coach_playoff_appearances'] = 0
            feat['coach_playoff_win_pct'] = 0
        
        # ===== TEAM FEATURES =====
        team_hist = historical_data.teams[historical_data.teams['tmID'] == team_id]
        
        if len(team_hist) > 0:
            # Historical team performance
            team_total = team_hist['won'].sum() + team_hist['lost'].sum()
            feat['team_avg_win_pct'] = team_hist['won'].sum() / team_total if team_total > 0 else 0.5
            feat['team_playoff_appearances'] = (team_hist['playoff'] == 'Y').sum()
            
            # Recent team performance (last 2 years)
            recent_team = team_hist.sort_values('year', ascending=False).head(2)
            recent_total = recent_team['won'].sum() + recent_team['lost'].sum()
            feat['team_recent_win_pct'] = recent_team['won'].sum() / recent_total if recent_total > 0 else 0.5
            
            # REMOVED: team_coaching_changes (instability metric that didn't help)
            
        else:
            feat['team_avg_win_pct'] = 0.5
            feat['team_playoff_appearances'] = 0
            feat['team_recent_win_pct'] = 0.5
        
        # ===== COACH-TEAM FIT =====
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        
        feat['coach_tenure_with_team'] = len(coach_with_team)
        
        if len(coach_with_team) > 0:
            ct_total = coach_with_team['won'].sum() + coach_with_team['lost'].sum()
            feat['coach_team_win_pct'] = coach_with_team['won'].sum() / ct_total if ct_total > 0 else 0.5
        else:
            feat['coach_team_win_pct'] = 0.5
        
        features_list.append(feat)
    
    return pd.DataFrame(features_list)
