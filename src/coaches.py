import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

from parser import get_historical_data, get_preseason_data


def create_target_variable(coaches_df):
    """
    Create target variable: 1 if coach was fired mid-season (stint > 0), 0 otherwise
    """
    coaches_df = coaches_df.copy()
    coaches_df['coach_changed'] = (coaches_df['stint'] > 0).astype(int)
    return coaches_df


def engineer_features(preseason_data, historical_data):
    """
    Engineer features from preseason and historical data
    """
    features_list = []
    
    for _, coach_row in preseason_data.coaches.iterrows():
        coach_id = coach_row['coachID']
        team_id = coach_row['tmID']
        year = coach_row['year']
        
        features = {
            'coachID': coach_id,
            'tmID': team_id,
            'year': year
        }
        
        # Historical coach performance features
        coach_history = historical_data.coaches[historical_data.coaches['coachID'] == coach_id]
        
        if len(coach_history) > 0:
            features['coach_years_exp'] = len(coach_history)
            features['coach_career_win_pct'] = (
                coach_history['won'].sum() / (coach_history['won'].sum() + coach_history['lost'].sum())
                if (coach_history['won'].sum() + coach_history['lost'].sum()) > 0 else 0
            )
            features['coach_times_fired'] = (coach_history['stint'] > 0).sum()
            features['coach_prev_year_win_pct'] = 0
            
            # Most recent season performance
            recent = coach_history.sort_values('year', ascending=False).iloc[0]
            if recent['won'] + recent['lost'] > 0:
                features['coach_prev_year_win_pct'] = recent['won'] / (recent['won'] + recent['lost'])
            
            # Playoff success
            features['coach_playoff_appearances'] = (coach_history['post_wins'] > 0).sum()
            total_playoff_games = coach_history['post_wins'].sum() + coach_history['post_losses'].sum()
            features['coach_playoff_win_pct'] = (
                coach_history['post_wins'].sum() / total_playoff_games
                if total_playoff_games > 0 else 0
            )
        else:
            # New coach
            features['coach_years_exp'] = 0
            features['coach_career_win_pct'] = 0.5
            features['coach_times_fired'] = 0
            features['coach_prev_year_win_pct'] = 0.5
            features['coach_playoff_appearances'] = 0
            features['coach_playoff_win_pct'] = 0
        
        # Team historical performance
        team_history = historical_data.teams[historical_data.teams['tmID'] == team_id]
        
        if len(team_history) > 0:
            features['team_avg_win_pct'] = (
                team_history['won'].sum() / (team_history['won'].sum() + team_history['lost'].sum())
                if (team_history['won'].sum() + team_history['lost'].sum()) > 0 else 0.5
            )
            features['team_playoff_appearances'] = (team_history['playoff'] == 'Y').sum()
            
            # Recent team performance (last 2 years)
            recent_team = team_history.sort_values('year', ascending=False).head(2)
            if len(recent_team) > 0:
                features['team_recent_win_pct'] = (
                    recent_team['won'].sum() / (recent_team['won'].sum() + recent_team['lost'].sum())
                    if (recent_team['won'].sum() + recent_team['lost'].sum()) > 0 else 0.5
                )
            else:
                features['team_recent_win_pct'] = 0.5
            
            # Team stability (coach changes in history)
            team_coaches = historical_data.coaches[historical_data.coaches['tmID'] == team_id]
            features['team_coaching_changes'] = (team_coaches['stint'] > 0).sum()
        else:
            features['team_avg_win_pct'] = 0.5
            features['team_playoff_appearances'] = 0
            features['team_recent_win_pct'] = 0.5
            features['team_coaching_changes'] = 0
        
        # Coach-team fit features
        coach_with_team = historical_data.coaches[
            (historical_data.coaches['coachID'] == coach_id) & 
            (historical_data.coaches['tmID'] == team_id)
        ]
        
        features['coach_tenure_with_team'] = len(coach_with_team)
        if len(coach_with_team) > 0:
            features['coach_team_win_pct'] = (
                coach_with_team['won'].sum() / (coach_with_team['won'].sum() + coach_with_team['lost'].sum())
                if (coach_with_team['won'].sum() + coach_with_team['lost'].sum()) > 0 else 0.5
            )
        else:
            features['coach_team_win_pct'] = 0.5
        
        features_list.append(features)
    
    return pd.DataFrame(features_list)


def train_model(historical_data, model_type='Random Forest'):
    """
    Train a single model on historical data
    Returns: trained model, scaler, feature_cols
    """
    # Get all preseason data for each year in historical data
    all_training_data = []
    
    for year in historical_data.coaches['year'].unique():
        # Get preseason data for this year
        preseason = get_preseason_data(year)
        
        # Get historical data up to (but not including) this year for feature engineering
        hist_for_features = get_historical_data(year)
        
        # Engineer features
        features = engineer_features(preseason, hist_for_features)
        
        # Get targets from the full historical_data
        year_coaches = historical_data.coaches[historical_data.coaches['year'] == year].copy()
        year_coaches = create_target_variable(year_coaches)
        target_map = year_coaches.set_index('coachID')['coach_changed'].to_dict()
        features['target'] = features['coachID'].map(target_map)
        
        all_training_data.append(features)
    
    training_df = pd.concat(all_training_data, ignore_index=True)
    
    # Prepare features and target
    feature_cols = [col for col in training_df.columns if col not in ['coachID', 'tmID', 'year', 'target']]
    X_train = training_df[feature_cols].values
    y_train = training_df['target'].values
    
    # Create and train model
    if model_type == 'Logistic Regression':
        model = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        model.fit(X_train, y_train)
    elif model_type == 'Random Forest':
        model = RandomForestClassifier(n_estimators=100, random_state=42, 
                                      max_depth=10, class_weight='balanced')
        scaler = None
        model.fit(X_train, y_train)
    elif model_type == 'Gradient Boosting':
        model = GradientBoostingClassifier(n_estimators=100, random_state=42, 
                                          max_depth=5, learning_rate=0.1)
        scaler = None
        model.fit(X_train, y_train)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model, scaler, feature_cols


def test_model(model, scaler, feature_cols, test_data, true_data):
    """
    Test a trained model
    
    Args:
        model: trained sklearn model
        scaler: fitted scaler (or None)
        feature_cols: list of feature column names
        test_data: PreseasonData object from get_preseason_data()
        true_data: actual coaches dataframe for that year with stint info
    
    Returns:
        metrics dict, predictions dataframe with coach IDs and predictions
    """
    # Get historical data for feature engineering (all data before test year)
    test_year = test_data.coaches['year'].iloc[0]
    historical = get_historical_data(test_year)
    
    # Engineer features
    X_test_df = engineer_features(test_data, historical)
    
    # Get true labels
    true_coaches = create_target_variable(true_data)
    target_map = true_coaches.set_index('coachID')['coach_changed'].to_dict()
    X_test_df['target'] = X_test_df['coachID'].map(target_map)
    
    # Drop missing targets
    X_test_df = X_test_df.dropna(subset=['target'])
    
    if len(X_test_df) == 0:
        return None, None
    
    y_test = X_test_df['target'].values
    X_test = X_test_df[feature_cols].values
    
    # Make predictions
    if scaler is not None:
        X_test = scaler.transform(X_test)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Create predictions dataframe
    predictions_df = X_test_df[['coachID', 'tmID', 'target']].copy()
    predictions_df['predicted'] = y_pred
    predictions_df['pred_proba'] = y_pred_proba
    predictions_df.columns = ['coachID', 'tmID', 'actual', 'predicted', 'pred_proba']
    
    # Calculate metrics
    metrics = {
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0,
        'n_samples': len(y_test),
        'n_positive': int(y_test.sum())
    }
    
    return metrics, predictions_df


def main():
    """
    Main training and testing pipeline
    """
    print("=" * 80)
    print("COACH CHANGE PREDICTION PIPELINE")
    print("=" * 80)
    
    # Get all available years
    all_data = get_historical_data(999)
    available_years = sorted(all_data.coaches['year'].unique())
    
    # Need at least 2 years of history
    test_years = [y for y in available_years if y >= available_years[2]]
    
    print(f"\nAvailable years: {available_years}")
    print(f"Testing on years: {test_years}\n")
    
    # Model types to test
    model_types = ['Logistic Regression', 'Random Forest', 'Gradient Boosting']
    
    all_results = {model_type: [] for model_type in model_types}
    
    # For each test year
    for year in test_years:
        print(f"\n{'='*80}")
        print(f"YEAR {year}")
        print(f"{'='*80}")
        
        # Get training data (all years before this one)
        historical_data = get_historical_data(year)
        print(f"Training samples: {len(historical_data.coaches)}")
        
        # Get test data
        test_data = get_preseason_data(year)
        
        # Get true outcomes for this year
        true_data = pd.read_csv("dataset/coaches.csv")
        true_data = true_data[true_data['year'] == year]
        
        n_positive = (true_data['stint'] > 0).sum()
        print(f"Test samples: {len(test_data.coaches)}, Coach changes: {n_positive}\n")
        
        # Train and test each model type
        for model_type in model_types:
            try:
                # Train model
                model, scaler, feature_cols = train_model(historical_data, model_type)
                
                # Test model
                metrics, predictions_df = test_model(model, scaler, feature_cols, test_data, true_data)
                
                if metrics is None:
                    print(f"{model_type}: SKIPPED (no valid samples)")
                    continue
                
                all_results[model_type].append(metrics)
                
                print(f"{model_type}:")
                print(f"  Precision: {metrics['precision']:.3f}")
                print(f"  Recall:    {metrics['recall']:.3f}")
                print(f"  F1:        {metrics['f1']:.3f}")
                print(f"  ROC-AUC:   {metrics['roc_auc']:.3f}")
                
                # Show actual vs predicted coach changes
                actual_changes = predictions_df[predictions_df['actual'] == 1]
                predicted_changes = predictions_df[predictions_df['predicted'] == 1]
                
                print(f"\n  Actual coach changes ({len(actual_changes)}):")
                if len(actual_changes) > 0:
                    for _, row in actual_changes.iterrows():
                        status = "✓ PREDICTED" if row['predicted'] == 1 else "✗ MISSED"
                        print(f"    {row['coachID']} ({row['tmID']}) - {status} (prob: {row['pred_proba']:.3f})")
                else:
                    print("    None")
                
                print(f"\n  Predicted coach changes ({len(predicted_changes)}):")
                if len(predicted_changes) > 0:
                    for _, row in predicted_changes.iterrows():
                        status = "✓ CORRECT" if row['actual'] == 1 else "✗ FALSE POSITIVE"
                        print(f"    {row['coachID']} ({row['tmID']}) - {status} (prob: {row['pred_proba']:.3f})")
                else:
                    print("    None")
                
                print()
                
            except Exception as e:
                print(f"{model_type}: ERROR - {e}\n")
    
    # Overall results
    print(f"\n{'='*80}")
    print("OVERALL PERFORMANCE (AVERAGED ACROSS YEARS)")
    print(f"{'='*80}\n")
    
    for model_type in model_types:
        if len(all_results[model_type]) > 0:
            avg_precision = np.mean([r['precision'] for r in all_results[model_type]])
            avg_recall = np.mean([r['recall'] for r in all_results[model_type]])
            avg_f1 = np.mean([r['f1'] for r in all_results[model_type]])
            avg_roc_auc = np.mean([r['roc_auc'] for r in all_results[model_type]])
            
            print(f"{model_type}:")
            print(f"  Avg Precision: {avg_precision:.3f}")
            print(f"  Avg Recall:    {avg_recall:.3f}")
            print(f"  Avg F1:        {avg_f1:.3f}")
            print(f"  Avg ROC-AUC:   {avg_roc_auc:.3f}\n")
    
    print(f"{'='*80}")
    print("PIPELINE COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()