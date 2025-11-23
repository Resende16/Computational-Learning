import pandas as pd
import numpy as np
from data import *
from parser import *
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

#--------- --------- --------- 
# Get set of teams that changed coaches mid-season
#--------- --------- ---------
def get_teams_with_coach_changes(coaches_df):
    return coaches_df[coaches_df['stint'] > 0]['tmID'].unique().tolist()

#--------- --------- --------- 
# Engineer features to be used by the model
#--------- --------- ---------
def engineer_features(historical_data):
    return None

#--------- --------- --------- 
# Train a model for a given year
#--------- --------- ---------

def train_model(model, year, feature_fn=engineer_features):
    train_df = pd.DataFrame()

    for y in range(1, year):
        preseason = get_preseason_data(y)
        postseason = get_postseason_data(y)
        historical = get_historical_data(y)
        
        features_df = feature_fn(preseason, historical)
        
        # Append target variable
        changed_teams = get_teams_with_coach_changes(postseason.coaches)
        features_df['changed_coach'] = features_df['tmID'].isin(changed_teams).astype(int)
        
        train_df = pd.concat([train_df, features_df], ignore_index=True)
    
    # Separate features and target
    X = train_df.drop(['tmID', 'coachID', 'changed_coach'], axis=1)
    y = train_df['changed_coach']
    
    model.fit(X, y)
    return model

#--------- --------- --------- 
# Test a model for a given year
#--------- --------- ---------

def test_model(model, year, feature_fn=engineer_features):
    preseason = get_preseason_data(year)
    historical = get_historical_data(year)
    postseason = get_postseason_data(year)
  
    # Engineer features and append target
    features_df = feature_fn(preseason, historical)
    changed_teams = get_teams_with_coach_changes(postseason.coaches)
    features_df['changed_coach'] = features_df['tmID'].isin(changed_teams).astype(int)
    
    # Make predictions
    X = features_df.drop(['tmID', 'coachID', 'changed_coach'], axis=1)
    y_true = features_df['changed_coach']
    y_pred = model.predict(X)

    # Calculate ROC AUC
    y_proba = model.predict_proba(X)[:, 1]
    roc_auc = roc_auc_score(y_true, y_proba)

    # Predictions DF -> tmID, coachID, predicted, actual
    predictions_df = features_df[['tmID', 'coachID']].assign(predicted=y_pred, actual=y_true)
    
    return ModelResults(
        predictions = predictions_df,
        accuracy = accuracy_score(y_true, y_pred), # not useful for this problem
        precision = precision_score(y_true, y_pred, zero_division=0),
        recall = recall_score(y_true, y_pred, zero_division=0),
        f1 = f1_score(y_true, y_pred, zero_division=0),
        roc_auc = roc_auc
    )

#--------- --------- --------- 
# Evaluate a model for a given year
#--------- --------- ---------

def evaluate_model(model, year, feature_fn=engineer_features, verbose=True):
    if model is None:
        raise ValueError("ERROR: Model must be provided!")
    if feature_fn is None:
        raise ValueError("ERROR: Feature function must be provided!")
    
    trained_model = train_model(model, year, feature_fn)

    results = test_model(trained_model, year, feature_fn)
    
    if verbose:
        print(f"\n=== YEAR {year} ===")
        y_true = results.predictions['actual']
        y_pred = results.predictions['predicted']

        print(f"Coach changes: {y_true.sum()}/{len(y_true)}")
        print(f"Predicted changes: {y_pred.sum()}/{len(y_pred)}")

        print("\n---- Metrics ----")
        print(f"Precision: {results.precision:.3f}")
        print(f"Recall: {results.recall:.3f}")
        print(f"F1: {results.f1:.3f}")
        print(f"ROC AUC: {results.roc_auc:.3f}")
    
    return results
