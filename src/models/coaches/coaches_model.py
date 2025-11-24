import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import os
import random
import string

from data import ModelResults
from parser import get_historical_data, get_postseason_data, get_preseason_data

__all__ = ['evaluate_model', 'generate_plots']




#--------- --------- ---------
# Get set of teams that changed coaches mid-season
#--------- --------- ---------
def _get_teams_with_coach_changes(coaches_df):
    return coaches_df[coaches_df['stint'] > 0]['tmID'].unique().tolist()

#--------- --------- ---------
# Train a model for a given year
#--------- --------- ---------






def _train_model(model, year, feature_fn):
    train_df = pd.DataFrame()

    for y in range(1, year):
        preseason = get_preseason_data(y)
        postseason = get_postseason_data(y)
        historical = get_historical_data(y)
        
        features_df = feature_fn(preseason, historical)
        
        # Append target variable
        changed_teams = _get_teams_with_coach_changes(postseason.coaches)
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

def _test_model(model, year, feature_fn):
    preseason = get_preseason_data(year)
    historical = get_historical_data(year)
    postseason = get_postseason_data(year)
  
    # Engineer features and append target
    features_df = feature_fn(preseason, historical)
    changed_teams = _get_teams_with_coach_changes(postseason.coaches)
    features_df['changed_coach'] = features_df['tmID'].isin(changed_teams).astype(int)
    
    # Make predictions
    X = features_df.drop(['tmID', 'coachID', 'changed_coach'], axis=1)
    y_true = features_df['changed_coach']
    y_pred = model.predict(X)

    # Calculate ROC AUC
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X)[:, 1]
    else:
        y_proba = model.decision_function(X)
    roc_auc = roc_auc_score(y_true, y_proba)

    # Predictions DF -> tmID, coachID, predicted, actual
    predictions_df = features_df[['tmID', 'coachID']].assign(predicted=y_pred, actual=y_true)
    
    return ModelResults(
        year = year,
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

def _evaluate_model_for_year(model, year, feature_fn, verbose=True):
    if model is None:
        raise ValueError("ERROR: Model must be provided!")
    if feature_fn is None:
        raise ValueError("ERROR: Feature function must be provided!")
    
    trained_model = _train_model(model, year, feature_fn)

    results = _test_model(trained_model, year, feature_fn)
    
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

#--------- --------- ---------
# Evaluate a model for all years + generate plots
#--------- --------- ---------

def evaluate_model(model, feature_fn, verbose=True, plot=True):
    start_year = 3
    end_year = 10

    results = []
    
    for y in range(start_year, end_year + 1):
        year_results = _evaluate_model_for_year(model, y, feature_fn, verbose=False)
        results.append(year_results)

    if verbose:
        model_name = type(model).__name__
        avg_precision = sum(r.precision for r in results) / len(results)
        avg_recall = sum(r.recall for r in results) / len(results)
        avg_f1 = sum(r.f1 for r in results) / len(results)
        avg_roc_auc = sum(r.roc_auc for r in results) / len(results)

        print(f"\n=== AVERAGE METRICS FOR {model_name} ===")
        print(f"Avg. Precision: {avg_precision:.3f}")
        print(f"Avg. Recall:    {avg_recall:.3f}")
        print(f"Avg. F1:        {avg_f1:.3f}")
        print(f"Avg. ROC AUC:   {avg_roc_auc:.3f}\n")
    
    if plot:
        model_name = type(model).__name__
        fig = generate_plots( { model_name: results } )
        return results, fig
    
    return results

#--------- --------- ---------
# Generate plots for model evaluation
#--------- --------- ---------

def generate_plots(results, save_to_file=True):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fig.suptitle(f'Model Performance Across Seasons\nGenerated @ {timestamp}', 
            fontsize=16, fontweight='bold')
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#BC4B51']
    metrics = [
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1 Score'),
        ('roc_auc', 'ROC AUC')
    ]
    
    for idx, (metric_name, title) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        
        for color_idx, (model_name, model_results) in enumerate(results.items()):
            years = [r.year for r in model_results]
            values = [getattr(r, metric_name) for r in model_results]
            
            color = colors[color_idx % len(colors)]
            ax.plot(years, values, marker='o', linewidth=2, markersize=6, 
                   color=color, label=model_name)
        
            for year, value in zip(years, values):
                ax.annotate(f'{value:.2f}', 
                    xy=(year, value),
                    xytext=(0, 8),
                    textcoords='offset points',
                    ha='center',
                    fontsize=10)
        
        ax.set_xlabel('Season', fontsize=12, fontweight='bold')
        ax.set_ylabel(title, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
        ax.legend(loc='best', fontsize=9)
        ax.set_xticks(years)
    
    plt.tight_layout()

    if save_to_file:
        unique_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=5))
        filename = f"plot_{unique_id}.png"
        
        this_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(this_dir, filename)
    
        plt.savefig(filepath, dpi=400, bbox_inches='tight')
        print(f"Saved plot to {filename}!")

    return fig
