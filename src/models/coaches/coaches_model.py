import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from parser import get_historical_data, get_postseason_data, get_preseason_data
from data import ModelResults
from plot import generate_plots


__all__ = ['evaluate_model', 'generate_plots', 'try_model_on_year_11']


from scipy.stats import pointbiserialr

import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pointbiserialr

def save_changed_coach_correlation(df_train, year, prefix="", use_pointbiserial=False):
    """
    Calcula a correlação de todas as features numéricas com changed_coach
    e guarda um CSV + heatmap (png) em results/corr/.
    """

    df = df_train.copy()
    df["changed_coach"] = df["changed_coach"].astype(float)

    num_cols = df.select_dtypes(include=["int64", "float64"]).columns

    if "changed_coach" not in num_cols:
        num_cols = list(num_cols) + ["changed_coach"]

    if not use_pointbiserial:
        corr = df[num_cols].corr()
        corr_changed = corr[["changed_coach"]].sort_values("changed_coach", ascending=False)
    else:
        features = [c for c in num_cols if c != "changed_coach"]
        corr_series = df[features].apply(lambda col: pointbiserialr(df["changed_coach"], col)[0])
        corr_changed = corr_series.to_frame(name="changed_coach").sort_values("changed_coach", ascending=False)

    csv_path = f"{prefix}corr_changed_coach_year_{year}.csv"
    corr_changed.to_csv(csv_path)

    plt.figure(figsize=(6, max(4, len(corr_changed) * 0.25)))
    sns.heatmap(corr_changed, annot=False, cmap="coolwarm", center=0)
    plt.title(f"Correlation with changed_coach (train < year {year})")
    plt.tight_layout()
    png_path = f"results/corr/{prefix}corr_changed_coach_year_{year}.png"
    plt.savefig(png_path)
    plt.close()

    return csv_path, png_path

#--------- --------- ---------
# Get set of teams that changed coaches mid-season
#--------- --------- ---------
def _get_teams_with_coach_changes(coaches_df):
    return coaches_df[coaches_df['stint'] > 0]['tmID'].unique().tolist()



def _train_model(model, year, feature_fn):
    train_df = pd.DataFrame()

    for y in range(1, year):
        preseason = get_preseason_data(y)
        postseason = get_postseason_data(y)
        historical = get_historical_data(y)
        
        features_df = feature_fn(preseason, historical)
        
        changed_teams = _get_teams_with_coach_changes(postseason.coaches)
        features_df['changed_coach'] = features_df['tmID'].isin(changed_teams).astype(int)
        
        train_df = pd.concat([train_df, features_df], ignore_index=True)
    
    
    corr_df = save_changed_coach_correlation(train_df,10, use_pointbiserial=True)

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
  
    features_df = feature_fn(preseason, historical)
    changed_teams = _get_teams_with_coach_changes(postseason.coaches)
    features_df['changed_coach'] = features_df['tmID'].isin(changed_teams).astype(int)
    
    X = features_df.drop(['tmID', 'coachID', 'changed_coach'], axis=1)
    y_true = features_df['changed_coach']
    y_pred = model.predict(X)

    # Calculate ROC AUC
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X)[:, 1]
    else:
        y_proba = model.decision_function(X)
    roc_auc = roc_auc_score(y_true, y_proba)

    predictions_df = features_df[['tmID', 'coachID']].assign(predicted=y_pred, actual=y_true)
    
    return ModelResults(
        year = year,
        predictions = predictions_df,
        accuracy = accuracy_score(y_true, y_pred), 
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
# Try a model on year 11, with no access to post season data
#--------- --------- ---------

def try_model_on_year_11(model, feature_fn, preseason):
    if model is None:
        raise ValueError("ERROR: Model must be provided!")
    if feature_fn is None:
        raise ValueError("ERROR: Feature function must be provided!")
    if preseason is None:
        raise ValueError("ERROR: Pre-season data for year 11 must be provided!")
    
    trained_model = _train_model(model, 11, feature_fn)

    # Engineer features
    historical = get_historical_data(11)
    features_df = feature_fn(preseason, historical)
    
    # Predict
    X = features_df.drop(['tmID', 'coachID'], axis=1)
    y_pred = trained_model.predict(X)

    # { tmID, coachID, predicted_coach_change }
    predictions_df = features_df[['tmID', 'coachID']].assign(predicted_coach_chance=y_pred)

    return predictions_df
