
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC

from models.coaches.coaches_features import engineer_features
from models.coaches.coaches_model import _get_teams_with_coach_changes, _train_model, evaluate_model, generate_plots
from parser import get_historical_data, get_postseason_data, get_preseason_data

#--------- --------- ---------
# Evaluate the model using different parameters,
# such as different models and features
#--------- --------- ---------


def runYear11C():
    modelType=LogisticRegression(
            max_iter=1000, 
            random_state=42, 
            class_weight='balanced', 
            C=0.5
        )
    year=11
    feature_fn=engineer_features
    model=_train_model(modelType, year, feature_fn)
    preseason = get_preseason_data(year)
    historical = get_historical_data(year)
    #postseason = get_postseason_data(year)  
    features_df = feature_fn(preseason, historical)
    #changed_teams = _get_teams_with_coach_changes(postseason.coaches)
    #features_df['changed_coach'] = features_df['tmID'].isin(changed_teams).astype(int)
    
    # Make predictions
    X = features_df.drop(['tmID', 'coachID', 'changed_coach'], axis=1)
    y_true = features_df['changed_coach']
    y_pred = model.predict(X)
   


def main():
    models = {
        #--------- ---------
        # Best models
        #--------- ---------
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=42, 
            class_weight='balanced', 
            C=0.5
        ),
        'Ridge Classifier': RidgeClassifier(
            alpha=1.0, 
            class_weight='balanced', 
            random_state=42
        ),
        'Ridge Strong': RidgeClassifier(
            alpha=5.0,
            class_weight='balanced', 
            random_state=42
        ),
        'Ridge Lighter': RidgeClassifier(
            alpha=0.6,
            class_weight='balanced',
            andom_state=42
        ),
        #--------- ---------
        # OK models, but more unstable
        #--------- ---------
        'SVM_Linear_Stable': SVC(
            kernel='linear',
            C=0.8,
            class_weight='balanced',
            probability=True,
            random_state=42,
            max_iter=10000
        ),
        'SVM_Linear_Heavy': SVC(
            kernel='linear',
            C=1.5,
            class_weight='balanced',
            probability=True,
            random_state=42,
            max_iter=10000
        ),
    }
    
    print("=== EVALUATING MODELS ===")
    
    all_results = {}
    
    for model_name, model in models.items():
        print(f"\n=== EVALUATING {model_name} ===")

        results, _ = evaluate_model(model, engineer_features, verbose=True, plot=True)
        all_results[model_name] = results

    # Generate combined plots
    generate_plots(all_results, save_to_file=True)
    
    print("Evaluation complete.")

if __name__ == "__main__":
    main()
