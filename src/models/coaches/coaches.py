from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import SVC
from models.coaches.coaches_features import engineer_features
from models.coaches.coaches_model import  evaluate_model, generate_plots, try_model_on_year_11
from parser import get_preseason_data

#--------- --------- ---------
# Evaluate the model using different parameters,
# such as different models and features
#--------- --------- ---------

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
            random_state=42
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

# --- example function for testing for season 11 ---

def main2():
    season_11_dir = "dataset/season-11/"
    preseason = get_preseason_data(11, 
                                season_11_dir + "coaches.csv", 
                                season_11_dir + "players_teams.csv", 
                                season_11_dir + "teams.csv",
                                "dataset/players.csv")
    model = LogisticRegression(
            max_iter=1000, 
            random_state=42, 
            class_weight='balanced', 
            C=0.5
    )
    results_df = try_model_on_year_11(model, engineer_features, preseason)

    results_df.to_csv("predictions/season-11-coaches.csv", index=False)

if __name__ == "__main__":
    main()
