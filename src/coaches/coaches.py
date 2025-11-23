from .coaches_features import *
from .coaches_model import *
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

#--------- --------- ---------
# Evaluate the model using different parameters,
# such as different models and features
#--------- --------- ---------

def main():
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced', C=0.5),
        'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced', max_depth=4, min_samples_leaf=1),
        'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced', max_depth=5, min_samples_leaf=1)
    }
    
    print("=== EVALUATING MODELS ===")
    
    all_results = {}
    
    for model_name, model in models.items():
        print(f"\n=== EVALUATING {model_name} ===")

        results, plot = evaluate_model(model, engineer_features, verbose=True, plot=True)
        all_results[model_name] = results

    # Generate combined plots
    generate_plots(all_results, save_to_file=True)
    
    print("Evaluation complete.")

if __name__ == "__main__":
    main()
