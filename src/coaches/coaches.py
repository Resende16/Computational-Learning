from coaches_features import *
from coaches_model import *
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import pandas as pd


def main():
    """
    Evaluate multiple models across years 2-10 and generate comparison graphs.
    """
    # Define models to evaluate
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    }
    
    # Years to evaluate
    years = range(2, 11)
    
    # Store results for each model
    all_results = {model_name: {
        'years': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'roc_auc': []
    } for model_name in models.keys()}
    
    # Evaluate each model for each year
    print("=" * 60)
    print("EVALUATING MODELS FOR COACH CHANGE PREDICTION")
    print("=" * 60)
    
    for model_name, model in models.items():
        print(f"\n{'=' * 60}")
        print(f"MODEL: {model_name}")
        print(f"{'=' * 60}")
        
        for year in years:
            try:
                # Create a fresh copy of the model for each year
                if model_name == 'Logistic Regression':
                    model_copy = LogisticRegression(max_iter=1000, random_state=42)
                elif model_name == 'Decision Tree':
                    model_copy = DecisionTreeClassifier(max_depth=5, random_state=42)
                else:
                    model_copy = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
                
                # Evaluate model
                results = evaluate_model(model_copy, year, engineer_features, verbose=True)
                
                # Store results
                all_results[model_name]['years'].append(year)
                all_results[model_name]['precision'].append(results.precision)
                all_results[model_name]['recall'].append(results.recall)
                all_results[model_name]['f1'].append(results.f1)
                all_results[model_name]['roc_auc'].append(results.roc_auc)
                
            except Exception as e:
                print(f"Error evaluating {model_name} for year {year}: {e}")
    
    # Generate plots for each model
    print(f"\n{'=' * 60}")
    print("GENERATING PLOTS")
    print(f"{'=' * 60}")
    
    for model_name in models.keys():
        generate_model_plots(model_name, all_results[model_name])
    
    # Generate summary CSV files
    print(f"\n{'=' * 60}")
    print("GENERATING SUMMARY FILES")
    print(f"{'=' * 60}")
    
    for model_name in models.keys():
        save_results_to_csv(model_name, all_results[model_name])
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


def generate_model_plots(model_name, results):
    """
    Generate a 2x2 grid of plots for precision, recall, F1, and ROC AUC.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{model_name} - Performance Metrics Across Seasons', fontsize=16, fontweight='bold')
    
    metrics = ['precision', 'recall', 'f1', 'roc_auc']
    titles = ['Precision', 'Recall', 'F1 Score', 'ROC AUC']
    
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        years = results['years']
        values = results[metric]
        
        ax.plot(years, values, marker='o', linewidth=2, markersize=8, color='#2E86AB')
        ax.set_xlabel('Season', fontsize=12, fontweight='bold')
        ax.set_ylabel(title, fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
        ax.set_xticks(years)
        
        # Add value labels on points
        for x, y in zip(years, values):
            ax.annotate(f'{y:.2f}', (x, y), textcoords="offset points", 
                       xytext=(0, 10), ha='center', fontsize=9)
    
    plt.tight_layout()
    
    # Save figure
    filename = f"{model_name.replace(' ', '_').lower()}_metrics.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Saved plot: {filename}")
    plt.close()


def save_results_to_csv(model_name, results):
    """
    Save model results to a CSV file.
    """
    df = pd.DataFrame({
        'Year': results['years'],
        'Precision': results['precision'],
        'Recall': results['recall'],
        'F1_Score': results['f1'],
        'ROC_AUC': results['roc_auc']
    })
    
    filename = f"{model_name.replace(' ', '_').lower()}_results.csv"
    df.to_csv(filename, index=False)
    print(f"Saved results: {filename}")


if __name__ == "__main__":
    main()
