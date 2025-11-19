import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def prepare_train_test(train_df, test_df, features, target_col):
    X_train = train_df[features]
    y_train = train_df[target_col]

    X_test = test_df[features]
    y_test = test_df[target_col]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test

def train_predict_rank(year,df, conf_id):
    
    df_conf = df[df['confID'] == conf_id]

    df_train = df_conf[df_conf['year'] < year]
    df_test = df_conf[df_conf['year'] == year]
    print(df_test.columns)

    teams_cols = ["year", "teamID", "franchID", "lgID", "confID", "name", "arena"]
    df_test = df_test[teams_cols]
    print(df_test.columns)

  
    numerical_features = df_conf.select_dtypes(include=['int64', 'float64']).columns.tolist()
    drop_cols = ['year', 'tmID', 'confID', 'rank', 'playoff', 'W', 'L']
    features = [f for f in numerical_features if f not in drop_cols]

    X_train, X_test, y_train, y_test = prepare_train_test(df_train, df_test, features, 'rank')

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"MAE: {mae:.3f}, MSE: {mse:.3f}, R²: {r2:.3f}")

    df_test = df_test.copy()
    df_test['predicted_score'] = y_pred
    df_test['predicted_rank'] = df_test['predicted_score'].rank(method='first', ascending=True).astype(int)
    df_test = df_test.sort_values('predicted_rank')
    print(df_test[['tmID', 'rank', 'predicted_rank']]) 

    return df_test



def store_outputs(results):
 
    output = []

    n = len(results)
    for i in range(1, n+1): 
        try:
            tm_pred = results.loc[results['predicted_rank'] == i, 'tmID'].values[0]
            tm_actual = results.loc[results['rank'] == i, 'tmID'].values[0]
            output.append((i, tm_pred, tm_actual))
        except IndexError:
            continue

    return output

        


def runForAllyears():
    df = pd.read_csv('./processDataSet/output_teams.csv')
    dfRaw=pd.read_csv('./dataset/teams.csv')

    all_pairs = []

    for year in range(2, 11):
        
        print(f"\nYear: {year}")

        results_conf0 = train_predict_rank(year, df, 0)
        results_conf1 = train_predict_rank(year, df, 1)

        results = pd.concat([results_conf0, results_conf1])
        pairs = store_outputs(results)
        all_pairs.extend(pairs)

    correct_count = sum(1 for _, pred, actual in all_pairs if pred == actual)
    total = len(all_pairs)
    accuracy = correct_count / total * 100

    print(f"\n Right Accerts : {correct_count}/{total} ({accuracy:.2f}%)")

    return all_pairs


def show_correlation_matrix(df, target_col='rank', output_path='correlation_results.txt'):
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    corr = numeric_df.corr()

    corr_target = corr[target_col].sort_values(ascending=False)

    print("\n Correlação com a variável alvo:")
    print(corr_target)

    with open(output_path, 'w') as f:
        f.write(" Correlação com a variável alvo:\n")
        f.write(corr_target.to_string())  
        f.write("\n\n--- Full Correlation Matrix ---\n")
        f.write(corr.to_string())

    print(f"\n Correlation results saved to '{output_path}'")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap='coolwarm', annot=False)
    plt.title("Matriz de Correlação")
    plt.show()
if __name__ == "__main__":
    #df = pd.read_csv('./processDataSet/output_teams.csv')
    #show_correlation_matrix(df, target_col='rank')
    runForAllyears()