import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def prepare_train_test(train_df, test_df, features, target_col):
    # Separar X e y
    X_train = train_df[features]
    y_train = train_df[target_col]
    
    X_test = test_df[features]
    y_test = test_df[target_col]
    
    # Escalar features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test



def test_model_team():
    df=pd.read_csv('./output_teams.csv')
    df1 = df[df['year'] <= 9]   
    df2 = df[df['year'] == 10]  
        
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    X_train_scaled, X_test_scaled, y_train, y_test= prepare_train_test(df1, df2, numerical_features, 'W')


def train_predict_model(df):
    # Separar treino e teste
    df_train = df[df['year'] <= 9]
    df_test = df[df['year'] == 10]
    
    # Selecionar features numéricas
    numerical_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Remover coluna alvo das features
    if 'W' in numerical_features:
        numerical_features.remove('W')
    
    # Preparar treino e teste
    X_train, X_test, y_train, y_test = prepare_train_test(df_train, df_test, numerical_features, 'W')
    
    # Modelo
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    
    # Previsões
    y_pred = model.predict(X_test)
    
    # Avaliação
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("MAE:", mae)
    print("MSE:", mse)
    print("R²:", r2)
    
    # Adicionar previsões ao DataFrame de teste
    df_test = df_test.copy()
    df_test['predicted_W'] = y_pred.round().astype(int)
    
    print(df_test[['year', 'tmID', 'W', 'predicted_W']])
    return model, df_test


if __name__ == "__main__":
    df = pd.read_csv('./output_teams.csv')
    model, df_test_with_preds = train_predict_model(df)

# FOI O CHAT QUE FEZ nao ligar ao modelo e uma shit