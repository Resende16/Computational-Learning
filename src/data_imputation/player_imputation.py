from sklearn.linear_model import LinearRegression

def fit_height_weight_models(df, pos_col='pos'):
    models = {}
    valid = df.dropna(subset=['height', 'weight'])
    for pos in valid[pos_col].unique():
        sub = valid[valid[pos_col] == pos]
        if len(sub) < 5:
            continue  
        X = sub[['height', 'weight']].values
        mh = LinearRegression()
        mw = LinearRegression()
        mh.fit(sub[['weight']], sub['height'])
        mw.fit(sub[['height']], sub['weight'])
        models[pos] = {'mh': mh, 'mw': mw}
    return models

def impute_height_weight_with_models(df, models, pos_col='pos'):
    mask_h = df['height'].isna() & df['weight'].notna()
    for idx in df[mask_h].index:
        pos = df.at[idx, pos_col]
        if pos in models:
            mh = models[pos]['mh']
            df.at[idx, 'height'] = float(mh.predict([[df.at[idx, 'weight']]]))

    mask_w = df['weight'].isna() & df['height'].notna()
    for idx in df[mask_w].index:
        pos = df.at[idx, pos_col]
        if pos in models:
            mw = models[pos]['mw']
            df.at[idx, 'weight'] = float(mw.predict([[df.at[idx, 'height']]]))

    return df
