import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import os

def load_data():

    csv_awardsPlayers = pd.read_csv('../dataset/awards_players.csv')
    csv_coaches = pd.read_csv('../dataset/coaches.csv')
    csv_playersTeams = pd.read_csv('../dataset/players_teams.csv')
    csv_players = pd.read_csv('../dataset/players.csv')
    csv_seriesPost = pd.read_csv('../dataset/series_post.csv')
    csv_teamsPost = pd.read_csv('../dataset/teams_post.csv')
    csv_teams = pd.read_csv('../dataset/teams.csv')
    return csv_awardsPlayers, csv_coaches, csv_playersTeams, csv_players, csv_seriesPost, csv_teamsPost, csv_teams


def historiagram_summary(col,csv):
    for column in col:
        plt.figure(figsize=(10, 6))
        plt.hist(csv[column].dropna(), bins=30, edgecolor='k', alpha=0.7)
        plt.title(f'Histogram of {column}')
        plt.xlabel(column)
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.show()




def quick_summary(df, columns=None):
    summary = {}

    # If specific columns are provided, subset the dataframe
    if columns is not None:
        df = df[columns]

    # Convert data string to Datatime
    date_cols = [col for col in df.columns if "date" in col.lower()]
    for col in date_cols:
        df[col] = df[col].replace(["0000-00-00", ""], pd.NaT)
        df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)

    # Missing values
    summary["missing_values"] = df.isnull().sum().to_dict()

    # Detect numeric and categorical columns
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = [col for col in df.select_dtypes(include=["object", "category"]).columns if col not in date_cols]

    # Numeric summary + outliers
    if numeric_cols:
        summary["numeric_summary"] = df[numeric_cols].describe().to_dict()
        outliers = {}
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers[col] = int(((df[col] < lower) | (df[col] > upper)).sum())
        summary["outliers"] = outliers

    # Unique values for categorical columns
    if categorical_cols:
        unique_vals = {col: df[col].dropna().unique().tolist() for col in categorical_cols}
        summary["unique_values"] = unique_vals

    # Date summary
    if date_cols:
        date_summary = {}
        for col in date_cols:
            total = len(df[col])
            missing = df[col].isna().sum()
            valid = total - missing
            date_summary[col] = {
                "total_values": total,
                "valid_values": valid,
                "missing_values": missing,
                "min": df[col].min(),
                "max": df[col].max()
            }
        summary["date_summary"] = date_summary

    return summary


def plot_summary(df, name="Dataset", columns=None):
    # If specific columns are provided, subset the dataframe
    if columns is not None:
        df = df[columns]

    # 1. Missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        plt.figure(figsize=(10, 5))
        sns.barplot(x=missing.index, y=missing.values, palette="viridis")
        plt.xticks(rotation=45, ha='right')
        plt.title(f"Missing Values per Column - {name}")
        plt.ylabel("Number of Missing Values")
        plt.tight_layout()
        plt.show()
    
    # 2. Outliers for numeric columns
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if numeric_cols:
        for col in numeric_cols:
            plt.figure(figsize=(6, 4))
            sns.boxplot(x=df[col], color="skyblue")
            plt.title(f"Outliers in {col} - {name}")
            plt.tight_layout()
            plt.show()
    
    # 3. Categorical distributions
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in categorical_cols:
        plt.figure(figsize=(10, 4))
        sns.countplot(y=df[col], order=df[col].value_counts().index, palette="coolwarm")
        plt.title(f"Distribution of {col} - {name}")
        plt.tight_layout()
        plt.show()


def parse_csv(path):
    df = pd.read_csv(path)
    # Remove Id
    id_cols = [col for col in df.columns if "ID" in col]
    df = df.drop(columns=id_cols)
    return quick_summary(df)


def parse_csv_with_plot(path,columns=None):
    df = pd.read_csv(path)
    if columns is not None:
        df = df[columns]
    id_cols = [col for col in df.columns if "ID" in col]
    df = df.drop(columns=id_cols)
    summary = quick_summary(df)
    plot_summary(df, columns)
    return summary



"""  for path in datasets:
        print(f"\nSummary for {path}:")
        summary = parse_csv(path)
        print(summary)
"""

