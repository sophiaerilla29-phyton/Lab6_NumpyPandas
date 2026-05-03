import numpy as np
import pandas as pd

STUDENT_NAME = "Sophia Phoebe I. Erilla"
STUDENT_ID = 250095

# Step 1: Load dataset
df = pd.read_csv("Most Popular Programming Languages.csv")

# Step 2: Convert Month column
df["Month"] = pd.to_datetime(df["Month"])

# Step 3: Assign language
languages = sorted(df.columns[1:])
index = 95 % len(languages)
language = languages[index]

print("Assigned Language:", language)

# Step 4: Extract data
df_analysis = df[["Month", language]].copy()
df_analysis.columns = ["Month", "Popularity"]

# Step 5: Compute growth rate
df_analysis["Growth_Rate"] = df_analysis["Popularity"].pct_change() * 100

# Step 6: Moving statistics
df_analysis["Moving_Avg"] = df_analysis["Popularity"].rolling(12).mean()
df_analysis["Moving_STD"] = df_analysis["Popularity"].rolling(12).std()

# Step 7: Classify phases
df_analysis["Phase"] = np.where(df_analysis["Growth_Rate"] > 5, "Growth",
                        np.where(df_analysis["Growth_Rate"] < -5, "Decline", "Stable"))

# Step 8: Output
print(df_analysis.head())

print("\nStatistics:")
print(df_analysis["Popularity"].describe())

print("\nPhase Count:")
print(df_analysis["Phase"].value_counts())

# Step 1: Copy previous df_analysis

df_life = df_analysis.copy()

# Step 2: Compute mean & std
mean_growth = np.mean(df_life["Growth_Rate"].dropna())
std_growth = np.std(df_life["Growth_Rate"].dropna())

# Step 3: Classify lifecycle
df_life["Lifecycle"] = np.where(
    df_life["Growth_Rate"] > mean_growth, "Growth",
    np.where(df_life["Growth_Rate"] > 0, "Introduction",
    np.where(abs(df_life["Growth_Rate"]) <= 1, "Maturity",
    np.where(df_life["Growth_Rate"] < -std_growth, "Decline", "Stable")))
)

# Step 4: Output
print("\nLifecycle Table:")
print(df_life.head())

print("\nLifecycle Count:")
print(df_life["Lifecycle"].value_counts())

# Step 1: Choose second language
second_lang = languages[(index + 1) % len(languages)]

print("\nComparing:", language, "vs", second_lang)

# Step 2: Extract data
lang1 = df[language]
lang2 = df[second_lang]

# Step 3: Compute statistics
mean_a = lang1.mean()
mean_b = lang2.mean()

std_a = lang1.std()
std_b = lang2.std()

correlation = np.corrcoef(lang1, lang2)[0,1]

# Step 4: Dominance
dominance = np.sum(lang1 > lang2)
ratio = (dominance / len(df)) * 100

# Step 5: Output
print("\nMean:", mean_a, mean_b)
print("Std Dev:", std_a, std_b)
print("Correlation:", correlation)
print("Dominance Ratio:", ratio)