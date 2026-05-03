import numpy as np
import pandas as pd

STUDENT_NAME = "Sophia Phoebe I. Erilla"
STUDENT_ID = 250095

print("Activity 6: Numerical and Data Analysis with NumPy and Pandas")
print("Name:", STUDENT_NAME)
print("ID:", "TUPM-25-0095")
print("=" * 60)

# 1. Creating NumPy Arrays
print("\n1. Creating NumPy Arrays")
years_exp = np.array([1, 3, 5, 7, 10])
print("Years of Experience:", years_exp)

salaries = np.array([[50, 60, 70], [80, 90, 100]])
print("Salary Matrix:\n", salaries)

zeros_array = np.zeros((2, 2))
ones_array = np.ones((2, 3))
print("Zeros Array:\n", zeros_array)
print("Ones Array:\n", ones_array)

# Try It
years_exp_added = np.array([1, 3, 5, 7, 10, 12, 15])
salaries_added = np.array([[50, 60, 70], [80, 90, 100], [110, 120, 130]])
identity_matrix = np.eye(3)
print("Updated Years of Experience:", years_exp_added)
print("Updated Salary Matrix:\n", salaries_added)
print("3x3 Identity Matrix:\n", identity_matrix)

# 2. Array Operations
print("\n2. Array Operations")
exp_plus_5 = years_exp + 5
print("Years + 5:", exp_plus_5)

exp_times_2 = years_exp * 2
print("Years * 2:", exp_times_2)

sample1 = np.array([1, 2, 3])
sample2 = np.array([4, 5, 6])
dot_result = np.dot(sample1, sample2)
print("Dot Product:", dot_result)

print("Years - 1:", years_exp - 1)
print("Years / 2:", years_exp / 2)
print("Exponential:", np.exp(years_exp))
print("Natural Log:", np.log(years_exp))

# 3. Indexing and Slicing
print("\n3. Indexing and Slicing")
print("First year of experience:", years_exp[0])
print("First two salaries:", salaries[0, :2])
print("Second column salaries:", salaries[:, 1])
print("Last year of experience:", years_exp[-1])
print("Reversed years:", years_exp[::-1])
print("Salary subgroup:\n", salaries[:, :2])

# 4. Reshaping and Dimensions
print("\n4. Reshaping and Dimensions")
reshaped_exp = np.reshape(np.arange(1, 7), (2, 3))
print("Reshaped Experience Array:\n", reshaped_exp)

flattened_exp = reshaped_exp.flatten()
print("Flattened Array:", flattened_exp)

print("Transposed Array:\n", reshaped_exp.T)

# 5. Broadcasting in NumPy
print("\n5. Broadcasting in NumPy")
bonus = np.array([5, 10, 15])
salaries_with_bonus = salaries + bonus
print("Salaries after bonus:\n", salaries_with_bonus)

print("Salaries scaled by 2:\n", salaries * 2)

# 6. Statistical Operations
print("\n6. Statistical Operations")
print("Mean experience:", np.mean(years_exp))
print("Std deviation of experience:", np.std(years_exp))
print("Max salary:", np.max(salaries), "Min salary:", np.min(salaries))
print("Sum of all salaries:", np.sum(salaries))
print("Median experience:", np.median(years_exp))
print("75th percentile experience:", np.percentile(years_exp, 75))

# 7. NumPy Functions on Arrays
print("\n7. NumPy Functions on Arrays")
angles = np.array([0, np.pi/4, np.pi/2])
print("Sine of angles:", np.sin(angles))
print("Cosine of angles:", np.cos(angles))

salary_sums = np.apply_along_axis(np.sum, 1, salaries)
print("Sum of Salaries per person:", salary_sums)

print("Square root of years:", np.sqrt(years_exp))
print("Log of years:", np.log(years_exp))

# 8. Integrating NumPy and Pandas for Analysis
print("\n8. Integrating NumPy and Pandas for Analysis")
np.random.seed(STUDENT_ID)
data = np.random.randint(1, 50, size=(5, 3))

df_data = pd.DataFrame(data, columns=["X", "Y", "Z"])
print("Generated Data:\n", df_data)

df_data["Log_X"] = np.log(df_data["X"])
df_data["Sqrt_Y"] = np.sqrt(df_data["Y"])
print("DataFrame with NumPy Transformations:\n", df_data)

print("Correlation Matrix:\n", df_data.corr())

print("Column Means:\n", df_data.mean())
print("Column Medians:\n", df_data.median())

# 9. Importing and Summarizing Data Using Pandas
print("\n9. Importing and Summarizing Data Using Pandas")
df_data.to_csv("sample_data.csv", index=False)
print("Data saved to 'sample_data.csv'.")

df_imported = pd.read_csv("sample_data.csv")
print("Imported DataFrame:\n", df_imported)

summary_stats = df_imported.describe()
print("Summary Statistics:\n", summary_stats)

print("Column Means:\n", df_imported.mean())
print("Column Standard Deviations:\n", df_imported.std())

df_imported["Sum_XY"] = df_imported["X"] + df_imported["Y"]
df_imported.to_csv("modified_sample_data.csv", index=False)
print("Modified data saved to 'modified_sample_data.csv'.")

# 10. Data Grouping and Aggregation
print("\n10. Data Grouping and Aggregation")

try:
    df_kaggle = pd.read_csv("survey_results_public.csv")
    print("Loaded Dataset:\n", df_kaggle.head())

    df_subset = df_kaggle[["Country", "EdLevel", "YearsCodePro", "ConvertedComp"]]
    print("Subset of Data:\n", df_subset.head())

    df_clean = df_subset.dropna()
    print("Cleaned Data:\n", df_clean.head())

    df_clean["YearsCodePro"] = pd.to_numeric(df_clean["YearsCodePro"], errors="coerce")
    df_clean = df_clean.dropna()

    df_clean["ExperienceLevel"] = np.where(df_clean["YearsCodePro"] >= 10, "Senior", "Junior")

    grouped_data = df_clean.groupby(["Country", "ExperienceLevel"])["ConvertedComp"].mean()
    print("Grouped Average Salary:\n", grouped_data.head())

    grouped_data = grouped_data.reset_index()
    print("Formatted Grouped Data:\n", grouped_data.head())

except FileNotFoundError:
    print("survey_results_public.csv was not found.")
    print("Download the Stack Overflow 2023 survey CSV file and place it in the same folder.")
