import numpy as np
import pandas as pd

STUDENT_NAME = "Sophia Phoebe I. Erilla"
STUDENT_ID = 250095

np.random.seed(STUDENT_ID)

print("\n11")
df = pd.DataFrame({
    'Name': [STUDENT_NAME]*5,
    'Score': np.random.randint(STUDENT_ID%50, STUDENT_ID%100+50,5),
    'YearsCodePro': np.random.randint(0, STUDENT_ID%20+10,5)
})
print(df)

print("\n12")
df = pd.DataFrame({
    'EdLevel': ['Bachelor','Master','PhD','Bachelor','Master'],
    'ConvertedComp': np.random.randint(40000, 150000, 5)
})
print(df.groupby('EdLevel')['ConvertedComp'].mean())

print("\n13")
df = pd.DataFrame({
    'Country': ['Philippines','USA','UK','Canada','Germany'],
    'ConvertedComp': np.random.randint(40000, 150000, 5)
})
print(df.sort_values(by='ConvertedComp', ascending=False))

print("\n14")
df = pd.DataFrame({
    'Name':[STUDENT_NAME]*5,
    'YearsCodePro': np.random.randint(0, STUDENT_ID%20+10,5)
})
print(df[df['YearsCodePro'] > STUDENT_ID%10])

print("\n15")
df = pd.DataFrame({'ConvertedComp': np.random.randint(40000,150000,5)})
bins = [0,50000,100000,150000,200000]
labels = ['0-50k','50-100k','100-150k','>150k']
df['Bracket'] = pd.cut(df['ConvertedComp'], bins=bins, labels=labels)
print(df)

print("\n16")
df = pd.DataFrame({'ConvertedComp': np.random.randint(40000,150000,5)})
df['LogComp'] = np.log(df['ConvertedComp'])
print(df)

print("\n17")
df = pd.DataFrame({
    'YearsCodePro': np.random.randint(0, STUDENT_ID%20+10, 5),
    'ConvertedComp': np.random.randint(40000,150000,5)
})
print(df.corr())

print("\n18")
df = pd.DataFrame({
    'EdLevel':['Bachelor','Master','PhD','Bachelor','Master'],
    'ConvertedComp': np.random.randint(40000,150000,5)
})
summary = df.groupby('EdLevel')['ConvertedComp'].agg(['mean','median','std']).reset_index()
print(summary)

print("\n19")
df = pd.DataFrame({'ConvertedComp': np.random.randint(40000,150000,5)})
threshold = 110000
df['HighPay'] = np.where(df['ConvertedComp'] > threshold, 'Yes', 'No')
print(df)

print("\n20")
df = pd.DataFrame({
    'Country': ['Philippines','USA','UK','Canada','Germany'],
    'ConvertedComp': np.random.randint(40000,150000,5)
})
print(df.groupby('Country')['ConvertedComp'].agg(['mean','max']))