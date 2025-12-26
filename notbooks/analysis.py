import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Reading the dataset
data = pd.read_csv('Data/AI_Impact_on_Jobs_2030.csv')
print('This is the data we are going to analyze:',data)

# Data Understanding
print('This is the shape of the data:', data.shape)
print('These are the columns of data',data.columns)
print('Here is the type of data given :',data.dtypes)

# Missing values 
df = data.isnull().sum()
print('These are the missing values in each column:',df)

# Data Cleaning
data_cleaned = data.dropna()    
print('Here is  cleaned data:', data_cleaned)

# Ensure images directory exists (project-root/images)
images_dir = Path(__file__).resolve().parent.parent / 'images'
images_dir.mkdir(parents=True, exist_ok=True)

# Detecting outliers using iqr method

num_data = data_cleaned.select_dtypes(include='number')
Q1 = num_data.quantile(0.25)
Q3 = num_data.quantile(0.75)

IQR = Q3 -Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outlier = (num_data < lower_bound) | (num_data > upper_bound)
print('These are the outliers in the data:', outlier)
print('Total numbers of outliers :', outlier.sum())

# Categorical encoding (label/map)
categorical_cols = data_cleaned.select_dtypes(include='object').columns
for col in categorical_cols:    
    data_cleaned = data_cleaned.copy()
    data_cleaned[col] = data_cleaned[col].astype('category').cat.codes
print('Here is the data after encoding categorical variables:', data_cleaned)
# Exploratory Data Analysis (EDA)

#Distribution plots
for col in num_data.columns:
    plt.figure()
    data_cleaned[col].hist(bins=30)
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    out_path = images_dir / f'distribution_{col}.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
#Box plot outliers
for col in num_data.columns:
    plt.figure()
    data_cleaned.boxplot(column=col)
    plt.title(f'Box plot of {col}')
    plt.ylabel(col)
    out_path = images_dir / f'boxplot_{col}.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()

# Correlation matrix
correlation_matrix = data_cleaned.corr()
print('Here is the correlation matrix of the data:', correlation_matrix)
plt.figure(figsize=(10,8))
plt.matshow(correlation_matrix, fignum=1)   
plt.colorbar()
plt.title('Correlation Matrix', pad=20)
corr_path = images_dir / 'correlation_matrix.png'
plt.savefig(corr_path, bbox_inches='tight')
plt.close()

# Category vs Target analysis
target_col = 'Years_Experience'
for col in categorical_cols:
    plt.figure()
    data_cleaned.boxplot(column=target_col, by=col)
    plt.title(f'{target_col} by {col}')
    plt.suptitle('')
    plt.xlabel(col)
    plt.ylabel(target_col)
    out_path = images_dir / f'boxplot_{target_col}_by_{col}.png'
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()

# insights and observations
print('Insights and Observations:')
print('1. The dataset contains information about the impact of AI on jobs by 2030.')
print('2. There are several numerical and categorical features in the dataset.')
print('3. Missing values were handled by dropping rows with any missing data.')
print('4. Outliers were detected using the IQR method.')
print('5. Categorical features were encoded using label encoding.')
print('6. Distribution plots and box plots were created for numerical features to understand their distributions and identify outliers.')
print('7. A correlation matrix was generated to understand relationships between numerical features.')
print('8. Box plots were created to analyze the relationship between categorical features and the target variable (Job_Impact_Score).')
