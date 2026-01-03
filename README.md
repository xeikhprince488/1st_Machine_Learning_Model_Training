# 1st Machine Learning Model Training - CO2 Emissions Prediction

A comprehensive Jupyter Notebook demonstrating complete machine learning workflow for data preprocessing, exploratory data analysis, feature engineering, and correlation analysis using a CO2 emissions dataset.

## 📋 Table of Contents

- [Overview](#overview)
- [Project Workflow](#project-workflow)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Dataset](#dataset)
- [Notebook Sections Explained](#notebook-sections-explained)
- [Libraries Used](#libraries-used)
- [How to Use](#how-to-use)
- [Key Concepts](#key-concepts)
- [Future Enhancements](#future-enhancements)

## 🎯 Overview

This notebook serves as a foundational machine learning project that demonstrates the complete data preparation pipeline before building predictive models. It uses a CO2 emissions dataset to show practical application of data science techniques including data loading, exploration, cleaning, preprocessing, and visualization.

**Goal:** Prepare and analyze vehicle data to identify relationships between features and CO2 emissions, laying groundwork for building regression models.

## 🔄 Project Workflow

```
Load Data → Explore Data → Check Quality → Clean Data → Encode Features → Analyze Correlations → Visualize Results
```

### Detailed Workflow Steps:

1. **Data Import** - Load CO2 emissions CSV file into pandas DataFrame
2. **Data Exploration** - Understand structure, dimensions, and content
3. **Data Quality Assessment** - Identify missing values and data types
4. **Data Cleaning** - Remove unnecessary columns, handle inconsistencies
5. **Feature Engineering** - Convert categorical variables to numerical format
6. **Exploratory Analysis** - Calculate correlations between features
7. **Data Visualization** - Create heatmap for visual correlation analysis

## 📦 Prerequisites

- Python 3.7 or higher
- pip (Python package manager)
- Jupyter Notebook or JupyterLab
- CO2 dataset (co2.csv) in the same directory

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/xeikhprince488/1st_Machine_Learning_Model_Training.git
cd 1st_Machine_Learning_Model_Training
```

### 2. Install Required Libraries
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 3. Install Jupyter (if not already installed)
```bash
pip install jupyter
```

### 4. Launch Jupyter Notebook
```bash
jupyter notebook
```

Then open `Model_Training_1st_Lecture (2).ipynb` in your browser.

## 📊 Dataset

**File:** `co2.csv`

**Content:** Vehicle information including make, model, vehicle class, transmission type, fuel type, and CO2 emissions.

**Expected Columns:**
- `Make` - Vehicle manufacturer (categorical)
- `Model` - Specific model name (categorical)
- `Vehicle Class` - Type/size classification (categorical)
- `Transmission` - Transmission type (categorical)
- `Fuel Type` - Energy source type (categorical)
- Other numeric features and CO2 emissions target variable

## 📖 Notebook Sections Explained

### **Section 1: Import Libraries**
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
```

**Purpose:** Import all necessary libraries for data analysis and machine learning.

#### What Each Library Does:

- **NumPy** - Handles numerical arrays and mathematical operations
- **Pandas** - Creates and manipulates DataFrames for structured data
- **Matplotlib** - Creates static visualizations and plots
- **Seaborn** - Builds statistical visualizations (particularly heatmaps)
- **train_test_split** - Splits data into training (75%) and testing (25%) sets
- **metrics** - Provides classification and regression evaluation functions
- **Regression Metrics:**
  - `mean_absolute_error (MAE)` - Average absolute difference between predictions and actual values
  - `mean_squared_error (MSE)` - Average of squared differences (penalizes large errors more)
  - `r2_score` - Coefficient of determination (0-1 scale, 1 = perfect prediction)
- **LabelEncoder** - Converts categorical text labels to numerical integers

---

### **Section 2: Load Dataset**
```python
df = pd.read_csv('co2.csv')
df
```

**Purpose:** Load the CO2 emissions CSV file into a pandas DataFrame.

**Output:** Displays entire DataFrame with all rows and columns.

---

### **Section 3: Preview Dataset**
```python
df.head()
```

**Purpose:** Display first 5 rows of the dataset for quick preview.

**Use Case:** Quickly understand data structure without loading entire dataset to screen.

**Alternative:** `df.head(10)` shows first 10 rows.

---

### **Section 4: Dataset Dimensions**
```python
df.shape
```

**Purpose:** Returns tuple of (rows, columns) in dataset.

**Example Output:** `(1000, 8)` means 1000 rows and 8 columns.

---

### **Section 5: Count Rows**
```python
len(df)
```

**Purpose:** Get total number of rows in DataFrame.

**Note:** Different from `df.shape[0]` but serves same purpose.

---

### **Section 6: Data Type Information**
```python
df.info()
```

**Purpose:** Display comprehensive data information including:
- Column names
- Data types (int64, float64, object/string)
- Non-null count per column
- Memory usage

**Importance:** Identifies data type mismatches and data quality issues.

---

### **Section 7: Select Specific Columns**
```python
df[['Make', 'Model']]
```

**Purpose:** View only specified columns from DataFrame.

**Syntax:** Double square brackets `[[...]]` for multiple columns.

**Alternative:** Single brackets `df['Make']` for single column (returns Series).

---

### **Section 8: Detect Null Values - Method 1**
```python
df.isnull()
```

**Purpose:** Returns boolean DataFrame (True = null, False = non-null).

**Output:** Boolean grid showing missing value locations.

---

### **Section 9: Value Counts with Formatting**
```python
df['Make'].value_counts().to_frame()
```

**Purpose:** Count occurrences of each unique value in 'Make' column.

**What It Does:**
- `value_counts()` - Counts each unique value
- `.to_frame()` - Converts Series to nicely formatted DataFrame table

**Output:** Table showing each Make and its frequency.

---

### **Section 10: Boolean Filtering**
```python
df['Make'] == 'KIA'
```

**Purpose:** Create boolean Series (True/False) indicating where Make equals 'KIA'.

**Output:** Boolean array with True at rows matching 'KIA'.

---

### **Section 11: Filter Rows**
```python
df[df['Make'] == 'KIA']
```

**Purpose:** Return only rows where Make is 'KIA'.

**Concept:** Boolean indexing - uses True/False array to filter rows.

---

### **Section 12: Filter Rows and Columns**
```python
df[df['Make'] == 'KIA'][['Model', 'Fuel Type']]
```

**Purpose:** Filter to KIA vehicles AND display only Model and Fuel Type columns.

**Chaining:** First filter rows, then select specific columns.

---

### **Section 13: Detect Null Values - Method 2**
```python
df.isna()
```

**Purpose:** Alternative method to `isnull()` - detects null/NaN values.

**Difference:** Functionally identical to `isnull()` - both work the same way.

---

### **Section 14: Sum Null Values Per Column**
```python
df.isna().sum()
```

**Purpose:** Count total null values in each column.

**Output:** Series showing null count for each column.

**Use Case:** Identify which columns have missing data.

---

### **Section 15: Total Null Values**
```python
df.isna().sum().sum()
```

**Purpose:** Get total number of null values across entire DataFrame.

**How It Works:**
- First `.sum()` - sums nulls per column (returns Series)
- Second `.sum()` - sums all column totals (returns single integer)

---

### **Section 16: Display Column Names**
```python
df.columns
```

**Purpose:** Print all column names in DataFrame.

**Output:** Index of column names.

---

### **Section 17: Make Value Distribution**
```python
df['Make'].value_counts()
```

**Purpose:** Count how many times each vehicle Make appears.

**Output:** Series with Make as index and count as values.

---

### **Section 18: Encode Make Column (Text → Numbers)**
```python
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["Make"] = le.fit_transform(df["Make"])
df["Make"].value_counts()
```

**Purpose:** Convert categorical Make values (e.g., 'KIA', 'Ford') to numbers (0, 1, 2...).

**Why Needed:** Machine learning algorithms require numerical input, not text.

**Process:**
1. Initialize LabelEncoder
2. `fit_transform()` - learns mapping and applies transformation
3. Verify with `value_counts()`

**Example Mapping:**
```
BMW → 0
Ford → 1
KIA → 2
Toyota → 3
```

---

### **Section 19: Check Make Data Type**
```python
df['Make'].info()
```

**Purpose:** Display info about Make column specifically.

**Verification:** Confirm conversion from object/string to numeric type.

---

### **Section 20: Vehicle Class Value Distribution**
```python
df["Model"].value_counts()
```

**Purpose:** Count unique values in Model column before encoding.

**Note:** Identifies diversity of models in dataset.

---

### **Section 21: Drop Model Column**
```python
df.drop('Model', axis=1, inplace=True)
df.info()
```

**Purpose:** Remove Model column from DataFrame.

**Parameters:**
- `'Model'` - column name to drop
- `axis=1` - axis=1 means column (axis=0 means row)
- `inplace=True` - modify original DataFrame directly

**Why Drop:** Model has too many unique values (low predictive power), takes memory.

---

### **Section 22-25: Encode Remaining Categorical Columns**

#### Vehicle Class Encoding:
```python
df["Vehicle Class"] = le.fit_transform(df["Vehicle Class"])
```
Converts vehicle types (SUV, Sedan, Truck) → numeric codes.

#### Transmission Encoding (appears twice):
```python
df["Transmission"] = le.fit_transform(df["Transmission"])
```
Converts transmission types (Manual, Automatic, CVT) → numeric codes.

#### Fuel Type Encoding:
```python
df["Fuel Type"] = le.fit_transform(df["Fuel Type"])
```
Converts fuel types (Regular gasoline, Diesel, Ethanol) → numeric codes.

**Importance:** All features must be numeric for regression models.

---

### **Section 26: Final Data Type Check**
```python
df.info()
```

**Purpose:** Verify all columns are now numeric after encoding.

**Expected:** All columns show int64 or float64 (no object/string types).

---

### **Section 27: Correlation Explanation**
```python
# There are 3 types of correlation:
# Positive: between 0 to 1 (max at 1)
# Negative: between -1 to 0 (max at -1)
# Neutral: 0
```

**Three Correlation Types:**

1. **Positive Correlation (0 to +1)**
   - As X increases, Y increases
   - Example: Engine size → CO2 emissions
   - 1.0 = Perfect positive correlation
   - 0.9 = Very strong relationship

2. **Negative Correlation (-1 to 0)**
   - As X increases, Y decreases
   - Example: Fuel efficiency → CO2 emissions
   - -1.0 = Perfect negative correlation
   - -0.8 = Very strong inverse relationship

3. **No Correlation (≈0)**
   - No linear relationship between variables
   - Example: Color → CO2 emissions
   - Changes in X don't affect Y

---

### **Section 28: Calculate Correlation Matrix**
```python
correlation = df.corr()
correlation
```

**Purpose:** Calculate Pearson correlation coefficient between all numeric columns.

**Output:** Square matrix showing correlations:
- Rows = columns from DataFrame
- Columns = columns from DataFrame
- Values = correlation coefficients (-1 to +1)

**Interpretation Example:**
```
              Make  Vehicle Class  Transmission  CO2
Make          1.00      0.45          0.30     0.55
Vehicle Class 0.45      1.00          0.52     0.68
Transmission  0.30      0.52          1.00     0.42
CO2           0.55      0.68          0.42     1.00
```

---

### **Section 29: Correlation Heatmap Visualization**
```python
plt.figure(figsize=(8,8))
sns.heatmap(correlation, square=True, fmt='.1f', annot=True)
```

**Purpose:** Create visual representation of correlation matrix using colors.

**Parameters:**

- **figsize=(8,8)** - Create 8-inch by 8-inch plot
- **sns.heatmap()** - Seaborn function for color-coded matrix
  - **square=True** - Make each cell perfectly square (not rectangular)
  - **fmt='.1f'** - Format numbers to 1 decimal place (0.55 instead of 0.5523)
  - **annot=True** - Display correlation values inside each cell

**Color Interpretation:**
- **Dark Red/Colors** - Strong positive correlation (close to +1)
- **Light Colors** - Weak correlation (close to 0)
- **Dark Blue/Colors** - Strong negative correlation (close to -1)

**Use Case:** Visually identify which features most influence CO2 emissions.

---

## 🔑 Key Concepts

### Data Types
- **Categorical** - Text/labels (Make, Transmission, Vehicle Class)
- **Numerical** - Numbers (Engine size, CO2 emissions)
- **Boolean** - True/False (used for filtering)

### Encoding
Process of converting categorical variables to numerical format because ML algorithms need numbers.

### Train-Test Split
- **Training Set (75%)** - Data used to teach the model
- **Testing Set (25%)** - Data used to evaluate model performance

### Regression Metrics
- **MAE** - Average error magnitude (lower is better)
- **MSE** - Penalizes large errors (lower is better)
- **R² Score** - Accuracy percentage (higher is better, max 1.0)

### Correlation
Measures strength and direction of linear relationship between two variables.

---

## 🚀 How to Use

### Step 1: Prepare Environment
```bash
# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn jupyter

# Navigate to project directory
cd 1st_Machine_Learning_Model_Training
```

### Step 2: Place Dataset
Ensure `co2.csv` is in the same directory as the notebook.

### Step 3: Launch Notebook
```bash
jupyter notebook
```

### Step 4: Run Cells
- Click each cell and press **Shift+Enter** to execute
- Or click **Cell** → **Run All** to run entire notebook
- View outputs immediately below each cell

### Step 5: Interpret Results
- Check data shape and columns
- Review null values
- Analyze correlation heatmap
- Identify features with strongest CO2 relationship

---

## 📚 Libraries Reference

| Library | Function | Key Methods |
|---------|----------|------------|
| NumPy | Numerical computing | arrays, operations |
| Pandas | Data manipulation | DataFrame, Series, read_csv |
| Matplotlib | Static visualizations | figure, plot, hist |
| Seaborn | Statistical visualization | heatmap, jointplot, pairplot |
| Scikit-learn | Machine learning | train_test_split, LabelEncoder, metrics |

---

## 🔮 Future Enhancements

### Phase 2: Model Building
- [ ] Build linear regression model
- [ ] Build polynomial regression model
- [ ] Implement decision tree regressor
- [ ] Compare model performance

### Phase 3: Advanced Analysis
- [ ] Feature selection based on correlation
- [ ] Handle outliers using IQR or Z-score
- [ ] Feature scaling (normalization/standardization)
- [ ] Cross-validation for robust evaluation

### Phase 4: Deployment
- [ ] Save trained model using joblib
- [ ] Create prediction function
- [ ] Build web interface for predictions
- [ ] API endpoint for model serving

### Phase 5: Optimization
- [ ] Hyperparameter tuning
- [ ] Ensemble methods (Random Forest, Gradient Boosting)
- [ ] Time series analysis if temporal data available

---

## 📝 Code Comments Style

Throughout the notebook, comments explain:
- **What** - What the code does
- **Why** - Why this step is necessary
- **How** - How the method works

Example:
```python
# For converting categorical values into numerical 
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

# Just pass a function fit transform from the column 
# it will convert the categorical values in numerical
df["Make"] = le.fit_transform(df["Make"])
```

---

## 🎓 Learning Outcomes

After completing this notebook, you will understand:

✅ How to load and explore data using pandas
✅ Methods to identify and assess data quality
✅ Techniques for cleaning and preprocessing data
✅ How to encode categorical variables
✅ How to calculate and interpret correlations
✅ How to visualize data relationships
✅ Foundation for building ML regression models

---

## 📧 Contact & Support

**Author:** Sir Shoaib's Python Course
**Repository:** [1st_Machine_Learning_Model_Training](https://github.com/xeikhprince488/1st_Machine_Learning_Model_Training)

For questions or issues:
1. Check notebook comments
2. Review this README
3. Refer to library documentation
4. Consult course materials

---

## 📜 License

This project is part of educational coursework. Feel free to use, modify, and distribute for learning purposes.

---

## ✨ Quick Reference Cheat Sheet

```python
# Load data
df = pd.read_csv('file.csv')

# Explore
df.head()          # First 5 rows
df.shape           # Dimensions
df.info()          # Data types and nulls
df.isnull().sum()  # Null counts

# Clean
df.drop('col', axis=1, inplace=True)  # Remove column

# Encode
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['col'] = le.fit_transform(df['col'])

# Analyze
df.corr()          # Correlation matrix

# Visualize
sns.heatmap(df.corr(), annot=True, square=True)

# Evaluate
from sklearn.metrics import mean_absolute_error, r2_score
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
```

---

**Happy Learning! 🚀 Keep building amazing ML models!**
