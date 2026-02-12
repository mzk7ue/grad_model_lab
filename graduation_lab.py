#%% [markdown]
# # Week 4 - Lab 2: Graduation Lab

#%%
# Imports - Libraries needed for data manipulation and model building
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn import preprocessing
import random
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report
from sklearn import metrics
from sklearn import preprocessing

#%% [markdown]
# # Question 1: 
# **Question**: Can we predict whether an institution is a high aid institution based on its characteristics?
# **Target Variable:** aid_value

# %%
# Read in the dataset
grad_data = pd.read_csv('https://query.data.world/s/qpi2ltkz23yp2fcaz4jmlrskjx5qnp', encoding="cp1252")

# Check the structure of the dataset for issues with variable classes
grad_data.info()

#%%
# Drop columns that are mostly missing or not useful.
to_drop = list(range(39, 56))
to_drop.extend([27, 9, 10, 11, 28, 36, 60, 56])

# Drop selected columns
grad_data1 = grad_data.drop(grad_data.columns[to_drop], axis=1)

# Check structure
grad_data1.info()

#%%
# Drop additional columns taht do not look predictive
drop_more = [0,2,3,6,8,11,12,14,15,18,21,23,29,32,33,34,35]
grad_data2 = grad_data1.drop(grad_data1.columns[drop_more], axis=1)

# Check structure
grad_data2.info()

#%%
# View snippet of dataset
grad_data2.head()

#%%
# Replace NULL with np.nan
grad_data2.replace('NULL', np.nan, inplace=True)

#%%
# Encode HBCU column as 0/1
grad_data2['hbcu'] = [1 if grad_data2['hbcu'][i]=='X' else 0 for i in range(len(grad_data2['hbcu']))]
grad_data2['hbcu'].value_counts()
#%%
# Convert columns to category type 

grad_data2['hbcu'] = grad_data2.hbcu.astype('category')

grad_data2[['level', 'control']] = grad_data2[['level', 'control']].astype('category')

#%%
# Check data types
grad_data2.info()

#%%
# Visualize missing data
sns.displot(
    data=grad_data2.isna().melt(value_name="missing"),
    y="variable",
    hue="missing",
    multiple="fill",
    aspect=1.25
)

#%%
# Drop med_stat_value then delete the rest of the NA rows
grad_data2 = grad_data2.drop(grad_data[['med_sat_value']], axis=1)
grad_data2.dropna(axis = 0, how = 'any', inplace = True)

#%%
# Confirm all missing data removed
sns.displot(
    data=grad_data2.isna().melt(value_name="missing"),
    y="variable",
    hue="missing",
    multiple="fill",
    aspect=1.25
)

# %%
# Normalizing the numeric data
numeric_cols = grad_data2.select_dtypes(include = ['int64', 'float64']).columns
print(numeric_cols)

scaler = preprocessing.MinMaxScaler()

# Perform data transformation
d = scaler.fit_transform(grad_data2[numeric_cols])

# Convert it back to a Pandas Dataframe
scaled_df = pd.DataFrame(d, columns=numeric_cols)   

# Convert into an array
grad_data2[numeric_cols] = scaled_df

grad_data2.describe()
print(numeric_cols)

# %%
# One-hot Encoding categorical columns
cat_cols = grad_data2.select_dtypes(include='category').columns
print(cat_cols)

encoded = pd.get_dummies(grad_data2[cat_cols])
encoded.head()  

# %%
# Drop the old columns that we one-hot encoded from the dataset
grad_data2 = grad_data2.drop(cat_cols, axis = 1)

# Add the encoded columns to the data
grad_data2 = grad_data2.join(encoded)

# Check
grad_data2.info()

# %%
# Creating a binary target variable: aid_value
# Visualize the aid value distribution
print(grad_data2.boxplot(column='aid_value', vert=False, grid=False))

# Display summary statistics 
print(grad_data2.aid_value.describe())

# %%
# The upper quartile (75th percentile) is at 0.254348
# 1 = High graduation rate (aid > 0.254348), 0 = Low graduation rate (aid < 0.254348)
grad_data2['aid_f'] = pd.cut(grad_data2.aid_value,
                                    bins=[-1, 0.254348, 1],
                                    labels=[0, 1])

# Verify the new column
grad_data2.info()

# %%
# Drop null rows
grad_data2 = grad_data2.dropna(axis = 0)

grad_data2.info()

# %%
# Drop the string - College Names and aid value
grad_data2 = grad_data2.drop(['chronname', 'aid_value'], axis = 1)

grad_data2.info()

# %% [markdown]
# # Question 2
# Let's build and train a kNN model! 

# %%
# Check prevalence
print(grad_data2['aid_f'].value_counts()[1] / grad_data2['aid_f'].count())

# %% 
# Train, test, validation split
train, test = train_test_split(grad_data2, test_size = 0.4, stratify = grad_data2['aid_f'])
test, val = train_test_split(test, test_size = 0.5, stratify = test['aid_f'])

# Check distribution
print(train['aid_f'].value_counts())
print(test['aid_f'].value_counts())
print(val['aid_f'].value_counts())

# %%
# Train a kNN classifier
import random

# Make results repeatable
random.seed(1984)

X_train = train.drop(['aid_f'], axis = 1)
y_train = train['aid_f'].values

neigh = KNeighborsClassifier(n_neighbors = 3)
neigh.fit(X_train, y_train)

# %%
# Compute training accuracy
train_accuracy = neigh.score(X_train, y_train)
print(f"Training Accuracy: {train_accuracy}")

# %%
# Validation accuracy
X_val = val.drop(['aid_f'], axis = 1)
y_val = val['aid_f'].values

print(neigh.score(X_val, y_val))

# %%
# Test Accuracy
X_test = test.drop(['aid_f'], axis = 1).values
y_test = test['aid_f'].values

print(neigh.score(X_test, y_test))

# %% [markdown]
# # Question 5: Evaluating the model using a confusion matrix

# %%
# Predict validation labels
y_val_pred = neigh.predict(X_val)

# Create the confusion matrix
cm = confusion_matrix(y_val,y_val_pred, labels=neigh.classes_)
disp=ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=neigh.classes_)  
disp.plot()
plt.show()

# %%
# Create a classification report
print(classification_report(y_val_pred, y_val))

# %%
# Manual calculation of sensitivity and specificity to check
sensitivity = 129/(129+26) # TP/(TP+FN)
specificity = 428/(428+34) # TN/(TN+FP)
print(sensitivity, specificity)

# %%
# Calculate permutation importance for the neigh model
from sklearn.inspection import permutation_importance

perm_importance = permutation_importance(neigh, X_test, y_test, n_repeats=10)
importances = perm_importance.importances_mean

# %%
# Selecting the correct 'k'
def chooseK(k, X_train, y_train, X_test, y_test):
    random.seed(1)
    print("calculating... ", k, "k")    
    class_knn = KNeighborsClassifier(n_neighbors=k)
    class_knn.fit(X_train, y_train)
    
    # Calculate accuracy
    accu = class_knn.score(X_test, y_test)
    return accu


#%%
# Test odd k values from 1 to 21
test = pd.DataFrame({'k':list(range(1,22,2)), 
                     'accu':[chooseK(i, X_train, y_train, X_test, y_test) 
                             for i in list(range(1, 22, 2))]})

# %% 
print(test)

#%%
test = test.sort_values(by=['accu'], ascending=False)
print(test)

# %%
# Plot the accuracy vs k values
plt.plot(test['k'], test['accu'])
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.show()

# %%
# Predict probabilities and classes
test_probs = neigh.predict_proba(X_test)
test_preds = neigh.predict(X_test)

#%%
# Convert probabilities to datafram
test_probabilities = pd.DataFrame(test_probs, columns = ['low_aid_prob', 'high_aid_prob'])
test_probabilities.head()

#%% [markdown]
# # Question 3: Create a dataframe 

# %%
final_model = pd.DataFrame({'actual_class': y_test.tolist(),
                           'pred_class': test_preds.tolist(),
                           'pred_prob': [test_probabilities['high_aid_prob'][i] if test_preds[i]==1 else test_probabilities['low_aid_prob'][i] for i in range(len(test_preds))]})

final_model.head()

#%%
# Probability of the positive class for threshold adjustment
final_model['pos_pred'] = [final_model.pred_prob[i] if final_model.pred_class[i]==1 else 1-final_model.pred_prob[i] for i in range(len(final_model.pred_class))]
final_model.head()

# %%
# Convert actual predicted classes to categorical 
final_model.actual_class = final_model.actual_class.astype('category')
final_model.pred_class = final_model.pred_class.astype('category')

# %%
# Visualize
sns.displot(final_model, x="pos_pred", kind="kde")

# %%
# Count of unique predicted probabilities
final_model.pos_pred.value_counts()

#%%
# Adjusting Threshold Function
def adjust_thres(x, y, z):
    """
    x=pred_probabilities
    y=threshold
    z=tune_outcome
    """
    thres = pd.DataFrame({'new_preds': [1 if i > y else 0 for i in x]})
    thres.new_preds = thres.new_preds.astype('category')
    con_mat = confusion_matrix(z, thres)  
    print(con_mat)

# %%
# Original confusion matrix
confusion_matrix(final_model.actual_class, final_model.pred_class)   # original model

# %%
# Raised threshold: 0.9
adjust_thres(final_model.pos_pred, .90, final_model.actual_class)   # raise threshold 

# %% 
# Lowered threshold: 0.3
adjust_thres(final_model.pos_pred, .3, final_model.actual_class)   # lower threshold

# %% [markdown]
# # Question 4: 
# If you adjusted the k hyperparameter what do you think would happen to the threshold function? 
# Would the confusion look the same at the same threshold levels or not? 
# Why or why not?
#
# No, if you adjust the k hyperparameter, the confusion matrix would not look the same at the same threshold level. 
# This is because k directly affects the predicted probabilities, and the threshold function uses those probabilities. 
# As k changes, the distribution of probabilities changes, the number of positive cases changes, and so the confusion matrix changes.
# For example, even if the threshold stays at 0.5, the confusion matrix will be different if k changes.

# %% [markdown]
# # Question 5: 
# "Walk" through your question, summarize what concerns or positive elements 
# do you have about the model as it relates to your question?
#
# My question was: Can we predict whether an institution is a high aid institution based on its characteristics?
# From the confusion matrix, the sensitivity, or the true positive rate, was 0.8322 and the specificity (true negative rate) was 0.9264. 
# Based on these values, I think my model performed strongly and answers the question well. 

# %% [markdown]
# # Question 6: Create two functions

# %%
# Function 1: Cleaning the data and splitting it into training and testing 
def clean_and_split_data(df, target, test_size=0.4, val_size=0.5, random_state=1984):
    """
    Clean the dataset, create a binary target variable, normalize numeric data, 
    one-hot encode categorical variables, and split into train/test/validation sets.

    Parameters:
        df (pd.DataFrame): The raw dataset to be cleaned and processed.
        target (str): The name of the target variable (column) to predict.
        test_size (float): The fraction of data to assign to the initial test set (default 0.4).
        val_size (float): The fraction of the initial test set to assign to validation (default 0.5).
        random_state (int): The seed for reproducibility of train/test splits.
    
    Returns:
        train, test, val (pd.DataFrame): Cleaned and processed datasets split into train, test, and validation sets.
    """
    # Copy of original dataframe 
    df = df.copy() 

    # Drop specific columns
    to_drop = list(range(39, 56))
    to_drop.extend([27, 9, 10, 11, 28, 36, 60, 56])

    to_drop = [df.columns[i] for i in to_drop if i < df.shape[1]]
    df = df.drop(columns=to_drop)

    # Replace 'NULL' with NaN for easier handling of missing data
    df.replace('NULL', np.nan, inplace=True)

    # Encode hbcu column as binary if it exists
    if 'hbcu' in df.columns:
        df['hbcu'] = (df['hbcu'] == 'X').astype(int)
        
        # Converts it to a category datatype
        df['hbcu'] = df['hbcu'].astype('category')

    # Convert all object/string columns to category
    cat_cols = df.select_dtypes(include=['object', 'string', 'category']).columns
    df[cat_cols] = df[cat_cols].astype('category')

    # Drop rows only if the target is missing
    df = df.dropna(subset=[target])

    # Create a binary target variable
    if pd.api.types.is_numeric_dtype(df[target]):

        # Numeric targets: use 75th percentile as threshold
        threshold = df[target].quantile(0.75)
        df[target + '_f'] = pd.cut(
            df[target],
            bins=[-1, threshold, df[target].max() + 1e-6],
            labels=[0, 1]
        ).astype(float)
    else:
        # Categorical targets: convert to 0/1 (integers)
        df[target + '_f'] = df[target].astype(int)

    # Normalize numeric columns (excluding original target)
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if target in numeric_cols:
        numeric_cols.remove(target)

    scaler = preprocessing.MinMaxScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # One-hot encode categorical columns
    cat_cols = df.select_dtypes(include='category').columns
    encoded = pd.get_dummies(df[cat_cols])
    df = df.drop(cat_cols, axis=1).join(encoded)

    # Drop original target column
    if target in df.columns:
        df = df.drop(columns=[target])

    # Split into train, test, and validation sets using the new target
    target_col = target + '_f'
    train, test = train_test_split(
        df, test_size=test_size, stratify=df[target_col], random_state=random_state
    )
    test, val = train_test_split(
        test, test_size=val_size, stratify=test[target_col], random_state=random_state
    )

    return train, test, val

# %%
# Function 2: Training and testing the model with different k and threshold values
def optimization(X_train, y_train, X_test, y_test, k_values, threshold_values):
    """
    Train kNN models with different k values and threshold cutoffs, evaluate their performance, and return a sorted results dataframe.
    
    Parameters:
        X_train (pd.DataFrame or np.ndarray): Numeric features for training
        y_train (array-like): Binary target labels (0/1) for training
        X_test (pd.DataFrame or np.ndarray): Numeric features for testing
        y_test (array-like): Binary target labels (0/1) for testing
        k_values (list of int): Different k values for kNN
        threshold_values (list of floats - 0 to 1): Probability thresholds for classifying positive class
    
    Returns:
        results_df (pd.DataFrame): Contains the evaluation metrics for each k and threshold combination.
    """

    # List to store results for each combination of threshold and k values
    results = []
    
    # Fixed seed for reproducibility
    random.seed(1984)
    
    # Loop through each k value
    for k in k_values:
        
        # Train kNN classifier
        neigh = KNeighborsClassifier(n_neighbors=k)
        neigh.fit(X_train, y_train)
        
        # Get predicted probabilities for positive class
        probs = neigh.predict_proba(X_test)[:, 1]
        
        # Loop through each probability threshold
        for t in threshold_values:
            
            # Apply threshold
            preds = (probs > t).astype(int)
            
            # Confusion matrix
            cm = confusion_matrix(y_test, preds)
            
            # Extract TN, FP, FN, TP
            if cm.shape == (2,2):
                TN, FP, FN, TP = cm.ravel()
            else:
                TN = FP = FN = TP = 0
            
            # Accuracy 
            accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) != 0 else 0
            
            # Sensitivity & Specificity
            sensitivity = TP / (TP + FN) if (TP + FN) != 0 else 0
            specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
            
            # Store results for this combination of k and threshold value 
            results.append({
                "k": k,
                "threshold": t,
                "accuracy": accuracy,
                "sensitivity": sensitivity,
                "specificity": specificity,
            })
    
    # Convert list of results to a dataframe
    results_df = pd.DataFrame(results)
    
    # Sort by accuracy descending
    return results_df.sort_values(by="accuracy", ascending=False).reset_index(drop=True)


#%%
# Testing the functions
# Run cleaning and spliting for aid_value
train, test, val = clean_and_split_data(grad_data, target='aid_value')
print(train['aid_value_f'].value_counts())
print(test['aid_value_f'].value_counts())
print(val['aid_value_f'].value_counts())

#%%
# Run optimization for aid_value
target_f = 'aid_value_f'

# Drop any rows with NaN in train/test
train = train.dropna()
test = test.dropna()
val = val.dropna()

# Split X and y
X_train = train.drop(columns=[target_f])
y_train = train[target_f].values

X_test = test.drop(columns=[target_f])
y_test = test[target_f].values

k_values = [3, 5, 7, 9]            
threshold_values = [0.3, 0.5, 0.7]

results_df = optimization(X_train, y_train, X_test, y_test, k_values, threshold_values)
results_df

# %% [markdown]
# # Question 7: 
# How well does the model perform? 
# Did the interaction of the adjusted thresholds and k values help the model? 
# Why or why not? 
#
# The model performs reasonably well. 
# The overall accuracy ranges from 83% to 92% with high sensitivity depending on the combination of k and threshold values.
# This indicates the model is generally good at correctly identifying high aid and low aid institutions, although there is a small trade off between detecting true positives/negatives and avoiding false positives.
# The interaction did help as adjusting thresholds changes the balance between sensitivity and specificity, while changing k affects how sensitive the model predictions are.
# This is because k influences how the model averages neighbor information and the threshold determines what probability is considered positiv/negative. 
# A higher k can stabilize predictions, and a higher threshold can reduce false positives. By putting both together, we can control teh trade off between false positives/negatives and choose a model that meets the specific goal.

# %% [markdown]
# # Question 8: 
# Can we predict whether an institution has a high pell grant value based on its characteristics?

#%%
# Run cleaning and spliting for pell_value
train_pell, test_pell, val_pell = clean_and_split_data(grad_data, target='pell_value')

# Check distribution
print(train_pell['pell_value_f'].value_counts())
print(test_pell['pell_value_f'].value_counts())
print(val_pell['pell_value_f'].value_counts())

# %%
# Run optimization for pell_value
# Target column
target_f = 'pell_value_f'

train_pell = train_pell.dropna()
test_pell = test_pell.dropna()
val_pell = val_pell.dropna()
# Training set
X_train = train_pell.drop(columns=[target_f])
y_train = train_pell[target_f].values

# Testing set
X_test = test_pell.drop(columns=[target_f])
y_test = test_pell[target_f].values

k_values = [3, 5, 7, 9]             
threshold_values = [0.1, 0.3, 0.5] 

results_df = optimization(X_train, y_train, X_test, y_test, k_values, threshold_values)
results_df
