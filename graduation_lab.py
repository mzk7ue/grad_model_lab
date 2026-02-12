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
# **Question**: Assuming that higher aid will result in high graduation rates, can we predict which institutions will produce higher graduation rates?
# **Target Variable:** aid_value

# %%
# Read in the dataset
grad_data = pd.read_csv('https://query.data.world/s/qpi2ltkz23yp2fcaz4jmlrskjx5qnp', encoding="cp1252")

# Check the structure of the dataset for issues with variable classes
grad_data.info()

#%%
# We have a lot of data! A lot of these have many missing values or are otherwise not useful.
to_drop = list(range(39, 56))
to_drop.extend([27, 9, 10, 11, 28, 36, 60, 56])

#%%
grad_data1 = grad_data.drop(grad_data.columns[to_drop], axis=1)
grad_data1.info()
#%%
# drop even more data that doesn't look predictive
drop_more = [0,2,3,6,8,11,12,14,15,18,21,23,29,32,33,34,35]
grad_data2 = grad_data1.drop(grad_data1.columns[drop_more], axis=1)
grad_data2.info()
#%%
print(grad_data2.head())
#%%
grad_data2.replace('NULL', np.nan, inplace=True)
#%%
grad_data2['hbcu'] = [1 if grad_data2['hbcu'][i]=='X' else 0 for i in range(len(grad_data2['hbcu']))]
grad_data2['hbcu'].value_counts()
#%%
grad_data2['hbcu'] = grad_data2.hbcu.astype('category')
# convert more variables to factors
grad_data2[['level', 'control']] = grad_data2[['level', 'control']].astype('category')
#%%
# In R, we convert vals to numbers, but they already are in this import
grad_data2.info()
#%%
# check missing data
import seaborn as sns

sns.displot(
    data=grad_data2.isna().melt(value_name="missing"),
    y="variable",
    hue="missing",
    multiple="fill",
    aspect=1.25
)
#%%
#let's drop med_stat_value then delete the rest of the NA rows
grad_data2 = grad_data2.drop(grad_data[['med_sat_value']], axis=1)
grad_data2.dropna(axis = 0, how = 'any', inplace = True)
#%%
sns.displot(
    data=grad_data2.isna().melt(value_name="missing"),
    y="variable",
    hue="missing",
    multiple="fill",
    aspect=1.25
)
# %%
# Normalizing the data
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
# One-hot Encoding 
cat_cols = grad_data2.select_dtypes(include='category').columns
print(cat_cols)

encoded = pd.get_dummies(grad_data2[cat_cols])
encoded.head()  

# %%
# Drop the old columns that we one-hot encoded from the dataset
grad_data2 = grad_data2.drop(cat_cols, axis = 1)

# Add the encoded columns to the data
grad_data2 = grad_data2.join(encoded)

grad_data2.info()

# %%
# Creating a binary target variable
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
# Drop the string - College Names
grad_data2 = grad_data2.drop(['chronname'], axis = 1)

grad_data2.info()

# %% [markdown]
# # Question 2
# Let's build and train a kNN model! 

# %%
# Checking Prevalence
print(grad_data2['aid_f'].value_counts()[1] / grad_data2['aid_f'].count())

# %% 
# Splitting the dataset into 3 groups
train, test = train_test_split(grad_data2, test_size = 0.4, stratify = grad_data2['aid_f'])
test, val = train_test_split(test, test_size = 0.5, stratify = test['aid_f'])

# %%
# Let's train the classifier
import random

# To make results repeatable
random.seed(1984)

X_train = train.drop(['aid_f'], axis = 1)
y_train = train['aid_f'].values

neigh = KNeighborsClassifier(n_neighbors = 3)
neigh.fit(X_train, y_train)

# %%
train_accuracy = neigh.score(X_train, y_train)
print(f"Training Accuracy: {train_accuracy}")

# %%
# Check the model's accuracy on the validation data
X_val = val.drop(['aid_f'], axis = 1)
y_val = val['aid_f'].values

print(neigh.score(X_val, y_val))

# %%
# Test the accuracy on our test data
X_test = test.drop(['aid_f'], axis = 1).values
y_test = test['aid_f'].values

print(neigh.score(X_test, y_test))

# %% [markdown]
# # Question 5: Evaluating the model using a confusion matrix

# %%
# Evaluation model 
# Create a confusion matrix
y_val_pred = neigh.predict(X_val)

cm = confusion_matrix(y_val,y_val_pred, labels=neigh.classes_)
disp=ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=neigh.classes_)  
disp.plot()
plt.show()

# %%
# Create a classification report
print(classification_report(y_val_pred, y_val))

# %%
sensitivity = 129/(129+26) # TP/(TP+FN)
specificity = 428/(428+34) # TN/(TN+FP)
print(sensitivity, specificity)

# %%
# Calculate permutation importance for the neigh model
from sklearn.inspection import permutation_importance

# After fitting your KNN model
perm_importance = permutation_importance(neigh, X_test, y_test, n_repeats=10)
importances = perm_importance.importances_mean

# %%
# Selecting the correct 'k'
def chooseK(k, X_train, y_train, X_test, y_test):
    random.seed(1)
    print("calculating... ", k, "k")    # I'll include this so you can see the progress of the function as it runs
    class_knn = KNeighborsClassifier(n_neighbors=k)
    class_knn.fit(X_train, y_train)
    
    # calculate accuracy
    accu = class_knn.score(X_test, y_test)
    return accu

# We'll test odd k values from 1 to 21. We want to create a table of all the data, so we'll use list comprehension to create 
# the "accuracy" column. 

#%%
# REMEMBER: Python is end-exclusive; we want UP to 21 to we'll have to extend the end bound to include it
test = pd.DataFrame({'k':list(range(1,22,2)), 
                     'accu':[chooseK(i, X_train, y_train, X_test, y_test) 
                             for i in list(range(1, 22, 2))]})

# %% 
print(test)

#%%
test = test.sort_values(by=['accu'], ascending=False)
print(test)

# %%
# Graph the results
plt.plot(test['k'], test['accu'])
plt.xlabel('k')
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.show()

# %%
test_probs = neigh.predict_proba(X_test)
test_preds = neigh.predict(X_test)

#%%
# convert probabilities to pd df
test_probabilities = pd.DataFrame(test_probs, columns = ['low_aid_prob', 'high_aid_prob'])
test_probabilities.head()
#%% [markdown]
# # Question 3: Create a dataframe 

# %%
final_model = pd.DataFrame({'actual_class': y_test.tolist(),
                           'pred_class': test_preds.tolist(),
                           'pred_prob': [test_probabilities['high_aid_prob'][i] if test_preds[i]==1 else test_probabilities['low_aid_prob'][i] for i in range(len(test_preds))]})
# that last line is some list comprehension -- to understand that here in particular click the following link:
# https://stackoverflow.com/questions/4260280/if-else-in-a-list-comprehension


final_model.head()
#%%
final_model['pos_pred'] = [final_model.pred_prob[i] if final_model.pred_class[i]==1 else 1-final_model.pred_prob[i] for i in range(len(final_model.pred_class))]
final_model.head()

# %%
final_model.actual_class = final_model.actual_class.astype('category')
final_model.pred_class = final_model.pred_class.astype('category')

# %%
sns.displot(final_model, x="pos_pred", kind="kde")
# %%
final_model.pos_pred.value_counts()

#%%
from sklearn.metrics import confusion_matrix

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
# # Question 5: Looking at the results
confusion_matrix(final_model.actual_class, final_model.pred_class)   # original model

# %%
adjust_thres(final_model.pos_pred, .90, final_model.actual_class)   # raise threshold 

# %% 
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
# 


# %% [markdown]
# # Question 6:

# %% [markdown]
# # Question 7: 
# How well does the model perform? 
# Did the interaction of the adjusted thresholds and k values help the model? 
# Why or why not? 
# %%
