import numpy as np
import pandas as pd

### MEASURING IMPORTS ###
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

### PREPROCESSING IMPORTS ###
from scipy.sparse import csr_array
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, chi2

### TRAINING IMPORTS ###
from sklearn.model_selection import train_test_split 
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC 
from sklearn.tree import DecisionTreeClassifier 
from xgboost import XGBClassifier 
from imblearn.over_sampling import SMOTE, RandomOverSampler #For Oversampling (Data Augmentation)
from sklearn.pipeline import Pipeline

def data_preprocessing(train_npz, test_npz):
    print("Loading started...")
    train = np.load(train_npz, allow_pickle= True)
    test = np.load(test_npz, allow_pickle= True)
    X_train, y_train, X_test= train['X_train'], train['y_train'], test['X_test']
    train_ids, test_ids = train['ids'], test['ids']
    print("Loading done!")

    nonzeros = np.count_nonzero(X_train)
    total = X_train.size
    print("Nonzeros:", nonzeros)
    print("Density:", nonzeros / total)
    
    # print("Truncation started...")
    # svd = TruncatedSVD(n_components = 500, random_state=0)
    # X_train_trunc = svd.fit_transform(X_train)
    # X_test_trunc = svd.transform(X_test)
    # print("Truncation done!")
    
    X_train_pro, X_test_pro = X_train, X_test
    return X_train_pro, X_test_pro, y_train, test_ids, train_ids

X_train_pro, X_test_pro, y_train, test_ids, train_ids = data_preprocessing('train.npz', 'test.npz')


# Step 3: Assign scorer to 'accuracy'
scorer = "f1_macro"
def perform_grid_search(model, X_train, y_train, params):
    # Define the cross-validation strategy
    strat_kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=16)

    # Grid search for the model
    grid_search = GridSearchCV(model, params, scoring=scorer, cv = strat_kfold)
    
    # TODO fit to the data
    grid_search.fit(X_train, y_train)
    best_param = grid_search.best_params_
    best_score = grid_search.best_score_
    print("Best parameters are:", best_param)
    print("Best score is:", best_score)

    # Return the fitted grid search objects
    return grid_search, best_param, best_score

def training(model, X_train_pro, X_test_pro, y_train):
    X_train, X_val, y_train_c, y_val = train_test_split(X_train_pro, y_train, test_size=0.25, random_state=16, stratify=y_train)
    # sm = SMOTE(k_neighbors=2, sampling_strategy="auto")
    # X_train_a, y_train_a = sm.fit_resample(X_train, y_train_c)
    X_train_a = X_train
    y_train_a = y_train_c
    print(X_train_a.shape)
    
    param_grid_logreg = {
        'select__k': [10000],
        'model__C': [0.1, 1.0, 3.0],
        'model__penalty': ['l1', 'l2'],
        'model__solver': ['saga'],
    }

    param_grid_dtc = {
        'select__k': [10000],
        'model__criterion': ["gini", "entropy"] , 
        'model__max_depth': [None, 5, 10, 20],
        'model__min_samples_leaf': [1 ,2, 5, 10] ,
        'model__max_leaf_nodes': [None, 10, 20, 50]
    }

    param_grid_svm = {
        'select__k': [10000],
        'model__kernel': ['linear', 'rbf', 'sigmoid'],
        'model__C': [0.1, 1.0, 3.0, 10.0],
        'model__gamma': ['scale', 'auto'],
        'model__class_weight': ['balanced']
    }
    
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    scale_pos_weight = n_neg / n_pos
    
    param_grid_xgb = {
        'select__k': [10000],
        'model__max_depth': [3, 4, 7],               
        'model__learning_rate': [0.03, 0.05],   
        'model__n_estimators': [400, 600],      
        'model__subsample': [0.7, 0.8],         
        'model__colsample_bytree': [0.7, 0.8],  
        'model__scale_pos_weight': [scale_pos_weight] 
    }

    if model == "logreg":
        pipe = Pipeline([("select", SelectKBest(score_func=chi2)),
                         ('scaler', StandardScaler()),
                         ("model", LogisticRegression(max_iter=10000, n_jobs=-1, class_weight= "balanced"))])
        base_model = pipe
        param_grid = param_grid_logreg
    elif model == "svm":
        pipe = Pipeline([("select", SelectKBest(score_func=chi2)),
                         ('scaler', StandardScaler(class_weight="balanced")),
                         ("model", SVC())])
        base_model = pipe
        param_grid = param_grid_svm
    elif model == "dtc":
        pipe = Pipeline([("select", SelectKBest(score_func=chi2)),
                         ('scaler', StandardScaler()),
                         ("model", DecisionTreeClassifier())])
        base_model = pipe
        param_grid = param_grid_dtc
    elif model == "xgb":
        pipe = Pipeline([("select", SelectKBest(score_func=chi2)),
                         ("model", XGBClassifier(objective="binary:logistic"))])
        base_model = pipe
        param_grid = param_grid_xgb
    else:
        print("Unknown Model!")
        return None, None

    # Run GridSearchCV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=16)
    grid_search = GridSearchCV(base_model, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    grid_search.fit(X_train_a, y_train_a)

    # Best model
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    print(f"{model} best params: {best_params}")
    print(f"{model} CV best macro F1: {best_score:.4f}")

    # Evaluate on validation set
    y_pred = best_model.predict(X_val)
    cf = confusion_matrix(y_val, y_pred)
    print(f"{model} confusion matrix:\n{cf}")

    # Predict on test set
    y_test_pred = best_model.predict(X_test_pro)

    return y_test_pred, best_score


results = {}

# results["logreg"] = training("logreg", X_train_pro, X_test_pro, y_train)
# results["svm"] = training("svm", X_train_pro, X_test_pro, y_train)
# results["dtc"] = training("dtc", X_train_pro, X_test_pro, y_train)
results["xgb"] = training("xgb", X_train_pro, X_test_pro, y_train)


best_model_name = max(results, key=lambda m: results[m][1])
best_y_test_pred, best_score = results[best_model_name]

print("Best model:", best_model_name)
print("Best score:", best_score)

# Build submission DataFrame
submission = pd.DataFrame({
    "id": test_ids,
    "label": best_y_test_pred
})

# Save to CSV
print(submission)
submission.to_csv("submission.csv", index=False)
print("submission.csv saved!")