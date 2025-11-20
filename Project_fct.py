import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import classification_report
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def data_preprocessing(train_npz, test_npz):
    print("Loading started...")
    train = np.load(train_npz, allow_pickle= True)
    test = np.load(test_npz, allow_pickle= True)

    X_train, y_train, X_test= train['X_train'], train['y_train'], test['X_test']
    print("X_train, y_train and X_test obtained from train.npz and test.npz")
    train_ids, test_ids = train['ids'], test['ids']

    # ##Making Data Easier to load##
    X_train, X_test = X_train.astype('float32'), X_test.astype('float32')
    # X_train, X_test = csr_array(X_train), csr_array(X_test)
    
    ## Feature selection - Remove unuseful features - Variance equal to zero ##
    # print("Pruning started...")
    # select = VarianceThreshold(threshold=1e-6)
    # X_train_pruned = select.fit_transform(X_train)
    # X_test_pruned = select.transform(X_test)
    # print("Pruning done!")

    
    print("Truncation started...")
    svd = TruncatedSVD(n_components = 800)
    X_train_trunc = svd.fit_transform(X_train)
    X_test_trunc = svd.transform(X_test)
    print("Truncation done!")
    
    print("Scaling Started...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_trunc)
    X_test_scaled = scaler.transform(X_test_trunc)
    print("Scaling done!")
    
    X_train_pro, X_test_pro = X_train_scaled, X_test_scaled
    return X_train_pro, X_test_pro, y_train, test_ids, train_ids

X_train_pro, X_test_pro, y_train, test_ids, train_ids = data_preprocessing('train.npz', 'test.npz')



# Step 3: Assign scorer to 'accuracy'
scorer = "f1_macro"
def perform_grid_search(model, X_train, y_train, params):
    # Define the cross-validation strategy
    strat_kfold = StratifiedKFold(n_splits = 5)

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
    X_train, X_val, y_train_c, y_val = train_test_split(X_train_pro, y_train, test_size=0.25, random_state=16)
    
    param_grid_logreg = {
        'C': [0.1, 1.0, 3.0, 10.0],
        'penalty': ['l1', 'l2'],
        'solver': ['saga'], 
        'class_weight': ['balanced']
    }

    param_grid_dtc = {
        'criterion': ["gini", "entropy"] , 
        'max_depth': [None, 5, 10, 20],
        'min_samples_leaf': [1 ,2, 5, 10] ,
        'max_leaf_nodes': [None, 10, 20, 50]
    }

    param_grid_svm = {
        'kernel': ['linear', 'rbf', 'sigmoid'],
        'C': [0.1, 1.0, 3.0, 10.0],
        'gamma': ['scale', 'auto'],
        'class_weight': ['balanced']
    }
    
    param_grid_xg = {
        'eta': [0.1, 0.2, 0.3],
        'max_depth': [4, 6, 8],
        'tree_method': ['hist', 'approx'],
    }
    if model == "logreg":
        base_model = LogisticRegression(max_iter=20000, solver="saga", n_jobs=-1)
        param_grid = param_grid_logreg
    elif model == "svm":
        base_model = SVC()
        param_grid = param_grid_svm
    elif model == "dtc":
        base_model = DecisionTreeClassifier(random_state=0)
        param_grid = param_grid_dtc
    elif model == "xgb":
        base_model = XGBClassifier(random_state=0)
        param_grid = param_grid_xg
    else:
        print("Unknown Model!")
        return None, None

    # Run GridSearchCV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=16)
    grid_search = GridSearchCV(base_model, param_grid, scoring="f1_macro", cv=cv, n_jobs=-1)
    grid_search.fit(X_train, y_train_c)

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

results["logreg"] = training("logreg", X_train_pro, X_test_pro, y_train)
results["svm"] = training("svm", X_train_pro, X_test_pro, y_train)
results["dtc"] = training("dtc", X_train_pro, X_test_pro, y_train)
results["xgb"] = training("xgb", X_train_pro, X_test_pro, y_train)
# results["model_name"] = (y_test_pred, score)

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