import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

# Point MLflow explicitly to local experiment tracking backend directory
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("Tourism_Package_Purchase_Prediction")

# Ensure all tuning trials are captured in MLflow
mlflow.sklearn.autolog(max_tuning_runs=None, silent=True)

with mlflow.start_run():
    # 1. Load split datasets
    X_train = pd.read_csv("Xtrain.csv")
    X_test = pd.read_csv("Xtest.csv")
    y_train = pd.read_csv("ytrain.csv").values.ravel()
    y_test = pd.read_csv("ytest.csv").values.ravel()

    # 2. Categorize features
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X_train.select_dtypes(exclude=['object', 'category']).columns.tolist()

    # 3. Create robust preprocessing step
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

    # 4. Address severe class imbalance (81% No, 19% Yes)
    neg_count = sum(y_train == 0)
    pos_count = sum(y_train == 1)
    scale_weight = neg_count / pos_count
    print(f"Computed scale_pos_weight: {scale_weight:.4f}")

    # 5. Define ML pipeline with balanced training weight and warnings disabled
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            scale_pos_weight=scale_weight,
            eval_metric='logloss',
            random_state=42
        ))
    ])

    # 6. Define extended tuning grid to evaluate regularization and trees
    param_grid = {
        'classifier__n_estimators': [100, 150],
        'classifier__max_depth': [5, 7],
        'classifier__learning_rate': [0.05, 0.1, 0.2],
        'classifier__colsample_bytree': [0.8, 1.0]
    }

    # 7. Grid Search with 5-fold Cross-Validation optimized for minority F1 score
    print("Initializing 5-Fold Grid Search over parameter grid...")
    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"Best parameters found: {grid_search.best_params_}")

    # 8. Out-of-Sample Predictions
    y_pred = best_model.predict(X_test)
    y_train_pred = best_model.predict(X_train)

    # Metrics extraction
    test_acc = accuracy_score(y_test, y_pred)
    test_prec = precision_score(y_test, y_pred, zero_division=0)
    test_rec = recall_score(y_test, y_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_pred, zero_division=0)

    train_f1 = f1_score(y_train, y_train_pred, zero_division=0)

    print("\n=== Training Evaluation Metrics ===")
    print(f"Training F1 Score: {train_f1:.4f}")
    print("\n=== Testing Evaluation Metrics ===")
    print(f"Accuracy:  {test_acc:.4f}")
    print(f"Precision: {test_prec:.4f}")
    print(f"Recall:    {test_rec:.4f}")
    print(f"F1 Score:  {test_f1:.4f}")
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Log explicit evaluation parameters
    mlflow.log_metric("test_accuracy", test_acc)
    mlflow.log_metric("test_precision", test_prec)
    mlflow.log_metric("test_recall", test_rec)
    mlflow.log_metric("test_f1", test_f1)
    mlflow.log_metric("train_f1", train_f1)

    # 9. Save final artifact
    model_path = "tourism_project/deployment/best_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"\nSaved model successfully to: {model_path}")
