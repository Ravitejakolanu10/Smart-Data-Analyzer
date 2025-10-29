import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, 
    mean_squared_error, mean_absolute_error, r2_score, confusion_matrix, classification_report, roc_curve,ConfusionMatrixDisplay
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import ConfusionMatrixDisplay


import os
if not os.path.exists('static'):
    os.makedirs('static')
import csv

def analyze_dataset(filepath, target_column, selected_model):
    # Read dataset
    try:
        if filepath.endswith('.csv'):
            with open(filepath, 'r', encoding='utf-8') as f:
                sample = f.read(2048)
                dialect = csv.Sniffer().sniff(sample)
            dataset = pd.read_csv(filepath, delimiter=dialect.delimiter)
        elif filepath.endswith(".json"):
            dataset = pd.read_json(filepath, lines=True)
        elif filepath.endswith('.xlsx'):
            dataset = pd.read_excel(filepath)
        else:
            return {"error": "Unsupported file type."}
    except Exception as e:
        return {"error": f"Error reading file: {str(e)}"}

    title = filepath.split("/")[-1]
    rows, cols = dataset.shape
    columns = dataset.columns.values

    info = {
        "Total Rows": rows,
        "Total Columns": cols,
        "Columns": list(columns),
    }

    description = f"\nThis is a {title} Dataset Where it has {rows} rows and {cols} columns. includes {columns} columns "
    # Fill missing data
    for column in dataset.select_dtypes(include=['number']).columns:
        dataset[column] = dataset[column].fillna(dataset[column].mean())
    for column in dataset.select_dtypes(include=['object']).columns:
        dataset[column] = dataset[column].fillna(dataset[column].mode()[0])

    # Missing Data Analysis
    missing = dataset.isnull().sum()
    missing_percent = (missing / len(dataset)) * 100
    missing_df = pd.DataFrame({
        'Missing Values': missing.values,
        'Percentage (%)': missing_percent.round(2)
    })

    # Numerical and Categorical Columns
    numeric_cols = dataset.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = dataset.select_dtypes(include=['object']).columns.tolist()

    dataset_dtypes = dataset.dtypes.to_dict()
    dtype_html = pd.DataFrame(list(dataset_dtypes.items()), columns=['Column', 'Data Type'])
    # Feature Variance (for feature importance)
    feature_variance = dataset[numeric_cols].var()

    # Convert feature variance to DataFrame for easy table display
    feature_variance_df = pd.DataFrame({
        'Feature': feature_variance.index,
        'Variance': feature_variance.values
    })

    # Outlier Detection
    outlier_info = []

    for column in dataset.select_dtypes(include=['float64', 'int64']).columns:
        Q1 = dataset[column].quantile(0.25)
        Q3 = dataset[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = dataset[(dataset[column] < lower_bound) | (dataset[column] > upper_bound)][column]

        outlier_info.append({
            "Column": column,
            "Outlier Count": len(outliers),
            "Outlier Values": ", ".join(map(str, outliers.head(5).values)) if len(outliers) > 0 else "None"
        })

    outlier_df = pd.DataFrame(outlier_info)
    statistical_data = dataset.describe()
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=dataset[numeric_cols])
    # plt.xticks(rotation=90, ha='right', fontsize=12)
    # plt.tight_layout()
    plt.title("Boxplot of Numeric Columns (Outliers Shown as Dots)")
    plt.savefig("static/outliers")
    plt.close()
    # Dependent and Independent Variables Setup
    dependent_variable = None
    independent_variables = []

    if len(numeric_cols) <= 5:
        # Generate pairplot if there are 5 or fewer numeric columns
        sns.pairplot(dataset[numeric_cols])
        plt.savefig("static/pairplot.png")
        plt.close()
    else:
        # If there are more than 5 numeric columns, choose a subset of columns
        subset_cols = numeric_cols[:5]  # You can choose how many columns you want to plot (e.g., the first 5)
        sns.pairplot(dataset[subset_cols])
        plt.savefig("static/pairplot.png")
        plt.close()

    # Plot feature importance
    


    # Check for dependent variable and independent variables
    if len(numeric_cols) > 1:
        correlation_matrix = dataset[numeric_cols].corr()
        avg_corr = correlation_matrix.mean().abs().sort_values(ascending=False)
        if target_column and target_column in dataset.columns:
            dependent_variable = target_column
            independent_variables = [col for col in dataset.columns if col != target_column]
        independent_variables = list(set(numeric_cols) - {dependent_variable}) + categorical_cols
    else:
        return {"error": "Not enough numerical columns for prediction."}

    plt.figure(figsize=(10,6))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', cbar=True)
    plt.title("Correlation Heatmap")
    plt.savefig("static/heatmap")
    y = dataset[dependent_variable]  # Use the selected dependent variable


    
    
    

# Determine problem type based on selected model
    if selected_model == "linear_regression":
        model = LinearRegression()
        problem_type = "Regression"
    elif selected_model == "logistic_regression":
        model = LogisticRegression()
        problem_type = "Classification"
    elif selected_model == "svm":
        model = SVC(probability=True)
        problem_type = "Classification"
    elif selected_model == "naive_bayes":
        model = GaussianNB()
        problem_type = "Classification"
    elif selected_model == "decision_tree":
        model = DecisionTreeClassifier()
        problem_type = "Classification"
    elif selected_model == "random_forest":
        model = RandomForestClassifier()
        problem_type = "Classification"
    else:
        # Auto-detect if not specified
        if pd.api.types.is_numeric_dtype(y) and y.nunique() > 10:
            model = RandomForestRegressor()
            problem_type = "Regression"
        else:
            model = RandomForestClassifier()
            problem_type = "Classification"


    


    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        dataset[col] = le.fit_transform(dataset[col])
        label_encoders[col] = le


    x = dataset.drop(columns=[target_column])
    y = dataset[target_column]

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)

    # Train Model
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    except Exception as e:
        return {"error": f"Model training failed: {str(e)}"}
    

    model_results = {}
    models_to_test = {
        "Logistic Regression": LogisticRegression(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "Naive Bayes": GaussianNB(),
        "SVM": SVC(probability=True),
    }

    for name, test_model in models_to_test.items():
        try:
            test_model.fit(X_train, y_train)
            y_pred_test = test_model.predict(X_test)

            if problem_type == "Classification":
                accuracy = accuracy_score(y_test, y_pred_test)
                precision = precision_score(y_test, y_pred_test, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred_test, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred_test, average='weighted', zero_division=0)
                model_results[name] = {
                    "Accuracy": round(accuracy, 4),
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4),
                    "F1 Score": round(f1, 4)
                }
        except Exception as e:
            model_results[name] = {"Error": str(e)}


    import pickle  # At the top of your file

# Train Model
    try:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        
        # ✅ Save model to file
        UPLOAD_FOLDER = "uploads"  # or the path you used in your main app
        model_path = os.path.join(UPLOAD_FOLDER, "model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump((model, X_train.columns.tolist(), y_train.name), f)




    except Exception as e:
        return {"error": f"Model training failed: {str(e)}"}


    class_counts = y.value_counts()
    class_proportions = y.value_counts(normalize=True).rename("Proportion (%)") * 100
    class_distribution_df = pd.DataFrame({
        "Class": class_counts.index,
        "Count": class_counts.values,
        "Proportion (%)": class_proportions.round(2).values
    })

    if class_proportions.min() < 10:
        imbalance_warning = "⚠️ <strong>Class imbalance detected!</strong> One of the classes has less than 10% of the samples."

    insights = {
        "info": info,
        "columns" : columns,
        "description" : description,
        "dataset_dtypes" : dtype_html.to_html(index=False, classes="table table-bordered table-striped"),
        "missing_data": missing_df.to_html(classes="table table-bordered table-striped"),
        "numerical_cols" : numeric_cols,
        "categorical_cols" : categorical_cols,
        "feature_variance": feature_variance_df.to_html(index=False,classes="table table-bordered table-striped"),
        "outliers": outlier_df.to_html(index=False,classes="table table-bordered table-striped", border=1,justify="center",escape=False),
        "statistical_data": statistical_data.to_html(classes="table table-bordered table-striped"),
        "dependent_variable": dependent_variable,
        "independent_variables": independent_variables,
        "correlation": correlation_matrix.to_html(classes="table table-bordered table-striped", index=True),
        "problem_type" : problem_type,
        "class_distribution" : class_distribution_df.to_html(index=False, classes="table table-bordered table-striped"),

    }
    
    if problem_type == "Regression":
        plt.figure(figsize=(8, 5))
        sns.histplot(y, kde=True)
        plt.title("Target Variable Distribution")
        plt.xlabel(dependent_variable)
        plt.savefig("static/target_distribution")
        plt.close()
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        insights["metrics"] = {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2
        }
    else:
        labels = sorted(y.unique())
        if len(labels) <= 50:
            try:
                disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=labels, cmap='Blues')
                disp.plot(cmap='Blues')
                plt.title("Confusion Matrix")
                plt.savefig("static/confusion_matrix")
                plt.close()
            except ValueError as e:
                print("Confusion Matrix display error:", e)
        else:
            print("Too many labels to display clearly in confusion matrix.")
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        roc_auc = None  # Initialize

        if len(model.classes_) == 2:
            try:
                y_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, thresholds = roc_curve(y_test, y_proba)
                roc_auc = roc_auc_score(y_test, y_proba)

                plt.figure()
                plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
                plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curve')
                plt.legend()
                plt.savefig("static/roc_curve")
                plt.close()
            except Exception as e:
                print("ROC Curve error (binary):", e)
        else:
            try:
                y_proba = model.predict_proba(X_test)
                roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
                # Optional: Skip plotting ROC for multiclass due to complexity
                print("Multiclass ROC AUC calculated, but no plot shown.")
            except Exception as e:
                print("ROC AUC error (multiclass):", e)
        insights["metrics"] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC AUC": roc_auc
        }
        insights["model_comparison"] = pd.DataFrame(model_results).T.to_html(classes="table table-bordered")


    from sklearn.cluster import KMeans
    if len(numeric_cols) > 1:
        kmeans = KMeans(n_clusters=3, random_state=0)
        cluster_data = dataset[numeric_cols].copy()
        cluster_data['Cluster'] = kmeans.fit_predict(cluster_data)
        plt.figure(figsize=(8,6))
        sns.scatterplot(x=numeric_cols[0], y=numeric_cols[1], hue='Cluster', data=cluster_data, palette='Set2')
        plt.title("Clustering of Numeric Features")
        plt.savefig("static/clusters")
        plt.close()

    recommendations = []
    if len(missing_df[missing_df['Missing Values'] > 0]) > 0:
        recommendations.append("Consider handling missing values more thoroughly.")
    if outlier_df['Outlier Count'].astype(int).sum() > 0:
        recommendations.append("Check outlier columns — possible data entry errors.")
    if problem_type == "Classification" and class_proportions.min() < 10:
        recommendations.append("Apply SMOTE or class weighting due to imbalance.")
    insights["recommendations"] = recommendations

    
    return insights


