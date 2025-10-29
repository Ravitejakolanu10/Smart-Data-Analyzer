# visualizations.py
import pandas as pd

def generate_custom_visuals(file_path):
    try:
        # Load dataset based on file extension
        if file_path.endswith(".csv"):
            df = pd.read_csv(file_path, on_bad_lines='skip')
        elif file_path.endswith(".json"):
            df = pd.read_json(file_path, lines=True)
        elif file_path.endswith(".xlsx"):
            df = pd.read_excel(file_path)
        else:
            return {"error": "Unsupported file format"}

        # Get column names
        columns = df.columns.tolist()
        return {"columns": columns}

    except Exception as e:
        return {"error": str(e)}
