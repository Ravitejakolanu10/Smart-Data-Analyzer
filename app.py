from flask import Flask, render_template, request, session, redirect, url_for,send_file
import pandas as pd
import os
from xhtml2pdf import pisa
from insights_engine import analyze_dataset
from visualizations import generate_custom_visuals
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go
app = Flask(__name__)
import pickle


# Set a secret key for Flask session
os.makedirs("static/plots", exist_ok=True)
app.secret_key = os.urandom(24)

target = None
model = None

# Set upload folder
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')  # Ensure folder is relative to the current working directory
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Ensure the uploads folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER) 

from datetime import datetime

@app.route("/", methods=["GET", "POST"])
def index():
    message = None
    history = session.get("history", [])

    if request.method == "POST":
        file = request.files["dataset"]
        if file:
            filename = file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            # Load file
            try:
                if filename.endswith(".csv"):
                    df = pd.read_csv(filepath, on_bad_lines='skip', delimiter=",")
                    filetype = "CSV"
                elif filename.endswith(".json"):
                    df = pd.read_json(filepath, lines=True)
                    filetype = "JSON"
                elif filename.endswith(".xlsx") or filename.endswith(".xls"):
                    df = pd.read_excel(filepath)
                    filetype = "Excel"
                else:
                    message = "❌ Unsupported file format."
                    return render_template("index.html", message=message, history=history)

                # Update session
                session["filename"] = filename
                history.append({
                    "filename": filename,
                    "filetype": filetype,
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })
                session["history"] = history

                preview = df.to_html(classes="table table-bordered table-striped")
                columns = df.columns.tolist()
                message = f"✅ Successfully uploaded {filename}"
                
                return render_template("index.html", preview=preview, filename=filename, df=df, columns=columns, message=message, history=history)

            except Exception as e:
                message = f"❌ Failed to load file: {e}"
                return render_template("index.html", message=message, history=history)

    return render_template("index.html", message=message, history=history)




@app.route("/predict_manual", methods=["POST"])
def predict_manual():
    filename = session.get("filename")
    if not filename:
        return redirect(url_for('index'))

    # Load model, feature names, and target name
    try:
        with open(os.path.join(app.config["UPLOAD_FOLDER"], "model.pkl"), "rb") as f:
            model, feature_names, target_name = pickle.load(f)
    except Exception as e:
        return f"❌ Failed to load model: {e}"

    # Collect only feature inputs
    input_values = []
    for col in feature_names:
        val = request.form.get(col)
        if val is None:
            return f"❌ Missing input for column: {col}"
        try:
            input_values.append(float(val))
        except ValueError:
            return f"❌ Invalid input for column: {col}. Please enter a number."

    # Make prediction
    try:
        input_df = pd.DataFrame([input_values], columns=feature_names)
        prediction = model.predict(input_df)[0]
        return f"🔮 Predicted {target_name}: <b>{prediction}</b>"
    except Exception as e:
        return f"❌ Prediction Error: {e}"


@app.route("/predict", methods=["POST"])
def predict():
    if "testfile" not in request.files:
        return "❌ No file uploaded"

    test_file = request.files["testfile"]
    if test_file.filename == "":
        return "❌ No selected file"

    try:
        # Read uploaded test CSV
        test_df = pd.read_csv(test_file)

        # Load model and required training features
        model_path = os.path.join(app.config["UPLOAD_FOLDER"], "model.pkl")
        with open(model_path, "rb") as f:
            model, feature_names, target_column = pickle.load(f)  # ✅ Unpack tuple
            
        # Ensure all required features are present
        if not all(col in test_df.columns for col in feature_names):
            return "❌ Test file is missing one or more required features."

        # Extract features in correct order
        input_df = test_df[feature_names]

        # Predict
        predictions = model.predict(input_df)

        # Add prediction column
        test_df[f"Predicted {target_column}"] = predictions

        # Save results
        result_path = os.path.join(app.config["UPLOAD_FOLDER"], "predicted_results.csv")
        test_df.to_csv(result_path, index=False)

        return send_file(result_path, as_attachment=True)

    except Exception as e:
        return f"❌ Prediction Error: {e}"







@app.route("/insights", methods=["POST"])
def show_insights():
    target_column = request.form.get("target")
    target = target_column
    session["target_column"] = target_column
    selected_model = request.form.get("model")
    model = selected_model
    filename = session.get("filename")

    if not filename:
        return redirect(url_for('index'))  # If no file uploaded, redirect to index

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    insights = analyze_dataset(filepath, target_column, selected_model)  # You can also modify this to accept target/model if needed

    auto_insights = generate_auto_insights(filepath)

    print(f"Target: {target_column}, Model: {selected_model}, File: {filename}")

    if "error" in insights:
        return insights["error"]

    return render_template("insights.html", **insights, target_column=target_column, selected_model=selected_model,auto_insights=auto_insights, )


from ydata_profiling import ProfileReport

def generate_auto_insights(filepath):
    df = pd.read_csv(filepath)
    # Create the report
    profile = ProfileReport(df, title="Dataset Profile", minimal=True, explorative=True)

    # Export to JSON (programmatic access)
    profile_json = profile.to_json()

    # OR save to HTML and read some lines if preferred
    html_report_path = "static/profile_report.html"
    profile.to_file(html_report_path)

    # Simple summary as placeholder
    auto_summary = (
        f"The dataset contains {df.shape[0]} rows and {df.shape[1]} columns. "
        f"Columns include: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}. "
        f"A detailed profiling report has been generated and can be accessed below."
    )

    return auto_summary



@app.route("/generate_pdf", methods=["POST"])
def generate_pdf():
    filename = session.get("filename")
    if not filename:
        return redirect(url_for('index'))

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    insights = analyze_dataset(filepath, target, model)

    if "error" in insights:
        return insights["error"]

    # Generate HTML content from insights
    html_content = render_template("insights.html", **insights)

    # Save as PDF
    pdf_path = os.path.join(app.config["UPLOAD_FOLDER"], "report.pdf")
    with open(pdf_path, "w+b") as pdf_file:
        pisa.CreatePDF(html_content, dest=pdf_file)

    return send_file(pdf_path, as_attachment=True)


@app.route("/custom_visuals", methods=["POST"])
def custom_visuals():
    filename = session.get("filename")
    if not filename:
        return redirect(url_for("index"))

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    result = generate_custom_visuals(filepath)
    if "error" in result:
        return result["error"]

    columns = result["columns"]
    return render_template("visualisations.html", columns=columns)

import uuid  

@app.route("/generate_plot", methods=["POST"])
def generate_plot():
    color = request.form.get("color", "blue")
    x_col = request.form.get("x_col")
    y_cols = request.form.getlist("y_col")
    plot_type = request.form.get("plot_type")
    row_filter = request.form.get("row_filter", "").lower()
    chart_title = request.form.get("chart_title")
    x_label = request.form.get("x_label")
    y_label = request.form.get("y_label")

    overlay = 'overlay' in request.form  # Checkbox handling

    if not x_col or not y_cols:
        return "X and Y columns are required."

    filename = session.get("filename")
    if not filename:
        return redirect(url_for("index"))

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    df = pd.read_csv(filepath, on_bad_lines='skip')

    # Normalize columns
    df.columns = df.columns.str.strip().str.lower().str.replace('.', '_')
    x_col = x_col.strip().lower().replace('.', '_')
    y_cols = [y.strip().lower().replace('.', '_') for y in y_cols]

    if row_filter:
        try:
            df = df.query(row_filter)
        except Exception as e:
            return f"Invalid row filter: {e}"

    for col in [x_col] + y_cols:
        if col not in df.columns:
            return f"Column '{col}' not found in dataset."

    fig = None

    if overlay and len(y_cols) > 1 and plot_type in ['line', 'bar', 'scatter']:
        fig = go.Figure()
        for y in y_cols:
            if plot_type == "line":
                fig.add_trace(go.Scatter(x=df[x_col], y=df[y], mode='lines', name=y))
            elif plot_type == "bar":
                fig.add_trace(go.Bar(x=df[x_col], y=df[y], name=y))
            elif plot_type == "scatter":
                fig.add_trace(go.Scatter(x=df[x_col], y=df[y], mode='markers', name=y))
        fig.update_layout(
        title=chart_title or f"{plot_type.title()} Overlay",
        xaxis_title=x_label or x_col,
        yaxis_title=y_label or " / ".join(y_cols),
        template="plotly_white"
    )
    elif not overlay or len(y_cols) == 1:
        y_col = y_cols[0]
        if plot_type == "bar":
            fig = px.bar(df, x=x_col, y=y_col, color_discrete_sequence=[color])
        elif plot_type == "line":
            fig = px.line(df, x=x_col, y=y_col, color_discrete_sequence=[color])
        elif plot_type == "scatter":
            fig = px.scatter(df, x=x_col, y=y_col, color_discrete_sequence=[color])
        elif plot_type == "hist":
            fig = px.histogram(df, x=x_col, color_discrete_sequence=[color])
        elif plot_type == "box":
            fig = px.box(df, y=y_col, color_discrete_sequence=[color])
        elif plot_type == "pie":
            counts = df[x_col].value_counts()
            pie_df = pd.DataFrame({x_col: counts.index, 'count': counts.values})
            fig = px.pie(pie_df, names=x_col, values='count', color_discrete_sequence=px.colors.sequential.RdBu)
        fig.update_layout(
        title=chart_title or f"{plot_type.title()} Chart",
        xaxis_title=x_label or x_col,
        yaxis_title=y_label or y_col,
        template="plotly_white"
    )
    else:
        return "Overlay is only supported for bar, line, or scatter plots."

    if not fig:
        return "Failed to generate plot."

    # Save HTML file
    unique_id = uuid.uuid4().hex
    plot_filename = f"{unique_id}.html"
    plot_path = os.path.join("static", "plots", plot_filename)
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    with open(plot_path, "w", encoding="utf-8") as f:
        f.write(pio.to_html(fig, full_html=False))

    # Track session
    session.setdefault("plot_files", []).append(plot_filename)
    session.modified = True

    columns = df.columns.tolist()
    return render_template("visualisations.html", columns=columns, plot_files=session["plot_files"])



@app.route("/clear_plots", methods=["POST"])
def clear_plots():
    # First, get the plot files list if it exists
    plot_files = session.get("plot_files", [])

    # Remove the actual files from static/plots
    for file in plot_files:
        try:
            os.remove(os.path.join("static", "plots", file))
        except Exception:
            pass

    # Clear session entries
    session.pop("plot_files", None)
    session.pop("plots", None)

    return redirect(url_for("custom_visuals"))


def analyze_dataset_audio(filepath):
    df = pd.read_csv(filepath)

    info = {
        "Total Rows": df.shape[0],
        "Total Columns": df.shape[1],
        "Columns": ", ".join(df.columns)
    }

    # Compute all other summaries
    description = (
    f"This dataset contains {df.shape[0]} rows and {df.shape[1]} columns. "
    f"The dependent variable is '{df.columns[-1]}'. "
    f"There are {len(df.select_dtypes(include='number').columns)} numerical columns and "
    f"{len(df.select_dtypes(include='object').columns)} categorical columns. "
    f"Some of the columns include: {', '.join(df.columns[:5])}. "
    # f"The dataset appears to be suitable for a {problem_type.lower()} problem."
)


    return {
        "info": info,
        "description": description,
        "numerical_cols": df.select_dtypes(include='number').columns.tolist(),
        "categorical_cols": df.select_dtypes(include='object').columns.tolist(),
        "independent_variables": df.columns[:-1].tolist(),
        "dependent_variable": df.columns[-1],
        "dataset_dtypes": df.dtypes.to_frame().to_html(classes="table"),
        "missing_data": df.isnull().sum().to_frame("Missing").to_html(classes="table"),
        "feature_variance": df.var(numeric_only=True).to_frame("Variance").to_html(classes="table"),
        "outliers": df.describe().to_html(classes="table"),
        "statistical_data": df.describe().to_html(classes="table"),
        "correlation": df.corr(numeric_only=True).to_html(classes="table"),
        "problem_type": "Classification" or "Regression",  # dynamically set
        "metrics": {
            "Accuracy": 0.89,
            "Precision": 0.86,
            "Recall": 0.84,
            "F1 Score": 0.85,
            "ROC AUC": 0.87,
            "MSE": 1.2,
            "RMSE": 1.1,
            "MAE": 0.9,
            "R2": 0.75,
        },
        "imbalance_warning": "<p>No major imbalance detected</p>",
    }


from gtts import gTTS

@app.route("/play_audio")
def play_audio():
    filename = session.get("filename")
    if not filename:
        return "No file uploaded", 400

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    insights = analyze_dataset_audio(filepath)

    summary_text = insights.get("description", "No summary available")
    
    tts = gTTS(text=summary_text, lang='en')
    audio_path = os.path.join(app.config["UPLOAD_FOLDER"], "summary.mp3")
    tts.save(audio_path)

    print("Generated summary for audio:", summary_text)
    return send_file(audio_path, mimetype="audio/mpeg")

if __name__ == "__main__":
    app.run(debug=True)
