import pandas as pd

# Load your dataset (change path if needed)
df = pd.read_csv(r"C:\Users\ravit\Downloads\dataset.csv")  # <-- Replace with actual filename

# Drop the target column (last column)
df_test = df.drop(df.columns[-1], axis=1)

# Save the test data (without target)
df_test.to_csv("uploads/test_data.csv", index=False)

print("✅ Test file saved as 'test_data.csv' without the target column.")
