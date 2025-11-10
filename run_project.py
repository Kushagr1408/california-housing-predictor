import os
import pandas as pd
import numpy as np
import joblib
import time

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

TRAIN_DATA_FILE = "housing.csv"
NEW_INPUT_FILE = "input.csv"
OUTPUT_FILE = "output.csv"
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attribs, cat_attribs):
    
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])
    
    return full_pipeline

def run_training():
    
    print(f"Starting model training (as {MODEL_FILE} was not found)...")
    
    try:
        housing = pd.read_csv(TRAIN_DATA_FILE)
    except FileNotFoundError:
        print(f"Error: Training file '{TRAIN_DATA_FILE}' not found.")
        print(f"Please add {TRAIN_DATA_FILE} to the script's directory.")
        return

    housing['income_cat'] = pd.cut(housing["median_income"],
                                   bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
                                   labels=[1, 2, 3, 4, 5])
    
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        strat_test_set = housing.loc[test_index]
        # We don't need to save an input.csv here anymore
        strat_train_set = housing.loc[train_index]

    print("Created stratified test set.")

    housing_train = strat_train_set.drop(["median_house_value", "income_cat"], axis=1)
    housing_labels = strat_train_set["median_house_value"].copy()

    num_attribs = housing_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    
    housing_prepared = pipeline.fit_transform(housing_train)
    print("Preprocessing pipeline built and fitted to training data.")

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(housing_prepared, housing_labels)
    print("Model training complete.")

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print(f"Model saved to: {MODEL_FILE}")
    print(f"Pipeline saved to: {PIPELINE_FILE}")

def get_live_data_from_api():
    """
    THIS IS A MOCK FUNCTION.
    In a real project, you would replace this with a real API call,
    for example:
    
    import requests
    response = requests.get("http://api.your_live_data.com/get_housing")
    live_data_list = response.json()
    return live_data_list
    """
    print("Fetching live data from (mock) API...")
    time.sleep(1) # Simulate network delay
    
    # This is mock data, pretending to be a live feed.
    # It must have the same columns as your training data.
    mock_data_feed = [
        {"longitude": -122.23, "latitude": 37.88, "housing_median_age": 41.0, "total_rooms": 880.0, "total_bedrooms": 129.0, "population": 322.0, "households": 126.0, "median_income": 8.3252, "ocean_proximity": "NEAR BAY"},
        {"longitude": -118.45, "latitude": 34.25, "housing_median_age": 36.0, "total_rooms": 1453.0, "total_bedrooms": 270.0, "population": 808.0, "households": 275.0, "median_income": 4.3839, "ocean_proximity": "<1H OCEAN"},
        {"longitude": -121.56, "latitude": 39.01, "housing_median_age": 22.0, "total_rooms": 1891.0, "total_bedrooms": 340.0, "population": 1023.0, "households": 296.0, "median_income": 2.7303, "ocean_proximity": "INLAND"}
    ]
    
    return mock_data_feed


def run_inference():
    
    print(f"Loading saved model ({MODEL_FILE}) to run live predictions...")

    try:
        model = joblib.load(MODEL_FILE)
        pipeline = joblib.load(PIPELINE_FILE)
    except FileNotFoundError:
        print("Error: Model or pipeline file not found.")
        print("Please run the script once to train the model first.")
        return

    # 1. Get live data from the API
    live_data_list = get_live_data_from_api()
    
    if not live_data_list:
        print("No live data fetched. Exiting.")
        return
        
    # Convert live data into a DataFrame
    input_data = pd.DataFrame(live_data_list)
    
    # Save this new data to input.csv (optional, but good practice)
    input_data.to_csv(NEW_INPUT_FILE, index=False)
    print(f"Successfully fetched and saved {len(input_data)} new records to {NEW_INPUT_FILE}.")

    # 2. Transform and Predict
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)

    # 3. Save Results
    output_data = input_data.copy()
    output_data["predicted_median_house_value"] = predictions
    output_data.to_csv(OUTPUT_FILE, index=False)
    
    print(f"Predictions complete. Results saved to '{OUTPUT_FILE}'.")
    print("\n--- Live Predictions ---")
    print(output_data[["longitude", "latitude", "predicted_median_house_value"]])

if __name__ == "__main__":
    
    if not os.path.exists(MODEL_FILE):
        run_training()
    
    else:
        run_inference()