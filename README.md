Markdown

# California Housing Price Predictor

This project is a machine learning model that predicts the median house value for districts in California, based on the 1990 census data.

## How to Use

### 1. Prerequisites

Make sure you have Python 3 and `pip` installed. You will need the libraries listed in the `requirements.txt` file.

To install them, run:
```sh
pip install -r requirements.txt
2. Train the Model (First-Time Run)
To train the model, simply run the script from your terminal:

Bash

python run_project.py
This will:

Load the housing.csv dataset.

Train the RandomForestRegressor model.

Save the trained model as model.pkl and the data pipeline as pipeline.pkl.

3. Run Live Predictions (Future Runs)
Run the exact same command again:

Bash

python run_project.py
The script will see the saved .pkl files and will automatically:

Load the trained model and pipeline.

Call the (mock) get_live_data_from_api function.

Save the new predictions to output.csv.
