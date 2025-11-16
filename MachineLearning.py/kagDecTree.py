import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


# Path of the file to read
iowa_file_path = './train.csv'

# Fill in the line below to read the file into a variable home_data
home_data = pd.read_csv(iowa_file_path)

# Call line below with no argument to check that you've loaded the data correctly
print(home_data.head())
# print(home_data.describe())

avg_lot_size = home_data.LotArea.mean()
# print(f"Average Lot Size: {avg_lot_size} sq ft")

newest_home_age = home_data.YearBuilt.max()
# print(f"Newest Home Age: {2024 - newest_home_age} years")

# Set the targets and features
X = home_data[["LotArea", "YearBuilt", "1stFlrSF", "2ndFlrSF", "FullBath", "BedroomAbvGr", "TotRmsAbvGrd"]]
y = home_data.SalePrice
# print(X.head())
# print(y.head())

# Specify and fit the model
iowa_model = DecisionTreeRegressor()
iowa_model.fit(X, y)

# Make predictions
predictions = iowa_model.predict(X)
# print(predictions)

# Improve the model by using a validation set to estimate the out-of-sample error
# Split the data into training and validation subsets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
iowa_model2 = DecisionTreeRegressor()
iowa_model2.fit(X_train, y_train)
predictions2 = iowa_model2.predict(X_test)
mae = mean_absolute_error(y_test, predictions2)

# print(f"Mean Absolute Error: {mae}")
# print(f"Predictions on validation set: {predictions2[:5]}")
# print(f"Actual values: {y_test.to_numpy()[:5]}")

# Function to calculate MAE for a given value of max_leaf_nodes
def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):
    model = DecisionTreeRegressor(max_leaf_nodes=max_leaf_nodes, random_state=42)
    model.fit(train_X, train_y)
    preds_val = model.predict(val_X)
    mae = mean_absolute_error(val_y, preds_val)
    return mae
  
max_leaf_nodes = [5, 50, 100, 300, 500, 700, 900]
mae_values = []
for max_leaf in max_leaf_nodes:
    my_mae = get_mae(max_leaf, X_train, X_test, y_train, y_test)
    mae_values.append(my_mae)
    # print(f"Max leaf nodes: {max_leaf}  \t Mean Absolute Error: {my_mae}")

best_tree_size = max_leaf_nodes[np.argmin(mae_values)]

# Create a model with the best tree size and fit it to the training data
final_model = DecisionTreeRegressor(max_leaf_nodes=best_tree_size, random_state=42)
final_model.fit(X_train, y_train)
final_predictions = final_model.predict(X_test)
final_mae = mean_absolute_error(y_test, final_predictions)
# print("/nFinal Model")
# print(final_predictions[:10])
# print(y_test.to_numpy()[:10])
# print(final_mae)

# Creating a Random Forest model
rf_model = RandomForestRegressor(n_estimators=9000, random_state=42) # You can set n_estimators (number of trees) if desired
# nestimators=100 p 25550
# nestimators=9000 p 21480
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_mae = mean_absolute_error(y_test, rf_predictions)
# print("/nRandom Forest Model")
# print(rf_predictions[:10])
# print(y_test.to_numpy()[:10])
# print(rf_mae)