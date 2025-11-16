import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)  # Used to read a CSV file from a URL
print(df.to_string())  
# To string is used to display the entire DataFrame, If you used it as df = df.to_string() it would convert the DataFrame to a string object
# and you will not be able to clean numerical values as they will be converted to NaN


# Handle missing values
df.fillna({
    "Age": df["Age"].median(),
    "Embarked": df["Embarked"].mode()[0]
}, inplace=True)

# Drop unnecessary columns
df.drop(columns=["Cabin", "Ticket"], inplace=True)
print(df.head(10).to_string())

# Statistics with numpy
age_arr = df["Age"].to_numpy()
fare_arr = df["Fare"].to_numpy()
print(f"Mean Age: {np.mean(age_arr)}")
print(f"Mean Fare: {np.mean(fare_arr)}")
print(f"Median Age: {np.median(age_arr)}")
print(f"Median Fare: {np.median(fare_arr)}")
print(f"Standard Deviation Age: {np.std(age_arr)}")
print(f"Standard Deviation Fare: {np.std(fare_arr)}")
print(f"Variance Age: {np.var(age_arr)}")
print(f"Variance Fare: {np.var(fare_arr)}")
print(f"25th Percentile Age: {np.percentile(age_arr, 25)}")
print(f"25th Percentile Fare: {np.percentile(fare_arr, 25)}")
print(f"Max Age: {np.max(age_arr)}")
print(f"Max Fare: {np.max(fare_arr)}")
print(f"Min Age: {np.min(age_arr)}")
print(f"Min Fare: {np.min(fare_arr)}")

# Data visualization with matplotlib and seaborn
ydata = df["Age"].to_numpy()
xdata = df["Fare"].to_numpy()

plt.plot(xdata, ydata)
# plt.scatter(xdata, ydata)
# plt.bar(xdata, ydata)
# plt.hist(ydata, bins=20)
# plt.boxplot(ydata)
plt.xlabel('Fare')
plt.ylabel('Age')
plt.grid()
plt.title('Scatter plot of Age vs Fare')
plt.show()


 