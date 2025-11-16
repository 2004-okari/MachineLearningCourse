import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Print FIFA data
fifa_filepath = "./cvs/fifa.csv"
museum_filepath = "./cvs/museum_visitors.csv"
ign_filepath = "./cvs/ign_scores.csv"
fifa_data = pd.read_csv(fifa_filepath)
museum_data = pd.read_csv(museum_filepath)
ign_data = pd.read_csv(ign_filepath, index_col=0)

# print("FIFA Data:\n", fifa_data.head())
# print("Museum Data:\n", museum_data.head())
print("IGN Data:\n", ign_data.head())

# Data visualization with seaborn and matplotlib
# Figure 1
plt.figure(figsize=(16, 6))
sns.lineplot(data=fifa_data, marker='x')
plt.title("Average Goals per Match Over the Years in FIFA World Cup")
# plt.show()

print("\nMUSEUM Data:\n", museum_data.tail())
ca_museum_july18 = museum_data.loc[museum_data['Date'] == '2018-07-01', ['Chinese American Museum']]
avila_oct18 = museum_data.loc[museum_data['Date'] == '2018-10-01', ['Avila Adobe']]
# print("\nCalifornia Museum Visitors July 2018:\n", ca_museum_july18)
# print("\nAvila Adobe Museum Visitors October 2018:\n", avila_oct18)

# Figure 2
plt.figure(figsize=(16, 10))
sns.lineplot(data=museum_data, marker='o')
plt.title("Museum Visitors Over Time in Los Angeles")
plt.xlabel("Date")
plt.ylabel("Number of Visitors")
plt.xticks(rotation=45)
plt.grid()
# plt.show()

# Figure 3
plt.figure(figsize=(16, 6))
sns.lineplot(data=museum_data, x='Date', y='Avila Adobe', marker='o')
plt.title("Avila Adobe Museum Visitors Over Time")
plt.xlabel("Date")
plt.ylabel("Number of Visitors")
plt.xticks(rotation=45)
plt.grid(True)
# plt.show()

# Figure 4
high_score = ign_data['PC'].max()