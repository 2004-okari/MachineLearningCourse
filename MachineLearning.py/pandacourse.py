import pandas as pd

winemag = pd.read_csv("./cvs/winemag-data-130k-v2.csv", index_col=0)

fruits = pd.DataFrame({
  "Apple": [30],
  "Banana": [21],
})
print(fruits)

fruit_sales= pd.DataFrame({
  "Apples": [35, 24],
  "Bananas": [21, 34],
}, index=["2017 Sales", "2018 Sales"])
print("\n", fruit_sales)

ingredients = pd.Series({
  "Flour": "4 Cups",
  "Milk": "1 Cup",
  "Eggs": "2 Large",
  "Spam": "1 Can"
}, name="Dinner")
print("\n", ingredients)

reviews = pd.DataFrame(winemag)
print("\n", reviews.head())

animals = pd.DataFrame({
  'Cows': [12, 20, 14, 17],
  'Sheep': [22, 19, 23, 25]
}, index=['April', 'May', 'June', 'July'])
print("\n", animals)

desc = reviews.description
first_description = desc.iloc[0]
first_row = reviews.iloc[0]
print("\n", first_description, "\n", first_row)

sample_reviews = reviews.iloc[[1, 2, 3, 5, 8]]
print("\n", sample_reviews.head())

df = reviews.loc[[0, 1, 10, 100], ['country', 'province', 'region_1', 'region_2']]
print("\n", df)

df = reviews.loc[0:199, ['country', 'variety']] # using iloc = reviews.iloc[0:100, ["country", "variety"]]
print("\n", df)

italian_wines = reviews.loc[reviews.country == "Italy"]
print("\n", italian_wines.head())

top_oceania_wines = reviews.loc[(reviews.country.isin(["Australia", "New Zealand"])) & (reviews.points >= 90)]
print("\n", top_oceania_wines.head())

median_points = reviews.points.median()
print(f"\n Median points: {median_points}")

countries = reviews.country.unique()
print(f"\n Countries: {countries}")

reviews_per_country = reviews.country.value_counts()
print("\nReviews per country:\n", reviews_per_country)

centered_price = reviews.price - reviews.price.mean()
print("\nCentered price:\n", centered_price)

bargain_idx = (reviews.points / reviews.price).idxmax()
bargain_wine = reviews.loc[bargain_idx, "title"]
print("\nBest bargain wine:", bargain_wine)

descriptor_counts = pd.Series({
    "tropical": reviews.description.str.contains("tropical", case=False).sum(),
    "fruity": reviews.description.str.contains("fruity", case=False).sum()
})
print("\nDescriptor counts:\n", descriptor_counts)

# Explanation: The lambda function below assigns star ratings based on the country and points. The axis parameter is set to 1 to apply the function row-wise.
star_ratings = reviews.apply(
    lambda row: 3 if row['country'] == "Canada" else (3 if row['points'] >= 95 else (2 if row['points'] >= 85 else 1)),
    axis=1
)
print("\nStar ratings:\n", star_ratings)

reviews_written = reviews.taster_twitter_handle.value_counts()
reviews_written.index.name = "taster_twitter_handle"
reviews_written.name = "reviews_written"

print("\nReviews written per taster:\n", reviews_written)

best_rating_per_price = reviews.groupby('price')['points'].max().sort_index()
print("\nBest rating per price:\n", best_rating_per_price)

price_extremes = reviews.groupby("variety")["price"].agg(['min', 'max'])
print("\nPrice extremes per variety:\n", price_extremes)

sorted_varieties = price_extremes.sort_values(['min', 'max'], ascending=[False, False])
print("\nSorted varieties by price:\n", sorted_varieties)

reviewer_mean_ratings= reviews.groupby("taster_name")["points"].mean()
print("\nMean ratings per reviewer:\n", reviewer_mean_ratings)
print(reviewer_mean_ratings.describe())

country_variety_counts = reviews.groupby(["country", "variety"]).size().sort_values(ascending=False)
print("\nCountry and variety counts (most common first):\n", country_variety_counts)

# points = reviews.points.to_string()
# print("\nPoints:\n", points)