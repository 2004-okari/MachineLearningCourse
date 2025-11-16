import pandas as pd
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer, make_column_selector
from tensorflow.keras import layers, callbacks
import sklearn


# Import wine data
red_wine = pd.read_csv("./cvs/red-wine.csv")
red_wine.head()
input_shape = red_wine.drop("quality", axis=1).shape[1]
print("Input shape:", input_shape)

# Define a simple deep learning model
model = keras.Sequential([
  layers.InputLayer(shape=[input_shape]),
  layers.Dense(units=1)
])

w, b = model.layers[0].get_weights()
print("Weights\n{}\n\nBias\n{}".format(w, b))



# Create dummy input with random values (100 samples, 11 features)
# x = red_wine.drop("quality", axis=1).to_numpy()[:100]
# y = model.predict(x)

# plt.figure(dpi=100)
# plt.plot(range(100), y, "k")
# plt.xlim(0, 99)
# plt.ylim(-1, 1)
# plt.title("Untrained model")
# plt.xlabel("Sample index")
# plt.ylabel("Target y")
# plt.show()


# Import concrete data
concrete = pd.read_csv("./cvs/concrete.csv")
concrete.head()
input_shape_two = concrete.drop("CompressiveStrength", axis=1).shape[1]
print("Input shape:", input_shape_two)

model_two = keras.Sequential([
  layers.InputLayer(shape=[input_shape_two]),
  # layers.Dense(units=512, activation='relu'),
  # Other activation functions can be 'elu', 'sigmoid', 'tanh', 'softmax', etc.
  layers.Dense(units=512),
  layers.Activation('relu'),
  layers.Dense(units=512),
  layers.Activation('relu'),
  layers.Dense(units=512),
  layers.Activation('relu'),
  layers.Dense(units=1)
])


# Create model for fuel efficiency data
fuel = pd.read_csv("./cvs/fuel.csv")
input_shape_three = fuel.drop("FE", axis=1).shape[1]
X = fuel.copy()
print("Input shape:", X.shape[1])
y = X.pop('FE')
print("Input shape:", X.shape[1])

preprocessor = make_column_transformer(
    (StandardScaler(),
      make_column_selector(dtype_include=np.number)),
    # Use the correct OneHotEncoder kwarg depending on sklearn version
    (OneHotEncoder(**({'sparse_output': False} if tuple(map(int, sklearn.__version__.split('.')[:2])) >= (1, 2) else {'sparse': False})),
      make_column_selector(dtype_include=object)),
)

X = preprocessor.fit_transform(X)
y = np.log(y) # log transform target instead of standardizing

input_shape = [X.shape[1]]
print("Input shape: {}".format(input_shape))

# Define a deep learning model, compile it, and train it
model_three = keras.Sequential([
  layers.InputLayer(shape=input_shape),  # use post-preprocessing input shape
  layers.Dense(units=128),
  layers.Activation('relu'),
  layers.Dense(units=128),
  layers.Activation('relu'),
  layers.Dense(units=64),
  layers.Activation('relu'),
  layers.Dense(units=1)
])

model_three.compile(
  optimizer="adam",
  loss="mse",
)

history = model_three.fit(
  X, y,
  validation_split=0.2,
  epochs=100,
  batch_size=32,
)

# Evaluation of the model 
history_df = pd.DataFrame(history.history)
history_df.loc[:, ['loss', 'val_loss']].plot()
plt.show()

# learning_rate = 0.05
# batch_size = 32
# num_examples = 256

# def animate_sgd(learning_rate, batch_size, num_examples, steps=50, true_w=3.0, true_b=2.0):
#     raise NotImplementedError

# animate_sgd(
#     learning_rate=learning_rate,
#     batch_size=batch_size,
#     num_examples=num_examples,
#     # You can also change these, if you like
#     steps=50, # total training steps (batches seen)
#     true_w=3.0, # the slope of the data
#     true_b=2.0, # the bias of the data
# )

