import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import models,layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import sklearn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from scikeras.wrappers import KerasRegressor
from sklearn.model_selection import cross_val_score
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt




early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
#CHECKING DATA
df = pd.read_csv("housing.csv", sep='\s+', header=None) # as data is seperated by space adding sep and no header row to read in correct format
print(df.head())
print(df.columns)
print(df.describe())

#as this data dont have column names i searched for boston dataset and found exact column name - assigning
# CRIM -> crime rate  
# ZN  -> residential land zoned  
# INDUS -> non-retail business acres  
# CHAS-> charles river dummy variable  
# NOX -> nitric oxide concentration  
# RM -> average number of rooms  
# AGE -> proportion of old units  
# DIS -> distance to employment centers  
# RAD-> accessibility to highways  
# TAX -> property tax rate  
# PTRATIO-> pupil-teacher ratio  
# B-> proportion of black population  
# LSTAT -> percent lower status population  
# MEDV-> median house value  

df.columns = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE',
              'DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']

print(df.head())





X=df.drop('MEDV',axis=1).values
Y=df['MEDV'].values
print(X.shape, Y.shape)
#(506, 13) (506,) X 506 houses with 13 features Y to get actual price





def setup_model():
    model = Sequential()
    model.add(Input(shape=(13,)))
    model.add(Dense(64,activation='relu'))
    model.add(Dense(128,activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mean_squared_error',optimizer='adam') #MSEaverage of (predicted - actual)2 we are predicting continous number so used MSE
    return model





#normalizing data as each column has very wide range which will affect last result
#sklearn pipeline and kfold needs format of sklearn with .fit, .predict method but keras work differnt therefor using kerasregressor(as translator)

regressor = Pipeline([
    ('standardize',StandardScaler()),
    ('model', KerasRegressor(model=setup_model,epochs=50,batch_size=8,verbose=0,callbacks=[early_stop]))
])





kfold = KFold(n_splits=5, shuffle=True, random_state=42)
results= cross_val_score(regressor, X,Y,cv=kfold,scoring='neg_mean_squared_error')
print(f"MSE:{results.mean():.2f}, Std:{results.std():.2f}")





def single_layer_network(hidden_units=64):
    model = Sequential()
    model.add(Input(shape=(13,)))
    model.add(Dense(hidden_units,activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mean_squared_error',optimizer='adam') #MSEaverage of (predicted - actual)2 we are predicting continous number so used MSE
    return model
mse_values=[]
units=[32,64,128]
for layers in units:
    regressor1= Pipeline([
        ('standardize',StandardScaler()),
        ('model', KerasRegressor(model=single_layer_network,
                                 model__hidden_units=layers,epochs=50,batch_size=8,verbose=0,callbacks=[early_stop]))
    ])
    results= cross_val_score(regressor1, X,Y,cv=kfold,scoring='neg_mean_squared_error')
    mse = abs(results.mean())     
    mse_values.append(mse)#storing values for plots
    print(f"Hiddenunit={layers} ,MSE:{results.mean():.2f}, Std:{results.std():.2f}")

plt.figure()
plt.bar(units, mse_values)
plt.xlabel('Hidden Units')
plt.ylabel('MSE')
plt.title('MSE vs Hidden Units')
plt.show()



def arbitrary_network(hidden_units=64,num_layers=2):
    model=Sequential()
    model.add(Input(shape=(13,)))
    for layer in range(num_layers):
        model.add(Dense(hidden_units,activation='relu'))
    model.add(Dense(1))
    model.compile(loss='mean_squared_error',optimizer='adam')
    return model
    
depths = [1,2,3,4]
mse_depths = []
for num_layers in depths:
    regressor2= Pipeline([
        ('standardize', StandardScaler()),
        ('model',KerasRegressor( model=arbitrary_network,
                                model__hidden_units=62,
                                model__num_layers=num_layers,
                                epochs=50,batch_size=8,verbose=0, callbacks=[early_stop]))
    ])
    results = cross_val_score(regressor2, X, Y, cv=kfold, scoring='neg_mean_squared_error')
    mse = abs(results.mean())
    mse_depths.append(mse)
    print(f"Layers={num_layers} | MSE:{results.mean():.2f}, Std:{results.std():.2f}")
    

plt.figure()
plt.plot(depths, mse_depths, marker='o')
plt.xlabel('Depth')
plt.ylabel('MSE')
plt.title('Effect of Depth on MSE')
plt.show()





#EXTRA saving model for streamlit:)

# in training script, after all experiments:
import json
scaler = StandardScaler()
scaler.fit(X)
results_dict = {
    "units": {str(u): v for u, v in zip([32, 64, 128], mse_values)},
    "depths": {str(d): v for d, v in zip([1, 2, 3, 4], mse_depths)}
}

with open("results.json", "w") as f:
    json.dump(results_dict, f)

final_model = setup_model()
final_model.fit(scaler.fit_transform(X), Y, epochs=50, batch_size=8, verbose=0)
tf.keras.models.save_model(final_model, "boston_model.keras")
#ASSIGNMENT INSTRUCTION
# 1. Import all necessary libraries and load the dataset.DONE
# 2. Split the data into input (X) and (Y) variables.DONE
# 3. Define the model. Suggested model is formed by at least two fully connected hidden layers, in addition to the input and output layers. Make your best judgement for activation function and optimizer. For the sake of consistency and to compare against the expected output, use Mean Squared Error (MSE) for loss. DONE
# 4. Standardize the dataset for better performance. You can use scikit-learn's pipeline framework to perform standardization during the model evaluation process within each fold of the cross validation.DONE
# 5. Evaluate the model with k-fold cross validation. Print mean error (MSE) and standard deviation. Make your best judgement for k, number of epochs, and batch size.DONE
# 6. Now implement a fully connected neural network with a single hidden layer, and a ReLU nonlinearity. This should work for any number of units in the hidden layer and any sized input (but still just one output unit). How difficult was it to find an appropriate set of hidden units to solve this problem?DONE
# 7. Now, write more general code to handle a fully-connected network of arbitrary depth. This will be just like the network in Problem 6, but with more layers. Do some experiments to determine whether the depth of a network has any significant effect on how quickly your network can converge to a good solution.DONE