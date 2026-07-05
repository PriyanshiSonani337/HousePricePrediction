import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load dataset
df = pd.read_csv("Housing.csv")

# Select features
x = df[['area', 'bedrooms', 'bathrooms', 'stores', 'parking']]

# Target variable
y = df['price']

# split dataset
x_train, X_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42
    
)

# train_model
model = LinearRegression()
model.fit(x_train, y_train)

# save model
joblib.dump(model,'model.pkl')
print("model train successfully")
