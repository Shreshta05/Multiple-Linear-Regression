# MLR - independent problem exploration - car price predictiongit 
# 1 import
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 2 data
data = {
    "age_years": [1, 3, 5, 2, 7, 4, 6, 3, 8, 2,
                  5, 1, 9, 4, 6, 7, 2, 10, 3, 5,
                  8, 1, 6, 4, 9, 2, 7, 3, 5, 1],

    "mileage_kkm": [15, 40, 60, 25, 80, 50, 70, 35, 90, 20,
                       55, 10, 95, 45, 65, 85, 22, 100, 38, 58,
                       88, 12, 72, 48, 92, 18, 82, 30, 52, 14],

    "engine_cc": [1200, 1500, 1800, 1300, 2000, 1600, 1900, 1500, 2200, 1300,
                  1700, 1100, 2300, 1600, 1850, 2100, 1400, 2400, 1500, 1750,
                  2200, 1100, 1900, 1550, 2300, 1350, 2050, 1450, 1700, 1150],

    "price_inr": [850000, 650000, 500000, 780000, 420000, 600000, 480000, 670000, 350000, 800000,
                  520000, 900000, 300000, 610000, 490000, 450000, 790000, 250000, 660000, 530000,
                  360000, 920000, 470000, 620000, 310000, 820000, 430000, 690000, 540000, 910000]
}

df = pd.DataFrame(data)

# 3 explore the data
print("First five rows of data: ")
print(df.head())
print("Basic Statistics: ")
print(df.describe())

# 4 visualize
fig, axis = plt.subplots(1, 3, figsize = (14, 4))

scatter1 = axis[0].scatter(df['age_years'], df['price_inr'], c = df['price_inr'], cmap = "coolwarm", s=100, alpha=0.7, edgecolors='white', linewidth=1.5)
axis[0].set_xlabel('Age of cars (in yrs)', fontsize=12, fontweight='bold')
axis[0].set_ylabel('Price (INR)', fontsize=12, fontweight='bold')
axis[0].set_title('Age vs Price', fontsize=14, fontweight='bold')
plt.colorbar(scatter1, ax=axis[0], label='Price Intensity')

scatter2 = axis[1].scatter(df['mileage_kkm'], df['price_inr'], c = df['price_inr'], cmap = "viridis", s=100, alpha=0.7, edgecolors='white', linewidth=1.5)
axis[1].set_xlabel('Mileage of cars (per 1000km)', fontsize=12, fontweight='bold')
axis[1].set_ylabel('Price (INR)', fontsize=12, fontweight='bold')
axis[1].set_title('Mileage vs Price', fontsize=14, fontweight='bold')
plt.colorbar(scatter2, ax=axis[1], label='Price Intensity')

scatter3 = axis[2].scatter(df['engine_cc'], df['price_inr'], c = df['price_inr'], cmap = "plasma", s=100, alpha=0.7, edgecolors='white', linewidth=1.5)
axis[2].set_xlabel('Engine Power(in cc)', fontsize=12, fontweight='bold')
axis[2].set_ylabel('Price (INR)', fontsize=12, fontweight='bold')
axis[2].set_title('Engine power(cc) vs Price', fontsize=14, fontweight='bold')
plt.colorbar(scatter3, ax=axis[2], label='Price Intensity')

plt.suptitle('Car Price Prediction', fontsize = 16, fontweight = 'bold')
plt.tight_layout()
plt.savefig('carpricepred.png', dpi = 10, bbox_inches = 'tight')
plt.show()

# 5 prepare data for training
X = df[['age_years', 'mileage_kkm', 'engine_cc']]
y = df['price_inr']

# 6 split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 7 model creation
model = LinearRegression()
model.fit(X_train, y_train)

# 8 check model parameters
print("\n Model Parameters : ")
print(f"  Coefficients : Age = {model.coef_[0]:.2f}, Mileage = {model.coef_[1]:.2f}, Engine = {model.coef_[2]:.2f}")

# 9 predictions on test data
y_pred = model.predict(X_test)

# 10 model accuracy
from sklearn.metrics import r2_score
score = r2_score(y_test, y_pred)
print (f"\n Model Accuracy (R2_Score) = {score:.2f}")

# 11 answer Kitty's question
new_car = [[4, 50, 1600]]
predicted_price = model.predict(new_car)
print(f" Kitty's Question : What is the SP of car of 4yrs old, gives 50k km mileage and engine is 1600cc ?")
print(f" The Predicted price is = {predicted_price[0]:.0f} INR")
