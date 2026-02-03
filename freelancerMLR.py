#import
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#data
pages = [5, 12, 3, 8, 15, 4, 10, 6, 20, 7,
              9, 2, 14, 5, 11, 3, 8, 18, 6, 13,
              4, 16, 7, 10, 2, 12, 5, 9, 15, 6]

deadline_days = [14, 7, 21, 5, 10, 18, 6, 12, 8, 15,
                      4, 25, 9, 11, 7, 20, 6, 5, 14, 8,
                      16, 6, 10, 4, 22, 7, 13, 5, 9, 11]

rate_inr = [8000, 22000, 5000, 18000, 28000, 6500, 19000, 10000, 35000, 11000,
                 20000, 3500, 25000, 9000, 21000, 5500, 17000, 38000, 9500, 24000,
                 7000, 32000, 13000, 23000, 4000, 22500, 8500, 19500, 29000, 11500]

#convert the data
x = np.array([pages, deadline_days]).T
y = np.array(rate_inr)

print("Input Features (x): ")
print("Pages | Deadline_days")
print(x)

#create a model
model = LinearRegression()
model.fit(x, y)

print(f"\n ------- What the model has Learned!-------")
print(f"Coefficients : {model.coef_.round(2)}")  #round off to 2 decimal places

print(f" -> Coefficient Pages Contributes : {model.coef_[0]:.2f} points per unit !" )
print(f" -> Coefficient Deadline days Contributes : {model.coef_[1]:.2f} points per unit !")
print(f"Intercept: {model.intercept_:.2f}")


#predict for new project
new_project = [[10, 2]]
predicted_rate = model.predict(new_project)

print("\n ---------- NEW PROJECT PREDICTIONS ----------")
print(f"\nPriya's Question:  For a 10-page website, 5-day deadline, what should i quote? ")
print(f"Recommended Rate: {predicted_rate[0]:,.0f}")

#visualize

fig, axis = plt.subplots(1, 2, figsize = (14, 4))
features = [pages, deadline_days]
names = [ ' Pages ', 'Deadline Days']
colors = ['red', 'green']

for i, (features, names, colors) in enumerate(zip(features, names, colors)):
    axis[i].scatter(features, rate_inr, color = colors, s = 100, alpha = 0.7)
    axis[i].set_xlabel(names, fontsize = 12)
    axis[i].set_ylabel('Rate in INR', fontsize = 12)
    axis[i].set_title(f"{names} VS Rate in INR", fontsize = 14)
    axis[i].grid(True, alpha = 0.3)

plt.suptitle('MLR Freelancer Rate Prediction', fontsize = 16, fontweight = 'bold')
plt.tight_layout()
plt.savefig('Freelancer.png', dpi = 10, bbox_inches = 'tight')
plt.show()
 
print("\n The Graph is saved!")
