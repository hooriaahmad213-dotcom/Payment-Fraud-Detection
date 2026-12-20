
import numpy as np
from sklearn.linear_model import LogisticRegression

# Step 1: Training payment data
payments = [
    [12, 2, 0],
    [13, 13, 0],
    [110, 20, 1],
    [10, 4, 0],
    [78, 22, 1],
    [34, 19, 1]
]

# Step 2: Labels (0 = Normal, 1 = Fraud)
isfraud = [0, 0, 1, 0, 1, 1]

# Step 3: Train model
model = LogisticRegression()
model.fit(payments, isfraud)

# Step 4: Test new payments
newpay = [
    [110, 22, 1],
    [12, 2, 0]
]

ynew = model.predict(newpay)
proba = model.predict_proba(newpay)[:, 1]

# Step 5: Display predictions
for payment, prediction, probability in zip(newpay, ynew, proba):

    label = "FRAUD" if prediction == 1 else "OK"

    amount, hour, abroad = payment

    print(
        f"Rs {amount}k at {hour}:00, "
        f"abroad={abroad} -> {label} "
        f"(fraud proba {probability:.2f})"
    )
