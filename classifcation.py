	# %% [markdown]
# 1) import libraries & load dataset

# %%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# %%
df = pd.read_csv('loan_approval_dataset.csv')
df.info()

# %% [markdown]
# 2) data preprocessing

# %%
for i in df:
    print(i)

# %%
df = df[[" no_of_dependents", " income_annum", " loan_amount"," loan_term"," cibil_score", " loan_status"]]
df.info()

# %%
df[" loan_status"].value_counts()

# %%
df[ " loan_status"] = df[" loan_status"].str.strip().str.lower()

# %%
df[" loan_status"].value_counts()

# %%
df[ " loan_status"] = df[" loan_status"].map({"approved": 1, "rejected": 0})

# %%
df[" loan_status"].value_counts()

# %%
df.info()

# %% [markdown]
# 3) Train Test Split
# 

# %%
X = df[[" no_of_dependents", " income_annum", " loan_amount"," loan_term"," cibil_score"]]      
Y = df[" loan_status"]  

# %%
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=67)

# %%
X_train

# %%
scaler = StandardScaler()

# %%
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# %% [markdown]
# 4. Train Model

# %%
model = LogisticRegression()
model.fit(X_train, Y_train)

# %% [markdown]
# 5. Test Model

# %%
y_pred = model.predict(X_test)

# %% [markdown]
# 6. Evaluation

# %%
accuracy = accuracy_score(Y_test, y_pred)

# %%
accuracy

# %% [markdown]
# 7) Prediction on New Data

# %%
new_applicant = pd.DataFrame(
   [{ " no_of_dependents": 2,
        " income_annum": 5000000,
        " loan_amount": 50000000,
        " loan_term": 48,
        " cibil_score": 900}])

# %%
new_applicant.info()

# %%
new_applicant = scaler.transform(new_applicant)

# %%
result = model.predict(new_applicant)

# %%
probability = model.predict_proba(new_applicant)

# %%
print("result")

# %%
print("probability")

# %%



