import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/churn.csv")

sns.countplot(x="Churn", data=df)

plt.title("Customer Churn Distribution")

plt.show()