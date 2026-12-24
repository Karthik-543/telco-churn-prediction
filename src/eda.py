import os
import matplotlib.pyplot as plt
import seaborn as sns
from data_prep import load_and_clean_data


os.makedirs("reports", exist_ok=True)
sns.set_theme(style="whitegrid")

df = load_and_clean_data("C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")

plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn", palette="Set2")
plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.legend(title="Churn", labels=["No (0)", "Yes (1)"])
plt.tight_layout()
plt.savefig("reports/churn_by_contract.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.kdeplot(data=df[df["Churn"] == 0], x="tenure", fill=True, label="Stayed (0)", color="teal")
sns.kdeplot(data=df[df["Churn"] == 1], x="tenure", fill=True, label="Churned (1)", color="coral")
plt.title("Tenure Distribution: Stayed vs Churned")
plt.xlabel("Tenure (Months)")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig("reports/churn_by_tenure.png")
plt.close()


plt.figure(figsize=(9, 5))
payment_churn = df.groupby("PaymentMethod")["Churn"].mean().sort_values(ascending=False) * 100
sns.barplot(x=payment_churn.values, y=payment_churn.index, palette="magma")
plt.title("Churn Rate (%) by Payment Method")
plt.xlabel("Churn Rate (%)")
plt.ylabel("Payment Method")
plt.tight_layout()
plt.savefig("reports/churn_by_payment.png")
plt.close()

plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", palette="Set2")
plt.title("Monthly Charges: Stayed (0) vs Churned (1)")
plt.xticks([0, 1], ["Stayed (0)", "Churned (1)"])
plt.ylabel("Monthly Charges ($)")
plt.tight_layout()
plt.savefig("reports/churn_by_monthly_charges.png")
plt.close()

print("EDA plots saved successfully to the 'reports/' folder!")