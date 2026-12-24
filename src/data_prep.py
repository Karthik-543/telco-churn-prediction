import pandas as pd

def load_and_clean_data(filepath:str)-> pd.DataFrame:
    df=pd.read_csv(filepath)
    if "customerID" in df.columns:
        df=df.drop(columns=["customerID"])
    df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
    df["TotalCharges"]=df["TotalCharges"].fillna(0)

    df["Churn"]=df["Churn"].map({"Yes":1,"No":0})

    df["SeniorCitizen"]=df["SeniorCitizen"].map({1:"Yes",0:"No"})

    return df
if __name__=="__main__":
    df=load_and_clean_data("C:/Users/karth_bet6yd4/Desktop/telco-churn-prediction/data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print("Shape",df.shape)
    print("\nMissing values:\n",df.isnull().sum().sum())
    print("\nChurn distribution (%):\n",(df["Churn"].value_counts(normalize=True)*100),round(2))
