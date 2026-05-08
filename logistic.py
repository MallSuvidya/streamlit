import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(page_title="Logistic Regression Dashboard", layout="wide")

st.title("Logistic Regression Dashboard")

df = pd.read_csv("Cleaned_Social_Network_Ads.csv")

st.subheader("Original Dataset")
st.dataframe(df.head())

for column in df.columns:
    if df[column].dtype == object:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])

st.subheader("Processed Dataset")
st.dataframe(df.head())

target_column = st.selectbox(
    "Select Target Column",
    df.columns
)

X = df.drop(columns=[target_column])
y = df[target_column]

X = X.apply(pd.to_numeric)
y = pd.to_numeric(y)

test_size = st.slider(
    "Select Test Size",
    0.1,
    0.5,
    0.2
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
)

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Dataset Summary")
st.write(df.describe())

numeric_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns

#1. Age Distribution Histogram

st.subheader("Age Distribution")
fig, ax = plt.subplots(figsize=(8,4))
sns.histplot(df["Age"], bins=10, kde=True, ax=ax)
ax.set_title("Histogram of Age")
st.pyplot(fig)


# Gender vs Purchased

st.subheader("Gender vs Purchased")
fig, ax = plt.subplots(figsize=(8,4))
sns.countplot(x="Gender", hue="Purchased", data=pd.read_csv("Cleaned_Social_Network_Ads.csv"), ax=ax)
ax.set_title("Purchase Count by Gender")
st.pyplot(fig)

st.subheader("Age vs Estimated Salary Scatter Plot")

fig, ax = plt.subplots(figsize=(8,4))

# Scatter plot is the right choice for two numeric variables
sns.scatterplot(
    x="Age", 
    y="EstimatedSalary", 
    hue="Purchased",   # color points by purchase outcome
    data=pd.read_csv("Cleaned_Social_Network_Ads.csv"), 
    palette="coolwarm", 
    ax=ax
)

ax.set_title("Age vs Estimated Salary (Colored by Purchased)")
st.pyplot(fig)


# Load original dataset for charts
df_original = pd.read_csv("Cleaned_Social_Network_Ads.csv")

# Copy for processing (model training)
df = df_original.copy()

st.subheader("Estimated Salary Histogram")

df = pd.read_csv("Cleaned_Social_Network_Ads.csv")
st.bar_chart(df["EstimatedSalary"].value_counts().sort_index())


st.subheader("Age vs Estimated Salary Scatter Plot")

fig, ax = plt.subplots(figsize=(8,5))


st.subheader("Age vs Estimated Salary Scatter Plot")

st.scatter_chart(
    df_original,
    x="Age",                # must match column name exactly
    y="EstimatedSalary",
    color="Purchased"       # colors points by purchase outcome (0/1)
)



# st.boxplot(
#     x=df[box_col],
#     ax=ax2
# )

box_col = st.selectbox(
    "Select Column for Box Plot",
    df.columns,
    key="box"
)

st.subheader(f"Box Plot of {box_col}")

fig2, ax2 = plt.subplots(figsize=(8,4))
sns.boxplot(x=df[box_col], ax=ax2)   # use Seaborn boxplot
ax2.set_title(f"Box Plot of {box_col}")
st.pyplot(fig2)


ax2.set_title(f"Box Plot of {box_col}")

st.pyplot(fig2)

st.subheader("Scatter Plot")

x_axis = st.selectbox(
    "Select X-axis",
    numeric_cols,
    key="xaxis"
)

y_axis = st.selectbox(
    "Select Y-axis",
    numeric_cols,
    key="yaxis"
)

fig3, ax3 = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    x=df[x_axis],
    y=df[y_axis],
    hue=df[target_column],
    ax=ax3
)

ax3.set_title(f"{x_axis} vs {y_axis}")

st.pyplot(fig3)

st.subheader("Correlation Heatmap")

fig4, ax4 = plt.subplots(figsize=(10, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax4
)

st.pyplot(fig4)


st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred
)

st.text(report)

st.subheader("Actual vs Predicted Data")

comparison_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

st.dataframe(comparison_df.head(20))

st.subheader("Actual vs Predicted Graph")

fig7, ax7 = plt.subplots(figsize=(10, 5))

comparison_df.head(20).plot(
    kind='bar',
    ax=ax7
)

plt.xticks(rotation=0)

st.pyplot(fig7)

