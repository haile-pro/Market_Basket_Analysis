import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# -------------------
# Streamlit UI
# -------------------
st.set_page_config(page_title="Market Basket Analysis", layout="wide")

st.title("🛒 Market Basket Analysis with Association Rules")
st.write("Compare **Apriori** and **FP-growth** on the Groceries dataset")

# -------------------
# Upload dataset
# -------------------
uploaded_file = st.file_uploader("Upload your groceries dataset (CSV)", type=["csv"])

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.subheader("Sample Data")
    st.write(data.head())

    # -------------------
    # Preprocessing
    # -------------------
    transactions = data.groupby(['Member_number'])['itemDescription'].apply(list).reset_index()
    te = TransactionEncoder()
    te_array = te.fit(transactions['itemDescription']).transform(transactions['itemDescription'])
    df = pd.DataFrame(te_array, columns=te.columns_)

    # -------------------
    # Parameters
    # -------------------
    min_support = st.slider("Minimum Support", 0.01, 0.5, 0.05, 0.01)
    min_confidence = st.slider("Minimum Confidence", 0.01, 1.0, 0.3, 0.01)

    algo = st.radio("Select Algorithm", ["Apriori", "FP-growth"])

    # -------------------
    # Frequent Itemsets
    # -------------------
    if algo == "Apriori":
        frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    else:
        frequent_itemsets = fpgrowth(df, min_support=min_support, use_colnames=True)

    st.subheader(f"{algo} - Frequent Itemsets")
    st.write(frequent_itemsets.sort_values("support", ascending=False).head(10))

    # -------------------
    # Association Rules
    # -------------------
    if not frequent_itemsets.empty:
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        st.subheader(f"{algo} - Association Rules")
        st.write(rules.sort_values("lift", ascending=False).head(10))

        # -------------------
        # Visualization: Top 10 Frequent Items
        # -------------------
        st.subheader("Top 10 Frequent Items")
        item_freq = df.sum().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=item_freq.values, y=item_freq.index, palette="viridis", ax=ax)
        ax.set_title("Top 10 Most Frequent Items")
        ax.set_xlabel("Frequency")
        ax.set_ylabel("Items")
        st.pyplot(fig)
