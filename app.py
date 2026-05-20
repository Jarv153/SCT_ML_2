import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans

# Title
st.title("🛍️ Mall Customer Segmentation")

st.markdown("""
Customer segmentation dashboard powered by the K-Means Clustering algorithm.  
Analyze customer behavior using annual income and spending patterns through interactive clustering visualization.
""")

# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Show Dataset
st.subheader("Customer Dataset")
show_full = st.checkbox("Show Full Dataset")

if show_full:
    st.write(df)
else:
    st.write(df.head())

# Select Features
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Sidebar
st.sidebar.header("Clustering Settings")

st.sidebar.info(
    "Use the slider below to change the number of customer clusters."
)

k = st.sidebar.slider(
    "Select Number of Clusters",
    min_value=1,
    max_value=10,
    value=5
)

# Train KMeans
kmeans = KMeans(n_clusters=k, random_state=42)

y_kmeans = kmeans.fit_predict(X)
df['Cluster'] = y_kmeans
cluster_counts = df['Cluster'].value_counts().sort_index()

# Show Selected K
st.subheader(f"K-Means Clustering with K = {k}")

# Display Cluster Output
plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(10,7))

scatter = ax.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=y_kmeans,
    cmap='rainbow',
    s=100
)

ax.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=350,
    c='white',
    marker='X',
    label='Centroids'
)

ax.set_title("Mall Customer Segmentation", fontsize=18)

ax.set_xlabel("Annual Income (k$)", fontsize=12)

ax.set_ylabel("Spending Score (1-100)", fontsize=12)

ax.legend()

ax.grid(alpha=0.3)

st.pyplot(fig)


st.subheader("Customers per Cluster")

fig2, ax2 = plt.subplots()

ax2.bar(cluster_counts.index, cluster_counts.values)

ax2.set_xlabel("Cluster")

ax2.set_ylabel("Number of Customers")

ax2.set_title("Cluster Distribution")

st.pyplot(fig2)


st.subheader("Clustered Dataset")

show_full_clustered = st.checkbox("Show Full Clustered Dataset")

if show_full_clustered:
    st.write(df)
else:
    st.write(df.head())

csv = df.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name='clustered_customers.csv',
    mime='text/csv'
)



st.markdown("---")
st.markdown("###### Made with ❤️ by Jarv")