import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

st.set_page_config(page_title="Mall Customer Segmentation", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

data = load_data()

st.title("Mall Customer Segmentation using K-Means")
st.markdown(
    "Use the sidebar to choose clustering features, cluster count, and whether to display the elbow method. "
    "The visualization updates automatically when you change the inputs."
)

with st.sidebar:
    st.header("Controls")
    feature_options = [
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
    selected_features = st.multiselect(
        "Select features for clustering",
        feature_options,
        default=["Annual Income (k$)", "Spending Score (1-100)"]
    )
    n_clusters = st.slider("Number of clusters", 2, 10, 5)
    show_elbow = st.checkbox("Show Elbow Method", value=True)
    show_data = st.checkbox("Show dataset preview and summary", value=True)

if len(selected_features) < 2:
    st.warning("Select at least two features to perform clustering.")
else:
    feature_map = {
        "Age": "Age",
        "Annual Income (k$)": "Annual Income (k$)",
        "Spending Score (1-100)": "Spending Score (1-100)"
    }
    feature_columns = [feature_map[f] for f in selected_features]
    X = data[feature_columns].values

    if show_data:
        st.subheader("Dataset Preview")
        st.dataframe(data.head())
        st.subheader("Selected Feature Statistics")
        st.dataframe(data[feature_columns].describe())

    if show_elbow:
        with st.expander("Elbow Method WCSS", expanded=True):
            wcss = []
            for i in range(1, 11):
                kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42)
                kmeans.fit(X)
                wcss.append(kmeans.inertia_)

            fig, ax = plt.subplots()
            ax.plot(range(1, 11), wcss, marker="o", linestyle="-", color="#1f77b4")
            ax.set_title("Elbow Method")
            ax.set_xlabel("Number of clusters")
            ax.set_ylabel("WCSS")
            ax.grid(True, linestyle="--", alpha=0.5)
            st.pyplot(fig)

    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", random_state=42)
    cluster_labels = kmeans.fit_predict(X)
    data["Cluster"] = cluster_labels + 1

    st.subheader("Clustered Results")
    st.write(f"### Using features: {', '.join(feature_columns)}")

    if len(feature_columns) == 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        for cluster_id in range(n_clusters):
            cluster_points = X[cluster_labels == cluster_id]
            ax.scatter(
                cluster_points[:, 0],
                cluster_points[:, 1],
                label=f"Cluster {cluster_id + 1}",
                s=75,
                alpha=0.75
            )

        ax.scatter(
            kmeans.cluster_centers_[:, 0],
            kmeans.cluster_centers_[:, 1],
            s=220,
            c="black",
            marker="X",
            label="Centroids",
            edgecolors="white",
            linewidths=1.5
        )
        ax.set_xlabel(feature_columns[0])
        ax.set_ylabel(feature_columns[1])
        ax.set_title("Customer Segmentation")
        ax.legend(loc="best", fontsize="small")
        ax.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig)
    else:
        st.info("Scatter plot is shown only when exactly two features are selected.")

    st.write("### Cluster distribution")
    st.bar_chart(data["Cluster"].value_counts().sort_index())

    st.write("### Cluster centers")
    center_df = pd.DataFrame(kmeans.cluster_centers_, columns=feature_columns)
    center_df.index = [f"Cluster {i + 1}" for i in range(n_clusters)]
    st.dataframe(center_df)
