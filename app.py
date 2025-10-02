"""
Streamlit Agglomerative Clustering Dashboard
-------------------------------------------
Run locally:
  1) pip install -r requirements.txt  (see list below)
  2) streamlit run app.py

Minimal requirements (pin loosely for stability):
  streamlit>=1.36
  scikit-learn>=1.3
  scipy>=1.10
  pandas>=2.0
  numpy>=1.24
  matplotlib>=3.8
  plotly>=5.20

If you can't use requirements.txt, install manually:
  pip install streamlit scikit-learn scipy pandas numpy matplotlib plotly

References (shown in-app as well):
  - Scikit-learn AgglomerativeClustering: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html
  - Clustering overview (sklearn): https://scikit-learn.org/stable/modules/clustering.html
  - Dendrogram basics (SciPy): https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html
  - Silhouette score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
  - Davies–Bouldin: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html
  - Calinski–Harabasz: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.calinski_harabasz_score.html
"""

import io
import math
import textwrap
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
import plotly.express as px

# ---------------------------
# App Config
# ---------------------------
st.set_page_config(
    page_title="Agglomerative Clustering Lab",
    layout="wide",
)

# Constants for upload restrictions
MAX_FILE_MB = 5
MAX_ROWS = 10000
MAX_COLS = 50

# Sampling caps for heavy visuals
DENDRO_MAX_SAMPLES = 2000
SPECTRAL_MAX_SAMPLES = 800  # spectral clustering can be heavy

# ---------------------------
# Utility Functions
# ---------------------------

def _human_readable_bytes(n: int) -> str:
    units = ["B","KB","MB","GB","TB"]
    size = float(n)
    for u in units:
        if size < 1024:
            return f"{size:.1f} {u}"
        size /= 1024
    return f"{size:.1f} PB"


def validate_dataset(uploaded) -> Tuple[Optional[pd.DataFrame], List[str]]:
    """Validate uploaded CSV and return (df, errors)."""
    errors = []
    if uploaded is None:
        return None, []

    # size check
    size_bytes = getattr(uploaded, "size", None)
    if size_bytes is not None and size_bytes > MAX_FILE_MB * 1024 * 1024:
        errors.append(
            f"File too large: {_human_readable_bytes(size_bytes)} (limit {MAX_FILE_MB} MB)."
        )
        return None, errors

    # load CSV
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        errors.append(f"Failed to read CSV: {e}")
        return None, errors

    # basic shape checks
    if df.shape[0] > MAX_ROWS:
        errors.append(f"Too many rows: {df.shape[0]} (limit {MAX_ROWS}).")
    if df.shape[1] > MAX_COLS:
        errors.append(f"Too many columns: {df.shape[1]} (limit {MAX_COLS}).")

    # "Supervised" heuristic: disallow clear label columns
    label_like_names = {"target","label","class","y","response","outcome"}
    found_label_cols = [c for c in df.columns if str(c).strip().lower() in label_like_names]

    # Also consider categorical small-cardinality columns as likely labels
    n = len(df)
    small_cardinality_cols = []
    for c in df.columns:
        nunique = df[c].nunique(dropna=True)
        if nunique <= max(20, int(0.02*n)):
            # avoid flagging pure numeric IDs with huge range
            if not pd.api.types.is_float_dtype(df[c]) and not pd.api.types.is_integer_dtype(df[c]):
                small_cardinality_cols.append(c)

    likely_supervised = found_label_cols or small_cardinality_cols

    if found_label_cols:
        errors.append(
            "Dataset appears to contain label/target columns: " + ", ".join(found_label_cols)
        )
    if small_cardinality_cols:
        errors.append(
            "Dataset seems to include categorical columns with very few unique values (possible labels): "
            + ", ".join(map(str, small_cardinality_cols[:5]))
            + (" ..." if len(small_cardinality_cols) > 5 else "")
        )
        errors.append("Please upload purely unsupervised feature data (no ground-truth labels).")

    return (None if errors else df), errors


def describe_restrictions():
    st.markdown(
        """
        **Upload restrictions**
        - Only CSV files (no labels/targets). We reject common label names (e.g., `target`, `label`, `class`, `y`).
        - Avoid supervised data: low-cardinality categorical columns are flagged.
        - Size ≤ **5 MB**; ≤ **10,000 rows**; ≤ **50 columns**.
        - Mixed dtypes are okay — we'll auto-select numeric features. Consider one-hot encoding offline if needed.
        """
    )


def pick_numeric_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[str]]:
    """Select numeric columns, scale, return (df_num, X_scaled, used_cols, dropped_cols)."""
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    dropped = [c for c in df.columns if c not in num_cols]
    if len(num_cols) == 0:
        raise ValueError("No numeric columns found. Please upload numeric features.")

    df_num = df[num_cols].copy()

    # Impute simple (median) for safety
    for c in num_cols:
        if df_num[c].isna().any():
            df_num[c] = df_num[c].fillna(df_num[c].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_num.values)
    return df_num, X_scaled, num_cols, dropped


def pca_project(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(X)


def cluster_and_scores(labels: np.ndarray, X: np.ndarray) -> Dict[str, float]:
    # Some metrics undefined for 1 cluster or too small samples
    metrics = {}
    n_clusters = len(np.unique(labels))
    if n_clusters <= 1 or X.shape[0] < 5:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    try:
        metrics["silhouette"] = float(silhouette_score(X, labels))
    except Exception:
        metrics["silhouette"] = np.nan
    try:
        metrics["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    except Exception:
        metrics["davies_bouldin"] = np.nan
    try:
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    except Exception:
        metrics["calinski_harabasz"] = np.nan
    return metrics


def run_agglomerative(X: np.ndarray, n_clusters: int, linkage_method: str, metric: str) -> np.ndarray:
    # sklearn API changed "affinity"->"metric"; try new first, fallback to old
    try:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method, metric=metric)
    except TypeError:
        # Older sklearn
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method, affinity=metric)
    labels = model.fit_predict(X)
    return labels


def make_dendrogram(X: np.ndarray, method: str, metric: str):
    # Downsample for dendrogram if needed
    X_plot = X
    if X.shape[0] > DENDRO_MAX_SAMPLES:
        idx = np.random.RandomState(42).choice(X.shape[0], DENDRO_MAX_SAMPLES, replace=False)
        X_plot = X[idx]
    # SciPy linkage requires condensed distance for some metrics; let linkage handle pairs
    Z = linkage(X_plot, method=method, metric=metric)
    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(Z, no_labels=True, color_threshold=None, ax=ax)
    ax.set_title("Dendrogram (sampled)")
    st.pyplot(fig, clear_figure=True)


def generate_synthetic(name: str, n_samples: int, noise: float, random_state: int = 42) -> pd.DataFrame:
    from sklearn.datasets import make_blobs, make_moons, make_circles

    if name == "blobs":
        X, _ = make_blobs(n_samples=n_samples, centers=4, cluster_std=1.2, random_state=random_state)
    elif name == "moons":
        X, _ = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    elif name == "circles":
        X, _ = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=random_state)
    else:
        X, _ = make_blobs(n_samples=n_samples, centers=3, cluster_std=1.0, random_state=random_state)
    df = pd.DataFrame(X, columns=["x1","x2"])
    return df


# ---------------------------
# Sidebar Controls
# ---------------------------
st.sidebar.header("Data Source")
choice = st.sidebar.radio(
    "Choose an option:",
    ("Upload your dataset (CSV)", "Try our dataset"),
)

if choice == "Upload your dataset (CSV)":
    uploaded = st.sidebar.file_uploader("Upload CSV (unsupervised features only)", type=["csv"], accept_multiple_files=False)
    describe_restrictions()
    df, errors = validate_dataset(uploaded)
    if errors:
        with st.sidebar.expander("Upload issues", expanded=True):
            for e in errors:
                st.error(e)
else:
    with st.sidebar.expander("Synthetic dataset options", expanded=True):
        synth_type = st.selectbox("Shape", ["blobs","moons","circles"], index=0)
        synth_n = st.slider("Samples", min_value=200, max_value=5000, value=800, step=100)
        synth_noise = st.slider("Noise (moons/circles)", 0.0, 0.3, 0.05, 0.01)
    df = generate_synthetic(synth_type, synth_n, synth_noise)

# ---------------------------
# Preprocess
# ---------------------------
if df is not None:
    try:
        df_num, X_scaled, used_cols, dropped_cols = pick_numeric_matrix(df)
        with st.sidebar.expander("Feature selection", expanded=False):
            st.caption("Using numeric columns only:")
            st.code(", ".join(map(str, used_cols)) or "(none)")
            if dropped_cols:
                st.caption("Dropped non-numeric:")
                st.code(", ".join(map(str, dropped_cols)))
    except Exception as e:
        st.error(f"Preprocessing failed: {e}")
        df_num, X_scaled = None, None

# ---------------------------
# Agglomerative Controls
# ---------------------------
st.sidebar.header("Agglomerative Clustering")
linkage_method = st.sidebar.selectbox("Linkage", ["ward","average","complete","single"], index=0,
    help="'ward' requires Euclidean distance; others allow different metrics.")

metric_options = ["euclidean","l1","l2","manhattan","cosine"]
if linkage_method == "ward":
    metric = "euclidean"
    st.sidebar.caption("Metric fixed to Euclidean for Ward linkage.")
else:
    metric = st.sidebar.selectbox("Distance metric", metric_options, index=0)

n_clusters = st.sidebar.slider("Number of clusters (k)", min_value=2, max_value=15, value=4)

# ---------------------------
# Layout Tabs
# ---------------------------
st.title("Agglomerative Clustering Lab")

if df is None:
    st.info("Provide data via the sidebar to begin.")
    st.stop()

TabIntro, TabAgglo, TabCompare, TabData, TabRefs = st.tabs([
    "Overview",
    "Agglomerative Results",
    "Compare Algorithms",
    "Data Preview",
    "About & References",
])

with TabIntro:
    st.markdown(
        """
        This dashboard lets you run **Agglomerative (Hierarchical) Clustering** on your own data (with restrictions)
        or on built-in synthetic datasets. You can:
        - Inspect a **2D projection** (PCA) with colored cluster assignments.
        - View a **dendrogram** (sampled) to understand the hierarchy.
        - Compare against **KMeans, DBSCAN, Spectral,** and **Gaussian Mixture** using internal metrics.

        ⚠️ **No supervised labels.** We block likely label columns to keep this an unsupervised workflow.
        """
    )

with TabAgglo:
    st.subheader("Run Agglomerative Clustering")
    if X_scaled is None:
        st.warning("No usable numeric features.")
    else:
        labels = run_agglomerative(X_scaled, n_clusters=n_clusters, linkage_method=linkage_method, metric=metric)
        metrics = cluster_and_scores(labels, X_scaled)

        # PCA projection
        proj2d = pca_project(X_scaled, 2)
        fig_scatter = px.scatter(
            x=proj2d[:,0], y=proj2d[:,1], color=labels.astype(str),
            labels={"x":"PC1","y":"PC2","color":"cluster"},
            title="PCA Projection (colored by Agglomerative labels)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Metrics
        st.markdown("**Internal validation metrics**")
        mtab = pd.DataFrame([
            {"metric":"silhouette (higher=better)", "value": metrics.get("silhouette")},
            {"metric":"davies_bouldin (lower=better)", "value": metrics.get("davies_bouldin")},
            {"metric":"calinski_harabasz (higher=better)", "value": metrics.get("calinski_harabasz")},
        ])
        st.dataframe(mtab, use_container_width=True)

        # Dendrogram
        with st.expander("Show dendrogram (sampled)"):
            try:
                make_dendrogram(X_scaled, method=linkage_method, metric=metric if linkage_method != "ward" else "euclidean")
                st.caption("For readability we sample up to %d points." % DENDRO_MAX_SAMPLES)
            except Exception as e:
                st.error(f"Dendrogram failed: {e}")

with TabCompare:
    st.subheader("Compare Clustering Algorithms")
    if X_scaled is None:
        st.warning("No usable numeric features.")
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            k_k = st.number_input("KMeans: k", min_value=2, max_value=15, value=min(6, n_clusters))
        with col2:
            db_eps = st.number_input("DBSCAN: eps", min_value=0.01, max_value=10.0, value=0.5, step=0.05)
        with col3:
            db_min = st.number_input("DBSCAN: min_samples", min_value=3, max_value=50, value=5, step=1)

        # Optional Spectral (may be heavy)
        spectral_on = st.checkbox("Enable Spectral Clustering (may be slow on large n)", value=(X_scaled.shape[0] <= SPECTRAL_MAX_SAMPLES))
        gmm_on = st.checkbox("Enable Gaussian Mixture (soft clustering)", value=True)

        results = []

        # Agglomerative baseline (same as current settings)
        try:
            lab_ag = run_agglomerative(X_scaled, n_clusters=n_clusters, linkage_method=linkage_method, metric=metric)
            res_ag = cluster_and_scores(lab_ag, X_scaled)
            results.append({"algorithm":"Agglomerative", **res_ag, "n_clusters": int(len(np.unique(lab_ag)))})
        except Exception as e:
            st.error(f"Agglomerative error: {e}")

        # KMeans
        try:
            km = KMeans(n_clusters=int(k_k), n_init="auto", random_state=42)
            lab_km = km.fit_predict(X_scaled)
            res_km = cluster_and_scores(lab_km, X_scaled)
            results.append({"algorithm":"KMeans", **res_km, "n_clusters": int(len(np.unique(lab_km)))})
        except Exception as e:
            st.error(f"KMeans error: {e}")

        # DBSCAN
        try:
            db = DBSCAN(eps=float(db_eps), min_samples=int(db_min))
            lab_db = db.fit_predict(X_scaled)
            # treat noise (-1) as its own cluster for n_clusters count
            results.append({
                "algorithm":"DBSCAN",
                **cluster_and_scores(lab_db, X_scaled),
                "n_clusters": int(len(np.unique(lab_db)))
            })
        except Exception as e:
            st.error(f"DBSCAN error: {e}")

        # Spectral
        if spectral_on:
            try:
                if X_scaled.shape[0] > SPECTRAL_MAX_SAMPLES:
                    st.info(f"Sampling to {SPECTRAL_MAX_SAMPLES} rows for Spectral to keep it responsive.")
                    idx = np.random.RandomState(42).choice(X_scaled.shape[0], SPECTRAL_MAX_SAMPLES, replace=False)
                    X_spec = X_scaled[idx]
                else:
                    X_spec = X_scaled
                sp = SpectralClustering(n_clusters=int(k_k), assign_labels="kmeans", random_state=42, affinity="nearest_neighbors")
                lab_sp = sp.fit_predict(X_spec)
                res_sp = cluster_and_scores(lab_sp, X_spec)
                results.append({"algorithm":"Spectral", **res_sp, "n_clusters": int(len(np.unique(lab_sp)))})
            except Exception as e:
                st.error(f"Spectral error: {e}")

        # Gaussian Mixture
        if gmm_on:
            try:
                gm = GaussianMixture(n_components=int(k_k), random_state=42)
                lab_gm = gm.fit_predict(X_scaled)
                results.append({"algorithm":"GaussianMixture", **cluster_and_scores(lab_gm, X_scaled), "n_clusters": int(len(np.unique(lab_gm)))})
            except Exception as e:
                st.error(f"GaussianMixture error: {e}")

        if results:
            dfres = pd.DataFrame(results)
            st.dataframe(dfres.set_index("algorithm"), use_container_width=True)

            # Winner rationale
            if dfres["silhouette"].notna().any():
                winner = dfres.sort_values("silhouette", ascending=False).iloc[0]
                st.success(f"Top by silhouette: {winner['algorithm']} (silhouette={winner['silhouette']:.3f})")

        # Side-by-side 2D projection (for Agglomerative & KMeans)
        st.markdown("**2D PCA views**")
        cols = st.columns(2)
        try:
            lab_km = KMeans(n_clusters=int(k_k), n_init="auto", random_state=42).fit_predict(X_scaled)
        except Exception:
            lab_km = None

        proj2d = pca_project(X_scaled, 2)
        with cols[0]:
            fig1 = px.scatter(x=proj2d[:,0], y=proj2d[:,1], color=lab_ag.astype(str), labels={"x":"PC1","y":"PC2","color":"cluster"}, title="Agglomerative")
            st.plotly_chart(fig1, use_container_width=True)
        with cols[1]:
            if lab_km is not None:
                fig2 = px.scatter(x=proj2d[:,0], y=proj2d[:,1], color=(lab_km.astype(str)), labels={"x":"PC1","y":"PC2","color":"cluster"}, title="KMeans")
                st.plotly_chart(fig2, use_container_width=True)
            else:
                st.info("KMeans plot unavailable due to an earlier error.")

with TabData:
    st.subheader("Dataset Preview")
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    st.dataframe(df.head(200), use_container_width=True)
    st.caption("Showing first 200 rows for responsiveness.")

with TabRefs:
    st.subheader("Algorithm cheat-sheet")
    st.markdown(
        """
        **Agglomerative (Hierarchical)** — Bottom-up merging of clusters using a linkage criterion.
        Works with a variety of distance metrics; dendrogram reveals the merge tree. Sensitive to scaling.

        **KMeans** — Partitions data into k spherical-ish clusters by minimizing within-cluster variance. Fast, needs k.

        **DBSCAN** — Density-based; discovers arbitrary shapes and marks noise. Two key params: `eps`, `min_samples`.

        **Spectral Clustering** — Graph-based; useful for complex manifolds. Can be slow on large datasets.

        **Gaussian Mixture (GMM)** — Probabilistic soft assignments assuming Gaussian components; expect elliptical clusters.
        """
    )

    st.markdown("**Further reading**")
    st.write("- Scikit-learn AgglomerativeClustering docs: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html")
    st.write("- Clustering overview (sklearn): https://scikit-learn.org/stable/modules/clustering.html")
    st.write("- SciPy dendrogram: https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.dendrogram.html")
    st.write("- Silhouette score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html")
    st.write("- Davies–Bouldin: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html")
    st.write("- Calinski–Harabasz: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.calinski_harabasz_score.html")

    st.caption("All links open official project documentation.")
