"""from pathlib import Path
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd

try:
    import community as community_louvain  # python-louvain
except Exception:
    raise SystemExit("Install community-louvain: pip install python-louvain")

def load_graph():
    path = Path(__file__).parent / "Datasets" / "karate.gml"
    if not path.exists():
        raise FileNotFoundError(f"karate.gml not found at: {path}")

    try:
        # ✅ FIX: use 'id' since karate.gml has 'id' instead of 'label'
        G = nx.read_gml(path, label='id')
    except nx.NetworkXError:
        # fallback for other variants
        G = nx.read_gml(path, label=None)

    # convert to undirected if needed
    if G.is_directed():
        G = G.to_undirected()

    return nx.Graph(G)

def basic_stats(G: nx.Graph):
    n, m = G.number_of_nodes(), G.number_of_edges()
    print(f"[karate] nodes: {n} | edges: {m} | directed: {G.is_directed()}")
    print(f"Density: {nx.density(G):.3f}")
    print(f"Average clustering coefficient: {nx.average_clustering(G):.3f}")
    comps = list(nx.connected_components(G))
    print(f"Connected components: {len(comps)}")
    largest = max(comps, key=len)
    G_wcc = G.subgraph(largest).copy()
    print(f"Largest WCC size: {G_wcc.number_of_nodes()}")
    print(f"Average path length (WCC): {nx.average_shortest_path_length(G_wcc):.3f}")
    print(f"Diameter (WCC): {nx.diameter(G_wcc)}")

def centralities(G: nx.Graph):
    deg = dict(G.degree())
    close = nx.closeness_centrality(G)
    betw = nx.betweenness_centrality(G, normalized=True)
    pr = nx.pagerank(G)

    def top_bottom(d, k=10):
        s = sorted(d.items(), key=lambda x: x[1], reverse=True)
        return s[:k], s[-k:]

    for name, d in [("Degree", deg), ("Closeness", close), ("Betweenness", betw), ("PageRank", pr)]:
        top, bottom = top_bottom(d)
        print(f"\nTop 10 by {name}:")
        for u, v in top:
            print(f"  {u}: {v:.6f}")
        print(f"Bottom 10 by {name}:")
        for u, v in bottom:
            print(f"  {u}: {v:.6f}")

    df = pd.DataFrame({
        "node": list(G.nodes()),
        "degree": [deg[n] for n in G.nodes()],
        "closeness": [close[n] for n in G.nodes()],
        "betweenness": [betw[n] for n in G.nodes()],
        "pagerank": [pr[n] for n in G.nodes()],
    })
    out = Path(__file__).parent / "karate_centrality.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved centrality table → {out}")

def communities(G: nx.Graph):
    part = community_louvain.best_partition(G)
    modularity = community_louvain.modularity(part, G)
    n_comm = len(set(part.values()))
    print(f"\nDetected {n_comm} communities (modularity = {modularity:.3f})")

    pos = nx.spring_layout(G, seed=42)
    cmap = plt.get_cmap("tab20")
    colors = [cmap(part[n] % 20) for n in G.nodes()]
    sizes = [80 + 20 * G.degree(n) for n in G.nodes()]

    plt.figure(figsize=(7, 7))
    nx.draw_networkx(G, pos=pos, node_color=colors, node_size=sizes, with_labels=False, edge_color="#cccccc")
    plt.title(f"Karate Club Communities (k={n_comm}, Q={modularity:.3f})")
    plt.tight_layout()
    plt.show()

def main():
    G = load_graph()
    basic_stats(G)
    centralities(G)
    communities(G)

if __name__ == "__main__":
    main()"""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_karate():
    """
    Try to load a local GML (Datasets/karate.gml with label='id'), else fall back to
    NetworkX's built-in karate_club_graph().
    """
    gml_path = Path(__file__).parent / "Datasets" / "karate.gml"
    if gml_path.exists():
        try:
            G = nx.read_gml(gml_path, label="id")
        except Exception:
            G = nx.read_gml(gml_path)
    else:
        G = nx.karate_club_graph()
    # ensure simple undirected for these stats
    if G.is_directed():
        G = G.to_undirected()
    return G


def degree_distribution(G: nx.Graph):
    """Return the degree array and a dict {degree: count}."""
    degs = np.array([d for _, d in G.degree()])
    vals, counts = np.unique(degs, return_counts=True)
    return degs, dict(zip(vals.tolist(), counts.tolist()))


def print_report(G: nx.Graph):
    # Basic
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    avg_clust = nx.average_clustering(G)

    # Since Karate is undirected, SCC == WCC == largest connected component
    cc_nodes = max(nx.connected_components(G), key=len)
    G_SCC = G.subgraph(cc_nodes).copy()  # same as WCC for undirected
    scc_size = G_SCC.number_of_nodes()
    wcc_size = scc_size
    avg_path_len = nx.average_shortest_path_length(G_SCC)
    diameter = nx.diameter(G_SCC)

    # Degree distribution
    degs, hist = degree_distribution(G)

    # Centralities
    deg_cent = dict(G.degree())
    btw_cent = nx.betweenness_centrality(G, normalized=True)

    top2_degree = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:2]
    top2_betw = sorted(btw_cent.items(), key=lambda x: x[1], reverse=True)[:2]

    # ---- Print all requested fields ----
    print(f"Node: {n}")
    print(f"Edges: {m}")
    print(f"Edge Density: {density:.3f}")

    print("Degree distribution:")
    for k in sorted(hist):
        print(f"  degree {k}: {hist[k]} node(s)")

    print(f"Average clustering coefficient: {avg_clust:.3f}")
    print(f"Number of nodes in strongly connected component (SCC): {scc_size}")
    print(f"Number of nodes in weakly connected component (WCC): {wcc_size}")
    print(f"Average path length in SCC: {avg_path_len:.3f}")
    print(f"Diameter of SCC: {diameter}")

    print("\nNotion of centrality by degree (top 2):")
    for u, v in top2_degree:
        print(f"  node {u}: degree = {v}")

    print("\nNotion of centrality by betweenness (top 2):")
    for u, v in top2_betw:
        print(f"  node {u}: betweenness = {v:.6f}")

    return degs, deg_cent, btw_cent


def plot_network(G: nx.Graph, betweenness: dict, out_png="karate_network.png"):
    """Plot the network; node size by degree, color by betweenness."""
    pos = nx.spring_layout(G, seed=42)
    degs = np.array([d for _, d in G.degree()])
    sizes = 150 + 25 * degs  # scale for visibility
    colors = [betweenness[n] for n in G.nodes()]

    plt.figure(figsize=(8, 6))
    nodes = nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=colors, cmap="viridis")
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    nx.draw_networkx_labels(G, pos, font_size=8)
    cbar = plt.colorbar(nodes, shrink=0.8)
    cbar.set_label("Betweenness centrality")
    plt.title("Karate Club Network — size=degree, color=betweenness")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.show()


def plot_degree_distribution(degrees: np.ndarray, out_prefix="karate_degree"):
    """Plot degree histogram and a log–log CCDF for the tail."""
    # Linear histogram
    plt.figure(figsize=(6, 4))
    bins = range(int(degrees.min()), int(degrees.max()) + 2)
    plt.hist(degrees, bins=bins, edgecolor="k")
    plt.xlabel("Degree")
    plt.ylabel("Frequency")
    plt.title("Degree Distribution (linear)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_linear.png", dpi=300)
    plt.show()

    # Log–log CCDF
    vals, counts = np.unique(degrees, return_counts=True)
    ccdf = 1 - np.cumsum(counts) / counts.sum()
    plt.figure(figsize=(6, 4))
    plt.loglog(vals, ccdf, marker="o", linestyle="none")
    plt.xlabel("Degree (log)")
    plt.ylabel("CCDF (log)")
    plt.title("Degree Distribution (log–log CCDF)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_loglog.png", dpi=300)
    plt.show()


def main():
    G = load_karate()
    degrees, deg_cent, btw_cent = print_report(G)
    # Plots
    plot_network(G, btw_cent, out_png="karate_network.png")
    plot_degree_distribution(degrees, out_prefix="karate_degree")


if __name__ == "__main__":
    main()