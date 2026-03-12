import networkx as nx
import matplotlib.pyplot as plt

edges3 = [
    ("C_hold_ok", "HoldUpOK"),
    ("C_hold_ok", "RippleOK"),
    ("HoldUpOK", "SupplyOK"),
    ("RippleOK", "SupplyOK"),

    ("D_flyback_ok", "SurgeOK"),
    ("SurgeOK", "DriverStressHigh"),
    ("DriverStressHigh", "Q_driver_ok"),

    ("R_bias_ok", "DriveOK"),
    ("Q_driver_ok", "DriveOK"),

    ("SupplyOK", "Actuate"),
    ("DriveOK", "Actuate"),
    ("RelayCoil_ok", "Actuate"),
    ("Demand", "Actuate"),

    ("RippleOK", "RippleHigh"),
    ("SurgeOK", "SurgeSpikeObserved"),
    ("Actuate", "PeriodicTest"),
]

G3 = nx.DiGraph()
G3.add_edges_from(edges3)

plt.figure(figsize=(13,7.5))
pos = nx.spring_layout(G3, seed=23, k=0.8)
nx.draw_networkx(G3, pos, with_labels=True, arrows=True, node_size=1900, font_size=9)
plt.axis("off")
out_path3 = "D:\workspace\MachineLearning/bn_relay_driver_nodes_v3_surge_stress.png"
plt.tight_layout()
plt.savefig(out_path3, dpi=240)
out_path3

