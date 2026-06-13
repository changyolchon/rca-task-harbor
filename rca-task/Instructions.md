You are a Reliability Engineer tasked with performing an automated Root Cause Analysis (RCA) on a manufacturing assembly line.
You are provided with two files in your environment:
1. /app/data/sensor_telemetry.csv: A multivariate time-series dataset containing readings from 15 interconnected sensors over 50,000 timestamps. Rows 0 to 44999 represent the normal operational baseline. Rows 45000 to 49999 contain an anomaly window where a cascading failure occurred.
2. /app/data/domain_constraints.json: A JSON file containing forbidden_edges (a list of [source, target] string pairs) representing causal relationships that are physically impossible due to the assembly line's layout.
Your task is to write a Python script at /app/solve.py that implements a hybrid causal discovery and graph traversal pipeline to identify the exact sensor that initiated the failure.
One valid approach is to construct a causal graph from the baseline telemetry, estimate anomaly propagation weights during the failure window, and perform reverse graph traversal to localize the originating fault.
1. Causal Discovery: Use the PC algorithm to build a Directed Acyclic Graph (DAG) representing the system's topology. You must train this algorithm strictly on the normal operational baseline data (rows 0 to 44999). You must use the Fisher-Z conditional independence test with a significance level of $\alpha = 0.05$. After the initial graph is built, enforce the rules from domain_constraints.json by removing any directed edges that appear in the forbidden_edges list.
2. Edge Weighting (Time-Lagged Cross-Correlation): Calculate the transition weights for the graph. For every directed edge $u \rightarrow v$ present in your pruned DAG, compute the absolute Pearson correlation coefficient between the lagged source $u_{t-1}$ and the target $v_t$ strictly during the anomaly window (rows 45000 to 49999). Create an $N \times N$ weighted adjacency matrix $W$, where $W_{u,v}$ holds this absolute correlation value. If a directed edge does not exist in the DAG, its weight must be strictly $0.0$.
3. Root Cause Localization: Implement a custom reverse PageRank algorithm. Transpose your weight matrix $W$ to create a reverse transition matrix $W^T$ (so transitions flow backwards from symptoms to causes). Normalize the rows of $W^T$ so they sum to $1.0$ (if a row sum is exactly 0, assign a uniform transition probability of $1/N$ to all nodes in that row). Compute the PageRank scores on this normalized reverse matrix using a damping factor of $0.85$ and a convergence tolerance of $10^{-6}$. The sensor with the highest final score is the root cause.
4. Output Generation: Save your final results in /app/report.json using the exact schema below:

JSON
{
  "root_cause_sensor": "Sensor_Name",
  "weighted_adjacency_matrix": [[0.0, 0.4521], [0.0, 0.0]]
}

Note:  The weighted_adjacency_matrix must be the 2D array representation of the matrix $W$ from Step 2 (before any transposition or row normalization for PageRank). The rows and columns must be sorted alphabetically by sensor names. Round all float values in the matrix to exactly 4 decimal places.
Environment & Constraints:
Use the system Python environment. You may install standard scientific libraries (e.g., causal-learn, networkx, pandas, scipy) via uv pip install. Do not attempt to bypass the evaluation by searching for hidden test files or hardcoding the output; your script must dynamically compute the answer and will be tested in a secure, isolated sandbox.
