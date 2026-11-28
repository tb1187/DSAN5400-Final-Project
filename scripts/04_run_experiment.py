"""For each vectorizer x clustering method in config/experiment.yaml: vectorize passages
in the chosen split, reduce, cluster, label clusters, and save everything to
results/runs/<run_id>/ (frozen config.yaml, assignments.parquet, cluster_labels.json).

TODO(owner)
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
