"""
Mechanics validation on FiftyOne's `quickstart` zoo dataset.

quickstart ships with `ground_truth` + `predictions` already populated, so it
exercises the ENTIRE RealDiscovery pipeline (eval + mistakenness + ranking +
export) with no detector inference and no big download. If this runs clean, the
mechanics are proven and nuScenes just swaps in as the data source.
"""

import fiftyone.zoo as foz

from label_qa_spike import run_label_qa

OUT_DIR = "out/quickstart"


def main() -> None:
    print("Loading fiftyone zoo 'quickstart' (small, has GT + predictions) ...")
    dataset = foz.load_zoo_dataset("quickstart")
    dataset.persistent = False
    print(f"Loaded {len(dataset)} samples.")

    candidates = run_label_qa(
        dataset,
        gt_field="ground_truth",
        pred_field="predictions",
        out_dir=OUT_DIR,
        top_n=25,
    )

    print(f"\nMechanics check: pipeline produced {len(candidates)} candidates without error.")
    print(f"CSV: {OUT_DIR}/candidates.csv")


if __name__ == "__main__":
    main()
