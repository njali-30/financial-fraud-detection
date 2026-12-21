
import argparse

from src.data_preprocessing import preprocess_pipeline
from src.train import train_models
from src.evaluate import evaluate_best_model


def main():

    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection System"
    )

    parser.add_argument(
        "--task",
        choices=["preprocess", "train", "evaluate", "all"],
        default="all",
        help="Select the task to execute"
    )

    args = parser.parse_args()

    print("\nCREDIT CARD FRAUD DETECTION SYSTEM")
    print("=" * 50)

    if args.task == "preprocess":

        preprocess_pipeline()

    elif args.task == "train":

        train_models()

    elif args.task == "evaluate":

        evaluate_best_model()

    elif args.task == "all":

        print("\nStep 1: Data Preprocessing")
        preprocess_pipeline()

        print("\nStep 2: Model Training")
        train_models()

        print("\nStep 3: Model Evaluation")
        evaluate_best_model()

    print("\nWorkflow completed successfully!")


if __name__ == "__main__":
    main()
