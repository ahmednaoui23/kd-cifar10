"""Train the teacher, the baseline student or the distilled student.

    python train.py teacher
    python train.py student
    python train.py distill --temperature 4 --alpha 0.7
"""
import argparse
from pathlib import Path

import torch

from src.data import get_loaders
from src.engine import train
from src.models import count_parameters, make_student, make_teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["teacher", "student", "distill"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.checkpoints.mkdir(parents=True, exist_ok=True)

    teacher = None
    if args.mode == "distill":
        path = args.checkpoints / "teacher.pt"
        if not path.exists():
            parser.error(f"{path} not found. Run 'python train.py teacher' first.")
        teacher = make_teacher()
        teacher.load_state_dict(torch.load(path, map_location=device))

    train_loader, test_loader = get_loaders()

    torch.manual_seed(args.seed)
    model = make_teacher() if args.mode == "teacher" else make_student()
    lr = 0.1 if args.mode == "teacher" else 0.05
    print(f"mode={args.mode}  device={device}  params={count_parameters(model):,}")

    accuracy = train(model, train_loader, test_loader, device, args.epochs, lr,
                     teacher=teacher, temperature=args.temperature, alpha=args.alpha)

    torch.save(model.state_dict(), args.checkpoints / f"{args.mode}.pt")
    print(f"final test accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
