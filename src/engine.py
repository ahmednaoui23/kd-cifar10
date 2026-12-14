"""Training and evaluation loops."""
import time

import torch
import torch.nn.functional as F

from .losses import distillation_loss


def _autocast(device):
    return torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with _autocast(device):
            pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return 100 * correct / total


def train(model, train_loader, test_loader, device, epochs, lr,
          teacher=None, temperature=4.0, alpha=0.7):
    """Train with SGD and a one-cycle schedule. Distils if a teacher is given."""
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval()

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    accuracy = 0.0
    for epoch in range(epochs):
        model.train()
        start = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with _autocast(device):
                out = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        teacher_out = teacher(x)

            if teacher is None:
                loss = F.cross_entropy(out.float(), y)
            else:
                loss = distillation_loss(out.float(), teacher_out.float(), y, temperature, alpha)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        accuracy = evaluate(model, test_loader, device)
        print(f"epoch {epoch + 1}/{epochs}  loss {loss.item():.3f}  "
              f"test acc {accuracy:.2f}%  ({time.time() - start:.0f}s)")
    return accuracy
