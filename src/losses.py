"""Knowledge distillation loss (Hinton et al., 2015)."""
import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.7):
    """alpha * soft-target KL divergence + (1 - alpha) * cross-entropy.

    The T^2 factor keeps soft-target gradients on the same scale when T changes.
    """
    soft = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * temperature ** 2
    hard = F.cross_entropy(student_logits, labels)
    return alpha * soft + (1 - alpha) * hard
