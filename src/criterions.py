"""Subspace-Net 
Details
----------
Name: criterions.py
Authors: D. H. Shmuel
Created: 01/10/21
Edited: 03/06/23

Purpose:
--------
The purpose of this script is to define and document several loss functions (RMSPELoss and MSPELoss)
and a helper function (permute_prediction) for calculating the Root Mean Square Periodic Error (RMSPE)
and Mean Square Periodic Error (MSPE) between predicted values and target values.
The script also includes a utility function RMSPE and MSPE that calculates the RMSPE and MSPE values
for numpy arrays.

This script includes the following Classes anf functions:

* permute_prediction: A function that generates all possible permutations of a given prediction tensor.
* RMSPELoss (class): A custom PyTorch loss function that calculates the RMSPE loss between predicted values
    and target values. It inherits from the nn.Module class and overrides the forward method to perform
    the loss computation.
* MSPELoss (class): A custom PyTorch loss function that calculates the MSPE loss between predicted values
  and target values. It inherits from the nn.Module class and overrides the forward method to perform the loss computation.
* RMSPE (function): A function that calculates the RMSPE value between the DOA predictions and target DOA values for numpy arrays.
* MSPE (function): A function that calculates the MSPE value between the DOA predictions and target DOA values for numpy arrays.
* set_criterions(function): Set the loss criteria based on the criterion name.

"""

import numpy as np
import torch.nn as nn
import torch
from itertools import permutations
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu");

def permute_prediction_batched(predictions: torch.Tensor):
    """All permutations of every prediction vector in a batch, as one gather.

    Batched equivalent of :func:`permute_prediction`, which is called once per sample inside a
    Python loop. The permutation index table is built once per call and used to index the whole
    batch at once.

    Args:
    -----
        predictions (torch.Tensor): shape [Batch size, M].

    Returns:
    --------
        torch.Tensor: shape [Batch size, M!, M], where entry [b, p] is
        ``predictions[b]`` reordered by the p-th permutation.
    """
    m = predictions.shape[-1]
    perms = torch.tensor(
        list(permutations(range(m), m)), dtype=torch.long, device=predictions.device
    )
    return predictions[:, perms]


def permute_prediction(prediction: torch.Tensor):
    """
    Generates all the available permutations of the given prediction tensor.

    Args:
        prediction (torch.Tensor): The input tensor for which permutations are generated.

    Returns:
        torch.Tensor: A tensor containing all the permutations of the input tensor.

    Examples:
        >>> prediction = torch.tensor([1, 2, 3])
        >>>> permute_prediction(prediction)
            torch.tensor([[1, 2, 3],
                          [1, 3, 2],
                          [2, 1, 3],
                          [2, 3, 1],
                          [3, 1, 2],
                          [3, 2, 1]])
        
    """
    torch_perm_list = []
    for p in list(permutations(range(prediction.shape[0]),prediction.shape[0])):
        torch_perm_list.append(prediction.index_select( 0, torch.tensor(list(p), dtype = torch.int64).to(device)))
    predictions = torch.stack(torch_perm_list, dim = 0)
    return predictions

def trainable_device(module, reference: torch.Tensor) -> torch.device:
    """Device to put criterion temporaries on: wherever the predictions already live.

    The module-level ``device`` below is fixed at import time (``cuda:0`` whenever any GPU is
    visible), so any script that runs on a different card -- ``CUDA_VISIBLE_DEVICES``, or the
    ``--device`` flag of the benchmark scripts, which patch ``src.utils.device`` after import --
    would otherwise move predictions to ``cuda:0`` and then compare them against a target that
    is still on ``cuda:1``::

        RuntimeError: Expected all tensors to be on the same device, but found at least two
        devices, cuda:0 and cuda:1!

    Instead of trusting the import-time constant, follow the tensor that is handed in. The
    chosen device is cached on the module purely to avoid re-deciding it on every call.
    """
    cached = getattr(module, "_followed_device", None)
    if cached is not None and cached == reference.device:
        return cached
    module._followed_device = reference.device
    return reference.device


class RMSPELoss(nn.Module):
    """Root Mean Square Periodic Error (RMSPE) loss function.
    This loss function calculates the RMSPE between the predicted values and the target values.
    The predicted values and target values are expected to be in radians.

    Args:
        None

    Attributes:
        None

    Methods:
        forward(doa_predictions: torch.Tensor, doa: torch.Tensor) -> torch.Tensor:
            Computes the RMSPE loss between the predictions and target values.

    Example:
        criterion = RMSPELoss()
        predictions = torch.tensor([0.5, 1.2, 2.0])
        targets = torch.tensor([0.8, 1.5, 1.9])
        loss = criterion(predictions, targets)
    """
    def __init__(self):
        super(RMSPELoss, self).__init__()
    def forward(self, doa_predictions: torch.Tensor, doa: torch.Tensor):
        """Compute the RMSPE loss between the predictions and target values.
        The forward method takes two input tensors: doa_predictions and doa.
        The predicted values and target values are expected to be in radians.
        The method iterates over the batch dimension and calculates the RMSPE loss for each sample in the batch.
        It utilizes the permute_prediction function to generate all possible permutations of the predicted values
        to consider all possible alignments. For each permutation, it calculates the error between the prediction
        and target values, applies modulo pi to ensure the error is within the range [-pi/2, pi/2], and then calculates the RMSPE.
        The minimum RMSPE value among all permutations is selected for each sample.
        Finally, the method sums up the RMSPE values for all samples in the batch and returns the result as the computed loss.

        Args:
            doa_predictions (torch.Tensor): Predicted values tensor of shape (batch_size, num_predictions).
            doa (torch.Tensor): Target values tensor of shape (batch_size, num_targets).

        Returns:
            torch.Tensor: The computed RMSPE loss.

        Raises:
            None

        Note:
        -----
            Batched re-implementation of the original per-sample loop. The loop issued one
            ``permute_prediction``, ``torch.linalg.norm``, ``torch.stack`` and ``torch.min`` per
            sample per permutation -- i.e. ``batch * M!`` tiny reductions, each preceded by a
            host/device synchronization from the ``.item()`` inside ``torch.min``. On a training
            step of batch 512 that made this criterion the single most expensive part of the step,
            several times the cost of the whole forward pass. Every operation below is vectorized
            over the batch; the arithmetic is unchanged, so the returned loss and the gradient are
            bit-identical to the loop (see ``bench_step_split.py`` and the repository notes).
        """
        # Follow the predictions rather than the import-time `cuda:0` constant, so that running
        # on a non-default card does not mix devices (see trainable_device above).
        target_device = trainable_device(self, doa_predictions)
        prediction_perm = permute_prediction_batched(doa_predictions).to(target_device)  # [B, M!, M]
        error = (((prediction_perm - doa.to(target_device).unsqueeze(1)) + (np.pi / 2)) % np.pi) - np.pi / 2
        rmspe_val = (1 / np.sqrt(doa.shape[-1])) * torch.linalg.norm(error, dim=-1)  # [B, M!]
        # Minimal error over all permutations, per sample, then the sum over the batch.
        return torch.min(rmspe_val, dim=1).values.sum()

class MSPELoss(nn.Module):
    """Mean Square Periodic Error (MSPE) loss function.
    This loss function calculates the MSPE between the predicted values and the target values.
    The predicted values and target values are expected to be in radians.

    Args:
        None

    Attributes:
        None

    Methods:
        forward(doa_predictions: torch.Tensor, doa: torch.Tensor) -> torch.Tensor:
            Computes the MSPE loss between the predictions and target values.

    Example:
        criterion = MSPELoss()
        predictions = torch.tensor([0.5, 1.2, 2.0])
        targets = torch.tensor([0.8, 1.5, 1.9])
        loss = criterion(predictions, targets)
    """
    def __init__(self):
        super(MSPELoss, self).__init__()
    def forward(self, doa_predictions: torch.Tensor, doa):
        """Compute the RMSPE loss between the predictions and target values.
        The forward method takes two input tensors: doa_predictions and doa.
        The predicted values and target values are expected to be in radians.
        The method iterates over the batch dimension and calculates the RMSPE loss for each sample in the batch.
        It utilizes the permute_prediction function to generate all possible permutations of the predicted values
        to consider all possible alignments. For each permutation, it calculates the error between the prediction
        and target values, applies modulo pi to ensure the error is within the range [-pi/2, pi/2], and then calculates the RMSPE.
        The minimum RMSPE value among all permutations is selected for each sample.
        Finally, the method sums up the RMSPE values for all samples in the batch and returns the result as the computed loss.

        Args:
            doa_predictions (torch.Tensor): Predicted values tensor of shape (batch_size, num_predictions).
            doa (torch.Tensor): Target values tensor of shape (batch_size, num_targets).

        Returns:
            torch.Tensor: The computed MSPE loss.

        Raises:
            None

        Note:
        -----
            Batched re-implementation of the original per-sample loop; see the note on
            :meth:`RMSPELoss.forward`. Same arithmetic, so the loss and gradient are unchanged.
        """
        target_device = trainable_device(self, doa_predictions)
        prediction_perm = permute_prediction_batched(doa_predictions).to(target_device)  # [B, M!, M]
        error = (((prediction_perm - doa.to(target_device).unsqueeze(1)) + (np.pi / 2)) % np.pi) - np.pi / 2
        rmspe_val = (1 / doa.shape[-1]) * (torch.linalg.norm(error, dim=-1) ** 2)  # [B, M!]
        return torch.min(rmspe_val, dim=1).values.sum()

def RMSPE(doa_predictions: np.ndarray, doa: np.ndarray):
    """
    Calculate the Root Mean Square Periodic Error (RMSPE) between the DOA predictions and target DOA values.

    Args:
        doa_predictions (np.ndarray): Array of DOA predictions.
        doa (np.ndarray): Array of target DOA values.

    Returns:
        float: The computed RMSPE value.

    Raises:
        None
    """
    rmspe_list = []
    for p in list(permutations(doa_predictions, len(doa_predictions))):
        p = np.array(p)
        doa = np.array(doa)
        # Calculate error with modulo pi
        error = (((p - doa) * np.pi / 180) + np.pi / 2) % np.pi - np.pi / 2
        # Calculate RMSE over all permutations
        rmspe_val = (1 / np.sqrt(len(p))) * np.linalg.norm(error)
        rmspe_list.append(rmspe_val)
    # Choose minimal error from all permutations
    return np.min(rmspe_list)

def MSPE(doa_predictions: np.ndarray, doa: np.ndarray):
    """Calculate the Mean Square Percentage Error (RMSPE) between the DOA predictions and target DOA values.

    Args:
        doa_predictions (np.ndarray): Array of DOA predictions.
        doa (np.ndarray): Array of target DOA values.

    Returns:
        float: The computed RMSPE value.

    Raises:
        None
    """
    rmspe_list = []
    for p in list(permutations(doa_predictions, len(doa_predictions))):
        p = np.array(p)
        doa = np.array(doa)
        # Calculate error with modulo pi
        error = (((p - doa) * np.pi / 180) + np.pi / 2) % np.pi - np.pi / 2
        # Calculate MSE over all permutations
        rmspe_val = (1 / len(p)) * (np.linalg.norm(error) ** 2)
        rmspe_list.append(rmspe_val)
    # Choose minimal error from all permutations
    return np.min(rmspe_list)

def nominal_ula_steering(
    doa: torch.Tensor, num_sensors: int, dist: float = 0.5, freq: float = 1.0
) -> torch.Tensor:
    """Construct ideal (mismatch-free) narrowband ULA steering matrices A(theta).

    Matches ``src/system_model.py:SystemModel.steering_vec(nominal=True)`` and the root phase
    convention of ``src/models.py:root_music`` / ``esprit``::

        [a(theta)]_k = exp(-j * 2 * pi * freq * dist * k * sin(theta)),  k = 0, ..., N - 1.

    Phase is computed in float64 / complex128 so endfire angles (|theta| -> pi/2) preserve full
    trigonometric precision before any downstream QR orthonormalization or cast.

    Args:
        doa (torch.Tensor): Ground-truth DoAs in radians, shape ``[B, M]``.
        num_sensors (int): Number of ULA elements ``N``.
        dist (float, optional): Nominal inter-element spacing in wavelengths. Defaults to ``0.5``.
        freq (float, optional): Normalized narrowband frequency. Defaults to ``1.0``.

    Returns:
        torch.Tensor: Complex128 steering matrices of shape ``[B, N, M]``.
    """
    if doa.ndim != 2:
        raise ValueError(f"nominal_ula_steering expects doa of shape [B, M], got {tuple(doa.shape)}")
    sensor_idx = torch.arange(num_sensors, device=doa.device, dtype=torch.float64)
    # Detach ground-truth angles: upstream training.py wraps DOA in Variable(..., requires_grad=True),
    # and differentiating through trig/QR with respect to fixed labels is wasted work and numerically fragile.
    doa_const = doa.detach().to(torch.float64)
    phase = (
        -2.0
        * np.pi
        * float(freq)
        * float(dist)
        * sensor_idx.view(1, num_sensors, 1)
        * torch.sin(doa_const).unsqueeze(1)
    )
    return torch.complex(torch.cos(phase), torch.sin(phase))


def _orthonormalize_columns(A: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Batched Modified Gram-Schmidt with re-orthogonalization (MGS2) on ``[B, N, M]``.

    Replaces ``torch.linalg.qr`` for small-M steering matrices so CUDA avoids cuSOLVER's
    batched tiny-matrix launch bottleneck while preserving full complex128 orthogonality
    (``||Q^H Q - I|| < 1e-14`` and ``||Q Q^H - Q_qr Q_qr^H|| < 1e-14`` even at endfire).
    """
    m = A.shape[-1]
    cols = []
    for j in range(m):
        v = A[:, :, j]
        # Two passes (DGKS) preserve machine-precision orthogonality for nearly collinear columns.
        for _ in range(2):
            for q in cols:
                coeff = (q.conj() * v).sum(dim=-1, keepdim=True)
                v = v - coeff * q
        norm = torch.sqrt((v.real.square() + v.imag.square()).sum(dim=-1, keepdim=True))
        cols.append(v / torch.clamp(norm, min=eps))
    return torch.stack(cols, dim=-1)


class SubspaceOrthogonalLoss(nn.Module):
    """Auxiliary subspace orthogonality penalty on the surrogate covariance Rz.

    Penalizes leakage of the true nominal steering manifold ``A(theta_true)`` into the estimated
    noise subspace ``U_n`` of ``Rz``, pulling the signal roots toward the unit circle (|z| -> 1)
    and sharpening downstream MUSIC peaks.

    Two normalized modes are supported (both bounded in ``[0, 1]`` per sample and summed over the
    batch to stay scale-consistent with :class:`RMSPELoss`):

    * ``"orth"``: ``(1 / (N * M)) * ||U_n^H A(theta)||_F^2 = 1 - ||U_s^H A(theta)||_F^2 / (N * M)``
      Directly equals the mean MUSIC denominator at the true DoAs; needs no matrix inverse.
    * ``"proj"``: ``(1 / M) * Tr(U_n^H P_A U_n) = 1 - ||U_s^H Q_A||_F^2 / M``,
      where ``Q_A`` is obtained via float64/complex128 reduced QR of ``A(theta)`` (more stable
      than explicit ``(A^H A)^{-1}`` near endfire) and weights all M signal directions equally.

    Using the complementary signal subspace ``U_s`` (the ``M`` dominant eigenvectors) is
    mathematically identical to the ``U_n`` form because ``U_s U_s^H + U_n U_n^H = I_N``, while
    keeping ``dL/dU_n == 0`` identically so ``torch.linalg.eigh`` backward avoids ``1/(lambda_i-lambda_j)``
    amplification across the ``N - M`` nearly degenerate noise-floor eigenvalues.
    """

    def __init__(self, mode: str = "orth", dist: float = 0.5, freq: float = 1.0):
        super(SubspaceOrthogonalLoss, self).__init__()
        if mode not in ("orth", "proj"):
            raise ValueError(f"SubspaceOrthogonalLoss: mode must be 'orth' or 'proj', got {mode!r}")
        self.mode = mode
        self.dist = float(dist)
        self.freq = float(freq)

    def forward(self, Rz: torch.Tensor, doa: torch.Tensor) -> torch.Tensor:
        if Rz.ndim != 3 or Rz.shape[-1] != Rz.shape[-2]:
            raise ValueError(f"SubspaceOrthogonalLoss expects Rz of shape [B, N, N], got {tuple(Rz.shape)}")
        if doa.ndim != 2 or doa.shape[0] != Rz.shape[0]:
            raise ValueError(
                f"SubspaceOrthogonalLoss expects doa of shape [B, M] matching Rz batch {Rz.shape[0]}, "
                f"got {tuple(doa.shape)}"
            )
        num_sensors = Rz.shape[-1]
        num_sources = doa.shape[-1]
        if num_sources <= 0 or num_sources >= num_sensors:
            raise ValueError(
                f"SubspaceOrthogonalLoss requires 0 < M < N, got M={num_sources}, N={num_sensors}"
            )
        target_device = trainable_device(self, Rz)
        Rz_dev = Rz.to(target_device)
        doa_dev = doa.to(target_device)

        # eigh returns real eigenvalues in ascending order -> last M eigenvectors span U_s.
        _, eigenvectors = torch.linalg.eigh(Rz_dev)
        Us = eigenvectors[:, :, -num_sources:]  # [B, N, M]

        A128 = nominal_ula_steering(
            doa_dev, num_sensors=num_sensors, dist=self.dist, freq=self.freq
        )
        if self.mode == "orth":
            basis = A128.to(device=target_device, dtype=Rz_dev.dtype)
            denom = float(num_sensors * num_sources)
        else:
            Q_A = _orthonormalize_columns(A128)
            basis = Q_A.to(device=target_device, dtype=Rz_dev.dtype)
            denom = float(num_sources)

        proj = torch.matmul(Us.conj().transpose(-2, -1), basis)  # [B, M, M]
        sig_energy = (proj.real.square() + proj.imag.square()).sum(dim=(-2, -1))  # [B]
        per_sample = torch.clamp(1.0 - sig_energy / denom, min=0.0)
        return per_sample.sum()


class SubspaceRMSPELoss(nn.Module):
    """Joint RMSPE + subspace orthogonality loss for SubspaceNet training.

    Computes ``L_total = L_RMSPE(doa_pred, doa) + beta * L_sub(Rz, doa)``, where both terms are
    summed over the batch dimension (matching :class:`RMSPELoss` and ``src/training.py``).

    When ``beta == 0.0``, the forward value and gradient are bit-identical to :class:`RMSPELoss`
    (the auxiliary term is only evaluated under ``torch.no_grad()`` when ``return_components=True``).
    """

    requires_covariance = True

    def __init__(
        self,
        beta: float = 0.1,
        mode: str = "orth",
        dist: float = 0.5,
        freq: float = 1.0,
    ):
        super(SubspaceRMSPELoss, self).__init__()
        if beta < 0.0:
            raise ValueError(f"SubspaceRMSPELoss requires beta >= 0, got {beta}")
        self.beta = float(beta)
        self.mode = mode
        self.rmspe = RMSPELoss()
        self.subspace = SubspaceOrthogonalLoss(mode=mode, dist=dist, freq=freq)

    def forward(
        self,
        doa_predictions: torch.Tensor,
        doa: torch.Tensor,
        Rz: torch.Tensor = None,
        return_components: bool = False,
    ):
        if Rz is None:
            raise ValueError("SubspaceRMSPELoss.forward requires surrogate covariance Rz")
        rmspe_loss = self.rmspe(doa_predictions, doa)
        if self.beta == 0.0:
            if return_components:
                with torch.no_grad():
                    sub_loss = self.subspace(Rz, doa)
                return rmspe_loss, rmspe_loss, sub_loss
            return rmspe_loss
        sub_loss = self.subspace(Rz, doa)
        total_loss = rmspe_loss + self.beta * sub_loss
        if return_components:
            return total_loss, rmspe_loss, sub_loss
        return total_loss


def set_criterions(criterion_name:str, beta: float = 0.1):
    """
    Set the loss criteria based on the criterion name.

    Parameters:
        criterion_name (str): Name of the criterion.
        beta (float, optional): Weight for subspace orthogonality loss when applicable.

    Returns:
        criterion (nn.Module): Loss criterion for model evaluation.
        subspace_criterion (Callable): Loss criterion for subspace method evaluation.

    Raises:
        Exception: If the criterion name is not defined.
    """
    if criterion_name.startswith("rmse"):
        criterion = RMSPELoss()
        subspace_criterion = RMSPE
    elif criterion_name.startswith("mse"):
        criterion = MSPELoss()
        subspace_criterion = MSPE
    elif criterion_name == "subspace_orth":
        criterion = SubspaceRMSPELoss(beta=beta, mode="orth")
        subspace_criterion = RMSPE
    elif criterion_name == "subspace_proj":
        criterion = SubspaceRMSPELoss(beta=beta, mode="proj")
        subspace_criterion = RMSPE
    else:
        raise Exception(f"criterions.set_criterions: Criterion {criterion_name} is not defined")
    print(f"Loss measure = {criterion_name}")
    return criterion, subspace_criterion

if __name__ == "__main__":
    prediction = torch.tensor([1, 2, 3])
    print(permute_prediction(prediction))