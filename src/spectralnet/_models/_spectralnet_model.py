import torch
import torch.nn as nn


class SpectralNetModel(nn.Module):
    """SpectralNet with a differentiable orthonormalization layer.

    Training mode: each batch is orthonormalized with its own QR factorization,
    Y = sqrt(m) * Q, and gradients flow through the factorization. The loss is
    therefore invariant to the scale and mixing of the pre-orthonormalization
    output, so the network cannot shrink it toward a low-rank solution.

    Eval mode: Y = Y_tilde @ orthonorm_weights, using detached weights stored
    from training batches (the latest batch, or an EMA of the second-moment
    matrix if `ortho_momentum` is set).
    """

    def __init__(
        self,
        architecture: dict,
        input_dim: int,
        differentiable_ortho: bool = True,
        ortho_momentum: float = None,
    ):
        super(SpectralNetModel, self).__init__()
        self.architecture = architecture
        self.layers = nn.ModuleList()
        self.input_dim = input_dim
        self.differentiable_ortho = differentiable_ortho
        self.ortho_momentum = ortho_momentum
        self.orthonorm_weights = None
        self._second_moment = None  # EMA of Y^T Y / m, used when ortho_momentum is set

        current_dim = self.input_dim
        for i, layer in enumerate(self.architecture):
            next_dim = layer
            if i == len(self.architecture) - 1:
                self.layers.append(
                    nn.Sequential(nn.Linear(current_dim, next_dim), nn.Tanh())
                )
            else:
                self.layers.append(
                    nn.Sequential(nn.Linear(current_dim, next_dim), nn.LeakyReLU())
                )
                current_dim = next_dim

    @staticmethod
    def _canonical_qr(Y: torch.Tensor):
        """QR with the sign convention diag(R) > 0, so that Q and R are unique."""
        Q, R = torch.linalg.qr(Y)
        signs = torch.sign(torch.diagonal(R))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return Q * signs, signs.unsqueeze(1) * R

    def _make_orthonorm_weights(self, Y: torch.Tensor) -> torch.Tensor:
        """Detached weights W with (Y W)^T (Y W) / m = I, for eval-mode use."""
        with torch.no_grad():
            Y = Y.float()
            m = Y.shape[0]
            if self.ortho_momentum is None:
                _, R = self._canonical_qr(Y)
                return m**0.5 * torch.linalg.inv(R)
            # EMA of the second-moment matrix, then W = L^{-T} with L L^T = M
            M = Y.T @ Y / m
            if self._second_moment is None:
                self._second_moment = M
            else:
                self._second_moment.lerp_(M, self.ortho_momentum)
            L = torch.linalg.cholesky(self._second_moment)
            return torch.linalg.inv(L).T

    def forward(
        self, x: torch.Tensor, should_update_orth_weights: bool = True
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            The input tensor.
        should_update_orth_weights : bool, optional
            Whether to refresh the stored (eval-mode) orthonormalization weights
            from this batch. In training mode with `differentiable_ortho=True`
            the stored weights are refreshed on every batch anyway.

        Returns
        -------
        torch.Tensor
            The orthonormalized output, with Y^T Y / m = I on the batch.
        """
        for layer in self.layers:
            x = layer(x)
        Y_tilde = x

        if self.training and self.differentiable_ortho:
            m, k = Y_tilde.shape
            if m < k:
                raise ValueError(f"batch size {m} must be >= output dimension {k}")
            # fp32: under bf16/fp16 autocast the factorization loses rank
            with torch.autocast(Y_tilde.device.type, enabled=False):
                Q, _ = self._canonical_qr(Y_tilde.float())
                Y = m**0.5 * Q
            self.orthonorm_weights = self._make_orthonorm_weights(Y_tilde)
            return Y.to(Y_tilde.dtype)

        # Eval mode, or the original fixed-weights scheme (differentiable_ortho=False)
        if should_update_orth_weights or self.orthonorm_weights is None:
            self.orthonorm_weights = self._make_orthonorm_weights(Y_tilde)
        return Y_tilde @ self.orthonorm_weights.to(Y_tilde.dtype)
