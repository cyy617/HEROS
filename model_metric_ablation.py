import math
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Lorentz / product-hyperbolic utilities
# ------------------------------------------------------------
# Engineering conventions kept from the original implementation:
#   1) The time-like coordinate is stored in the LAST dimension.
#   2) Euclidean vectors are projected to the hyperboloid by directly
#      completing the time coordinate:
#          t = sqrt(1 / c + ||x||^2)
#      This is numerically stable and avoids a fragile expmap in training.
#   3) All inverse-trig / inverse-hyperbolic inputs are clamped.
# ============================================================


class LorentzGeometryMixin:
    eps: float = 1e-7

    _PRODUCT_METRIC_ALIASES = {
        "l1": "l1",
        "mean": "l1",
        "avg": "l1",
        "average": "l1",
        "l2": "l2",
        "rms": "l2",
        "min": "min",
        "max": "max",
    }

    def _normalize_product_metric(self, mode: Optional[str] = None) -> str:
        """Normalize and validate the product-space fusion mode."""
        if mode is None:
            mode = getattr(self, "product_metric", "l1")

        key = str(mode).strip().lower().replace("-", "").replace("_", "")
        if key not in self._PRODUCT_METRIC_ALIASES:
            valid = "l1, l2, min, max"
            raise ValueError(f"Unsupported product_metric={mode!r}. Choose one of: {valid}.")
        return self._PRODUCT_METRIC_ALIASES[key]

    def fuse_treewise_metric(
        self,
        values: torch.Tensor,
        mode: Optional[str] = None,
    ) -> torch.Tensor:
        """
        Fuse non-negative tree-wise geometric quantities along the last axis.

        The definitions follow the metric ablation in the paper:
            min: min_k d_k
            max: max_k d_k
            l2:  sqrt((1 / K) * sum_k d_k^2)
            l1:  (1 / K) * sum_k d_k

        The same fusion is used for both tree-wise distances and tree-wise
        angular/ordering quantities, so one flag controls the complete
        product-space metric ablation.
        """
        metric = self._normalize_product_metric(mode)

        if values.shape[-1] < 1:
            raise ValueError("The tree/factor dimension must be non-empty.")

        if metric == "min":
            return values.min(dim=-1).values
        if metric == "max":
            return values.max(dim=-1).values
        if metric == "l2":
            return torch.sqrt(values.square().mean(dim=-1).clamp(min=0.0))

        # l1 in Eq. (13): mean over semantic trees.
        return values.mean(dim=-1)

    def _clamp_temperature(self, t: torch.Tensor) -> torch.Tensor:
        return torch.clamp(t, min=1e-2)

    def project_to_hyperboloid(self, x_space: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Project Euclidean space-like coordinates to the Lorentz hyperboloid.

        Args:
            x_space: [..., d]
            c: positive curvature parameter. The manifold curvature is -c.

        Returns:
            x_h: [..., d + 1], with the time-like coordinate at the last dim.
        """
        c = c.clamp(min=1e-6)
        k = 1.0 / c
        x_time = torch.sqrt(k + torch.sum(x_space ** 2, dim=-1, keepdim=True).clamp(min=0.0))
        return torch.cat([x_space, x_time], dim=-1)

    def lorentz_inner_product(self, u: torch.Tensor, v: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        """
        Lorentz inner product with the time coordinate in the last dimension:
            <u, v>_L = u_space^T v_space - u_time v_time.
        """
        space_ip = torch.sum(u[..., :-1] * v[..., :-1], dim=-1, keepdim=keepdim)
        time_ip = u[..., -1:] * v[..., -1:] if keepdim else u[..., -1] * v[..., -1]
        return space_ip - time_ip

    def lorentz_distance(self, u: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Geodesic distance on the Lorentz hyperboloid.
        Supports broadcasting. Returns shape u/v broadcast shape without the last coordinate dim.
        """
        c = c.clamp(min=1e-6)
        inner_prod = self.lorentz_inner_product(u, v)
        acosh_input = torch.clamp(-c * inner_prod, min=1.0 + self.eps)
        return torch.sqrt(1.0 / c) * torch.acosh(acosh_input)

    def exterior_angle(self, abstract_h: torch.Tensor, concrete_h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Exterior angle used by Lorentz entailment cones.

        The first argument is treated as the more abstract node; the second
        argument is treated as the more concrete node.
        """
        c = c.clamp(min=1e-6)
        a_time = abstract_h[..., -1]
        b_time = concrete_h[..., -1]
        a_space = abstract_h[..., :-1]
        a_space_norm = a_space.norm(dim=-1).clamp(min=1e-8)

        inner_prod = self.lorentz_inner_product(abstract_h, concrete_h)
        numerator = b_time + a_time * c * inner_prod
        sqrt_term = torch.clamp((c * inner_prod) ** 2 - 1.0, min=1e-8)
        denominator = a_space_norm * torch.sqrt(sqrt_term)

        angle_input = torch.clamp(
            numerator / denominator.clamp(min=1e-8),
            min=-1.0 + self.eps,
            max=1.0 - self.eps,
        )
        return torch.acos(angle_input)

    def half_aperture(self, abstract_h: torch.Tensor, c: torch.Tensor, cone_k: float) -> torch.Tensor:
        """
        Half aperture of the entailment cone.
        """
        c = c.clamp(min=1e-6)
        space_norm = abstract_h[..., :-1].norm(dim=-1).clamp(min=1e-8)
        aper_input = torch.clamp(
            (2.0 * cone_k) / (torch.sqrt(c) * space_norm),
            min=-1.0 + self.eps,
            max=1.0 - self.eps,
        )
        return torch.asin(aper_input)

    def product_distance(self, x: torch.Tensor, y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Product-space hyperbolic distance using the selected fusion mode.

        Args:
            x, y: [..., K, d_h + 1]
        Returns:
            dist: [...]
        """
        tree_dist = self.lorentz_distance(x, y, c)  # [..., K]
        return self.fuse_treewise_metric(tree_dist)

    def product_exterior_angle(self, abstract_x: torch.Tensor, concrete_y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Exterior angle for each factor.

        Args:
            abstract_x, concrete_y: [..., K, d_h + 1]
        Returns:
            angle: [..., K]
        """
        return self.exterior_angle(abstract_x, concrete_y, c)

    def product_angle_score(self, abstract_x: torch.Tensor, concrete_y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Angular local-to-global similarity under the selected product metric.

        We first fuse the non-negative tree-wise exterior angles and then
        convert the fused angular discrepancy to a similarity via cosine.
        """
        tree_angle = self.product_exterior_angle(abstract_x, concrete_y, c)
        fused_angle = self.fuse_treewise_metric(tree_angle)
        return torch.cos(fused_angle)


class SelfAttentionEncoder(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(SelfAttentionEncoder, self).__init__()
        self.embed_dim = embed_dim
        if input_dim != embed_dim:
            self.input_proj = nn.Linear(input_dim, embed_dim)
        else:
            self.input_proj = nn.Identity()

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

    def forward(self, src):
        projected_src = self.input_proj(src)
        return self.encoder_layer(projected_src)


class FactorizedHyperbolicAlignment(nn.Module, LorentzGeometryMixin):
    """
    Hyperbolic Hierarchical-Compositional Alignment module.

    This module implements the retrieval head in a factorized product Lorentz
    space. It returns local product embeddings, initial anchors, reliability
    scores, OEM aggregation weights, and final outward global anchors.
    """

    def __init__(
        self,
        d_model: int,
        num_factors: int = 4,
        factor_dim: Optional[int] = None,
        tau_anchor: float = 1.00,
        sigma_radial: float = 1.0,
        lambda_radial: float = 1.0,
        lambda_intra: float = 1.0,
        lambda_cross: float = 1.0,
        outward_q: float = 1.0,
        product_metric: str = "l1",
    ):
        super().__init__()
        if factor_dim is None:
            factor_dim = max(1, d_model // num_factors)

        self.d_model = d_model
        self.num_factors = num_factors
        self.factor_dim = factor_dim

        self.txt_factor_proj = nn.Linear(d_model, num_factors * factor_dim)
        self.pcd_factor_proj = nn.Linear(d_model, num_factors * factor_dim)

        self.tau_anchor = nn.Parameter(torch.tensor(float(tau_anchor)))
        self.sigma_radial = sigma_radial
        self.lambda_radial = lambda_radial
        self.lambda_intra = lambda_intra
        self.lambda_cross = lambda_cross
        self.outward_q = outward_q
        self.product_metric = self._normalize_product_metric(product_metric)

    def _masked_mean(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, keepdim: bool = True) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1, keepdim=keepdim)

        mask = mask.bool()
        weight = mask.float().unsqueeze(-1)
        denom = weight.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = (x * weight).sum(dim=1, keepdim=True) / denom
        return out if keepdim else out.squeeze(1)

    def _factor_project(self, x: torch.Tensor, proj: nn.Linear, c: torch.Tensor) -> torch.Tensor:
        """
        Euclidean token -> K factorized Lorentz points.

        Input:  [B, L, d_model]
        Output: [B, L, K, factor_dim + 1]
        """
        B, L, _ = x.shape
        x_factor = proj(x).view(B, L, self.num_factors, self.factor_dim)
        return self.project_to_hyperboloid(x_factor, c)

    def _initial_anchor(self, x: torch.Tensor, proj: nn.Linear, c: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Initial Euclidean semantic anchor G_m^0, then projected to product Lorentz space.

        Output: [B, K, factor_dim + 1]
        """
        g0_euc = self._masked_mean(x, mask=mask, keepdim=True)
        return self._factor_project(g0_euc, proj, c).squeeze(1)

    def _origin_like(self, local_h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Origin of each factor, broadcastable to local_h.
        local_h: [B, L, K, d_h + 1]
        """
        origin_space = torch.zeros_like(local_h[..., :-1])
        origin_time = torch.ones_like(local_h[..., -1:]) * torch.sqrt(1.0 / c.clamp(min=1e-6))
        return torch.cat([origin_space, origin_time], dim=-1)

    def radial_specificity(self, local_h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Tree-specific radial specificity.

        local_h: [B, L, K, d_h + 1]
        Output:  [B, L, K]
        """
        origin = self._origin_like(local_h, c)

        # [B, L, K], no averaging over semantic trees.
        r = self.lorentz_distance(local_h, origin, c)

        sigma = max(float(self.sigma_radial), 1e-6)

        # Normalized softplus form: rho=0 when r=0, rho -> 1 as r grows.
        rho = 1.0 - F.softplus(-r / sigma) / math.log(2.0)
        return rho.clamp(min=0.0, max=1.0)

    def angular_consistency(self, local_h: torch.Tensor, anchor_h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Tree-specific angular consistency.

        We keep the original argument order of product_exterior_angle:
        local leaves are treated as the more abstract nodes, while the global
        anchor is treated as the more concrete node.

        local_h:  [B, L, K, d_h + 1]
        anchor_h: [B, K, d_h + 1]
        Output:   [B, L, K]
        """
        angle = self.product_exterior_angle(
            local_h,                 # [B, L, K, d_h + 1], abstract leaf
            anchor_h.unsqueeze(1),    # [B, 1, K, d_h + 1], concrete anchor
            c,
        )                             # [B, L, K]
        theta = angle / math.pi
        return (1.0 - theta).clamp(min=0.0, max=1.0)

    def compute_reliability(
        self,
        local_h: torch.Tensor,
        own_anchor_h: torch.Tensor,
        cross_anchor_h: torch.Tensor,
        c: torch.Tensor,
        local_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Tree-specific reliability.

        local_h: [B, L, K, d_h + 1]
        Output:  [B, L, K]
        """
        rho_rad = self.radial_specificity(local_h, c)                       # [B, L, K]
        rho_intra = self.angular_consistency(local_h, own_anchor_h, c)      # [B, L, K]
        rho_cross = self.angular_consistency(local_h, cross_anchor_h, c)    # [B, L, K]

        denom = max(self.lambda_radial + self.lambda_intra + self.lambda_cross, 1e-6)
        rho = (
            self.lambda_radial * rho_rad
            + self.lambda_intra * rho_intra
            + self.lambda_cross * rho_cross
        ) / denom
        rho = rho.clamp(min=0.0, max=1.0)

        if local_mask is not None:
            rho = rho.masked_fill(~local_mask.bool().unsqueeze(-1), -1e4)
        return rho

    def reliability_to_weights(self, rho: torch.Tensor, local_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Tree-wise OEM aggregation coefficients.

        rho:    [B, L, K]
        Output: [B, L, K]
        """
        tau = self._clamp_temperature(self.tau_anchor)
        logits = rho / tau
        if local_mask is not None:
            logits = logits.masked_fill(~local_mask.bool().unsqueeze(-1), -1e9)

        # Softmax over local leaves within each semantic tree.
        return F.softmax(logits, dim=1)

    def outward_aggregate(
        self,
        local_h: torch.Tensor,
        weights: torch.Tensor,
        c: torch.Tensor,
        local_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Reliability-guided outward aggregation in product Lorentz space.

        local_h: [B, L, K, d_h + 1]
        weights: [B, L, K]
        return:  [B, K, d_h + 1]
        """
        if local_mask is not None:
            weights = weights * local_mask.float().unsqueeze(-1)

        time = local_h[..., -1].clamp(min=1e-6)      # [B, L, K]
        outward = torch.pow(time, self.outward_q)    # [B, L, K]

        # Keep the radial lift while using tree-specific reliability weights.
        factor_weights = weights * outward           # [B, L, K]
        factor_weights = factor_weights / factor_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)

        # Extrinsic weighted mean. For stability we project the weighted space-like
        # part back to the hyperboloid. This keeps the original engineering style.
        aggregated_space = (factor_weights.unsqueeze(-1) * local_h[..., :-1]).sum(dim=1)
        return self.project_to_hyperboloid(aggregated_space, c)

    def forward(
        self,
        txt_euc: torch.Tensor,
        pcd_euc: torch.Tensor,
        c: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
        pcd_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        txt_local_h = self._factor_project(txt_euc, self.txt_factor_proj, c)
        pcd_local_h = self._factor_project(pcd_euc, self.pcd_factor_proj, c)

        txt_g0_h = self._initial_anchor(txt_euc, self.txt_factor_proj, c, mask=txt_mask)
        pcd_g0_h = self._initial_anchor(pcd_euc, self.pcd_factor_proj, c, mask=pcd_mask)

        txt_rho = self.compute_reliability(
            txt_local_h, own_anchor_h=txt_g0_h, cross_anchor_h=pcd_g0_h, c=c, local_mask=txt_mask
        )
        pcd_rho = self.compute_reliability(
            pcd_local_h, own_anchor_h=pcd_g0_h, cross_anchor_h=txt_g0_h, c=c, local_mask=pcd_mask
        )

        txt_weights = self.reliability_to_weights(txt_rho, local_mask=txt_mask)
        pcd_weights = self.reliability_to_weights(pcd_rho, local_mask=pcd_mask)

        txt_global_h = self.outward_aggregate(txt_local_h, txt_weights, c=c, local_mask=txt_mask)
        pcd_global_h = self.outward_aggregate(pcd_local_h, pcd_weights, c=c, local_mask=pcd_mask)

        return {
            "txt_local_h": txt_local_h,
            "pcd_local_h": pcd_local_h,
            "txt_global_h": txt_global_h,
            "pcd_global_h": pcd_global_h,
            "txt_g0_h": txt_g0_h,
            "pcd_g0_h": pcd_g0_h,
            "txt_rho": txt_rho,
            "pcd_rho": pcd_rho,
            "txt_weights": txt_weights,
            "pcd_weights": pcd_weights,
        }

    def forward_pairwise(
        self,
        txt_euc: torch.Tensor,
        pcd_euc: torch.Tensor,
        c: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
        pcd_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Pair-wise cross-conditioned HHCA for retrieval evaluation.

        Input:
            txt_euc: [B_t, L_t, D]
            pcd_euc: [B_p, L_p, D]

        Output:
            txt_global_h_pair: [B_t, B_p, K, d_h + 1]
            pcd_global_h_pair: [B_t, B_p, K, d_h + 1]
        """
        # ---------- local product embeddings ----------
        txt_local_h = self._factor_project(txt_euc, self.txt_factor_proj, c)
        pcd_local_h = self._factor_project(pcd_euc, self.pcd_factor_proj, c)

        # txt_local_h: [B_t, L_t, K, d_h+1]
        # pcd_local_h: [B_p, L_p, K, d_h+1]

        txt_g0_h = self._initial_anchor(
            txt_euc,
            self.txt_factor_proj,
            c,
            mask=txt_mask,
        )  # [B_t, K, d_h+1]

        pcd_g0_h = self._initial_anchor(
            pcd_euc,
            self.pcd_factor_proj,
            c,
            mask=pcd_mask,
        )  # [B_p, K, d_h+1]

        denom = max(
            self.lambda_radial + self.lambda_intra + self.lambda_cross,
            1e-6,
        )
        tau = self._clamp_temperature(self.tau_anchor)

        # ============================================================
        # 1) Text-side pair-wise reliability
        # ============================================================

        txt_rho_rad = self.radial_specificity(txt_local_h, c)          # [B_t, L_t, K]
        txt_rho_intra = self.angular_consistency(
            txt_local_h,
            txt_g0_h,
            c,
        )                                                            # [B_t, L_t, K]

        # Cross angle: each text token under every candidate point-cloud anchor.
        # Keep the original order: local leaf as abstract, global anchor as concrete.
        txt_cross_angle = self.product_exterior_angle(
            txt_local_h.unsqueeze(1),              # [B_t, 1,   L_t, K, d_h+1]
            pcd_g0_h.unsqueeze(0).unsqueeze(2),    # [1,   B_p, 1,   K, d_h+1]
            c,
        )                                          # [B_t, B_p, L_t, K]

        txt_rho_cross = (1.0 - txt_cross_angle / math.pi).clamp(
            min=0.0,
            max=1.0,
        )                                          # [B_t, B_p, L_t, K]

        txt_rho_pair = (
            self.lambda_radial * txt_rho_rad.unsqueeze(1)
            + self.lambda_intra * txt_rho_intra.unsqueeze(1)
            + self.lambda_cross * txt_rho_cross
        ) / denom                                  # [B_t, B_p, L_t, K]

        txt_rho_pair = txt_rho_pair.clamp(min=0.0, max=1.0)

        if txt_mask is not None:
            txt_rho_pair = txt_rho_pair.masked_fill(
                ~txt_mask.bool().unsqueeze(1).unsqueeze(-1),
                -1e4,
            )

        txt_weights_pair = F.softmax(
            txt_rho_pair / tau,
            dim=2,
        )                                          # [B_t, B_p, L_t, K]

        # Pair-wise outward aggregation for text.
        txt_time = txt_local_h[..., -1].clamp(min=1e-6)                # [B_t, L_t, K]
        txt_outward = torch.pow(txt_time, self.outward_q)              # [B_t, L_t, K]

        txt_factor_weights = txt_weights_pair * txt_outward.unsqueeze(1)  # [B_t, B_p, L_t, K]

        txt_factor_weights = txt_factor_weights / txt_factor_weights.sum(
            dim=2,
            keepdim=True,
        ).clamp(min=1e-8)

        txt_pair_space = (
            txt_factor_weights.unsqueeze(-1)
            * txt_local_h[..., :-1].unsqueeze(1)
        ).sum(dim=2)                                                  # [B_t, B_p, K, d_h]

        txt_global_h_pair = self.project_to_hyperboloid(
            txt_pair_space,
            c,
        )                                                            # [B_t, B_p, K, d_h+1]

        # ============================================================
        # 2) Point-cloud-side pair-wise reliability
        # ============================================================

        pcd_rho_rad = self.radial_specificity(pcd_local_h, c)          # [B_p, L_p, K]
        pcd_rho_intra = self.angular_consistency(
            pcd_local_h,
            pcd_g0_h,
            c,
        )                                                            # [B_p, L_p, K]

        # Cross angle: each point token under every candidate text anchor.
        # Keep the original order: local leaf as abstract, global anchor as concrete.
        pcd_cross_angle = self.product_exterior_angle(
            pcd_local_h.unsqueeze(0),              # [1,   B_p, L_p, K, d_h+1]
            txt_g0_h.unsqueeze(1).unsqueeze(2),    # [B_t, 1,   1,   K, d_h+1]
            c,
        )                                          # [B_t, B_p, L_p, K]

        pcd_rho_cross = (1.0 - pcd_cross_angle / math.pi).clamp(
            min=0.0,
            max=1.0,
        )                                          # [B_t, B_p, L_p, K]

        pcd_rho_pair = (
            self.lambda_radial * pcd_rho_rad.unsqueeze(0)
            + self.lambda_intra * pcd_rho_intra.unsqueeze(0)
            + self.lambda_cross * pcd_rho_cross
        ) / denom                                  # [B_t, B_p, L_p, K]

        pcd_rho_pair = pcd_rho_pair.clamp(min=0.0, max=1.0)

        if pcd_mask is not None:
            pcd_rho_pair = pcd_rho_pair.masked_fill(
                ~pcd_mask.bool().unsqueeze(0).unsqueeze(-1),
                -1e4,
            )

        pcd_weights_pair = F.softmax(
            pcd_rho_pair / tau,
            dim=2,
        )                                          # [B_t, B_p, L_p, K]

        # Pair-wise outward aggregation for point cloud.
        pcd_time = pcd_local_h[..., -1].clamp(min=1e-6)                # [B_p, L_p, K]
        pcd_outward = torch.pow(pcd_time, self.outward_q)              # [B_p, L_p, K]

        pcd_factor_weights = pcd_weights_pair * pcd_outward.unsqueeze(0)  # [B_t, B_p, L_p, K]

        pcd_factor_weights = pcd_factor_weights / pcd_factor_weights.sum(
            dim=2,
            keepdim=True,
        ).clamp(min=1e-8)

        pcd_pair_space = (
            pcd_factor_weights.unsqueeze(-1)
            * pcd_local_h[..., :-1].unsqueeze(0)
        ).sum(dim=2)                                                  # [B_t, B_p, K, d_h]

        pcd_global_h_pair = self.project_to_hyperboloid(
            pcd_pair_space,
            c,
        )                                                            # [B_t, B_p, K, d_h+1]

        return {
            "txt_global_h_pair": txt_global_h_pair,
            "pcd_global_h_pair": pcd_global_h_pair,
            "txt_weights_pair": txt_weights_pair,
            "pcd_weights_pair": pcd_weights_pair,
            "txt_rho_pair": txt_rho_pair,
            "pcd_rho_pair": pcd_rho_pair,
        }

class LorentzLoss(nn.Module, LorentzGeometryMixin):
    def __init__(
        self,
        temperature=0.07,
        entailment_lambda=0.2,
        cone_k=0.1,
        global_local_lambda=1.0,
        intra_lambda=0.5,
        reliability_lambda=10.0,
        entailment_alpha=0.1,
        eta_inter=1.0,
        eta_intra=1.2,
        global_local_temp=None,
        product_metric: str = "l1",
        local_global_metric: str = "angle",
    ):
        super().__init__()

        self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        if global_local_temp is None:
            global_local_temp = temperature
        self.global_local_temperature = nn.Parameter(torch.tensor(float(global_local_temp)))

        # Keep old argument names in RetrievalModel for compatibility with train.py.
        self.entailment_lambda = entailment_lambda      # lambda_g for global ordering branch
        self.global_local_lambda = global_local_lambda  # beta for local-global contrastive
        self.intra_lambda = intra_lambda                # lambda_l for local-global ordering branch
        self.reliability_lambda = reliability_lambda    # eta for reliability regularization

        self.entailment_alpha = entailment_alpha
        self.eta_inter = eta_inter
        self.eta_intra = eta_intra
        self.cone_k = cone_k
        self.product_metric = self._normalize_product_metric(product_metric)
        self.local_global_metric = str(local_global_metric).strip().lower()
        if self.local_global_metric not in {"angle", "distance"}:
            raise ValueError("local_global_metric must be 'angle' or 'distance'.")

    # -----------------------------
    # Contrastive losses
    # -----------------------------

    def global_contrastive_loss(self, txt_global_h, pcd_global_h, pos_mask, c):
        """
        Multi-positive global contrastive loss using negative product distance.
        txt_global_h, pcd_global_h: [B, K, d_h + 1]
        """
        dist = self.product_distance(txt_global_h.unsqueeze(1), pcd_global_h.unsqueeze(0), c)  # [B, B]
        temp = self._clamp_temperature(self.temperature)
        logits = -dist / temp

        numerator_i = torch.logsumexp(logits.masked_fill(~pos_mask, -float("inf")), dim=1)
        denominator_i = torch.logsumexp(logits, dim=1)
        loss_i = (denominator_i - numerator_i).mean()

        logits_t = logits.T
        pos_mask_t = pos_mask.T
        numerator_t = torch.logsumexp(logits_t.masked_fill(~pos_mask_t, -float("inf")), dim=1)
        denominator_t = torch.logsumexp(logits_t, dim=1)
        loss_t = (denominator_t - numerator_t).mean()

        return 0.5 * (loss_i + loss_t)

    def _select_valid_local_tokens(
        self,
        local_h: torch.Tensor,
        reliability: torch.Tensor,
        local_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        local_h:     [B, L, K, d_h + 1]
        reliability: [B, L] or [B, L, K]
        local_mask:  [B, L] or None
        returns:
            local_valid: [N_valid, K, d_h + 1]
            rho_valid:   [N_valid] or [N_valid, K]
            owner_idx:   [N_valid]
        """
        B, L = local_h.shape[:2]
        if local_mask is None:
            owner_idx = torch.arange(B, device=local_h.device).unsqueeze(1).expand(B, L).reshape(-1)
            local_valid = local_h.reshape(B * L, *local_h.shape[2:])
            if reliability.dim() == 3:
                rho_valid = reliability.reshape(B * L, reliability.shape[-1])
            else:
                rho_valid = reliability.reshape(B * L)
            return local_valid, rho_valid, owner_idx

        mask = local_mask.bool()
        owner_idx = torch.arange(B, device=local_h.device).unsqueeze(1).expand(B, L)[mask]
        return local_h[mask], reliability[mask], owner_idx

    def local_to_global_contrastive_loss_with_c(
        self,
        local_h: torch.Tensor,
        global_h: torch.Tensor,
        pos_mask: torch.Tensor,
        reliability: torch.Tensor,
        c: torch.Tensor,
        local_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        local_valid, rho_valid, owner_idx = self._select_valid_local_tokens(
            local_h, reliability, local_mask
        )
        if local_valid.numel() == 0:
            return global_h.new_tensor(0.0)

        # Aggregation uses tree-specific reliability [B, L, K].
        # The adaptive temperature in local-to-global contrastive loss still
        # needs a token-level scalar, so we average only here.
        if rho_valid.dim() > 1:
            rho_valid = rho_valid.mean(dim=-1)

        # local_valid: [N_valid, K, d_h+1]
        # global_h:    [B, K, d_h+1]
        if self.local_global_metric == "distance":
            # Keep raw product geodesic distance, matching global contrastive
            # learning. The angle's division by pi does not apply to distance.
            dissimilarity = self.product_distance(
                local_valid.unsqueeze(1), global_h.unsqueeze(0), c
            )
        else:
            tree_alpha = self.product_exterior_angle(
                local_valid.unsqueeze(1),   # [N_valid, 1, K, d_h+1]
                global_h.unsqueeze(0),      # [1, B, K, d_h+1]
                c,
            )                               # [N_valid, B, K]
            dissimilarity = self.fuse_treewise_metric(tree_alpha) / math.pi

        base_temp = self._clamp_temperature(self.global_local_temperature)
        adaptive_temp = base_temp * torch.exp(
            (1.0 - rho_valid).clamp(0.0, 1.0) / 2.0
        )

        logits = -dissimilarity / adaptive_temp.unsqueeze(-1).clamp(min=1e-2)
        local_pos_mask = pos_mask[owner_idx]  # [N_valid, B]
        numerator = torch.logsumexp(
            logits.masked_fill(~local_pos_mask, -float("inf")),
            dim=-1
        )
        denominator = torch.logsumexp(logits, dim=-1)

        return (denominator - numerator).mean()

    def piecewise_continuous_entail_loss(self, angle, aperture, eta):
        residual = angle - eta * aperture
        return F.relu(residual) + self.entailment_alpha * angle

    def ordering_energy(self, abstract_h: torch.Tensor, concrete_h: torch.Tensor, c: torch.Tensor, eta: float) -> torch.Tensor:
        """
        Product-space entailment energy E(A, B).

        abstract_h, concrete_h: [..., K, d_h + 1]
        return: [...]
        """
        angle = self.product_exterior_angle(abstract_h, concrete_h, c)       # [..., K]
        aperture = self.half_aperture(abstract_h, c, self.cone_k)            # [..., K]
        piecewise = self.piecewise_continuous_entail_loss(angle, aperture, eta=eta)
        return self.fuse_treewise_metric(piecewise)

    def global_ordering_loss(self, txt_global_h, pcd_global_h, pos_mask, c):
        """
        Cross-modal global ordering: text global anchor entails 3D global anchor.
        Only positive text-point pairs are constrained.
        """
        energy = self.ordering_energy(
            txt_global_h.unsqueeze(1),
            pcd_global_h.unsqueeze(0),
            c=c,
            eta=self.eta_inter,
        )  # [B, B]
        masked = energy * pos_mask.float()
        return masked.sum() / pos_mask.sum().clamp(min=1.0)

    def intra_modal_local_global_ordering_loss(
        self,
        local_h: torch.Tensor,
        global_h: torch.Tensor,
        c: torch.Tensor,
        local_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Local tokens are partial/abstract nodes; the final global anchor is
        treated as the more concrete node.
        """
        B, L = local_h.shape[:2]
        if local_mask is None:
            local_valid = local_h.reshape(B * L, *local_h.shape[2:])
            owner_idx = torch.arange(B, device=local_h.device).unsqueeze(1).expand(B, L).reshape(-1)
        else:
            mask = local_mask.bool()
            if mask.sum() == 0:
                return global_h.new_tensor(0.0)
            local_valid = local_h[mask]
            owner_idx = torch.arange(B, device=local_h.device).unsqueeze(1).expand(B, L)[mask]

        global_valid = global_h[owner_idx]
        return self.ordering_energy(local_valid, global_valid, c=c, eta=self.eta_intra).mean()

    # -----------------------------
    # Reliability regularization
    # -----------------------------

    # def reliability_regularization(self, weights: torch.Tensor, local_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    #     """
    #     Entropy regularization on OEM aggregation coefficients.

    #     The paper form can be written as -H(a). For numerical/logging stability,
    #     we minimize the equivalent non-negative form 1 - H(a) / log(L_valid).
    #     It has the same optimum: high-entropy aggregation early in training.
    #     """
    #     w = weights.clamp(min=1e-8)
    #     if local_mask is None:
    #         entropy = -(w * torch.log(w)).sum(dim=1)
    #         max_entropy = math.log(max(weights.shape[1], 2))
    #     else:
    #         mask = local_mask.bool()
    #         entropy = -(w * torch.log(w) * mask.float()).sum(dim=1)
    #         valid_len = mask.float().sum(dim=1).clamp(min=2.0)
    #         max_entropy = torch.log(valid_len)
    #         return (1.0 - entropy / max_entropy.clamp(min=1e-8)).mean()

    #     return (1.0 - entropy / max_entropy).mean()

    def reliability_regularization(
        self,
        weights: torch.Tensor,
        local_mask: Optional[torch.Tensor] = None,
        h_min: float = 0.35,
    ) -> torch.Tensor:
        """
        Entropy regularization on tree-wise aggregation weights.

        weights:    [B, L] or [B, L, K]
        local_mask: [B, L] or None

        Penalize only when normalized entropy is lower than h_min.
        This prevents early collapse but does not force uniform aggregation.
        """
        eps = 1e-8

        if weights.dim() == 2:
            # Backward-compatible path for old checkpoints/debugging.
            if local_mask is not None:
                local_mask = local_mask.bool()
                weights = weights.masked_fill(~local_mask, 0.0)
                valid_len = local_mask.float().sum(dim=1).clamp(min=2.0)
            else:
                valid_len = torch.full(
                    (weights.shape[0],),
                    weights.shape[1],
                    device=weights.device,
                    dtype=weights.dtype,
                ).clamp(min=2.0)

            entropy = -(weights * torch.log(weights + eps)).sum(dim=1)
            entropy_norm = entropy / torch.log(valid_len)
            loss = F.relu(h_min - entropy_norm).pow(2)
            return loss.mean()

        # Tree-wise path: weights [B, L, K].
        if local_mask is not None:
            local_mask = local_mask.bool()
            weights = weights.masked_fill(~local_mask.unsqueeze(-1), 0.0)
            valid_len = local_mask.float().sum(dim=1).clamp(min=2.0)  # [B]
        else:
            valid_len = torch.full(
                (weights.shape[0],),
                weights.shape[1],
                device=weights.device,
                dtype=weights.dtype,
            ).clamp(min=2.0)

        # Entropy over leaves, separately for each semantic tree.
        entropy = -(weights * torch.log(weights + eps)).sum(dim=1)   # [B, K]
        entropy_norm = entropy / torch.log(valid_len).unsqueeze(-1)  # [B, K]
        loss = F.relu(h_min - entropy_norm).pow(2)
        return loss.mean()

    def forward(
        self,
        txt_global_h,
        pcd_global_h,
        txt_local_h,
        pcd_local_h,
        pc_indices,
        c,
        txt_reliability,
        pcd_reliability,
        txt_weights,
        pcd_weights,
        txt_local_mask=None,
        return_details=False,
    ):
        pos_mask = pc_indices.unsqueeze(1) == pc_indices.unsqueeze(0)

        # 1) Global multi-positive contrastive loss.
        loss_global_cont = self.global_contrastive_loss(txt_global_h, pcd_global_h, pos_mask, c)

        # 2) Local-to-global contrastive loss with reliability-adaptive temperature.
        loss_gl_p2t = self.local_to_global_contrastive_loss_with_c(
            pcd_local_h,
            txt_global_h,
            pos_mask,
            reliability=pcd_reliability,
            c=c,
            local_mask=None,
        )
        loss_gl_t2p = self.local_to_global_contrastive_loss_with_c(
            txt_local_h,
            pcd_global_h,
            pos_mask,
            reliability=txt_reliability,
            c=c,
            local_mask=txt_local_mask,
        )
        loss_global_local = 0.5 * (loss_gl_p2t + loss_gl_t2p)

        # 3) Global cross-modal ordering.
        loss_global_ord = self.global_ordering_loss(txt_global_h, pcd_global_h, pos_mask, c)

        # 4) Intra-modal local-to-global ordering (Eq. 16).
        # Ablation: --loss_intra_lambda 0 disables this complete term, including
        # both the cone hinge and alpha-angle penalty, and skips its computation.
        if self.intra_lambda != 0.0:
            loss_txt_intra = self.intra_modal_local_global_ordering_loss(
                txt_local_h, txt_global_h, c=c, local_mask=txt_local_mask
            )
            loss_pcd_intra = self.intra_modal_local_global_ordering_loss(
                pcd_local_h, pcd_global_h, c=c, local_mask=None
            )
            loss_intra = 0.5 * (loss_txt_intra + loss_pcd_intra)
        else:
            loss_intra = txt_global_h.new_zeros(())

        # 5) Reliability entropy regularization on OEM weights.
        loss_txt_rel = self.reliability_regularization(txt_weights, local_mask=txt_local_mask)
        loss_pcd_rel = self.reliability_regularization(pcd_weights, local_mask=None)
        loss_rel = 0.5 * (loss_txt_rel + loss_pcd_rel)

        weighted_global_cont = loss_global_cont
        weighted_global_local = self.global_local_lambda * loss_global_local
        weighted_global_ord = self.entailment_lambda * loss_global_ord
        weighted_intra = self.intra_lambda * loss_intra
        weighted_rel = self.reliability_lambda * loss_rel

        total_loss = (
            weighted_global_cont
            + weighted_global_local
            + weighted_global_ord
            + weighted_intra
            + weighted_rel
        )

        if return_details:
            loss_dict = {
                "total_loss": total_loss.detach(),

                # raw losses
                "loss_global_cont": loss_global_cont.detach(),
                "loss_global_local": loss_global_local.detach(),
                "loss_global_ord": loss_global_ord.detach(),
                "loss_intra": loss_intra.detach(),
                "loss_rel": loss_rel.detach(),

                # weighted losses
                "weighted_global_cont": weighted_global_cont.detach(),
                "weighted_global_local": weighted_global_local.detach(),
                "weighted_global_ord": weighted_global_ord.detach(),
                "weighted_intra": weighted_intra.detach(),
                "weighted_rel": weighted_rel.detach(),
            }
            return total_loss, loss_dict

        return total_loss


class RetrievalModel(nn.Module, LorentzGeometryMixin):
    def __init__(
        self,
        d_model: int,
        d_txt: int,
        d_pcd: int,
        n_head: int,
        dropout: float = 0.1,
        num_layers: int = 6,
        hyperbolic_c: float = 1.0,
        loss_temp: float = 0.07,
        loss_lambda: float = 0.1,
        loss_global_local_lambda: float = 1.0,
        loss_intra_lambda: float = 0.5,
        loss_uncertainty_lambda: float = 10.0,
        loss_entail_alpha: float = 0.1,
        loss_eta_inter: float = 1.0,
        loss_eta_intra: float = 1.2,
        loss_global_local_temp: float = 0.07,
        # New HHCA arguments. They have defaults, so old train.py/inference.py still work.
        num_factors: int = 32,
        factor_dim: Optional[int] = None,
        tau_anchor: float = 1.00,
        sigma_radial: float = 1.0,
        lambda_radial: float = 1.0,
        lambda_reliability_intra: float = 1.0,
        lambda_reliability_cross: float = 1.0,
        outward_q: float = 2.0,
        product_metric: str = "l1",
        local_global_metric: str = "angle",
    ):
        super(RetrievalModel, self).__init__()

        # One flag controls all tree-wise geometric fusion used by distance,
        # local-global angle, and ordering energy.
        self.product_metric = self._normalize_product_metric(product_metric)

        self.text_encoder = nn.ModuleList(
            [
                SelfAttentionEncoder(
                    d_txt if i == 0 else d_model,
                    d_model,
                    n_head,
                    ff_dim=d_model * 4,
                    dropout=dropout,
                )
                for i in range(num_layers)
            ]
        )
        self.pcd_encoder = nn.ModuleList(
            [
                SelfAttentionEncoder(
                    d_pcd if i == 0 else d_model,
                    d_model,
                    n_head,
                    ff_dim=d_model * 4,
                    dropout=dropout,
                )
                for i in range(num_layers)
            ]
        )

        self.hhca = FactorizedHyperbolicAlignment(
            d_model=d_model,
            num_factors=num_factors,
            factor_dim=factor_dim,
            tau_anchor=tau_anchor,
            sigma_radial=sigma_radial,
            lambda_radial=lambda_radial,
            lambda_intra=lambda_reliability_intra,
            lambda_cross=lambda_reliability_cross,
            outward_q=outward_q,
            product_metric=self.product_metric,
        )

        self.log_c = nn.Parameter(torch.tensor(math.log(hyperbolic_c)))
        self.log_alpha_txt = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d_model))))
        self.log_alpha_pcd = nn.Parameter(torch.tensor(math.log(1.0 / math.sqrt(d_model))))

        self.loss_fn = LorentzLoss(
            temperature=loss_temp,
            entailment_lambda=loss_lambda,
            cone_k=0.1,
            global_local_lambda=loss_global_local_lambda,
            intra_lambda=loss_intra_lambda,
            reliability_lambda=loss_uncertainty_lambda,
            entailment_alpha=loss_entail_alpha,
            eta_inter=loss_eta_inter,
            eta_intra=loss_eta_intra,
            global_local_temp=loss_global_local_temp,
            product_metric=self.product_metric,
            local_global_metric=local_global_metric,
        )
        self.local_global_metric = self.loss_fn.local_global_metric

    def _encode_tokens(self, txt: torch.Tensor, point_cloud: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in self.text_encoder:
            txt = layer(txt)

        for layer in self.pcd_encoder:
            point_cloud = layer(point_cloud)

        return txt, point_cloud

    def forward(
        self,
        txt: torch.Tensor,
        point_cloud: torch.Tensor,
        text_mask: torch.Tensor = None,
        pc_indices: torch.Tensor = None,
        return_details: bool = False,
    ):
        txt, point_cloud = self._encode_tokens(txt, point_cloud)

        c = torch.exp(self.log_c).clamp(0.1, 10.0)
        alpha_txt = torch.exp(self.log_alpha_txt)
        alpha_pcd = torch.exp(self.log_alpha_pcd)

        txt_scaled = txt * alpha_txt
        pcd_scaled = point_cloud * alpha_pcd

        if self.training:
            hhca_out = self.hhca(
                txt_scaled,
                pcd_scaled,
                c=c,
                txt_mask=text_mask,
                pcd_mask=None,
            )

            txt_global_h = hhca_out["txt_global_h"]
            pcd_global_h = hhca_out["pcd_global_h"]

            if pc_indices is None:
                raise ValueError("pc_indices must be provided during training.")

            return self.loss_fn(
                txt_global_h=txt_global_h,
                pcd_global_h=pcd_global_h,
                txt_local_h=hhca_out["txt_local_h"],
                pcd_local_h=hhca_out["pcd_local_h"],
                pc_indices=pc_indices,
                c=c,
                txt_reliability=hhca_out["txt_rho"],
                pcd_reliability=hhca_out["pcd_rho"],
                txt_weights=hhca_out["txt_weights"],
                pcd_weights=hhca_out["pcd_weights"],
                txt_local_mask=text_mask,
                return_details=return_details,
            )

        # ============================================================
        # Evaluation: pair-wise cross-conditioned HHCA
        # ============================================================
        hhca_pair_out = self.hhca.forward_pairwise(
            txt_scaled,
            pcd_scaled,
            c=c,
            txt_mask=text_mask,
            pcd_mask=None,
        )

        txt_global_h_pair = hhca_pair_out["txt_global_h_pair"]
        pcd_global_h_pair = hhca_pair_out["pcd_global_h_pair"]

        similarity_matrix = -self.product_distance(
            txt_global_h_pair,
            pcd_global_h_pair,
            c=c,
        )  # [B_t, B_p]

        return similarity_matrix
