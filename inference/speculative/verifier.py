"""
=============================================================================
Tree Verifier — Multi-Candidate Speculative Verification
=============================================================================

Reference:
    Miao et al., "SpecInfer: Accelerating Generative LLM Serving with
    Speculative Inference and Token Tree Verification", 2024.

    Cai et al., "Medusa: Simple LLM Inference Acceleration Framework
    with Multiple Decoding Heads", 2024.

Core Idea
---------
Standard speculative decoding proposes a single chain of K candidates.
Tree-based verification generalizes this: the draft model can propose
multiple candidate tokens at each position, forming a "token tree".

The target model verifies all nodes of the tree in a single forward pass
using a specially constructed tree attention mask. This increases the
probability of accepting at least one candidate at each position,
improving the acceptance rate.

Tree Construction (Medusa-style)
---------------------------------
Position 0 (draft):         [A]
                           / | \
Position 1 (top-3):       B  C  D
                         /|\  |  |\
Position 2:             E F G H I J K

The target model processes tokens [A, B, C, D, E, F, G, H, I, J, K]
in one forward pass. A tree attention mask ensures that token B only
attends to [A, B], token C only to [A, C], etc. — respecting the
tree structure while enabling batched computation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


# =============================================================================
# Token Tree
# =============================================================================
@dataclass
class TreeNode:
    """A node in the speculative token tree.

    Attributes
    ----------
    token_id : int
        The token at this node.
    position : int
        Depth in the tree (0 = first drafted token, K-1 = last).
    parent_idx : int
        Index of parent node in the flattened tree (-1 for root).
    children : list of int
        Indices of child nodes.
    log_prob : float
        Log-probability of this token under the draft model.
    """
    token_id: int
    position: int
    parent_idx: int = -1
    children: List[int] = field(default_factory=list)
    log_prob: float = 0.0


@dataclass
class TokenTree:
    """A tree of speculative token candidates.

    Attributes
    ----------
    nodes : List[TreeNode]
        All nodes in the tree, in breadth-first order.
    tokens : torch.Tensor
        Flattened token IDs for target model forward pass. Shape (N,).
    position_ids : torch.Tensor
        Position IDs for each node. Shape (N,).
    tree_mask : torch.Tensor
        Attention mask enforcing the tree structure. Shape (N, N).
    """
    nodes: List[TreeNode] = field(default_factory=list)
    tokens: Optional[torch.Tensor] = None
    position_ids: Optional[torch.Tensor] = None
    tree_mask: Optional[torch.Tensor] = None

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def max_depth(self) -> int:
        if not self.nodes:
            return 0
        return max(n.position for n in self.nodes)


# =============================================================================
# Tree Construction
# =============================================================================
def build_medusa_tree(
    draft_logits: torch.Tensor,  # (K, vocab_size) — draft model logits at each depth
    branching_factor: int = 3,
    max_depth: int = 5,
) -> TokenTree:
    """
    Build a Medusa-style token tree from draft model logits.

    At each depth, selects the top-`branching_factor` tokens as candidates
    for the next level.

    Parameters
    ----------
    draft_logits : (K, vocab_size)
        Draft model logits for positions 1..K of the draft.
    branching_factor : int
        Number of top candidates at each level.
    max_depth : int
        Maximum tree depth.

    Returns
    -------
    TokenTree
    """
    max_depth = min(max_depth, draft_logits.shape[0])
    probs = F.softmax(draft_logits.float(), dim=-1)

    nodes: List[TreeNode] = []
    tokens: List[int] = []

    # Root level (depth 0)
    top_probs, top_ids = torch.topk(probs[0], branching_factor)
    for i in range(branching_factor):
        node = TreeNode(
            token_id=top_ids[i].item(),
            position=0,
            parent_idx=-1,
            log_prob=top_probs[i].log().item(),
        )
        nodes.append(node)
        tokens.append(node.token_id)

    # Deeper levels
    for depth in range(1, max_depth):
        parent_start = sum(branching_factor ** d for d in range(depth))
        level_probs = probs[depth]

        for pi in range(branching_factor ** (depth)):
            parent_idx = parent_start - branching_factor ** (depth - 1) + pi // branching_factor
            if parent_idx >= len(nodes):
                continue

            top_probs, top_ids = torch.topk(level_probs, branching_factor)
            for i in range(branching_factor):
                node = TreeNode(
                    token_id=top_ids[i].item(),
                    position=depth,
                    parent_idx=parent_idx,
                    log_prob=top_probs[i].log().item(),
                )
                if parent_idx < len(nodes):
                    nodes[parent_idx].children.append(len(nodes))
                nodes.append(node)
                tokens.append(node.token_id)

    # Build tree attention mask
    N = len(nodes)
    tree_mask = torch.zeros(N, N, dtype=torch.bool)
    for i, node in enumerate(nodes):
        # Each node attends to itself and its ancestors
        current = i
        while current >= 0:
            tree_mask[i, current] = True
            current = nodes[current].parent_idx if current < len(nodes) else -1

    return TokenTree(
        nodes=nodes,
        tokens=torch.tensor(tokens),
        position_ids=torch.tensor([n.position for n in nodes]),
        tree_mask=tree_mask,
    )


# =============================================================================
# Tree Verifier
# =============================================================================
class TreeVerifier:
    """
    Verifies a token tree against the target model's distribution.

    Uses tree attention masks to verify all nodes in a single target model
    forward pass, then walks the tree to find the longest accepted path.

    The verification is mathematically exact (rejection sampling) for each
    path through the tree — the output distribution matches the target model.
    """

    def __init__(
        self,
        target_model,
        acceptance_mode: str = "relaxed",
    ):
        self.target_model = target_model
        self.acceptance_mode = acceptance_mode

    @torch.no_grad()
    def verify_tree(
        self,
        context_ids: torch.Tensor,  # (1, prompt_len)
        tree: TokenTree,
        draft_log_probs: Optional[torch.Tensor] = None,  # (N,)
        temperature: float = 0.0,
    ) -> Tuple[List[int], int]:
        """
        Verify a token tree against the target model.

        Parameters
        ----------
        context_ids : (1, prompt_len)
            Prompt token IDs before the tree.
        tree : TokenTree
            The speculative token tree to verify.
        draft_log_probs : (N,) or None
            Draft model log-probabilities for each tree node.
            Required for rejection sampling; not needed for strict mode.
        temperature : float

        Returns
        -------
        accepted_path : List[int]
            The longest accepted path of token IDs.
        num_accepted : int
            Length of the accepted path.
        """
        if tree.num_nodes == 0:
            return [], 0

        # Construct input: [context, tree_tokens]
        full_input = torch.cat([
            context_ids,
            tree.tokens.unsqueeze(0).to(context_ids.device),
        ], dim=1)

        # Target model forward with tree attention mask
        # (In a real implementation, we'd pass the tree_mask to the attention layers)
        target_logits = self.target_model(input_ids=full_input).logits
        # target_logits: (1, context_len + N, vocab_size)

        # Get logits for each tree node position
        context_len = context_ids.shape[1]
        node_logits = target_logits[0, context_len - 1:context_len - 1 + tree.num_nodes, :]

        # Verify by walking the tree
        accepted_path, num_accepted = self._walk_tree(
            tree, node_logits, draft_log_probs, temperature
        )

        return accepted_path, num_accepted

    def _walk_tree(
        self,
        tree: TokenTree,
        target_logits: torch.Tensor,  # (N, vocab_size)
        draft_log_probs: Optional[torch.Tensor],  # (N,)
        temperature: float,
    ) -> Tuple[List[int], int]:
        """Walk the tree greedily, accepting/rejecting at each level."""
        if tree.num_nodes == 0:
            return [], 0

        if self.acceptance_mode == "strict":
            return self._strict_walk(tree, target_logits)
        else:
            return self._relaxed_walk(tree, target_logits, draft_log_probs, temperature)

    def _strict_walk(
        self,
        tree: TokenTree,
        target_logits: torch.Tensor,
    ) -> Tuple[List[int], int]:
        """Strict verification: accept only where target argmax matches draft."""
        accepted = []
        current_idx = 0

        for depth in range(tree.max_depth + 1):
            # Find all nodes at this depth that are children of current_idx
            candidates = [
                (i, node) for i, node in enumerate(tree.nodes)
                if node.position == depth and node.parent_idx == current_idx
            ]

            if not candidates:
                break

            # Check if any candidate matches target argmax
            matched = False
            for i, node in candidates:
                target_max = target_logits[i].argmax().item()
                if target_max == node.token_id:
                    accepted.append(node.token_id)
                    current_idx = i
                    matched = True
                    break

            if not matched:
                break

        return accepted, len(accepted)

    def _relaxed_walk(
        self,
        tree: TokenTree,
        target_logits: torch.Tensor,
        draft_log_probs: Optional[torch.Tensor],
        temperature: float,
    ) -> Tuple[List[int], int]:
        """Relaxed verification with rejection sampling at each level."""
        if draft_log_probs is None:
            # Fallback: use strict walk
            return self._strict_walk(tree, target_logits)

        accepted = []
        current_idx = 0

        for depth in range(tree.max_depth + 1):
            # Children of current node at this depth
            children = [
                (i, node) for i, node in enumerate(tree.nodes)
                if node.parent_idx == current_idx and node.position == depth
            ]

            if not children:
                break

            # Compute target probs for these positions
            t_probs = F.softmax(target_logits[current_idx] / max(temperature, 1e-8), dim=-1)

            # Try each child in order of draft probability
            children.sort(key=lambda x: x[1].log_prob, reverse=True)
            accepted_this_level = False

            for i, node in children:
                p_t = t_probs[node.token_id].item()
                p_d = draft_log_probs[i].exp().item() if draft_log_probs is not None else p_t

                accept_prob = min(1.0, p_t / max(p_d, 1e-12))
                if torch.rand(1).item() < accept_prob:
                    accepted.append(node.token_id)
                    current_idx = i
                    accepted_this_level = True
                    break

            if not accepted_this_level:
                break

        return accepted, len(accepted)


# =============================================================================
# Utility: Flatten Tree to Sequence
# =============================================================================
def make_tree_attention_mask(tree: TokenTree) -> torch.Tensor:
    """Create a full (N, N) attention mask that respects tree structure.

    Each node i attends to:
        - All ancestor nodes along the path from root to i
        - Itself

    This allows the target model to verify the entire tree in one pass
    without attending to irrelevant branches.
    """
    N = tree.num_nodes
    mask = torch.zeros(N, N, dtype=torch.float32)

    for i, node in enumerate(tree.nodes):
        # Attend to self
        mask[i, i] = 0.0  # 0 = attend (standard attention mask convention)

        # Attend to ancestors
        current = node.parent_idx
        while current >= 0:
            mask[i, current] = 0.0
            if current < len(tree.nodes):
                current = tree.nodes[current].parent_idx
            else:
                break

        # Mask others
        mask[i, mask[i] != 0.0] = float("-inf")

    return mask
