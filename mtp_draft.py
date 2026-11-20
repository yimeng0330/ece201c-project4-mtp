
"""
ECE 201C - Project 4: Speculative Decoding with MTP

This module estimates the cost of drafting tokens using
Multi-Token Prediction (MTP) modules.

Draft computation:
    Input hidden state + token embedding
    -> Projection (2H -> H)
    -> One Transformer Layer
    -> Shared LM Output Head
    -> Predicted token

Full-model verification is handled separately.
"""

from dataclasses import dataclass


@dataclass
class MTPConfig:
    """Configuration for MTP draft modeling."""

    num_guesses: int
    acceptance_probability: float

    def validate(self):
        if self.num_guesses < 0:
            raise ValueError("num_guesses must be nonnegative")

        if not 0.0 <= self.acceptance_probability <= 1.0:
            raise ValueError(
                "acceptance_probability must be between 0 and 1"
            )


def expected_accepted_tokens(config: MTPConfig) -> float:
    """
    Expected output tokens per speculative decoding round.

    E[N] = 1 + p + p^2 + ... + p^D
    """
    config.validate()

    return sum(
        config.acceptance_probability ** i
        for i in range(config.num_guesses + 1)
    )


def estimate_mtp_draft_time(
    num_guesses: int,
    projection_time: float,
    transformer_layer_time: float,
    output_head_time: float,
) -> float:
    """
    Preliminary cost-composition helper.

    All timing inputs are in seconds.

    The timing components will later be calculated using
    RAPID-LLM's own hardware-aware performance model.
    """

    if num_guesses < 0:
        raise ValueError("num_guesses must be nonnegative")

    for value in (
        projection_time,
        transformer_layer_time,
        output_head_time,
    ):
        if value < 0:
            raise ValueError("Timing values cannot be negative")

    time_per_guess = (
        projection_time
        + transformer_layer_time
        + output_head_time
    )

    return num_guesses * time_per_guess

def estimate_mtp_projection_time(
    timing_model,
    batch_size: int,
    hidden_dim: int,
) -> float:
    """
    Estimate MTP projection latency using RAPID-LLM's
    native hardware-aware GEMM timing model.

    Projection:
        [B, 2H] @ [2H, H] -> [B, H]

    Returns:
        Projection latency in seconds.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")

    M = batch_size
    K = 2 * hidden_dim
    N = hidden_dim

    gemm_time, _, _, _ = timing_model.get_gemm_time(
        M,
        K,
        N,
        name="mtp_projection",
    )

    return gemm_time

def estimate_mtp_transformer_time(
    timing_model,
    batch_size: int,
    context_length: int,
) -> float:
    """Estimate one dense MTP transformer layer's decode latency."""
    if batch_size <= 0 or context_length <= 0:
        raise ValueError("Batch size and context length must be positive")

    _, breakdown = timing_model._build_decode_transformer_results(
        batch_size=batch_size,
        total_seq_len=context_length,
        use_moe_layer=False,
        query_tokens=1,
    )

    return breakdown["transformer_time_f"]


def estimate_mtp_output_head_time(
    timing_model,
    batch_size: int,
    context_length: int,
) -> float:
    """Estimate the shared output head's execution time."""
    if batch_size <= 0 or context_length <= 0:
        raise ValueError("Batch size and context length must be positive")

    _, breakdown = timing_model._build_decode_transformer_results(
        batch_size=batch_size,
        total_seq_len=context_length,
        use_moe_layer=False,
        query_tokens=1,
    )

    return breakdown["linear_softmax_f"]

def estimate_full_mtp_draft_time(
    timing_model,
    num_guesses: int,
    batch_size: int,
    context_length: int,
    hidden_dim: int,
) -> float:
    """
    Estimate total MTP draft latency across D sequential guesses.

    Each guess:
      1. Projection (2H -> H)
      2. One Transformer layer
      3. Shared output head

    Context length increases by one after each guess.

    Returns total draft time in seconds.
    """
    if num_guesses < 0:
        raise ValueError("num_guesses must be nonnegative")

    if batch_size <= 0 or context_length <= 0 or hidden_dim <= 0:
        raise ValueError("Batch, context length and H must be positive")

    if num_guesses == 0:
        return 0.0

    projection = estimate_mtp_projection_time(
        timing_model, batch_size, hidden_dim
    )

    total_time = 0.0

    for i in range(num_guesses):
        current_context = context_length + i

        # Build one RAPID-LLM transformer timing breakdown
        _, breakdown = timing_model._build_decode_transformer_results(
            batch_size=batch_size,
            total_seq_len=current_context,
            use_moe_layer=False,
            query_tokens=1,
        )

        transformer = breakdown["transformer_time_f"]
        output_head = breakdown["linear_softmax_f"]

        total_time += projection + transformer + output_head

    return total_time



def estimate_mtp_memory(
    num_guesses: int,
    batch_size: int,
    context_length: int,
    hidden_dim: int,
    intermediate_size: int,
    num_heads: int,
    kv_heads: int,
    bytes_per_param: int = 2,
    bytes_per_kv: int = 2,
) -> dict:
    """
    Estimate incremental MTP memory in bytes.

    Assumptions:
      - One dense Llama-style transformer layer per module
      - GQA attention
      - Three gated FFN matrices
      - Separate KV cache for each MTP module
      - Shared embedding and LM head (not counted again)

    This is an analytical estimate, not measured peak memory.
    """
    if num_guesses < 0:
        raise ValueError("num_guesses must be nonnegative")

    if min(
        batch_size, context_length, hidden_dim,
        intermediate_size, num_heads, kv_heads,
        bytes_per_param, bytes_per_kv
    ) <= 0:
        raise ValueError("Model and workload parameters must be positive")

    if hidden_dim % num_heads != 0:
        raise ValueError("hidden_dim must be divisible by num_heads")

    if num_heads % kv_heads != 0:
        raise ValueError("num_heads must be divisible by kv_heads")

    head_dim = hidden_dim // num_heads
    kv_width = kv_heads * head_dim

    # Projection per MTP module: 2H -> H
    projection_params = 2 * hidden_dim * hidden_dim

    # GQA attention: Q, K, V, output projection
    attention_params = (
        hidden_dim * hidden_dim
        + 2 * hidden_dim * kv_width
        + hidden_dim * hidden_dim
    )

    # Llama-style gated feed-forward network
    ffn_params = 3 * hidden_dim * intermediate_size

    transformer_params = attention_params + ffn_params

    projection_bytes = (
        num_guesses * projection_params * bytes_per_param
    )

    transformer_bytes = (
        num_guesses * transformer_params * bytes_per_param
    )

    # Each MTP module maintains its own K/V history
    kv_cache_bytes = (
        num_guesses
        * batch_size
        * context_length
        * 2
        * kv_heads
        * head_dim
        * bytes_per_kv
    )

    total_bytes = (
        projection_bytes
        + transformer_bytes
        + kv_cache_bytes
    )

    return {
        "projection_bytes": projection_bytes,
        "transformer_bytes": transformer_bytes,
        "kv_cache_bytes": kv_cache_bytes,
        "total_bytes": total_bytes,
    }





if __name__ == "__main__":
    config = MTPConfig(
        num_guesses=3,
        acceptance_probability=0.8,
    )

    expected = expected_accepted_tokens(config)

    print("ECE 201C - MTP Draft Module")
    print(f"Number of guesses (D): {config.num_guesses}")
    print(f"Acceptance probability (p): {config.acceptance_probability}")
    print(f"Expected tokens per round: {expected:.4f}")

