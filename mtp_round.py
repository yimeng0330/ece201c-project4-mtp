"""Combine the course MTP draft model with one full-model verification call."""

import argparse

from config import parse_config, validate_configs
from inference_timing import TimeCalculationLLMInference
from mtp_draft import (
    MTPConfig,
    estimate_full_mtp_draft_time,
    expected_accepted_tokens,
)
from simulate_inference_graph import DecodeGraph, InferenceConfig


def estimate_mtp_round(decode_graph, timing_model, mtp_config, cached_tokens, step_id=0):
    """Return simulated durations in seconds and the expected token count."""
    if cached_tokens < 0:
        raise ValueError("cached_tokens must be nonnegative")
    expected_tokens = expected_accepted_tokens(mtp_config)
    num_guesses = mtp_config.num_guesses
    draft_seconds = estimate_full_mtp_draft_time(
        timing_model=timing_model,
        num_guesses=num_guesses,
        batch_size=decode_graph.config.batch_size,
        context_length=cached_tokens + 1,
        hidden_dim=decode_graph.config.hidden_dim,
    )
    verify_seconds, _ = decode_graph.price_decode_step(
        cached_tokens=cached_tokens,
        query_tokens=num_guesses + 1,
        step_id=step_id,
    )
    round_seconds = draft_seconds + verify_seconds
    return {
        "draft_seconds": draft_seconds,
        "verify_seconds": verify_seconds,
        "round_seconds": round_seconds,
        "expected_tokens": expected_tokens,
        "seconds_per_output_token": round_seconds / expected_tokens,
    }

def expected_decode_seconds(
    first_round_seconds, last_round_seconds, output_tokens, mtp_config
):
    """Estimate the time to reach the requested output length."""
    mtp_config.validate()
    if output_tokens < 1:
        raise ValueError("output_tokens must be positive")

    p = mtp_config.acceptance_probability
    num_guesses = mtp_config.num_guesses

    # Probabilities of emitting 1, 2, ..., num_guesses + 1 tokens.
    emitted_probabilities = [
        (1 - p) * p ** accepted for accepted in range(num_guesses)
    ]
    emitted_probabilities.append(p ** num_guesses)

    # Interpolate the cost of a round as the context grows.
    round_cost_slope = (
        (last_round_seconds - first_round_seconds) / (output_tokens - 1)
        if output_tokens > 1
        else 0.0
    )

    # Work backward from the state where all requested tokens are ready.
    seconds_remaining = [0.0] * (output_tokens + 1)
    for generated in range(output_tokens - 1, -1, -1):
        round_seconds = first_round_seconds + generated * round_cost_slope
        future_seconds = sum(
            chance * seconds_remaining[min(generated + emitted, output_tokens)]
            for emitted, chance in enumerate(emitted_probabilities, start=1)
        )
        seconds_remaining[generated] = round_seconds + future_seconds

    return seconds_remaining[0]

def main():
    parser = argparse.ArgumentParser(description="Estimate one MTP round after prefill.")
    parser.add_argument("--hardware_config", required=True)
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--num_guesses", type=int, default=3)
    parser.add_argument("--acceptance_probability", type=float, default=0.8)
    parser.add_argument(
        "--full-decode", action="store_true",
        help="Estimate the time to reach the YAML's output length.",
    )
    parser.add_argument(
        "--ar-decode-seconds", type=float,
        help="Ordinary decode time for the same workload, in seconds.",
    )
    parser.add_argument(
        "--peak-memory", action="store_true",
        help="Estimate peak GPU memory for this MTP configuration.",
    )
    args = parser.parse_args()

    if args.ar_decode_seconds is not None and (
        not args.full_decode or args.ar_decode_seconds <= 0
    ):
        parser.error("--ar-decode-seconds requires --full-decode and a positive time")

    mtp_config = MTPConfig(args.num_guesses, args.acceptance_probability)
    mtp_config.validate()
    hardware = parse_config(args.hardware_config, config_type="hardware")
    model = parse_config(args.model_config, config_type="LLM")
    validate_configs(hardware, model)
    timing_model = TimeCalculationLLMInference(hardware, model, mode="LLM")
    decode_config = InferenceConfig(
        batch_size=timing_model._effective_transformer_batch(),
        seq_len=timing_model.seq_len - timing_model.model.decode_len,
        decode_len=timing_model.model.decode_len,
        hidden_dim=timing_model.hidden_dim,
        num_heads=timing_model.num_heads,
        kv_heads=timing_model.kv_heads,
        intermediate_size=timing_model.intermediate_size,
        vocab_size=timing_model.vocab_size,
        num_layers=timing_model.num_layers,
        use_moe=timing_model.use_moe,
        num_experts=timing_model.moe_num_experts,
        top_k=timing_model.moe_top_k,
        moe_dp=timing_model.moe_dp,
        pp=timing_model.pp,
        tp=timing_model.tp,
        cp=timing_model.cp,
        tp_sp=timing_model.tp_sp,
    )
    decode_graph = DecodeGraph(
        config=decode_config,
        hw_config=hardware,
        model_config=model,
        time_calc_cls=TimeCalculationLLMInference,
        use_moe=decode_config.use_moe,
        num_experts=decode_config.num_experts,
        top_k=decode_config.top_k,
        mode="inference",
        dp=1,
        pp=decode_config.pp,
        tp=decode_config.tp,
        cp=decode_config.cp,
        ep=decode_config.moe_dp,
        comp_times={},
        comm_metadata={},
        misc_metadata={"sequence_parallel": decode_config.tp_sp},
    )

    result = estimate_mtp_round(
        decode_graph, timing_model, mtp_config, cached_tokens=decode_config.seq_len
    )
    print(f"Batch: {decode_config.batch_size}")
    print(f"Cached positions before verification: {decode_config.seq_len}")
    print(f"Draft time: {result['draft_seconds'] * 1000:.4f} ms")
    print(f"Verification time: {result['verify_seconds'] * 1000:.4f} ms")
    print(f"Round time: {result['round_seconds'] * 1000:.4f} ms")
    print(f"Expected output tokens per round: {result['expected_tokens']:.4f}")
    print(f"Approximate latency: {result['seconds_per_output_token'] * 1000:.4f} ms/token")

    if args.full_decode:
        output_tokens = decode_config.decode_len
        if output_tokens < 1:
            parser.error("--full-decode requires a positive decode_len")

        last_result = result
        if output_tokens > 1:
            generated = output_tokens - 1
            last_result = estimate_mtp_round(
                decode_graph,
                timing_model,
                mtp_config,
                cached_tokens=decode_config.seq_len + generated,
                step_id=generated,
            )

        decode_seconds = expected_decode_seconds(
            result["round_seconds"],
            last_result["round_seconds"],
            output_tokens,
            mtp_config,
        )
        average_ms = decode_seconds * 1000 / output_tokens

        print(f"Expected MTP decode time: {decode_seconds:.4f} s")
        print(f"Average MTP decode latency: {average_ms:.4f} ms/token")

        if args.ar_decode_seconds is not None:
            speedup = args.ar_decode_seconds / decode_seconds
            print(f"Decode speedup over AR: {speedup:.4f}x")
    if args.peak_memory:
        timing_model.calc_time(mtp_num_guesses=args.num_guesses)


if __name__ == "__main__":
    main()
