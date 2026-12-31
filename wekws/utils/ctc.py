"""Shared helpers for keyword matching and streaming prefix pruning."""


def is_sublist(main_list, check_list):
    """Find the first contiguous keyword, including a match at the end."""
    size = len(check_list)
    for start in range(len(main_list) - size + 1):
        if main_list[start:start + size] == check_list:
            return start
    return -1


def prune_streaming_beam(sorted_hyps, path_beam):
    """Keep relative prefix weights without scaling keyword confidences."""
    beam = sorted_hyps[:path_beam]
    if beam:
        # All paths include the probability of the preceding stream. A
        # long blank run can push even the best path below the repeated
        # token cutoff or underflow to zero. Scale both CTC states together.
        best_blank, best_nonblank, _ = beam[0][1]
        scale = best_blank + best_nonblank
        if scale > 0:
            return [(prefix, (pb / scale, pnb / scale, nodes))
                    for prefix, (pb, pnb, nodes) in beam]

    # An empty beam cannot grow a new prefix on subsequent frames.
    return [(tuple(), (1.0, 0.0, []))]
