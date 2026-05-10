def greedy_mpr(neighbors: dict[int, set[int]]) -> set[int]:
    """
    Greedy MPR selection algorithm (RFC 3626).

    Select minimal set of 1-hop neighbors that cover all 2-hop neighbors.

    Args:
        neighbors: {neighbor_id: {two_hop_neighbors_reachable_via_this_neighbor}}

    Returns:
        Set of selected MPR node IDs.
    """
    mpr: set[int] = set()
    uncovered: dict[int, set[int]] = {k: set(v) for k, v in neighbors.items()}
    all_two_hop: set[int] = set().union(*neighbors.values()) if neighbors else set()

    while all_two_hop:
        best_neighbor = None
        best_cover = 0

        for nid, covers in uncovered.items():
            new = len(covers & all_two_hop)
            if new > best_cover:
                best_cover = new
                best_neighbor = nid
            elif new == best_cover and best_neighbor is not None:
                # Tie-break: choose node with higher degree
                if len(neighbors.get(nid, set())) > len(neighbors.get(best_neighbor, set())):
                    best_neighbor = nid

        if best_neighbor is None or best_cover == 0:
            break

        mpr.add(best_neighbor)
        all_two_hop -= uncovered[best_neighbor]
        del uncovered[best_neighbor]

    return mpr
