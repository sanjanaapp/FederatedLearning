import copy


def federated_aggregate(global_model, client_updates):
    """Weighted federated aggregation across hospital client updates."""
    total_samples = sum(n for _, n in client_updates)
    new_state = copy.deepcopy(global_model.state_dict())

    for key in new_state.keys():
        if new_state[key].dtype.is_floating_point:
            new_state[key] = sum(
                (n / total_samples) * state[key] for state, n in client_updates
            )
        else:
            new_state[key] = client_updates[0][0][key]

    global_model.load_state_dict(new_state)
    return global_model
