"""Memory-only microbatch controls; all upstream forward/backward loops stay intact.

Choose sizes on the trainer from globally padded lengths, then send the same
values to every rank. The helper and setter need neither CUDA nor Ray. Remote
worker classes are loaded lazily when the trainer requests them.
"""


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def choose_micro_batch(configured_max, padded_length, token_budget, local_batch_size):
    """Largest power-of-two divisor of the local batch within the token budget.

    A single long sequence is always allowed: splitting a sequence would change
    the model computation. This is a microbatch bound, not an absolute memory
    guarantee for an arbitrarily long individual sequence.
    """
    for name, value in (("configured_max", configured_max), ("padded_length", padded_length),
                        ("token_budget", token_budget), ("local_batch_size", local_batch_size)):
        _positive_int(name, value)
    size = 1 << (configured_max.bit_length() - 1)
    while size > 1 and (
        size > local_batch_size or local_batch_size % size or size * padded_length > token_budget
    ):
        size //= 2
    return size


class AdaptiveMicroBatchMixin:
    def set_opsd_micro_batches(self, forward=None, train=None):
        """Set rank-local limits after the trainer chooses identical values.

        Validate both fields before mutating either one. No model state,
        optimizer state, batch boundaries, or loss normalization is changed.
        """
        if forward is not None:
            _positive_int("forward", forward)
        if train is not None:
            _positive_int("train", train)
        if forward is not None:
            self.cfg.micro_forward_batch_size_per_gpu = forward
        if train is not None:
            self.cfg.micro_train_batch_size_per_gpu = train
        return {
            "forward": self.cfg.micro_forward_batch_size_per_gpu,
            "train": self.cfg.micro_train_batch_size_per_gpu,
        }


def __getattr__(name):
    names = {
        "AdaptiveFSDPPolicyWorkerBase", "AdaptiveFSDPRefWorkerBase",
        "AdaptiveFSDPPolicyWorker", "AdaptiveFSDPRefWorker",
    }
    if name not in names:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import ray
    from skyrl.backends.skyrl_train.workers.fsdp.fsdp_worker import (
        FSDPPolicyWorkerBase,
        FSDPRefWorkerBase,
    )

    # Module-level names let Ray/cloudpickle resolve the classes by reference.
    for kind, base in (("Policy", FSDPPolicyWorkerBase), ("Ref", FSDPRefWorkerBase)):
        base_name = f"AdaptiveFSDP{kind}WorkerBase"
        worker_base = type(base_name, (AdaptiveMicroBatchMixin, base), {"__module__": __name__})
        globals()[base_name] = worker_base
        globals()[f"AdaptiveFSDP{kind}Worker"] = ray.remote(num_gpus=1)(worker_base)
    return globals()[name]
