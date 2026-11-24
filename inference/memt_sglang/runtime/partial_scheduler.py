"""Opt-in multi-request partial prefill on pinned native scheduling primitives.

KV/positions continue across fragments. Memory reads the current private
candidate at each accepted fragment. Full logical-input KV credits prevent
parked partial requests from overcommitting the non-evictable chunk cache.
All hooks require serialized, FCFS scheduling; normal mode remains untouched.
"""

from functools import wraps

from memt_sglang.protocol import MemoryRequest, is_memt_rid
from memt_sglang.runtime.features import commit_chunk_policy, partial_max_chunk_tokens


def fragment_tokens(policy, total, prefix, budget, *, chunk_tokens, maximum=0):
    if policy not in ("global", "tail"):
        raise ValueError("Partial policy must be global or tail")
    if any(type(x) is not int for x in (total, prefix, budget, maximum, chunk_tokens)):
        raise ValueError("Fragment limits must be integers")
    if total < 1 or not 0 <= prefix < total or maximum < 0 or chunk_tokens < 1:
        raise ValueError("Invalid logical fragment range")
    if budget <= 0:
        return 0
    remaining = total - prefix
    if policy == "tail" and prefix < total // chunk_tokens * chunk_tokens:
        if prefix % chunk_tokens:
            raise ValueError("Ordinary block starts must be aligned")
        return chunk_tokens if min(budget, maximum or budget) >= chunk_tokens else 0
    return min(remaining, budget, maximum or remaining)


def partial_query_token_reserve(scheduler):
    return max(4096, scheduler.server_args.chunked_prefill_size)


def partial_swa_floor(policy, requests, window, page, query_reserve, *, chunk_tokens):
    """Enough retained windows and one forward-progress fragment, in tokens."""
    quantum = chunk_tokens if policy == "tail" else page
    return requests * (window + 2 * page) + quantum + query_reserve


class PartialPrefill:
    """Carry native prefill admission state across hooks on the scheduler thread."""

    def __init__(self, *, policy, chunk_tokens):
        self.policy = policy
        self.chunk_tokens = chunk_tokens
        self.maximum = partial_max_chunk_tokens()
        self.scheduler = None

    def records(self, scheduler):
        if not hasattr(scheduler, "_memt_partial_records"):
            scheduler._memt_partial_records = {}
        return scheduler._memt_partial_records

    def debt(self, scheduler):
        result = 0
        for req, credit in self.records(scheduler).values():
            if req.finished():
                continue
            allocated = req.kv.kv_allocated_len if req.kv is not None else 0
            result += max(0, credit - allocated)
        return result

    def swa_floor(self, scheduler, extra=0):
        """Retained prefixes need a window, not a full-document SWA cache.

        Completed fragments are evicted to the window before queue re-entry.
        Leave a minimum progress fragment, plus the query reserve. The actual
        step shrinks to available SWA rather than requiring the configured
        token ceiling to fit in the pool.
        Full/compressed KV still receives full logical-context credits.
        """
        window = scheduler.tree_cache.sliding_window_size
        page = scheduler.page_size
        retained = sum(not r.finished() for r, _ in self.records(scheduler).values())
        return partial_swa_floor(
            self.policy,
            retained + extra,
            window,
            page,
            partial_query_token_reserve(scheduler),
            chunk_tokens=self.chunk_tokens,
        )

    def prefill(self, original, scheduler, *args, **kwargs):
        # Retained fragments reuse their native request slots. Admit them
        # ahead of fresh requests that may have to wait for a slot.
        if self.records(scheduler):
            scheduler.waiting_queue.sort(key=lambda req: req.req_pool_idx is None)
        self.scheduler = scheduler
        try:
            return original(scheduler, *args, **kwargs)
        finally:
            self.scheduler = None

    def add(self, original, adder, req, *args, **kwargs):
        scheduler = self.scheduler
        if scheduler is None:
            return original(adder, req, *args, **kwargs)
        request = MemoryRequest.from_rid(req.rid) if is_memt_rid(req.rid) else None
        if request is not None and request.operation == "commit":
            return self.add_commit(original, adder, req, request, *args, **kwargs)
        return self.add_native(original, adder, req, *args, **kwargs)

    def add_native(self, original, adder, req, *args, **kwargs):
        from sglang.srt.managers.schedule_policy import AddReqResult

        scheduler = self.scheduler
        # New queries may use unreserved KV only. Decode has additional
        # explicit headroom; retraction recovery remains required.
        credit = self.debt(scheduler)
        new_slot = req.req_pool_idx is None
        planned = getattr(adder, "_memt_new_slots", 0)
        if new_slot and planned >= scheduler.req_to_token_pool.available_size():
            return AddReqResult.NO_TOKEN
        adder.rem_total_token_offset += credit
        try:
            result = original(adder, req, *args, **kwargs)
        finally:
            adder.rem_total_token_offset -= credit
        if new_slot and any(r is req for r in adder.can_run_list):
            adder._memt_new_slots = planned + 1
        return result

    def add_commit(self, original, adder, req, request, *args, **kwargs):
        from sglang.srt.managers.schedule_policy import AddReqResult

        scheduler = self.scheduler
        full = req.full_untruncated_fill_ids
        prefix = len(req.prefix_indices)
        if len(full) != request.length or prefix >= request.length:
            return AddReqResult.OTHER
        query_reserve = partial_query_token_reserve(scheduler)
        room = adder.rem_input_tokens
        if adder.rem_chunk_tokens is not None:
            room = min(room, adder.rem_chunk_tokens)
        if adder.is_hybrid_swa:
            room = min(
                room,
                max(
                    0,
                    int(adder.rem_swa_tokens)
                    - query_reserve
                    - scheduler.tree_cache.sliding_window_size
                    - 2 * adder.page_size,
                ),
            )
        count = fragment_tokens(
            self.policy,
            request.length,
            prefix,
            int(room),
            chunk_tokens=self.chunk_tokens,
            maximum=self.maximum,
        )
        if count <= 0:
            return AddReqResult.OTHER
        recs = self.records(scheduler)
        new = req.rid not in recs
        if new:
            allocator = scheduler.token_to_kv_pool_allocator
            available = (
                allocator.full_available_size()
                if adder.is_hybrid_swa
                else allocator.available_size()
            )
            credit = adder.ceil_paged_tokens(request.length) + adder.page_size
            if available - self.debt(scheduler) - query_reserve < credit:
                return AddReqResult.NO_TOKEN
            if adder.is_hybrid_swa:
                swa_capacity = scheduler.swa_tokens_per_layer
                if swa_capacity < self.swa_floor(scheduler, extra=1):
                    return AddReqResult.NO_TOKEN
        new_slot = req.req_pool_idx is None
        planned = getattr(adder, "_memt_new_slots", 0)
        if new_slot and planned >= scheduler.req_to_token_pool.available_size():
            return AddReqResult.NO_TOKEN
        old_chunk = adder.rem_chunk_tokens
        # Bound the native operation to this one fragment. The full input is
        # restored before batch construction; extend_range selects actual rows.
        req.full_untruncated_fill_ids = full[: prefix + count]
        adder.rem_chunk_tokens = None
        adder.rem_input_tokens += 1  # Native exact-fit check is >= rather than >.
        try:
            result = original(adder, req, *args, **kwargs)
        finally:
            adder.rem_input_tokens -= 1
            req.full_untruncated_fill_ids = full
            adder.rem_chunk_tokens = old_chunk
        accepted = any(r is req for r in adder.can_run_list)
        if not accepted:
            return result
        if req.extend_range.start != prefix or req.extend_range.length != count:
            raise RuntimeError("Native admission changed a validated commit fragment")
        if new:
            recs[req.rid] = (req, credit)
        if old_chunk is not None:
            adder.rem_chunk_tokens = old_chunk - count
        adder._memt_new_slots = planned + int(new_slot)
        req._memt_worker_sessions = (
            scheduler.tp_worker.model_runner.model.memt_runtime.worker_sessions
        )
        req._memt_partial = req.extend_range.end < request.length
        if req._memt_partial:
            req.inflight_middle_chunks += 1
        # The original result may have observed chunk=None; honor the real
        # remaining chunk budget after charging this fragment.
        return adder.budget_state()

    def next_batch(self, original, scheduler, running_batch, last_batch):
        recs = self.records(scheduler)
        for rid, (req, _credit) in list(recs.items()):
            if req.finished():
                recs.pop(rid, None)
        if last_batch is not None and last_batch.forward_mode.is_extend():
            partials = [
                r
                for r in last_batch.reqs
                if getattr(r, "_memt_partial", False) and not r.finished()
            ]
            for req in partials:
                if req.extend_range.end > len(req.prefix_indices):
                    scheduler.stash_chunked_request(req)
                if (
                    scheduler.tree_cache.supports_swa()
                    and scheduler.tree_cache.is_chunk_cache()
                ):
                    # Serialized native extend normally performs this just
                    # before its next allocation. Do it when parking instead,
                    # so admission sees the actually reusable SWA capacity.
                    last_batch._evict_swa(req, req.extend_range.end)
                req._memt_resume = True
                if not any(r is req for r in scheduler.waiting_queue):
                    scheduler.waiting_queue.append(req)
            if partials:
                last_batch.filter_batch(chunked_req_to_exclude=partials)
                running_batch.batch_is_full = False
        return original(scheduler, running_batch, last_batch)

    def slots(self, original, scheduler, running_bs):
        value = original(scheduler, running_bs)
        retained = sum(
            r.req_pool_idx is not None and not r.finished()
            for r, _ in self.records(scheduler).values()
        )
        return max(
            value,
            min(
                scheduler.max_running_requests - running_bs,
                retained + scheduler.req_to_token_pool.available_size(),
            ),
        )

    def abort(self, original, scheduler, recv_req):
        from sglang.srt.mem_cache.common import release_kv_cache

        # Native waiting-queue abort assumes that no KV has been allocated.
        # Parked fragments violate that assumption, so release their KV first.
        recs = self.records(scheduler)
        for rid, (req, _credit) in list(recs.items()):
            if not (recv_req.abort_all or rid.startswith(recv_req.rid)):
                continue
            if not getattr(req, "_memt_partial", False):
                continue
            # A fence can arrive after result processing but before the next
            # scheduler call has parked this fragment in waiting_queue.
            for batch in (
                getattr(scheduler, "running_batch", None),
                getattr(scheduler, "last_batch", None),
            ):
                if batch is not None and any(r is req for r in batch.reqs):
                    batch.filter_batch(chunked_req_to_exclude=[req])
            if not any(r is req for r in scheduler.waiting_queue):
                scheduler.waiting_queue.append(req)
            req._memt_resume = True
        for req in scheduler.waiting_queue:
            if (recv_req.abort_all or req.rid.startswith(recv_req.rid)) and getattr(
                req, "_memt_resume", False
            ):
                if req.kv is not None and getattr(req, "mamba_pool_idx", None) is None:
                    release_kv_cache(req, scheduler.tree_cache, is_insert=False)
                req._memt_resume = False
                recs.pop(req.rid, None)
        return original(scheduler, recv_req)


def _resume_input(original, req, tree_cache=None, *args, **kwargs):
    if getattr(req, "_memt_resume", False):
        tree_cache = None  # ChunkCache.match_prefix intentionally returns zero.
    return original(req, tree_cache, *args, **kwargs)


def _retract(original, req):
    result = original(req)
    sessions = getattr(req, "_memt_worker_sessions", None)
    if sessions is not None:
        sessions.mark_retracted(req.rid)
    req._memt_resume = False
    return result


def _hook(cls, name, wrapper):
    original = getattr(cls, name)

    @wraps(original)
    def wrapped(instance, *args, **kwargs):
        return wrapper(original, instance, *args, **kwargs)

    setattr(cls, name, wrapped)


def install_partial_prefill(*, chunk_tokens):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.managers.scheduler import Scheduler

    from memt_sglang.runtime.plan import set_commit_block_tokens

    policy = commit_chunk_policy()
    if policy == "atomic":
        return
    set_commit_block_tokens(chunk_tokens)
    if getattr(Scheduler, "_memt_partial_installed", False):
        return
    hooks = PartialPrefill(policy=policy, chunk_tokens=chunk_tokens)
    _hook(Scheduler, "_get_new_batch_prefill_raw", hooks.prefill)
    _hook(PrefillAdder, "add_one_req", hooks.add)
    _hook(Req, "init_next_round_input", _resume_input)
    _hook(Req, "reset_for_retract", _retract)
    _hook(Scheduler, "get_next_batch_to_run", hooks.next_batch)
    _hook(Scheduler, "get_num_allocatable_reqs", hooks.slots)
    _hook(Scheduler, "abort_request", hooks.abort)
    Scheduler._memt_partial_installed = True
