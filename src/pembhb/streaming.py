"""Concurrent data generation for streaming TMNRE rounds.

A background producer thread fills a pool of ``n_buffers`` GPU-resident buffers
while the trainer (consumer) iterates over them, one buffer per epoch. The
``RingBuffer`` below is the synchronisation core: it guarantees a buffer is
never overwritten before it has been trained on at least once, and applies
back-pressure (the producer blocks) when the consumer falls behind.
"""

import threading

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from pembhb import get_torch_complex_dtype, get_torch_dtype
from pembhb.utils import mbhb_collate_fn, parse_periodic_bc_spec


class RingBuffer:
    """Pool of ``n_buffers`` fixed-size buffers shared by one producer thread
    and one consumer (the trainer).

    Per-buffer state, all guarded by a single ``threading.Condition``:

    - ``in_use``   : the consumer is iterating this buffer this epoch.
    - ``consumed`` : the consumer has finished >=1 epoch since the last fill.
    - ``filling``  : the producer is currently writing this buffer.

    A buffer is *free to fill* iff ``consumed and not in_use and not filling``.
    """

    def __init__(self, n_buffers, buffer_size, sample_shapes, dtypes, device="cpu",
                 host_fields=(), reuse_threshold=1):
        """
        :param sample_shapes: per-field per-sample shape, e.g.
            ``{"wave_fd": (n_channels, n_freq), "params": (n_params,)}``.
        :param dtypes: per-field torch dtype, same keys as ``sample_shapes``.
        :param host_fields: field names kept on CPU regardless of ``device``
            (e.g. ``params`` — tiny, and downstream callbacks read them with
            ``np.asarray`` exactly as in the HDF5 path).
        """
        self.device = device
        self.host_fields = set(host_fields)
        self.fields = {
            name: [
                torch.empty((buffer_size, *shape), dtype=dtypes[name],
                            device="cpu" if name in self.host_fields else device)
                for _ in range(n_buffers)
            ]
            for name, shape in sample_shapes.items()
        }
        self._init_state(n_buffers, buffer_size, reuse_threshold)

    def _init_state(self, n_buffers, buffer_size, reuse_threshold):
        """Initialise the storage-agnostic synchronisation state (all the flags
        the producer/consumer protocol below reads). Shared verbatim by the GPU
        ring and the disk-backed :class:`DiskRingBuffer`, so the "no unseen
        overwrite" / round-robin / reuse-threshold logic is identical."""
        self.n = n_buffers
        self.M = buffer_size
        self._in_use = [False] * n_buffers
        self._consumed = [0] * n_buffers  # nothing trained on yet
        self._filling = [False] * n_buffers
        self._fill_seq = [0] * n_buffers  # when each buffer was last filled (LRU)
        self._fill_clock = 0  # monotonic counter, bumped on every fill
        self._rr = 0  # consumer round-robin pointer
        self._stop = False
        self._cond = threading.Condition()
        self.reuse_threshold = reuse_threshold
        self._seen_rows = [ torch.zeros(buffer_size, dtype=torch.bool) for _ in range(n_buffers)]
        self.distinct_sims_seen=0
        self.count_seen=False
        # False only between restart() and the buffer's first commit of the new round
        self._valid = [True] * n_buffers

    def restart(self):
        """Reuse the ring for a new round: clear every flag and mark all buffers
        not readable until their first ``commit_fill``. The stored rows are kept."""
        self._init_state(self.n, self.M, self.reuse_threshold)
        self._valid = [False] * self.n

    def valid_buffers(self):
        return [j for j in range(self.n) if self._valid[j]]

    def move_rows(self, src, dst):
        """Copy the rows at flat positions ``src`` (buffer * M + row) to ``dst``;
        both ascending. All of ``src`` is read before anything is written."""
        src, dst = np.asarray(src), np.asarray(dst)
        for bufs in self.fields.values():
            dev = bufs[0].device
            rows = torch.cat([bufs[j][torch.as_tensor(src[src // self.M == j] % self.M, device=dev)]
                              for j in np.unique(src // self.M)])
            for j in np.unique(dst // self.M):
                sel = dst // self.M == j
                bufs[j][torch.as_tensor(dst[sel] % self.M, device=dev)] = rows[torch.as_tensor(sel, device=dev)]

    def write_rows(self, j, offs, chunk):
        """Copy a sub-batch into buffer ``j`` at the row offsets ``offs``."""
        for name, dst_list in self.fields.items():
            dst_list[j][torch.as_tensor(offs, device=dst_list[j].device)] = chunk[name].to(dst_list[j].dtype)
    # --- producer side --------------------------------------------------

    def seed_fill(self, j, chunk):
        """Write the initial contents of buffer ``j`` (bypasses the
        free-to-fill precondition; used once before the producer starts)."""
        self._copy_in(j, chunk)
        with self._cond:
            self._filling[j] = False
            self._consumed[j] = 0
            self._fill_clock += 1
            self._fill_seq[j] = self._fill_clock
            self._seen_rows[j].zero_() 
            self._cond.notify_all()

    def acquire_writable(self):
        """Block until a buffer is free to fill, mark it ``filling`` and return
        its index. Returns ``None`` if the buffer was stopped."""
        with self._cond:
            while not self._stop:
                eligible = [
                    j for j in range(self.n)
                    if self._consumed[j]>=self.reuse_threshold and not self._in_use[j] and not self._filling[j]
                ]
                if eligible:
                    j = min(eligible, key=lambda k: self._fill_seq[k])  # least-recently filled
                    self._filling[j] = True
                    return j
                self._cond.wait()
        return None

    def write(self, j, chunk):
        """Fill buffer ``j`` (previously acquired) and mark it ready."""
        self._copy_in(j, chunk)
        with self._cond:
            self._filling[j] = False
            self._consumed[j] = 0 # reset count for that buffer
            self._fill_clock += 1
            self._seen_rows[j].zero_()
            self._fill_seq[j] = self._fill_clock
            self._cond.notify_all()

    # --- consumer side --------------------------------------------------

    def next_readable(self):
        """Pick the next non-``filling`` buffer round-robin, mark it ``in_use``
        and return its index. Blocks only in the (rare) case every other buffer
        is currently being filled."""
        with self._cond:
            while not self._stop:
                for _ in range(self.n):
                    j = self._rr
                    self._rr = (self._rr + 1) % self.n
                    if not self._filling[j] and self._valid[j]:
                        self._in_use[j] = True
                        return j
                self._cond.wait()
        return None

    def acquire_readable_many(self, k):
        """Lock ``k`` *distinct* buffers in a single atomic step and return their
        indices (round-robin, oldest pointer first), or ``None`` if the ring was
        stopped.

        The disk consumer needs a whole epoch's worth of buffers at once
        (``k = samples_per_epoch / buffer_size``), which ``next_readable`` cannot
        provide: called ``k`` times in a row it only skips buffers being
        *filled*, never ones it just handed out, so the producer finishing a fill
        between two calls can make the round-robin wrap and return the same
        buffer twice. Picking all ``k`` under one ``_cond`` acquisition closes
        that race — the producer cannot change any flag in between — and skipping
        ``_in_use`` makes the pick self-consistent.

        Requires ``1 <= k <= n_buffers - 1``: at least one buffer must stay free
        for the producer, otherwise a fill could never start.
        """
        k = int(k)
        if not 1 <= k <= self.n - 1:
            raise ValueError(
                f"acquire_readable_many(k={k}) needs 1 <= k <= n_buffers-1 "
                f"(n_buffers={self.n}); one buffer must stay free for the producer"
            )
        with self._cond:
            while not self._stop:
                picked = []
                for _ in range(self.n):          # bounded scan, as in next_readable
                    j = self._rr
                    self._rr = (self._rr + 1) % self.n
                    if not self._filling[j] and not self._in_use[j]:
                        self._in_use[j] = True   # claim now: no duplicate pick
                        picked.append(j)
                        if len(picked) == k:
                            return picked
                # Fewer than k free in a full scan (only possible if a caller
                # holds buffers from a previous epoch). Undo the partial claim so
                # no flag leaks, then wait for a release/fill to change something.
                for j in picked:
                    self._in_use[j] = False
                self._cond.wait()
        return None

    def release_epoch(self, j):
        """Mark buffer ``j`` consumed (>=1 epoch done) and no longer in use."""
        with self._cond:
            self._in_use[j] = False
            self._consumed[j] += 1
            self._cond.notify_all()

    # --- lifecycle ------------------------------------------------------

    def stop(self):
        """Wake any blocked producer/consumer so they can exit cleanly."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    # --- internals ------------------------------------------------------

    def _copy_in(self, j, chunk):
        """Copy a dict of ``(M, *shape)`` field tensors into buffer ``j``."""
        for name, dst_list in self.fields.items():
            dst_list[j].copy_(chunk[name])

    def write_slice(self, j, off, chunk):
        """Copy a sub-batch of ``n`` samples into buffer ``j`` at offset ``off``.

        Used to fill a buffer incrementally (sub-batched generation) without
        ever materialising a full ``M``-sample chunk or flipping any flag.
        """
        n = next(iter(chunk.values())).shape[0]
        for name, dst_list in self.fields.items():
            dst_list[j][off:off + n].copy_(chunk[name])

    def commit_fill(self, j):
        """Mark buffer ``j`` ready after an incremental fill (see ``write_slice``)."""
        with self._cond:
            self._filling[j] = False
            self._valid[j] = True
            self._consumed[j] = 0
            self._seen_rows[j].zero_()
            self._fill_clock += 1
            self._fill_seq[j] = self._fill_clock
            self._cond.notify_all()

    def mark_seen(self, j, rows):
        """Count the distinct, not-yet-seen rows of buffer ``j``'s current fill
        that the consumer is about to yield. ``rows`` is the CPU index tensor of
        exactly the rows trained on this touch. No-op unless counting is armed."""
        if not self.count_seen:
            return
        seen = self._seen_rows[j]
        new = int((~seen[rows]).sum())
        seen[rows] = True
        self.distinct_sims_seen += new


class _FixedParams:
    """Sampler stand-in that hands the simulator a given set of parameters."""

    def __init__(self, sampler, tmnre):
        self._sampler, self._tmnre = sampler, tmnre

    def sample(self, n, t_obs_end):
        assert n == self._tmnre.shape[1]
        return self._sampler.samples_to_bbhx_input(self._tmnre.copy(), t_obs_end), self._tmnre

    def __getattr__(self, name):
        return getattr(self._sampler, name)


def plan_reuse(ring, old_sampler, new_sampler, t_obs_end, move_chunk=2000):
    """Carry the previous round's simulations into the new round's ring, in place.

    Every slot of the new ring gets a parameter draw from the new proposal. A
    draw that falls in A = support(old) & support(new) is replaced by a stored
    row (an old simulation inside A, i.e. an independent draw of the same
    density on A) while any are left; the other slots keep their draw and are
    simulated. The ring therefore holds draws of the new proposal whether or
    not it is nested in the old one.

    Returns ``{buffer: (row offsets, tmnre (P, n))}`` for the slots still to
    simulate plus the counts, or ``None`` if a sampler is of an unknown type.
    Call ``ring.restart()`` afterwards; buffers become readable as the producer
    commits them.
    """
    from pembhb.mask_truncation import proposal_contains

    M, N = ring.M, ring.n * ring.M
    theta = new_sampler.sample(N, t_obs_end)[1]
    in_new, in_old = proposal_contains(new_sampler, theta), proposal_contains(old_sampler, theta)
    if in_new is None or in_old is None:
        return None
    in_a = in_new & in_old
    stored = []
    for j in ring.valid_buffers():   # a buffer whose fill never completed holds rows of an older proposal
        p = ring.fields["params"][j].cpu().numpy().T.astype(np.float64)
        stored.append(j * M + np.nonzero(proposal_contains(new_sampler, p) & proposal_contains(old_sampler, p))[0])
    stored = np.concatenate(stored) if stored else np.zeros(0, dtype=np.int64)
    use = in_a & (np.cumsum(in_a) <= stored.size)
    slots = np.nonzero(use)[0]              # slot of the c-th stored row; slots[c] >= c
    n_used = slots.size
    stored = stored[:n_used]
    for c in range(0, n_used, move_chunk):                  # pack to the front: stored[c] >= c
        ring.move_rows(stored[c:c + move_chunk], np.arange(c, min(c + move_chunk, n_used)))
    for c in reversed(range(0, n_used, move_chunk)):        # spread to the slots, last rows first
        ring.move_rows(np.arange(c, min(c + move_chunk, n_used)), slots[c:c + move_chunk])
    fresh = np.nonzero(~use)[0]
    todo = {j: (fresh[fresh // M == j] % M, theta[:, fresh[fresh // M == j]]) for j in range(ring.n)}
    return {"todo": todo, "n_reused": int(n_used), "n_fresh": int(fresh.size),
            "params": torch.as_tensor(theta.T, dtype=ring.fields["params"][0].dtype)}


class Producer:
    """Background thread that continuously refills a ``RingBuffer`` from a
    simulator.

    Each iteration claims a free-to-fill buffer, generates ``ring.M`` samples on
    the GPU (``sim.sample(M, keep_on_gpu=True)``) and writes them in. It blocks
    in ``acquire_writable`` when no buffer is free (back-pressure) and exits
    cleanly when ``ring.stop()`` is called. Any exception is stored on
    ``self.error`` and the ring is stopped so the consumer never hangs.
    """

    def __init__(self, ring, sim, gen_batch_size=250, plan=None):
        self.ring = ring
        self.sim = sim
        self.gen_batch_size = int(gen_batch_size)  # sub-batch per bbhx call (VRAM)
        self.error = None
        self.n_seed = 0    # buffers filled by the blocking seed_fill_all()
        self.n_chunks = 0  # buffers refreshed by the running producer loop
        # plan_reuse output: per buffer, the slots still to simulate (see plan_reuse)
        self._todo = dict(plan["todo"]) if plan else {}
        self.n_reused = plan["n_reused"] if plan else 0
        self.n_planned = 0  # waveforms simulated to complete the reused buffers
        self._thread = threading.Thread(target=self._run, daemon=True)

    @property
    def samples_generated(self):
        """Total waveforms generated this round = (seed + running) * M + planned."""
        return (self.n_seed + self.n_chunks) * self.ring.M + self.n_planned

    def _fill_planned(self, j):
        """Simulate buffer ``j``'s planned slots at their planned parameters, then commit."""
        offs, theta = self._todo[j]
        real = self.sim.sampler
        try:
            for i in range(0, len(offs), self.gen_batch_size):
                if self.ring._stop:
                    return False
                th = theta[:, i:i + self.gen_batch_size]
                self.sim.sampler = _FixedParams(real, th)
                self.ring.write_rows(j, offs[i:i + self.gen_batch_size],
                                     self._chunk(self.sim.sample(th.shape[1], keep_on_gpu=True)))
                self.n_planned += th.shape[1]
        finally:
            self.sim.sampler = real
        del self._todo[j]
        self.ring.commit_fill(j)
        return True

    def fill_first_planned(self):
        """Blocking: complete the planned buffer with the fewest slots to simulate."""
        self._fill_planned(min(self._todo, key=lambda j: len(self._todo[j][0])))

    def _chunk(self, sample):
        """Map one ``sim.sample`` output onto the ring's field tensors."""
        # sim.sample returns parameters as (n_params, N); the dataset/collate
        # convention is sample-first (N, n_params), matching the HDF5 path
        # (simulator stores ``parameters.T``). Transpose to match.
        params = torch.as_tensor(sample["parameters"]).t().contiguous()
        chunk = {
            "wave_fd": sample["wave_fd"],   # torch CUDA tensor, (N, C, F)
            "params": params,               # (N, n_params), host -> copied on write
        }
        if "wave_td" in self.ring.fields:
            chunk["wave_td"] = sample["wave_td"]
        return chunk

    def _fill(self, j):
        """Fill buffer ``j`` with ``M`` samples, generated in sub-batches of
        ``gen_batch_size`` so bbhx never builds the whole buffer at once
        (bounds the transient VRAM) and written straight into the buffer slice
        (no separate full-M chunk tensor)."""
        M, gb = self.ring.M, self.gen_batch_size
        for off in range(0, M, gb):
            if self.ring._stop:     # round over: leave the buffer as it is (old and new rows, same proposal)
                return False
            n = min(gb, M - off)
            sample = self.sim.sample(n, keep_on_gpu=True)
            self.ring.write_slice(j, off, self._chunk(sample))
        self.ring.commit_fill(j)
        return True

    def seed_fill_all(self):
        """Blocking initial fill of every buffer; call once before ``start()``."""
        for j in range(self.ring.n):
            self._fill(j)
            self.n_seed += 1

    def start(self):
        self._thread.start()

    def join(self, timeout=None):
        self._thread.join(timeout=timeout)

    def _run(self):
        try:
            for j in sorted(self._todo, key=lambda j: len(self._todo[j][0])):
                if not self._fill_planned(j):
                    return
            while True:
                j = self.ring.acquire_writable()
                if j is None:
                    return
                if self._fill(j):
                    self.n_chunks += 1
        except Exception as e:  # noqa: BLE001 - surface to the main thread
            self.error = e
            self.ring.stop()


class StreamingChunkIterable(IterableDataset):
    """Iterable view that streams whole chunks round-robin until ``length``
    samples have been yielded, decoupling the epoch (a sample count) from the
    buffer size.

    Each ``__iter__`` locks **one** buffer at a time via ``acquire`` (=
    ``ring.next_readable``), yields its ``M`` samples in a fresh within-chunk
    permutation, then ``release``s it (= ``ring.release_epoch``) before moving
    to the next buffer. The final chunk of an epoch is read only partially when
    ``length`` is not a multiple of ``M`` — so the epoch ends at exactly
    ``length`` samples, with no ``idx % M`` replay. Consecutive epochs continue
    the round-robin from the ring's internal pointer, so every chunk is read
    once before any is revisited.

    ``acquire``/``release`` are callbacks onto ``StreamingDataModule`` so it can
    track the held buffer (``_active_j``) for the post-``fit`` safety net; the
    ring's one-buffer-at-a-time locking invariant is unchanged.
    """

    def __init__(self, ring, acquire, release, length, seed=None):
        self.ring = ring
        self.acquire = acquire
        self.release = release
        self.length = int(length)
        self.has_td = "wave_td" in ring.fields
        self._seed = seed

    def __len__(self):
        return self.length

    def __iter__(self):
        g = torch.Generator()
        if self._seed is not None:
            g.manual_seed(int(self._seed))
        yielded = 0
        while yielded < self.length:
            j = self.acquire()          # locks one buffer (blocks if none free)
            if j is None:               # ring stopped (producer died / round end)
                return
            try:
                wave_fd = self.ring.fields["wave_fd"][j]
                params = self.ring.fields["params"][j]
                wave_td = self.ring.fields["wave_td"][j] if self.has_td else None
                M = wave_fd.shape[0]
                r = min(M, self.length - yielded)# compute how many rows will be needed for this over-the-buffer iteration
                rows = torch.randperm(M, generator=g)[:r]
                self.ring.mark_seen(j, rows)
                for i in rows.tolist():
                    out = {"wave_fd": wave_fd[i], "params": params[i]}
                    if self.has_td:
                        out["wave_td"] = wave_td[i]
                    yield out
                    yielded += 1

            finally:
                self.release(j)         # free the chunk as soon as its pass ends


class LiveBufferDataset(Dataset):
    """Map-style view over a single ring buffer index ``j`` (legacy behaviour,
    selectable via ``StreamingDataModule(dataset_style="mapstyle")``).

    One buffer is locked for the whole epoch and cycled over (``idx % M``) for
    ``length`` samples. A slow producer therefore just causes data *reuse* (never
    a wait), and because the buffer is only released at the *next* epoch's
    ``train_dataloader`` call, the producer back-pressures during the epoch and
    leaves the GPU to training / the PPKS eval. Relies on
    ``Trainer(reload_dataloaders_every_n_epochs=1)``.
    """

    def __init__(self, ring, j, length=None):
        self.wave_fd = ring.fields["wave_fd"][j]   # (M, C, F) on device
        self.params = ring.fields["params"][j]     # (M, P) on device
        self.M = self.wave_fd.shape[0]
        # length lets one epoch span more steps than the buffer holds by cycling
        # over it (idx % M), so the streaming epoch can match a large HDF5 epoch
        # (and thus the per-epoch validation/callback cadence).
        self.length = int(length) if length else self.M
        self.has_td = "wave_td" in ring.fields
        if self.has_td:
            self.wave_td = ring.fields["wave_td"][j]

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        i = idx % self.M
        out = {"wave_fd": self.wave_fd[i], "params": self.params[i]}
        if self.has_td:
            out["wave_td"] = self.wave_td[i]
        return out


class _FrozenPoolDataset(Dataset):
    """Map-style dataset over a fixed (val/test) pool of GPU tensors."""

    def __init__(self, pool):
        self.w, self.p = pool["wave_fd"], pool["params"]

    def __len__(self):
        return self.w.shape[0]

    def __getitem__(self, i):
        return {"wave_fd": self.w[i], "params": self.p[i]}


class StreamingDataModule(L.LightningDataModule):
    """Drop-in replacement for ``MBHBDataModule`` backed by a live ring buffer.

    Training streams whole chunks round-robin (via ``StreamingChunkIterable``):
    one buffer is locked at a time, read once, then released, until the epoch's
    ``samples_per_epoch`` sample budget is met. The epoch is thus a pure sample
    count, decoupled from the buffer size. Validation/test read a *frozen* pool
    generated once at round start. Noise is produced on-device via the existing
    ``gpu_noise`` deferred path (``mbhb_collate_fn(..., gpu_noise=True)`` +
    ``GPUNoiseMixin.on_after_batch_transfer``).

    The public method surface mirrors ``MBHBDataModule`` so ``_train_joint`` is
    unchanged: ``setup``, ``get_noise_scale``, ``get_asd``, ``get_freqs``,
    ``get_times``, ``get_max_td``, ``get_params_mean_std``,
    ``get_sincos_mean_std``, ``median_snr``, ``train/val/test_dataloader``.
    """

    def __init__(self, ring, sim, val_pool, batch_size, noise_factor=1.0,
                 n_train_noise_realisations=1, device="cuda", samples_per_epoch=None,
                 dataset_style="iterable", params_pool=None):
        super().__init__()
        # dataset_style selects the train-dataloader semantics:
        #   "iterable"  (default) -> StreamingChunkIterable: stream distinct chunks
        #                round-robin until samples_per_epoch, releasing each after
        #                one pass (producer runs continuously = fresher data, but
        #                contends with training for the GPU).
        #   "mapstyle"  (legacy, July-6 commit) -> LiveBufferDataset: lock one
        #                buffer for the whole epoch and cycle over it; producer
        #                back-pressures during the epoch (faster training).
        assert dataset_style in ("iterable", "mapstyle"), dataset_style
        self.dataset_style = dataset_style
        self.ring = ring
        self.sim = sim
        self.val_pool = val_pool          # dict: {"wave_fd": (Mv,C,F), "params": (Mv,P)} on device
        self.batch_size = batch_size
        self.noise_factor = noise_factor
        self.n_train_noise_realisations = n_train_noise_realisations
        self.device = device
        # Epoch = samples_per_epoch training examples (a sample count, not a
        # buffer count): the trainer streams chunks round-robin until this many
        # are read. Defaults to one buffer.
        self.samples_per_epoch = int(samples_per_epoch) if samples_per_epoch else ring.M

        # noise_scale = filtered_asd / sqrt(4*df); on-device so materialize_gpu_noise
        # draws coloured noise on the same device as the (GPU-resident) waveforms.
        noise_scale_np = sim.filtered_asd / np.sqrt(4.0 * sim.df)
        # Train waveforms live on GPU -> GPU noise_scale. The frozen val/test
        # pool lives on CPU (matching the HDF5 raw-batch semantics that manual
        # callback loops read via np.asarray) -> CPU noise_scale.
        self.noise_scale = torch.as_tensor(noise_scale_np, dtype=get_torch_dtype(), device=device)
        self._val_noise_scale = self.noise_scale.cpu()
        self.td_params = None             # FD-only streaming for now

        # Normalisation stats + SNR safety check from the seed-filled buffers
        # (computed once, before the producer starts overwriting anything).
        # Kept on CPU to match MBHBDataModule.get_params_mean_std (downstream
        # code does np.array(mean) on the result).
        # params_pool: given when the ring is still being completed (round-to-round reuse)
        self._params_pool = params_pool if params_pool is not None else torch.cat(
            [ring.fields["params"][j] for j in range(ring.n)], dim=0).cpu()
        self.median_snr = self._compute_median_snr()

        self._active_j = None             # buffer currently locked by the iterator
        self._examples_consumed = 0
        self._epoch = 0                   # per-epoch seed for within-chunk shuffle
        self.test = _FrozenPoolDataset(val_pool)  # exposed for PP-KS eval

    # --- normalisation / metadata (MBHBDataModule contract) --------------

    def _compute_median_snr(self):
        wave = self.val_pool["wave_fd"].detach().cpu().numpy()
        snr = self.sim.get_SNR_FD(wave)
        return float(np.median(np.asarray(snr)))

    def setup(self, stage=None):
        pass  # buffers are already allocated and seed-filled by the caller

    def get_noise_scale(self):
        return self.noise_scale

    def get_asd(self):
        return torch.as_tensor(self.sim.asd, dtype=get_torch_dtype(), device=self.device)

    def get_freqs(self):
        return self.sim.freqs

    def get_times(self):
        return None

    def get_max_td(self):
        return None

    def get_params_mean_std(self):
        p = self._params_pool
        return p.mean(dim=0), p.std(dim=0)

    def get_sincos_mean_std(self, periodic_bc_params):
        indices, k_by_index = parse_periodic_bc_spec(periodic_bc_params)
        p = self._params_pool
        sincos_mean, sincos_std = [], []
        for idx in indices:
            col = k_by_index[idx] * p[:, idx]
            s, c = torch.sin(col), torch.cos(col)
            sincos_mean.extend([s.mean().item(), c.mean().item()])
            sincos_std.extend([s.std().item(), c.std().item()])
        return sincos_mean, sincos_std

    # --- dataloaders ------------------------------------------------------

    def _collate(self, shuffle, n_noise, noise_scale):
        nf, td = self.noise_factor, self.td_params
        return lambda b: mbhb_collate_fn(b, noise_scale, nf, noise_shuffling=shuffle, td_params=td,
                                         n_noise_realisations=n_noise, gpu_noise=True,
                                         noise_model=self.sim.noise_model)

    def _acquire(self):
        """Lock the next buffer round-robin and remember it (safety-net for
        ``release_active``). Returns ``None`` if the ring was stopped."""
        j = self.ring.next_readable()
        self._active_j = j
        return j

    def _release(self, j):
        if j is not None:
            self.ring.release_epoch(j)
        if self._active_j == j:
            self._active_j = None

    def train_dataloader(self, shuffle=True, num_workers=None, pin_memory=False,
                         single_chunk=False):
        length = self.ring.M if single_chunk else self.samples_per_epoch

        if self.dataset_style == "mapstyle":
            # Legacy: release the buffer trained on last epoch, then claim the next
            # one and cycle over it for `length` samples. Relies on
            # Trainer(reload_dataloaders_every_n_epochs=1).
            if self._active_j is not None:
                self.ring.release_epoch(self._active_j)
            self._active_j = self.ring.next_readable()
            ds = LiveBufferDataset(self.ring, self._active_j, length=length)
            return DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle, num_workers=0,
                              collate_fn=self._collate(shuffle, self.n_train_noise_realisations,
                                                       self.noise_scale))

        # Stream chunks round-robin until samples_per_epoch samples are read; the
        # iterable locks one buffer at a time (invariant unchanged). shuffle is
        # honoured *within* each chunk. single_chunk caps the epoch at one buffer
        # (M samples) for cheap normalisation-stat passes.
        seed = self._epoch if shuffle else None
        self._epoch += 1
        ds = StreamingChunkIterable(self.ring, self._acquire, self._release,
                                    length=length, seed=seed)
        # num_workers MUST be 0: workers are separate processes and cannot share
        # the parent process's GPU tensors. shuffle=False at the DataLoader level
        # (an IterableDataset can't use it); shuffling is done inside the iterable.
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=0,
                          collate_fn=self._collate(shuffle, self.n_train_noise_realisations,
                                                   self.noise_scale))

    def _val_loader(self):
        return DataLoader(self.test, batch_size=self.batch_size, shuffle=False,
                          num_workers=0, collate_fn=self._collate(False, 1, self._val_noise_scale))

    def val_dataloader(self):
        return self._val_loader()

    def test_dataloader(self):
        return self._val_loader()

    def release_active(self):
        """Release the final epoch's buffer (call once after trainer.fit)."""
        if self._active_j is not None:
            self.ring.release_epoch(self._active_j)
            self._active_j = None
