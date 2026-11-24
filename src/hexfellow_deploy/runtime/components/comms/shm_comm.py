import hashlib
import math
import struct
import sys
import time
from multiprocessing import shared_memory
from typing import Tuple, Optional, Generator
from typing_extensions import override
from contextlib import contextmanager
import logging

import numpy as np
import posix_ipc

from hexfellow_deploy.runtime.components.comms.base_comm import DABaseComm

# Python 3.13+ lets us opt a SharedMemory out of the resource_tracker (we manage
# unlink ourselves), which avoids the "N leaked shared_memory objects" warnings
# under fork. No-op on older runtimes (e.g. the 3.10 ROS robot env).
_TRACK_KW = {"track": False} if sys.version_info >= (3, 13) else {}


class DASHMComm(DABaseComm):
    """Shared memory communication component.

    A topic owns exactly one shared-memory segment **and** one POSIX named
    semaphore (a per-topic mutex), both keyed off the topic name. Because the
    semaphore is *named*, it can be reopened by spawned workers and unrelated
    processes (or inherited through fork) — so
    :meth:`DASHMNumPyComm.attach` yields a fully-functional comm (buffer + lock),
    not just a raw buffer. The owner (``create=True``) creates both and unlinks
    them on cleanup; an attacher (``create=False``) opens both by name.

    Caveat: a POSIX semaphore is not released if its holder is killed mid-write,
    so a crash between ``acquire`` and ``release`` wedges blocking readers until
    the next restart (the owner's create-path unlinks stale locks). Consumers in
    a real-time loop should pass a finite ``timeout`` rather than block forever.
    """

    _SEM_PREFIX = "/da_"
    _SEM_SUFFIX = "_lock"
    _HEADER = struct.Struct(">8sQ")
    _HEADER_MAGIC = b"HFIPC001"

    def __init__(self, name: str, size: int, *, create: bool = True):
        super().__init__(name)
        self._size = size
        self._create = create
        self._payload_offset = self._HEADER.size if sys.platform == "darwin" else 0
        # Darwin limits POSIX IPC names to 31 bytes. Keep the public/logical
        # topic name unchanged and map both kinds of IPC to a stable short name.
        # Linux keeps its historical names for existing attach() consumers.
        if sys.platform == "darwin":
            digest = hashlib.sha256(self._name.encode("utf-8")).hexdigest()[:24]
            self._shm_name = f"hf_{digest}"
            self._sem_name = f"/hf_{digest}"
        else:
            self._shm_name = self._name
            self._sem_name = f"{self._SEM_PREFIX}{self._name}{self._SEM_SUFFIX}"
        self._shm = None
        self._sem = None

    def __getstate__(self):
        """Send IPC identities, never open handles or copied array payloads."""
        state = self.__dict__.copy()
        state["_reopen_on_unpickle"] = self._shm is not None
        state["_shm"] = None
        state["_sem"] = None
        if "_array" in state:
            state["_array"] = None
        if state["_reopen_on_unpickle"]:
            # The original process remains the only owner of unlink().
            state["_create"] = False
        return state

    def __setstate__(self, state):
        reopen = state.pop("_reopen_on_unpickle", False)
        self.__dict__.update(state)
        if reopen:
            # Dynamic dispatch rebuilds the NumPy view for every wrapper type.
            self.initialize()

    @override
    def initialize(self) -> bool:
        """Create (or attach to) the shared memory segment and its named lock.

        The owner creates the semaphore (the per-topic mutex, initial value 1)
        *before* the segment, so any process that can open the segment is
        guaranteed the lock already exists.
        """
        if self._create:
            logging.getLogger("DASHMComm").info(f"Creating shared memory {self._name}")
            # remove any stale segment / semaphore from a previous crashed run
            try:
                stale = shared_memory.SharedMemory(name=self._shm_name, **_TRACK_KW)
                stale.close()
                stale.unlink()
            except FileNotFoundError:
                pass
            try:
                posix_ipc.unlink_semaphore(self._sem_name)
            except posix_ipc.ExistentialError:
                pass
            self._sem = posix_ipc.Semaphore(
                self._sem_name, flags=posix_ipc.O_CREAT,
                initial_value=0 if self._payload_offset else 1
            )
        else:
            logging.getLogger("DASHMComm").info(
                f"Attaching to shared memory {self._name}"
            )
            try:
                self._sem = posix_ipc.Semaphore(self._sem_name)
            except posix_ipc.ExistentialError as e:
                raise FileNotFoundError(
                    f"attach: lock semaphore for topic '{self._name}' not found "
                    f"({self._sem_name}) — is the owner (DAManager) running?"
                ) from e
        try:
            self._shm = shared_memory.SharedMemory(
                name=self._shm_name, create=self._create,
                size=self._size+self._payload_offset, **_TRACK_KW
            )
            if self._payload_offset:
                # Darwin can round fstat().st_size up to a page. A wire header
                # records the declared bytes so differently sized topics within
                # that same page still fail attachment. Linux retains its wire
                # layout and exact fstat size check.
                if self._create:
                    self._shm.buf[:self._payload_offset] = self._HEADER.pack(
                        self._HEADER_MAGIC, self._size
                    )
                    self._sem.release()
                else:
                    with self._hold(.5) as acquired:
                        if not acquired:
                            raise TimeoutError(f"attach: topic '{self._name}' lock is unavailable")
                        self._validate_mapping()
            else:
                self._validate_mapping()
        except BaseException:
            # A failed attach must close its handles without unlinking the owner.
            self._close_handles()
            raise
        logging.getLogger("DASHMComm").info(f"Shared memory {self._name} initialized")
        self._initialized.value = True
        return True

    def _validate_mapping(self):
        actual = self._shm.size
        if self._payload_offset:
            if actual < self._payload_offset:
                raise ValueError(f"attach: invalid IPC header for '{self._name}'")
            magic, declared = self._HEADER.unpack(bytes(self._shm.buf[:self._payload_offset]))
            if magic != self._HEADER_MAGIC or actual < self._payload_offset+declared:
                raise ValueError(f"attach: invalid IPC header for '{self._name}'")
        else:
            declared = actual
        if declared != self._size:
            raise ValueError(
                f"attach size mismatch for '{self._name}': declared {self._size} bytes "
                f"but the live segment declares {declared} bytes — the attaching process "
                f"must supply the same shape/dtype the owner created."
            )

    def _acquire(self, timeout: Optional[float]) -> bool:
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("Semaphore timeout must be finite and nonnegative")
        if sys.platform != "darwin" or timeout is None or timeout == 0:
            try:
                self._sem.acquire(timeout)
                return True
            except posix_ipc.BusyError:
                return False

        # macOS has no sem_timedwait. Try the same named mutex without blocking,
        # using a monotonic deadline so a clock adjustment cannot extend a lease.
        deadline = time.monotonic() + timeout
        while True:
            try:
                self._sem.acquire(0)
                return True
            except posix_ipc.BusyError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(0.0001, remaining))
                if time.monotonic() >= deadline:
                    return False

    @contextmanager
    def _hold(self, timeout: Optional[float]) -> Generator[bool, None, None]:
        """Yield False on timeout, and release only a successfully acquired lock."""
        acquired = self._acquire(timeout)
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            self._sem.release()

    @override
    def run(self) -> None:
        """Run the shared memory communication component."""
        pass  # nothing to do here

    def _close_handles(self):
        # Drop the NumPy view before closing its mmap. Spawned copies have
        # create=False, so this never unlinks IPC owned by their parent.
        if hasattr(self, "_array"):
            self._array = None
        try:
            if self._shm is not None:
                segment, self._shm = self._shm, None
                try:
                    if self._create:
                        segment.unlink()
                finally:
                    segment.close()
        finally:
            if self._sem is not None:
                semaphore, self._sem = self._sem, None
                try:
                    if self._create:
                        semaphore.unlink()
                finally:
                    semaphore.close()

    @override
    def clean_up(self) -> bool:
        """Close local handles; only the creating process unlinks the IPC."""
        self._close_handles()
        self._cleaned_up.value = True
        return True


class DASHMNumPyComm(DASHMComm):
    """Shared memory communication component for numpy arrays."""

    def __init__(
        self,
        name: str,
        size: Tuple[int, ...],
        dtype: np.dtype,
        *,
        create: bool = True,
    ):
        # compute the size of the shared memory. Normalize the shape to a tuple so
        # `.shape` is always iterable regardless of how the config expressed it
        # (e.g. `15`, `[15]`, or `${tuple:[15]}`).
        self._dtype = np.dtype(dtype)
        self._timestamp_size = 8
        self._shape = (int(size),) if isinstance(size, int) else tuple(size)
        shm_size = int(np.prod(self._shape) * self._dtype.itemsize) + self._timestamp_size
        super().__init__(name, shm_size, create=create)
        self._array = None

    @classmethod
    def attach(cls, *args, **kwargs) -> "DASHMNumPyComm":
        """Map a segment created by another (non-forked) process.

        Builds the wrapper with ``create=False`` and initializes it, so an
        external consumer (e.g. a model runner in its own process) can read/write
        a topic owned by a running :class:`DAManager`. The positional/keyword
        args are the wrapper's own (e.g. ``joint_names``, ``height``/``width``);
        pass exactly the shape/dtype the owner created — a size mismatch raises
        in ``initialize``. The per-topic named semaphore is opened by name, so
        ``send``/``receive`` on an attached comm are lock-protected against the
        owner's writes.
        """
        if "create" in kwargs:
            raise TypeError("attach() always uses create=False; do not pass 'create'")
        comm = cls(*args, create=False, **kwargs)
        comm.initialize()
        return comm

    @override
    def initialize(self) -> bool:
        """Initialize the shared memory."""
        super().initialize()

        self._array = np.ndarray(
            self._shape, dtype=self._dtype, buffer=self._shm.buf[self._payload_offset+self._timestamp_size :
                                                        self._payload_offset+self._size]
        )
        return True

    @override
    def send(
        self, data: Tuple[float, np.ndarray], timeout: Optional[float] = None
    ) -> bool:
        timestamp, data = data
        assert isinstance(timestamp, float)
        assert (
            data.shape == self._array.shape
        ), f"Shape mismatch: {data.shape} != {self._array.shape}"
        assert (
            data.dtype == self._array.dtype
        ), f"Dtype mismatch: {data.dtype} != {self._array.dtype}"
        with self._hold(timeout) as acquired:
            if not acquired:
                return False
            self._array[:] = data
            self._shm.buf[self._payload_offset : self._payload_offset+self._timestamp_size] = struct.pack(">d", timestamp)
        return True

    @override
    def receive(self, timeout: Optional[float] = None) -> Tuple[float, np.ndarray]:
        with self._hold(timeout) as acquired:
            if not acquired:
                return 0.0, np.zeros(self._shape, dtype=self._dtype)
            timestamp = struct.unpack(">d", self._shm.buf[self._payload_offset : self._payload_offset+self._timestamp_size])[0]
            return timestamp, self._array.copy()

    @property
    def dtype(self) -> np.dtype:
        """Get the dtype of the shared memory."""
        return self._dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        """Get the shape of the shared memory."""
        return self._shape

    @property
    def array(self) -> np.ndarray:
        """Get the array of the shared memory.
        Warning: this is not lock-protected. Do not modify the array directly.
        """
        return self._array

    @contextmanager
    def zero_copy_receive(
        self, timeout: Optional[float] = None
    ) -> Generator[Tuple[float, np.ndarray], None, None]:
        """Context manager that allows zero-copy receive of the shared memory.
        Writing to the array is not allowed.
        """
        with self._hold(timeout) as acquired:
            if not acquired:
                yield 0.0, np.zeros(self._shape, dtype=self._dtype)
                return
            timestamp = struct.unpack(">d", self._shm.buf[self._payload_offset : self._payload_offset+self._timestamp_size])[0]
            try:
                self._array.flags.writeable = False
                yield timestamp, self._array
            finally:
                self._array.flags.writeable = True
