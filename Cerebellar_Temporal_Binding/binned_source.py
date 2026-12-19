"""Index prequantized events for fixed-step simulations."""

from __future__ import annotations

import brainstate
import brainunit as u
import jax
import jax.numpy as jnp
import numpy as np

from braincell.network.event import EventSequence, EventTable, _round_half_up_steps


@jax.jit
def _arrival_ticks(times_ms, delay_ms, dt_ms):
    return _round_half_up_steps((times_ms + delay_ms) / dt_ms).astype(jnp.int32)


class BinnedEventSequence(EventSequence):
    """Use a count-table lookup while retaining the original event timestamps.

    Configure the step size, recording duration, and allowed static delays
    before connecting the source. Exact duplicate schedules share storage.
    Pass a fixed capacity to keep the JAX array shapes constant across seeds.
    """

    @classmethod
    def from_times(
        cls, times, *, dt_ms, duration_ms, max_unique_sources=None, delays_ms=(0.0,), name=None,
    ):
        rows = tuple(times)
        return cls(rows, dt_ms, duration_ms, max_unique_sources, delays_ms, name)

    def __init__(self, times, dt_ms, duration_ms, max_unique_sources, delays_ms, name):
        delays = np.unique([0.0, *delays_ms])
        if (
            not np.isfinite(delays).all() or np.any(delays < 0.0)
            or not np.isfinite([dt_ms, duration_ms]).all()
            or not 0.0 < dt_ms <= duration_ms
        ):
            raise ValueError("Require positive finite duration and step, and finite nonnegative delays.")
        capacity = len(times) if max_unique_sources is None else max_unique_sources
        if not isinstance(capacity, (int, np.integer)) or capacity < 1:
            raise ValueError("Require a positive number of unique schedules.")
        n_ticks = int(np.ceil((duration_ms + delays[-1]) / dt_ms)) + 2
        self._dt_ms = float(dt_ms)
        self._duration_ms = float(duration_ms)
        self._delays_ms = delays
        self._capacity = int(capacity)
        self._n_ticks = n_ticks
        table, rows, counts = self._compile_rows(times)
        super().__init__(len(times), table, name)
        self._rows = brainstate.ShortTermState(jnp.asarray(rows))
        self._counts = brainstate.ShortTermState(jnp.asarray(counts))

    def _compile_rows(self, times):
        active_rows = []
        groups = {}
        rows = np.empty(len(times), dtype=np.int32)
        for i, row in enumerate(times):
            if not isinstance(row, u.Quantity):
                raise TypeError("BinnedEventSequence expects one time quantity per source.")
            values = np.asarray(row.to_decimal(u.ms), dtype=np.float64).reshape(-1)
            key = values.tobytes()
            if key not in groups:
                groups[key] = len(groups)
            active_rows.append(values)
            rows[i] = groups[key]

        if len(groups) > self._capacity:
            raise ValueError(f"Got {len(groups)} unique schedules, above capacity {self._capacity}.")
        lengths = np.array([len(row) for row in active_rows], dtype=int)
        all_times = np.concatenate(active_rows) if active_rows else np.empty(0, dtype=float)
        table = EventTable(
            source_index=np.repeat(np.arange(len(times), dtype=np.int64), lengths),
            time=all_times * u.ms,
        )
        if np.any(all_times > self._duration_ms):
            raise ValueError("Events lie past the configured duration.")

        _, representative = np.unique(rows, return_index=True)
        unique_schedules = [active_rows[i] for i in representative]
        inputs = np.concatenate(unique_schedules) if unique_schedules else np.empty(0, dtype=float)
        group_idx = np.repeat(np.arange(len(unique_schedules)), [len(row) for row in unique_schedules])
        counts = np.zeros((len(self._delays_ms), self._capacity, self._n_ticks), dtype=np.uint8)
        for i, delay in enumerate(self._delays_ms):
            ticks = np.asarray(_arrival_ticks(jnp.asarray(inputs), delay, self._dt_ms))
            slots, multiplicity = np.unique(group_idx * self._n_ticks + ticks, return_counts=True)
            if np.any(multiplicity > np.iinfo(np.uint8).max):
                raise ValueError("An event bin contains more than 255 spikes from one source.")
            counts[i].reshape(-1)[slots] = multiplicity
        return table, rows, counts

    def set_times(self, times):
        """Change trial input while keeping JIT shapes and brainstate handles fixed."""
        times = tuple(times)
        if len(times) != self.size:
            raise ValueError("Cannot change the number of source endpoints.")
        table, rows, counts = self._compile_rows(times)
        object.__setattr__(self, "events", table)
        self._rows.value = jnp.asarray(rows)
        self._counts.value = jnp.asarray(counts)

    def current_event_count(self, source_index):
        """Read the zero-delay count at the active BrainState boundary."""
        return self.event_count(
            source_index, t=brainstate.environ.get("t"), delay=0.0 * u.ms,
            dt=brainstate.environ.get_dt(),
        )

    def event_count(self, source_index, *, t, delay, dt):
        sources = np.asarray(source_index, dtype=np.int64).reshape(-1)
        call_dt = float(dt.to_decimal(u.ms))
        if not np.isclose(call_dt, self._dt_ms, rtol=1e-7, atol=0.0):
            raise ValueError("Event lookup step differs from its configured dt.")
        delay_ms = np.asarray(delay.to_decimal(u.ms), dtype=float)
        delay_idx = np.searchsorted(self._delays_ms, delay_ms).clip(0, len(self._delays_ms) - 1)
        if np.any(self._delays_ms[delay_idx] != delay_ms):
            raise ValueError("Event lookup delay was not configured.")

        t_ms = jnp.asarray(t.to_decimal(u.ms))
        tick = _round_half_up_steps(t_ms / jnp.asarray(call_dt))
        valid_tick = (tick >= 0) & (tick < self._n_ticks)
        safe_tick = tick.astype(jnp.int32).clip(0, self._n_ticks - 1)
        valid_source = (sources >= 0) & (sources < self.size)
        group = self._rows.value[sources.clip(0, self.size - 1)]
        counts = self._counts.value[delay_idx, group, safe_tick]
        return jnp.where(valid_tick & valid_source, counts.astype(jnp.int32), 0)
